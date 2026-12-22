"""Parallel Zstandard decoding with ordered R4F reconstruction and writes."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time

from codec.config import (
    DEFAULT_GPU_SLOTS, DEFAULT_HOST_BUFFERS, DEFAULT_WORKERS, FRAME_BYTES,
    validate_backend_resources,
)
from container.format import read_compressed_record, read_container
from dataio.integrity import MIB
from dataio.output import exclusive_output

from .host import decompress


def write_frames(output, view):
    if output.write(view) != len(view):
        raise IOError('short decoded write')


def write_ticket(output, ticket):
    write_frames(output, ticket.view())


class Decoder:
    def __init__(self, *, workers=DEFAULT_WORKERS, slots=DEFAULT_GPU_SLOTS,
                 host_buffers=DEFAULT_HOST_BUFFERS, backend='gpu'):
        validate_backend_resources(backend, workers, slots, host_buffers)
        self.backend = backend
        self.slots = slots if backend == 'gpu' else workers
        self.host_buffers = host_buffers
        self.engine = None
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.writer = ThreadPoolExecutor(max_workers=1) if backend == 'gpu' else None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        if self.writer is not None:
            self.writer.shutdown(wait=True)
        self.pool.shutdown(wait=True)

    def prepare(self, source):
        """Prepare the reconstruction backend outside a benchmark's timed region."""
        container = read_container(source)
        capacity = max(record.payload_size for record in container.records)
        if (self.engine is None or self.engine.geometry != container.geometry
                or self.engine.capacity < capacity):
            self.engine = None
            if self.backend == 'cpu':
                from codec.cpu import CPUDecoder

                self.engine = CPUDecoder(capacity, container.geometry)
            else:
                from gpu.decoder import GPUDecoder

                self.engine = GPUDecoder(capacity, container.geometry, slots=self.slots,
                                         host_buffers=self.host_buffers)

    def decode(self, source, target):
        if self.closed:
            raise RuntimeError('decoder is closed')
        started = time.perf_counter()
        container = read_container(source)
        capacity = max(record.payload_size for record in container.records)
        if (self.engine is None or self.engine.geometry != container.geometry
                or self.engine.capacity < capacity):
            raise ValueError('prepare the decoder for this container before decoding')
        engine = self.engine
        engine.reset_scene()
        frames = sum(record.frame_count for record in container.records)
        reads, writes = deque(), deque()
        records = iter(zip(container.records, container.metadata['records']))

        with container.path.open('rb') as inp, exclusive_output(target) as out:
            # Read ahead and queue Zstandard decompression.
            def prefetch():
                item = next(records, None)
                if item is not None:
                    record, meta = item
                    blob = read_compressed_record(inp, record)
                    future = self.pool.submit(
                        decompress, blob, record, meta, container.metadata['window_log'])
                    reads.append((record, future))

            try:
                for _ in range(self.slots):
                    prefetch()
                # Rebuild and write the superframes in file order.
                while reads:
                    record, future = reads.popleft()
                    payload = future.result()
                    prefetch()
                    if self.backend == 'cpu':
                        write_frames(out, engine.decode(payload, record))
                        continue
                    if len(writes) >= self.host_buffers:
                        writes.popleft().result()
                    slot = engine.slots[record.sf_index % len(engine.slots)]
                    ticket = engine.submit(payload, record, slot)
                    ticket.lease.future = self.writer.submit(write_ticket, out, ticket)
                    writes.append(ticket.lease.future)
                while writes:
                    writes.popleft().result()
                if out.tell() != frames * FRAME_BYTES or engine.completed_frames() != frames:
                    raise ValueError('decoded frame count mismatch')
            finally:
                # A failed future must not leave the writer using a closing file.
                for future in writes:
                    try:
                        future.result()
                    except Exception:
                        pass
                if self.backend == 'gpu':
                    for stream in (engine.h2d, engine.compute, engine.d2h):
                        stream.synchronize()

        wall = time.perf_counter() - started
        return dict(frames=frames, raw_bytes=frames * FRAME_BYTES, wall_seconds=wall,
                    throughput_mib_s=frames * FRAME_BYTES / MIB / wall)
