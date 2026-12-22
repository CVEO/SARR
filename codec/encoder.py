"""R4F transform and parallel Zstandard encoding."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import zstandard as zstd

from codec.config import (
    Compression, DEFAULT_GPU_SLOTS, DEFAULT_MAX_ESCAPE_BYTES, DEFAULT_MAX_EVENTS,
    DEFAULT_WORKERS, FRAME_BYTES, Geometry, validate_capacity, validate_backend_resources,
)
from container.format import (
    ContainerRecord, FLAG_PARTIAL, FLAG_RESET, FLAG_TAIL_CARRY, HEADER_BYTES,
    RECORD_BYTES, container_path, default_header,
)
from dataio.integrity import MIB, sha
from dataio.output import exclusive_output
from dataio.packed import validate_raw


def compress(ticket, params):
    payload = ticket.view()
    payload_hash = sha(payload)
    blob = zstd.ZstdCompressor(compression_params=params).compress(payload)
    return blob, dict(payload_sha256=payload_hash, compressed_sha256=sha(blob))


def read_slot(handle, slot, frames):
    if slot.future is not None:
        slot.future.result()
    view = memoryview(slot.host_input[:frames * FRAME_BYTES])
    total = 0
    while total < len(view):
        size = handle.readinto(view[total:])
        if not size:
            raise IOError('short packed input read')
        total += size


class Encoder:
    def __init__(self, *, geometry=Geometry(), compression=Compression(),
                 workers=DEFAULT_WORKERS, slots=DEFAULT_GPU_SLOTS,
                 max_events=DEFAULT_MAX_EVENTS, max_escape_bytes=DEFAULT_MAX_ESCAPE_BYTES,
                 backend='gpu'):
        validate_backend_resources(backend, workers, slots)
        validate_capacity(max_events, max_escape_bytes)
        self.geometry = geometry
        self.compression = compression
        self.params = zstd.ZstdCompressionParameters.from_level(
            compression.zstd_level, window_log=compression.window_log, threads=0)
        if backend == 'cpu':
            from codec.cpu import CPUEncoder

            self.front = CPUEncoder(geometry, max_events, max_escape_bytes, workers)
        else:
            from gpu.encoder import AsyncFrontend

            self.front = AsyncFrontend(geometry, max_events, max_escape_bytes, slots)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.closed = False

    def close(self):
        if not self.closed:
            self.reader.shutdown(wait=True)
            self.pool.shutdown(wait=True)
            self.front.synchronize()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def encode(self, source, target):
        if self.closed:
            raise RuntimeError('encoder is closed')
        source, target = Path(source), container_path(target)
        started = time.perf_counter()
        frames = validate_raw(source)
        sf_frames = self.geometry.sf_frames
        record_count = (frames + sf_frames - 1) // sf_frames
        header = default_header(record_count, self.geometry)
        records, hashes, pending = [], [], deque()
        slots = self.front.slots
        self.front.reset_scene()

        try:
            with source.open('rb', buffering=0) as inp, exclusive_output(target) as out:
                # Reserve space for the file header and superframe index.
                out.seek(HEADER_BYTES + record_count * RECORD_BYTES)

                # Write the oldest pending compressed superframe.
                def collect():
                    index, start, count, ticket, future = pending.popleft()
                    blob, digests = future.result()
                    flags = FLAG_RESET if ticket.reset else 0
                    if count != sf_frames:
                        flags |= FLAG_PARTIAL
                        if not ticket.reset:
                            flags |= FLAG_TAIL_CARRY
                    records.append(ContainerRecord(
                        out.tell(), len(blob), ticket.size, index, start, count, flags))
                    out.write(blob)
                    hashes.append(digests)

                read = self.reader.submit(read_slot, inp, slots[0], min(frames, sf_frames))
                # Overlap input reads, transforms and compression.
                for index, start in enumerate(range(0, frames, sf_frames)):
                    count = min(sf_frames, frames - start)
                    read.result()
                    slot = slots[index % len(slots)]
                    if len(slots) > 1 and start + count < frames:
                        read = self.reader.submit(
                            read_slot, inp, slots[(index + 1) % len(slots)],
                            min(sf_frames, frames - start - count))
                    ticket = self.front.submit(slot, index, start, count, count != sf_frames)
                    slot.future = self.pool.submit(compress, ticket, self.params)
                    pending.append((index, start, count, ticket, slot.future))
                    if len(pending) >= len(slots):
                        collect()
                    if len(slots) == 1 and start + count < frames:
                        read = self.reader.submit(
                            read_slot, inp, slot, min(sf_frames, frames - start - count))
                while pending:
                    collect()

                # Write metadata and fill in the reserved index.
                metadata = json.dumps(dict(
                    zstd_level=self.compression.zstd_level,
                    window_log=self.compression.window_log,
                    records=hashes,
                ), separators=(',', ':')).encode('utf-8')
                header = replace(header, metadata_offset=out.tell(), metadata_bytes=len(metadata))
                out.write(metadata)
                out.seek(0)
                out.write(header.pack())
                for record in records:
                    out.write(record.pack())
        except BaseException:
            self.close()
            raise

        wall = time.perf_counter() - started
        return dict(frames=frames, raw_bytes=frames * FRAME_BYTES,
                    compressed_bytes=target.stat().st_size, wall_seconds=wall,
                    throughput_mib_s=frames * FRAME_BYTES / MIB / wall)
