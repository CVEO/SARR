"""Three-stream GPU frontend for SARR interval differencing and R4F."""
from dataclasses import dataclass
import struct
import numpy as np
import cupy as cp
from pathlib import Path
from codec.config import tile_pixel_order
from container.payload import pack_payload_header

CUDA = Path(__file__).with_name("encode.cu").read_text(encoding="utf-8")
SCAN = cp.RawKernel(CUDA, "scan")
PACK = cp.RawKernel(CUDA, "pack")
PREFIX = 64 + 200000
BODY = PREFIX + 72


def pinned(size, dtype=np.uint8):
    dt = np.dtype(dtype)
    owner = cp.cuda.alloc_pinned_memory(size * dt.itemsize)
    return np.frombuffer(owner, dt, count=size)


@dataclass
class Slot:
    host_input: object
    device_input: object
    host_wire: object
    device_wire: object
    uploaded: object
    emitted: object
    ready: object
    future: object = None


@dataclass
class Ticket:
    slot: Slot
    size: int
    reset: bool

    def view(self):
        self.slot.ready.synchronize()
        return memoryview(self.slot.host_wire[:self.size])


class AsyncFrontend:
    def __init__(self, geometry, max_events, max_escape, slots):
        self.geo = geometry
        self.compute = cp.cuda.Stream(non_blocking=True)
        self.h2d = cp.cuda.Stream(non_blocking=True)
        self.d2h = cp.cuda.Stream(non_blocking=True)
        self.order = cp.asarray(tile_pixel_order(geometry.tile_size), dtype=cp.int32)
        self.last = cp.empty(100000, cp.int32)
        self.prev = cp.empty(100000, cp.uint16)
        self.counts = cp.empty(100000, cp.uint32)
        self.lengths = cp.empty_like(self.counts)
        self.nes = cp.empty_like(self.counts)
        self.eo = cp.empty_like(self.counts)
        self.bo = cp.empty_like(self.counts)
        self.tags = cp.empty(max_events, cp.uint8)
        self.error = cp.empty(1, cp.int32)
        self.meta_host = pinned(4, np.uint32)
        self.meta_ready = cp.cuda.Event(disable_timing=True)
        self.max_events, self.max_escape = max_events, max_escape
        capacity = BODY + (max_events + 3) // 4 + max_escape
        self.slots = []
        for _ in range(slots):
            self.slots.append(Slot(
                pinned(geometry.sf_frames * 12500),
                cp.empty(geometry.sf_frames * 12500, cp.uint8),
                pinned(capacity), cp.empty(capacity, cp.uint8),
                cp.cuda.Event(disable_timing=True),
                cp.cuda.Event(disable_timing=True),
                cp.cuda.Event(disable_timing=True)))
        cp.cuda.get_current_stream().synchronize()
        self.reset_scene()

    # Clear the interval state before starting a new recording.
    def reset_scene(self):
        self.synchronize()
        with self.compute:
            self.last.fill(-1)
            self.prev.fill(0)
        self.next_frame = 0
        for slot in self.slots:
            slot.future = None

    def synchronize(self):
        for stream in (self.h2d, self.compute, self.d2h):
            stream.synchronize()

    def submit(self, slot, sf, start, nf, partial):
        if start != self.next_frame:
            raise ValueError('noncontiguous SF state')
        reset = self.geo.should_reset(sf, partial)
        nraw = nf * 12500
        rt = cp.cuda.runtime
        rt.memcpyAsync(slot.device_input.data.ptr, slot.host_input.ctypes.data,
                       nraw, rt.memcpyHostToDevice, self.h2d.ptr)
        slot.uploaded.record(self.h2d)
        with self.compute:
            self.compute.wait_event(slot.uploaded)
            if reset:
                self.last.fill(-1)
                self.prev.fill(0)
            self.error.fill(0)
            # Analysis does not use the output pointers.
            args = (slot.device_input, np.int32(nf), np.int32(start),
                    np.int32(not reset), self.order, self.last, self.prev,
                    self.counts, self.lengths, self.nes, self.eo, self.bo,
                    self.tags, slot.device_wire, slot.device_wire[64:PREFIX])
            # Count events and escape bytes before sizing the payload.
            SCAN((391,), (256,), args + (np.int32(0), self.error))
            cp.cumsum(self.counts, dtype=cp.uint32, out=self.eo)
            cp.cumsum(self.lengths, dtype=cp.uint32, out=self.bo)
            meta = cp.stack((self.eo[-1], self.bo[-1],
                             cp.sum(self.nes, dtype=cp.uint32), self.error[0])).astype(cp.uint32)
            rt.memcpyAsync(self.meta_host.ctypes.data, meta.data.ptr, 16,
                           rt.memcpyDeviceToHost, self.compute.ptr)
            self.meta_ready.record(self.compute)
        # Output length is data dependent. This one host synchronization stays.
        self.meta_ready.synchronize()
        n, nb, ne, error = map(int, self.meta_host)
        if error or n > self.max_events or nb > self.max_escape:
            raise ValueError(('invalid interval or capacity exceeded', n, nb, error))
        nt = (n + 3) // 4
        size = BODY + nt + nb
        slot.host_wire[:64] = np.frombuffer(
            pack_payload_header(self.geo, nf, n, nt, nb, ne, reset), dtype=np.uint8)
        struct.pack_into('<9Q', slot.host_wire, PREFIX, nt, 0, 0, 0, 0, 0, 0, 0, nb)
        with self.compute:
            self.eo -= self.counts
            self.bo -= self.lengths
            rt.memcpyAsync(slot.device_wire.data.ptr + PREFIX,
                           slot.host_wire.ctypes.data + PREFIX, 72,
                           rt.memcpyHostToDevice, self.compute.ptr)
            # Write the tags and escapes into their assigned ranges.
            emit_args = args[:13] + (slot.device_wire[BODY + nt:size], args[14])
            SCAN((391,), (256,), emit_args + (np.int32(1), self.error))
            if nt:
                PACK(((nt + 255) // 256,), (256,),
                     (self.tags, slot.device_wire[BODY:BODY + nt], np.uint32(n)))
            slot.emitted.record(self.compute)
        # Copy the finished payload back to the host.
        self.d2h.wait_event(slot.emitted)
        rt.memcpyAsync(slot.host_wire.ctypes.data + 64,
                       slot.device_wire.data.ptr + 64, size - 64,
                       rt.memcpyDeviceToHost, self.d2h.ptr)
        slot.ready.record(self.d2h)
        self.next_frame = start + nf
        return Ticket(slot, size, reset)
