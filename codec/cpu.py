"""CPU implementation of the SARR v1 R4F transform."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from codec.config import FRAME_BYTES, HEIGHT, PIXELS, WIDTH, tile_pixel_order
from container.payload import (
    BODY_OFFSET, DESCRIPTOR, DESCRIPTOR_OFFSET, HEADER, pack_payload_header, payload_header,
)


@njit(cache=True, nogil=True)
def scan(raw, frames, start, order, last, previous, counts, tags, escapes, emit):
    events = escape_bytes = escape_count = 0
    for pixel in order:
        byte = (HEIGHT - 1 - pixel // WIDTH) * (WIDTH // 8) + (pixel % WIDTH) // 8
        mask = 1 << (pixel % 8)
        last_frame = np.int64(last[pixel])
        gap_before = np.int64(previous[pixel])
        negative = count = 0
        for frame in range(frames):
            if not raw[frame * FRAME_BYTES + byte] & mask:
                continue
            absolute = start + frame
            gap = frame + 1 if last_frame < 0 else absolute - last_frame
            if not 1 <= gap <= 65535:
                raise ValueError('invalid interval')
            residual = gap - gap_before
            if residual == 0:
                tag = 0
            elif residual == 1 or residual == -1:
                sign = int(residual < 0)
                tag = 1 + (sign ^ (1 - negative))
                negative = sign
            else:
                tag = 3
                negative = 0
                escape_count += 1
                zigzag = 2 * residual if residual >= 0 else -2 * residual - 1
                while zigzag >= 128:
                    if emit:
                        escapes[escape_bytes] = (zigzag & 127) | 128
                    escape_bytes += 1
                    zigzag >>= 7
                if emit:
                    escapes[escape_bytes] = zigzag
                escape_bytes += 1
            if emit:
                tags[events // 4] |= tag << (2 * (events % 4))
            count += 1
            events += 1
            last_frame, gap_before = absolute, gap
        if emit:
            counts[pixel] = count & 255
            counts[PIXELS + pixel] = count >> 8
            last[pixel], previous[pixel] = last_frame, gap_before
    return events, escape_bytes, escape_count


@njit(cache=True, nogil=True)
def read_escape(escapes, pos):
    value = np.int64(0)
    for shift in range(0, 35, 7):
        if pos >= len(escapes):
            break
        byte = np.int64(escapes[pos])
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if (shift and byte == 0) or value > 0xffffffff:
                raise ValueError('invalid R4F escape value')
            residual = (value >> 1) ^ -(value & 1)
            if -1 <= residual <= 1:
                raise ValueError('ordinary residual in R4F escape stream')
            return residual, pos
    raise ValueError('truncated or oversized R4F escape value')


@njit(cache=True, nogil=True)
def reconstruct(order, counts, tags, escapes, events, expected_escapes,
                output, frames, start, last, previous):
    event = pos = escape_count = 0
    for pixel in order:
        count = np.int64(counts[pixel]) | (np.int64(counts[PIXELS + pixel]) << 8)
        if count > frames or event + count > events:
            raise ValueError('invalid R4F pixel count')
        byte = (HEIGHT - 1 - pixel // WIDTH) * (WIDTH // 8) + (pixel % WIDTH) // 8
        mask = 1 << (pixel % 8)
        last_frame = np.int64(last[pixel])
        gap = np.int64(previous[pixel])
        negative = 0
        for _ in range(count):
            tag = (tags[event // 4] >> (2 * (event % 4))) & 3
            event += 1
            if tag == 3:
                escape_count += 1
                if escape_count > expected_escapes:
                    raise ValueError('too many R4F escapes')
                residual, pos = read_escape(escapes, pos)
                gap += residual
                negative = 0
            elif tag:
                negative = (np.int64(tag) - 1) ^ (1 - negative)
                gap += -1 if negative else 1
            if not 1 <= gap <= 65535:
                raise ValueError('invalid reconstructed interval')
            absolute = start + gap - 1 if last_frame < 0 else last_frame + gap
            frame = absolute - start
            if not 0 <= frame < frames:
                raise ValueError('reconstructed spike outside superframe')
            output[frame * FRAME_BYTES + byte] |= mask
            last_frame = absolute
        last[pixel], previous[pixel] = last_frame, gap
    if event != events or escape_count != expected_escapes or pos != len(escapes):
        raise ValueError('R4F event or escape count mismatch')


@dataclass
class InputSlot:
    host_input: np.ndarray
    future: object = None


@dataclass
class EncodedTicket:
    payload: bytearray
    reset: bool

    @property
    def size(self):
        return len(self.payload)

    def view(self):
        return memoryview(self.payload)


class CPUEncoder:
    def __init__(self, geometry, max_events, max_escape_bytes, workers):
        self.geometry = geometry
        self.max_events = max_events
        self.max_escape_bytes = max_escape_bytes
        self.order = tile_pixel_order(geometry.tile_size)
        self.slots = [InputSlot(np.empty(geometry.sf_frames * FRAME_BYTES, np.uint8))
                      for _ in range(min(workers + 1, 5))]
        self.empty = np.empty(0, np.uint8)
        self.last = np.empty(PIXELS, np.int32)
        self.previous = np.empty(PIXELS, np.uint16)

    def reset_scene(self):
        self.last.fill(-1)
        self.previous.fill(0)
        self.next_frame = 0
        for slot in self.slots:
            slot.future = None

    def synchronize(self):
        # The transform completes before submit returns.
        pass

    def submit(self, slot, index, start, frames, partial):
        if start != self.next_frame:
            raise ValueError('noncontiguous SF state')
        reset = self.geometry.should_reset(index, partial)
        if reset:
            self.last.fill(-1)
            self.previous.fill(0)
        args = (slot.host_input, frames, start, self.order, self.last, self.previous)
        events, escape_bytes, escapes = scan(*args, self.empty, self.empty, self.empty, False)
        if events > self.max_events or escape_bytes > self.max_escape_bytes:
            raise ValueError('R4F event or escape capacity exceeded')
        tag_bytes = (events + 3) // 4
        payload = bytearray(BODY_OFFSET + tag_bytes + escape_bytes)
        payload[:HEADER.size] = pack_payload_header(
            self.geometry, frames, events, tag_bytes, escape_bytes, escapes, reset)
        DESCRIPTOR.pack_into(payload, DESCRIPTOR_OFFSET, tag_bytes, 0, 0, 0, 0, 0, 0, 0, escape_bytes)
        wire = np.frombuffer(payload, np.uint8)
        scan(*args, wire[HEADER.size:DESCRIPTOR_OFFSET], wire[BODY_OFFSET:BODY_OFFSET + tag_bytes],
             wire[BODY_OFFSET + tag_bytes:], True)
        self.next_frame = start + frames
        return EncodedTicket(payload, reset)


class CPUDecoder:
    def __init__(self, capacity, geometry):
        self.capacity = capacity
        self.geometry = geometry
        self.order = tile_pixel_order(geometry.tile_size)

    def reset_scene(self):
        self.last = np.full(PIXELS, -1, np.int32)
        self.previous = np.zeros(PIXELS, np.uint16)
        self.next_frame = 0

    def completed_frames(self):
        return self.next_frame

    def decode(self, payload, record):
        header = payload_header(payload, self.geometry)
        frames, events = header['frames'], header['events']
        start, reset = self.next_frame, header['reset']
        if (record.start_frame != start or record.frame_count != frames
                or record.is_reset != reset or start + frames > 2147483647):
            raise ValueError('record/payload/state mismatch')
        sizes = DESCRIPTOR.unpack_from(payload, DESCRIPTOR_OFFSET)
        tag_bytes, escape_bytes = sizes[0], sizes[8]
        if (any(sizes[1:8]) or tag_bytes != (events + 3) // 4
                or BODY_OFFSET + tag_bytes + escape_bytes != len(payload)):
            raise ValueError('invalid R4F descriptor')
        if events % 4 and payload[BODY_OFFSET + tag_bytes - 1] >> (2 * (events % 4)):
            raise ValueError('nonzero R4F tag padding')
        wire = np.frombuffer(payload, np.uint8)
        output = np.zeros(frames * FRAME_BYTES, np.uint8)
        last, previous = self.last.copy(), self.previous.copy()
        if reset:
            last.fill(-1)
            previous.fill(0)
        reconstruct(self.order, wire[HEADER.size:DESCRIPTOR_OFFSET],
                    wire[BODY_OFFSET:BODY_OFFSET + tag_bytes], wire[BODY_OFFSET + tag_bytes:],
                    events, header['escapes'], output, frames, start, last, previous)
        self.last, self.previous = last, previous
        self.next_frame += frames
        return output
