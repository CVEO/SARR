"""R4F payload header used by the CUDA transforms."""

import struct

from codec.config import HEIGHT, PIXELS, WIDTH

# Lay out the header, pixel counts, descriptor and body.
HEADER = struct.Struct('<4sBBBBHHIHHBBHIQIQIBBBH7x')
DESCRIPTOR = struct.Struct('<9Q')
COUNT_BYTES = 2 * PIXELS
DESCRIPTOR_OFFSET = HEADER.size + COUNT_BYTES
BODY_OFFSET = DESCRIPTOR_OFFSET + DESCRIPTOR.size
MAGIC = b'ERP1'


def pack_payload_header(geometry, frames, events, tag_bytes, escape_bytes, escapes, reset):
    return HEADER.pack(
        MAGIC, 1, 33, 3, 0, 1, geometry.sf_frames, frames, HEIGHT, WIDTH,
        16, geometry.tile_size, 0, PIXELS, events, COUNT_BYTES,
        DESCRIPTOR.size + tag_bytes + escape_bytes, escapes, 1, 2, int(reset),
        geometry.checkpoint_period,
    )


def max_payload_size(frames):
    events = frames * PIXELS
    return BODY_OFFSET + (events + 3) // 4 + 3 * events


# Check the payload layout and read its frame and event counts.
def payload_header(payload, geometry):
    if len(payload) < BODY_OFFSET:
        raise ValueError('truncated R4F payload')
    f = HEADER.unpack_from(payload)
    if f[:7] != (MAGIC, 1, 33, 3, 0, 1, geometry.sf_frames):
        raise ValueError('invalid R4F payload format')
    if f[8:14] != (HEIGHT, WIDTH, 16, geometry.tile_size, 0, PIXELS):
        raise ValueError('invalid R4F payload geometry')
    if (f[15], f[18], f[19], f[21]) != (COUNT_BYTES, 1, 2, geometry.checkpoint_period):
        raise ValueError('invalid R4F payload state')
    frames, events, escapes, reset = f[7], f[14], f[17], f[20]
    if not 1 <= frames <= geometry.sf_frames or not 0 <= escapes <= events <= frames * PIXELS:
        raise ValueError('invalid R4F payload counts')
    if reset not in (0, 1) or len(payload) != DESCRIPTOR_OFFSET + f[16]:
        raise ValueError('invalid R4F payload length or reset flag')
    return dict(frames=frames, events=events, escapes=escapes, reset=bool(reset))
