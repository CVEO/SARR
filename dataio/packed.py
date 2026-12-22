"""Canonical input is the exact row order of a headerless raw DAT, LSB first."""
from pathlib import Path
import json
import numpy as np
from .spike_reader import SpikeReader
from codec.config import FRAME_BYTES
from .integrity import file_sha
from .output import exclusive_output

PREPARE_CHUNK_FRAMES = 1000


# Check that the file contains complete packed frames.
def validate_raw(path):
    size = Path(path).stat().st_size
    frames, tail = divmod(size, FRAME_BYTES)
    if frames == 0 or tail:
        raise ValueError('input must contain nonempty, complete 250x400 packed frames; trailing bytes are rejected')
    if frames > 2147483647:
        raise ValueError('absolute frame index exceeds int32 range')
    return frames


def prepare(source, target, source_format):
    source, target = Path(source), Path(target)
    reader = SpikeReader(source, format=source_format, flip_rows=False)
    if reader.trailing_bytes:
        raise ValueError('trailing bytes in source: refuse to silently discard them')
    if reader.frame_count == 0:
        raise ValueError('input must contain at least one complete frame')
    with exclusive_output(target) as out:
        for start in range(0, reader.frame_count, PREPARE_CHUNK_FRAMES):
            packed = np.ascontiguousarray(reader.read_packed_frames(start, min(PREPARE_CHUNK_FRAMES, reader.frame_count-start)))
            # DatReader's header-layout API always flips rows; canonical files
            # preserve the source pixel-row order for both source formats.
            if source_format == 'header':
                packed = np.ascontiguousarray(packed[:, ::-1, :])
            out.write(memoryview(packed).cast('B'))
    info = dict(source=str(source), source_format=source_format, canonical=str(target),
                width=400, height=250, frames=reader.frame_count, bytes=target.stat().st_size,
                layout='frame-row-packed-column; source pixel-row order; LSB-first',
                sha256=file_sha(target))
    Path(str(target)+'.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return info


# Count the set bits across all frames.
def pulse_count(path):
    validate_raw(path)
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    total = 0
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            total += int(lut[np.frombuffer(block, np.uint8)].sum(dtype=np.uint64))
    return total
