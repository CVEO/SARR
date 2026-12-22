"""Streaming reader for 400x250 binary-pulse ``.dat`` files.

The file protocol was derived from ``decode_and_preview.py`` supplied with
the dataset.  A decoded frame is returned in the same coordinate system as
that script: its row axis has been flipped vertically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import json
import mmap

import numpy as np


HEIGHT = 250
WIDTH = 400
HEADER_SIZE = 16
PIXEL_BYTES_PER_ROW = WIDTH // 8
ROW_INDEX_BYTES = 1
PAD_BYTES = 1
BYTES_PER_ROW = PIXEL_BYTES_PER_ROW + ROW_INDEX_BYTES + PAD_BYTES
FRAME_BODY_SIZE = HEIGHT * BYTES_PER_ROW
FRAME_SIZE = HEADER_SIZE + FRAME_BODY_SIZE
SYNC_PREFIX = bytes((0x00, 0x63, 0x60, 0x63))
HEADER_PREFIX = bytes((0x00, 0x63, 0x60, 0x63, 0x21, 0x00, 0x10, 0x00))


@dataclass(frozen=True)
class DatMetadata:
    """Protocol and layout information for one opened data file."""

    path: Path
    byte_offset: int
    frame_count: int
    trailing_bytes: int
    frame_size: int = FRAME_SIZE
    height: int = HEIGHT
    width: int = WIDTH


@dataclass(frozen=True)
class FrameSegment:
    """A contiguous physical run of logical frames."""

    logical_start: int
    physical_offset: int
    offset_delta: int


def _has_expected_header(data: bytes, offset: int) -> bool:
    return data[offset : offset + len(HEADER_PREFIX)] == HEADER_PREFIX


def _has_sync_run(data: bytes, offset: int, run_length: int = 32) -> bool:
    """Require several consecutive frame syncs at the candidate spacing."""

    return all(
        data[offset + index * FRAME_SIZE : offset + index * FRAME_SIZE + len(SYNC_PREFIX)]
        == SYNC_PREFIX
        for index in range(run_length)
    )


def find_data_offset(path: str | Path, search_bytes: int = 200_000) -> int:
    """Find the first frame boundary, allowing a possible file-level prefix."""

    path = Path(path)
    with path.open("rb") as handle:
        # A long run prevents periodic payload bytes from being mistaken for
        # the actual frame grid. The extra read is only a few hundred KiB.
        data = handle.read(max(search_bytes, FRAME_SIZE * 32 + len(SYNC_PREFIX)))

    # Candidate must leave enough bytes for the remaining sync run.
    limit = max(0, len(data) - ((32 - 1) * FRAME_SIZE + len(SYNC_PREFIX)))
    position = 0
    while position <= limit:
        candidate = data.find(SYNC_PREFIX, position)
        if candidate < 0 or candidate > limit:
            break
        if _has_expected_header(data, candidate) and _has_sync_run(data, candidate):
            return candidate
        position = candidate + 1

    raise ValueError(
        f"Could not locate two consecutive valid frame headers in {path}. "
        "Check the file protocol or increase search_bytes."
    )


def _discover_segments(path: Path, initial_offset: int, search_radius: int = 20_000) -> tuple[list[FrameSegment], int, int]:
    """Discover physical grid shifts while preserving logical frame numbers."""

    segments = [FrameSegment(logical_start=0, physical_offset=initial_offset, offset_delta=0)]
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        physical = initial_offset
        logical = 0
        data_length = len(data)
        while physical + len(SYNC_PREFIX) <= data_length:
            if data[physical : physical + len(SYNC_PREFIX)] == SYNC_PREFIX:
                physical += FRAME_SIZE
                logical += 1
                continue

            start = max(initial_offset, physical - search_radius)
            end = min(data_length, physical + search_radius + FRAME_SIZE)
            candidate = data.find(SYNC_PREFIX, start, end)
            while candidate >= 0 and not _has_sync_run(data, candidate):
                candidate = data.find(SYNC_PREFIX, candidate + 1, end)
            if candidate < 0:
                break

            delta = candidate - physical
            if delta == FRAME_SIZE:
                raise ValueError(
                    f"Missing or damaged frame near logical frame {logical}; "
                    f"next valid sync is one frame away at byte {candidate}."
                )
            segments.append(
                FrameSegment(logical_start=logical, physical_offset=candidate, offset_delta=delta)
            )
            physical = candidate + FRAME_SIZE
            logical += 1

        trailing = max(0, data_length - physical)
    return segments, logical, trailing


class DatReader:
    """Read binary pulse frames without loading the complete file into memory."""

    def __init__(self, path: str | Path, *, verify_headers: bool = True, segment_cache_path: str | Path | None = None) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        offset = find_data_offset(self.path)
        self._segment_cache_path = Path(segment_cache_path) if segment_cache_path else None
        stat = self.path.stat()
        payload_size = stat.st_size - offset
        if payload_size < FRAME_SIZE:
            raise ValueError(f"Invalid payload length for {self.path}: {payload_size} bytes after offset {offset}.")
        cached = self._load_cached_segments(offset)
        if cached is None:
            self.segments = [FrameSegment(logical_start=0, physical_offset=offset, offset_delta=0)]
            frame_count, trailing_bytes = divmod(payload_size, FRAME_SIZE)
        else:
            self.segments, frame_count, trailing_bytes = cached
        if frame_count <= 0:
            raise ValueError(f"No complete frames found in {self.path}.")
        self.metadata = DatMetadata(
            path=self.path,
            byte_offset=offset,
            frame_count=frame_count,
            trailing_bytes=trailing_bytes,
        )
        if verify_headers:
            self.verify_frame_headers()

    # Reuse a saved map of physical frame locations when available.
    def _load_cached_segments(self, offset: int) -> tuple[list[FrameSegment], int, int] | None:
        cache_path = self._segment_cache_path
        if cache_path is None:
            return None
        stat = self.path.stat()
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    cached.get("file_size") == stat.st_size
                    and cached.get("mtime_ns") == stat.st_mtime_ns
                    and cached.get("initial_offset") == offset
                ):
                    segments = [FrameSegment(**item) for item in cached["segments"]]
                    return segments, int(cached["frame_count"]), int(cached["trailing_bytes"])
            except (OSError, ValueError, KeyError, TypeError):
                pass

        return None

    def _save_segments_cache(self) -> None:
        if self._segment_cache_path is None:
            return
        stat = self.path.stat()
        self._segment_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._segment_cache_path.write_text(
            json.dumps(
                {
                    "file_size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "initial_offset": self.metadata.byte_offset,
                    "frame_count": self.frame_count,
                    "trailing_bytes": self.metadata.trailing_bytes,
                    "segments": [segment.__dict__ for segment in self.segments],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _ensure_frame_location(self, frame_index: int, search_radius: int = 20_000) -> None:
        """Check a requested frame and lazily discover a shift only on failure."""

        import bisect
        import mmap

        starts = [segment.logical_start for segment in self.segments]
        segment = self.segments[bisect.bisect_right(starts, frame_index) - 1]
        expected = segment.physical_offset + (frame_index - segment.logical_start) * FRAME_SIZE
        with self.path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[expected : expected + len(SYNC_PREFIX)] == SYNC_PREFIX:
                return
            # A mismatch is rare: walk only from the last known segment until
            # this requested frame, then resynchronize around the first miss.
            logical = segment.logical_start
            physical = segment.physical_offset
            while logical <= frame_index:
                if data[physical : physical + len(SYNC_PREFIX)] == SYNC_PREFIX:
                    physical += FRAME_SIZE
                    logical += 1
                    continue
                start = max(segment.physical_offset, physical - search_radius)
                end = min(len(data), physical + search_radius + FRAME_SIZE)
                candidate = data.find(SYNC_PREFIX, start, end)
                while candidate >= 0 and not _has_sync_run(data, candidate):
                    candidate = data.find(SYNC_PREFIX, candidate + 1, end)
                if candidate < 0:
                    raise ValueError(f"Could not resynchronize near logical frame {logical}.")
                delta = candidate - physical
                if delta == FRAME_SIZE:
                    raise ValueError(f"Missing or damaged frame near logical frame {logical}.")
                self.segments.append(FrameSegment(logical, candidate, delta))
                physical = candidate + FRAME_SIZE
                logical += 1
            self.segments.sort(key=lambda item: item.logical_start)
        self._save_segments_cache()

    @property
    def frame_count(self) -> int:
        return self.metadata.frame_count

    def verify_frame_headers(self, every: int = 1_000) -> None:
        """Verify the first, last, and regularly sampled frame headers."""

        if every <= 0:
            raise ValueError("every must be positive")
        indices = set(range(0, self.frame_count, every))
        indices.add(self.frame_count - 1)
        with self.path.open("rb") as handle:
            for frame_index in sorted(indices):
                offset = self._physical_offset(frame_index)
                handle.seek(offset)
                # The first frame uses HEADER_PREFIX for format discovery.
                # Later protocol-header fields can vary during acquisition, so
                # only the documented four-byte sync marker is invariant.
                header = handle.read(len(SYNC_PREFIX))
                if header != SYNC_PREFIX:
                    handle.seek(max(0, offset - FRAME_SIZE))
                    neighborhood = handle.read(FRAME_SIZE * 3)
                    nearby = []
                    cursor = 0
                    while True:
                        found = neighborhood.find(SYNC_PREFIX, cursor)
                        if found < 0:
                            break
                        nearby.append(offset - FRAME_SIZE + found)
                        cursor = found + 1
                    raise ValueError(
                        f"Invalid frame sync at frame {frame_index} (expected byte {offset}); "
                        f"actual={header.hex(' ')}; nearby_sync_offsets={nearby[:8]}. "
                        "This indicates a dropped/inserted byte, a variable frame length, "
                        "or a damaged .dat segment."
                    )

    def _physical_offset(self, frame_index: int) -> int:
        self._ensure_frame_location(frame_index)
        starts = [segment.logical_start for segment in self.segments]
        import bisect

        segment = self.segments[bisect.bisect_right(starts, frame_index) - 1]
        return segment.physical_offset + (frame_index - segment.logical_start) * FRAME_SIZE

    @staticmethod
    def _decode_raw(raw: bytes, num_frames: int) -> np.ndarray:
        frame_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, FRAME_SIZE)
        rows = frame_bytes[:, HEADER_SIZE:].reshape(num_frames, HEIGHT, BYTES_PER_ROW)
        packed_pixels = rows[:, :, :PIXEL_BYTES_PER_ROW]
        frames = np.unpackbits(packed_pixels, axis=2, bitorder="little")
        return frames[:, ::-1, :].copy()

    @staticmethod
    def _extract_packed_raw(raw: bytes, num_frames: int) -> np.ndarray:
        """Extract LSB-first pixels without expanding them to one byte per bit."""
        frame_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, FRAME_SIZE)
        rows = frame_bytes[:, HEADER_SIZE:].reshape(num_frames, HEIGHT, BYTES_PER_ROW)
        packed_pixels = rows[:, :, :PIXEL_BYTES_PER_ROW]
        return np.ascontiguousarray(packed_pixels[:, ::-1, :])

    # Read a logical frame range across physical segments.
    def _read_consecutive_raw_parts(
        self, start_frame: int, num_frames: int
    ) -> list[tuple[bytes, int]]:
        """Read logical frames as physical contiguous parts across resync segments."""
        self._ensure_frame_location(start_frame)
        self._ensure_frame_location(start_frame + num_frames - 1)
        parts: list[tuple[bytes, int]] = []
        current = start_frame
        remaining = num_frames
        with self.path.open("rb") as handle:
            while remaining:
                next_starts = [
                    segment.logical_start
                    for segment in self.segments
                    if segment.logical_start > current
                ]
                segment_end = min(next_starts) if next_starts else self.frame_count
                take = min(remaining, segment_end - current)
                byte_start = self._physical_offset(current)
                byte_count = take * FRAME_SIZE
                handle.seek(byte_start)
                raw = handle.read(byte_count)
                if len(raw) != byte_count:
                    raise IOError(
                        f"Short read: expected {byte_count} bytes, received {len(raw)}."
                    )
                parts.append((raw, take))
                current += take
                remaining -= take
        return parts

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Decode a consecutive frame range into ``uint8[n, 250, 400]`` values 0/1."""

        if start_frame < 0 or num_frames < 0:
            raise ValueError("start_frame and num_frames must be non-negative")
        if start_frame + num_frames > self.frame_count:
            raise IndexError(
                f"Requested frames [{start_frame}, {start_frame + num_frames}) but file "
                f"contains {self.frame_count} frames."
            )
        if num_frames == 0:
            return np.empty((0, HEIGHT, WIDTH), dtype=np.uint8)

        decoded = [
            self._decode_raw(raw, take)
            for raw, take in self._read_consecutive_raw_parts(start_frame, num_frames)
        ]
        return decoded[0] if len(decoded) == 1 else np.concatenate(decoded, axis=0)

    # Extract the packed payloads from the selected frames.
    def read_packed_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Read pixels as ``uint8[n, 250, 50]`` LSB-first packed bytes.

        The row axis matches :meth:`read_frames`; frame headers, row indices,
        and row padding are omitted without an unpack/repack round trip.
        """
        if start_frame < 0 or num_frames < 0:
            raise ValueError("start_frame and num_frames must be non-negative")
        if start_frame + num_frames > self.frame_count:
            raise IndexError(
                f"Requested frames [{start_frame}, {start_frame + num_frames}) but file "
                f"contains {self.frame_count} frames."
            )
        if num_frames == 0:
            return np.empty((0, HEIGHT, PIXEL_BYTES_PER_ROW), dtype=np.uint8)
        packed = [
            self._extract_packed_raw(raw, take)
            for raw, take in self._read_consecutive_raw_parts(start_frame, num_frames)
        ]
        return packed[0] if len(packed) == 1 else np.concatenate(packed, axis=0)

    def iter_frames(
        self, *, start_frame: int = 0, stop_frame: int | None = None, batch_size: int = 128
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(start_frame, frames)`` batches bounded by ``batch_size``."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if stop_frame is None:
            stop_frame = self.frame_count
        if start_frame < 0 or stop_frame < start_frame or stop_frame > self.frame_count:
            raise IndexError("Invalid streaming frame range")

        current = start_frame
        while current < stop_frame:
            length = min(batch_size, stop_frame - current)
            yield current, self.read_frames(current, length)
            current += length
