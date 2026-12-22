"""Unified loader for the two spike-video file layouts used by the project.

Supported formats:

"header"
    Existing protocol files: 16-byte frame header plus 250 rows of
    50-byte packed pixels, 1-byte row index, and 1-byte padding.

"raw"
    Headerless bit-packed files: exactly 250 rows x 50 packed pixel bytes per
    frame, LSB-first, with no row index or padding.

Both readers expose frame_count and read_frames(start_frame, count).
Returned arrays are uint8 with shape (n, 250, 400) and values 0/1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dat_reader import DatReader, HEIGHT, WIDTH


RAW_FRAME_BYTES = HEIGHT * (WIDTH // 8)


class SpikeReader:
    """Read either the headered or headerless spike frame layout."""

    def __init__(
        self,
        path: str | Path,
        *,
        format: str = "header",
        verify_headers: bool = True,
        flip_rows: bool = True,
    ) -> None:
        if format not in {"header", "raw"}:
            raise ValueError("format must be 'header' or 'raw'")
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.format = format
        self.flip_rows = flip_rows
        self._reader = (
            DatReader(self.path, verify_headers=verify_headers)
            if format == "header"
            else None
        )
        if self._reader is not None:
            self.frame_count = self._reader.frame_count
            self.trailing_bytes = self._reader.metadata.trailing_bytes
            self.frame_bytes = self._reader.metadata.frame_size
        else:
            self.frame_count, self.trailing_bytes = divmod(
                self.path.stat().st_size, RAW_FRAME_BYTES
            )
            if self.frame_count <= 0:
                raise ValueError(f"No complete raw frames found in {self.path}.")
            self.frame_bytes = RAW_FRAME_BYTES

    # Return one byte per pixel for callers that need unpacked frames.
    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Read consecutive frames as uint8 values with shape (n, 250, 400)."""
        if start_frame < 0 or num_frames < 0:
            raise ValueError("start_frame and num_frames must be non-negative")
        if start_frame + num_frames > self.frame_count:
            raise IndexError(
                f"Requested frames [{start_frame}, {start_frame + num_frames}) "
                f"but file contains {self.frame_count} frames."
            )
        if num_frames == 0:
            return np.empty((0, HEIGHT, WIDTH), dtype=np.uint8)
        if self._reader is not None:
            return self._reader.read_frames(start_frame, num_frames)
        with self.path.open("rb") as handle:
            handle.seek(start_frame * RAW_FRAME_BYTES)
            raw = handle.read(num_frames * RAW_FRAME_BYTES)
        expected = num_frames * RAW_FRAME_BYTES
        if len(raw) != expected:
            raise IOError(f"Short raw frame read: {len(raw)} != {expected} bytes.")
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, HEIGHT, WIDTH // 8)
        frames = np.unpackbits(packed, axis=2, bitorder="little")
        return frames[:, ::-1, :].copy() if self.flip_rows else frames.copy()

    # Return the packed bytes for the requested frame range.
    def read_packed_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Read frame-major LSB-first bytes as ``uint8[n, 250, 50]``.

        This is equivalent to packing :meth:`read_frames` with
        ``np.packbits(..., bitorder="little")`` but avoids bit expansion.
        """
        if start_frame < 0 or num_frames < 0:
            raise ValueError("start_frame and num_frames must be non-negative")
        if start_frame + num_frames > self.frame_count:
            raise IndexError(
                f"Requested frames [{start_frame}, {start_frame + num_frames}) "
                f"but file contains {self.frame_count} frames."
            )
        if num_frames == 0:
            return np.empty((0, HEIGHT, WIDTH // 8), dtype=np.uint8)
        if self._reader is not None:
            return self._reader.read_packed_frames(start_frame, num_frames)
        with self.path.open("rb") as handle:
            handle.seek(start_frame * RAW_FRAME_BYTES)
            raw = handle.read(num_frames * RAW_FRAME_BYTES)
        expected = num_frames * RAW_FRAME_BYTES
        if len(raw) != expected:
            raise IOError(f"Short raw frame read: {len(raw)} != {expected} bytes.")
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(
            num_frames, HEIGHT, WIDTH // 8
        )
        return (
            np.ascontiguousarray(packed[:, ::-1, :])
            if self.flip_rows
            else packed.copy()
        )
