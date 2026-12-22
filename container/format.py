"""SARR v1 container, superframe index, and integrity metadata."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import BinaryIO, Any

from codec.config import Compression, Geometry, HEIGHT, WIDTH
from .payload import BODY_OFFSET, max_payload_size
import re


MAGIC = b"SARR"
VERSION = 1
HEADER_STRUCT = struct.Struct("<4sHHIIIIIIQQQQ")
RECORD_STRUCT = struct.Struct("<QQIIQIIQ")
HEADER_BYTES = HEADER_STRUCT.size
RECORD_BYTES = RECORD_STRUCT.size
assert HEADER_BYTES == 64
assert RECORD_BYTES == 48

FLAG_RESET = 1 << 0
FLAG_PARTIAL = 1 << 1
FLAG_TAIL_CARRY = 1 << 2
KNOWN_FLAGS = FLAG_RESET | FLAG_PARTIAL | FLAG_TAIL_CARRY


@dataclass(frozen=True)
class ContainerHeader:
    flags: int
    height: int
    width: int
    sf_frames: int
    tile_size: int
    checkpoint_period: int
    record_count: int
    table_offset: int
    table_bytes: int
    metadata_offset: int
    metadata_bytes: int

    def pack(self) -> bytes:
        return HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            self.flags,
            self.height,
            self.width,
            self.sf_frames,
            self.tile_size,
            self.checkpoint_period,
            self.record_count,
            self.table_offset,
            self.table_bytes,
            self.metadata_offset,
            self.metadata_bytes,
        )


@dataclass(frozen=True)
class ContainerRecord:
    compressed_offset: int
    compressed_size: int
    payload_size: int
    sf_index: int
    start_frame: int
    frame_count: int
    flags: int
    reserved: int = 0

    @property
    def is_reset(self) -> bool:
        return bool(self.flags & FLAG_RESET)

    @property
    def is_partial(self) -> bool:
        return bool(self.flags & FLAG_PARTIAL)

    @property
    def is_tail_carry(self) -> bool:
        return bool(self.flags & FLAG_TAIL_CARRY)

    def pack(self) -> bytes:
        return RECORD_STRUCT.pack(
            self.compressed_offset,
            self.compressed_size,
            self.payload_size,
            self.sf_index,
            self.start_frame,
            self.frame_count,
            self.flags,
            self.reserved,
        )


@dataclass(frozen=True)
class Container:
    path: Path
    header: ContainerHeader
    records: tuple[ContainerRecord, ...]
    metadata: dict[str, Any]

    @property
    def geometry(self):
        return Geometry(self.header.sf_frames, self.header.checkpoint_period, self.header.tile_size)


def default_header(
    record_count: int, geometry: Geometry
) -> ContainerHeader:
    return ContainerHeader(
        flags=0,
        height=HEIGHT,
        width=WIDTH,
        sf_frames=geometry.sf_frames,
        tile_size=geometry.tile_size,
        checkpoint_period=geometry.checkpoint_period,
        record_count=record_count,
        table_offset=HEADER_BYTES,
        table_bytes=record_count * RECORD_BYTES,
        metadata_offset=0,
        metadata_bytes=0,
    )


def unpack_header(raw: bytes) -> ContainerHeader:
    if len(raw) != HEADER_BYTES:
        raise ValueError("truncated SARR container header")
    values = HEADER_STRUCT.unpack(raw)
    magic, version = values[:2]
    if magic != MAGIC or version != VERSION:
        raise ValueError("unsupported SARR magic/version")
    return ContainerHeader(*values[2:])


def unpack_record(raw: bytes) -> ContainerRecord:
    if len(raw) != RECORD_BYTES:
        raise ValueError("truncated SARR record")
    return ContainerRecord(*RECORD_STRUCT.unpack(raw))


# Load the header, superframe index and metadata.
def read_container(path: str | Path) -> Container:
    source = container_path(path)
    file_size = source.stat().st_size
    with source.open("rb") as stream:
        header = unpack_header(stream.read(HEADER_BYTES))
        geometry = Geometry(header.sf_frames, header.checkpoint_period, header.tile_size)
        _validate_header(header, file_size)
        stream.seek(header.table_offset)
        records = tuple(
            unpack_record(stream.read(RECORD_BYTES))
            for _ in range(header.record_count)
        )
        _validate_records(records, header, file_size, geometry)
        stream.seek(header.metadata_offset)
        raw_metadata = stream.read(header.metadata_bytes)
        if len(raw_metadata) != header.metadata_bytes:
            raise ValueError("truncated SARR metadata")
    try:
        metadata = json.loads(raw_metadata.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid SARR JSON metadata") from exc
    if not isinstance(metadata, dict) or set(metadata) != {'zstd_level', 'window_log', 'records'}:
        raise ValueError('invalid SARR metadata fields')
    if any(type(metadata[key]) is not int for key in ('zstd_level', 'window_log')):
        raise ValueError('invalid SARR compression settings')
    Compression(metadata['zstd_level'], metadata['window_log'])
    hashes = metadata['records']
    if not isinstance(hashes, list) or len(hashes) != len(records):
        raise ValueError('SARR integrity record count mismatch')
    for entry in hashes:
        if not isinstance(entry, dict) or set(entry) != {'payload_sha256', 'compressed_sha256'}:
            raise ValueError('invalid SARR integrity entry')
        if any(not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
               for digest in entry.values()):
            raise ValueError('invalid SARR SHA-256')
    return Container(source, header, records, metadata)


def container_path(path):
    path = Path(path)
    if path.suffix != '.sarr':
        raise ValueError('SARR containers must use the .sarr extension')
    return path


def _validate_header(header, file_size):
    if header.flags:
        raise ValueError("unsupported SARR container flags")
    if (header.height, header.width) != (HEIGHT, WIDTH):
        raise ValueError("SARR geometry mismatch")
    if header.record_count <= 0:
        raise ValueError("SARR must contain at least one record")
    if header.table_offset != HEADER_BYTES:
        raise ValueError("invalid SARR table offset")
    if header.table_bytes != header.record_count * RECORD_BYTES:
        raise ValueError("invalid SARR table length")
    table_end = header.table_offset + header.table_bytes
    if table_end > file_size:
        raise ValueError("truncated SARR record table")
    if header.metadata_offset < table_end or header.metadata_bytes <= 0:
        raise ValueError("invalid SARR metadata range")
    if header.metadata_offset + header.metadata_bytes != file_size:
        raise ValueError("SARR metadata must terminate the file")


# Check the byte ranges and frame sequence in the index.
def _validate_records(
    records: tuple[ContainerRecord, ...],
    header: ContainerHeader,
    file_size: int,
    geometry: Geometry,
) -> None:
    data_start = header.table_offset + header.table_bytes
    expected_offset = data_start
    expected_start = 0
    for index, record in enumerate(records):
        if record.sf_index != index:
            raise ValueError("SARR records are not in sf_index order")
        if record.start_frame != expected_start:
            raise ValueError("SARR records are not frame-contiguous")
        if record.compressed_offset != expected_offset:
            raise ValueError("SARR compressed record offsets are not contiguous")
        if record.compressed_size <= 0:
            raise ValueError("invalid SARR record length")
        if record.compressed_offset + record.compressed_size > file_size:
            raise ValueError("truncated SARR compressed record")
        if record.flags & ~KNOWN_FLAGS or record.reserved:
            raise ValueError("invalid SARR record flags/reserved field")
        partial = record.frame_count != geometry.sf_frames
        if not 1 <= record.frame_count <= geometry.sf_frames:
            raise ValueError("invalid SARR record frame count")
        if not BODY_OFFSET <= record.payload_size <= max_payload_size(record.frame_count):
            raise ValueError("invalid SARR payload size")
        if record.start_frame + record.frame_count > 2_147_483_647:
            raise ValueError("SARR absolute frame index exceeds int32 range")
        if partial != record.is_partial:
            raise ValueError("SARR partial flag/frame count mismatch")
        if partial and index != len(records) - 1:
            raise ValueError("only the final SARR record may be partial")
        expected_reset = geometry.should_reset(index, partial)
        if record.is_reset != expected_reset:
            raise ValueError("SARR reset flag violates checkpoint policy")
        expected_tail_carry = partial and not expected_reset
        if record.is_tail_carry != expected_tail_carry:
            raise ValueError("SARR tail_carry flag mismatch")
        expected_offset += record.compressed_size
        expected_start += record.frame_count
    if expected_offset != header.metadata_offset:
        raise ValueError("SARR record data does not meet metadata offset")


# Read the compressed bytes for one superframe.
def read_compressed_record(
    stream: BinaryIO, record: ContainerRecord
) -> bytes:
    stream.seek(record.compressed_offset)
    data = stream.read(record.compressed_size)
    if len(data) != record.compressed_size:
        raise ValueError("truncated SARR compressed payload")
    return data
