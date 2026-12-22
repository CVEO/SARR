"""Verify and decompress individual Zstandard superframes."""

import threading
import zstandard as zstd

from dataio.integrity import sha

LOCAL = threading.local()


def decompress(blob, record, meta, window_log):
    if sha(blob) != meta['compressed_sha256']:
        raise ValueError('compressed SHA mismatch')
    frame = zstd.get_frame_parameters(blob)
    if frame.window_size > 1 << window_log:
        raise ValueError('Zstandard frame exceeds the configured window')
    if frame.content_size != record.payload_size:
        raise ValueError('Zstandard content size does not match the SARR index')
    # Reuse one Zstandard decompressor per worker thread.
    if not hasattr(LOCAL, 'decompressor'):
        LOCAL.decompressor = zstd.ZstdDecompressor()
    payload = LOCAL.decompressor.decompress(blob, max_output_size=record.payload_size, allow_extra_data=False)
    if len(payload) != record.payload_size or sha(payload) != meta['payload_sha256']:
        raise ValueError('payload size/SHA mismatch')
    return payload
