"""Shared codec options for the command line and the benchmark."""

from codec.config import (
    BACKENDS, Compression, DEFAULT_GPU_SLOTS, DEFAULT_HOST_BUFFERS, DEFAULT_MAX_ESCAPE_BYTES,
    DEFAULT_MAX_EVENTS, DEFAULT_WORKERS, Geometry, TILE_SIZES, validate_capacity,
    validate_backend_resources,
)


# Add the CPU worker and GPU buffer options.
def add_resources(parser, *, decoding=False):
    parser.add_argument('--backend', choices=BACKENDS, default='gpu', help='R4F backend (default: gpu)')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS, help='CPU Zstandard workers')
    parser.add_argument('--gpu-slots', type=int, default=DEFAULT_GPU_SLOTS, help='GPU workspace slots')
    if decoding:
        parser.add_argument('--host-buffers', type=int, default=DEFAULT_HOST_BUFFERS,
                            help='pinned decoded-output buffers')


def add_encoding(parser):
    parser.add_argument('--sf-frames', type=int, default=1000, help='frames per superframe')
    parser.add_argument('--checkpoint-period', type=int, default=2, help='superframes per checkpoint')
    parser.add_argument('--tile-size', type=int, choices=TILE_SIZES, default=25)
    parser.add_argument('--zstd-level', type=int, default=1)
    parser.add_argument('--window-log', type=int, default=16, help='base-2 Zstandard window size')
    parser.add_argument('--max-events', type=int, default=DEFAULT_MAX_EVENTS)
    parser.add_argument('--max-escape-bytes', type=int, default=DEFAULT_MAX_ESCAPE_BYTES)


def decoder_options(args):
    validate_backend_resources(args.backend, args.workers, args.gpu_slots, args.host_buffers)
    return dict(backend=args.backend, workers=args.workers, slots=args.gpu_slots,
                host_buffers=args.host_buffers)


# Turn parsed flags into encoder settings.
def encoder_options(args):
    validate_backend_resources(args.backend, args.workers, args.gpu_slots)
    validate_capacity(args.max_events, args.max_escape_bytes)
    return dict(geometry=Geometry(args.sf_frames, args.checkpoint_period, args.tile_size),
                compression=Compression(args.zstd_level, args.window_log),
                backend=args.backend, workers=args.workers, slots=args.gpu_slots, max_events=args.max_events,
                max_escape_bytes=args.max_escape_bytes)
