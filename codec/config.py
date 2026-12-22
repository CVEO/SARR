"""The SARR geometry and resource settings shared by the CLI and benchmark."""

from dataclasses import dataclass

HEIGHT = 250
WIDTH = 400
PIXELS = HEIGHT * WIDTH
FRAME_BYTES = PIXELS // 8
TILE_SIZES = (1, 2, 5, 10, 25, 50)
DEFAULT_WORKERS = 4
DEFAULT_GPU_SLOTS = 5
DEFAULT_HOST_BUFFERS = 2
DEFAULT_MAX_EVENTS = 100_000_000
DEFAULT_MAX_ESCAPE_BYTES = 300_000_000
BACKENDS = ('gpu', 'cpu')


@dataclass(frozen=True)
class Geometry:
    sf_frames: int = 1000
    checkpoint_period: int = 2
    tile_size: int = 25

    def __post_init__(self):
        if not 1 <= self.sf_frames <= 10_000:
            raise ValueError('superframe length must be in [1, 10000]')
        if not 1 <= self.checkpoint_period <= 65_535:
            raise ValueError('checkpoint period must be in [1, 65535]')
        if self.tile_size not in TILE_SIZES:
            raise ValueError(f'tile size must be one of {TILE_SIZES}')

    # Decide where a superframe starts with fresh interval state.
    def should_reset(self, index, partial):
        return index == 0 or (not partial and index % self.checkpoint_period == 0)


@dataclass(frozen=True)
class Compression:
    zstd_level: int = 1
    window_log: int = 16

    def __post_init__(self):
        if not 1 <= self.zstd_level <= 22:
            raise ValueError('Zstandard level must be in [1, 22]')
        if not 10 <= self.window_log <= 30:
            raise ValueError('Zstandard window log must be in [10, 30]')


def validate_resources(workers, slots, host_buffers=DEFAULT_HOST_BUFFERS):
    for label, value in (('workers', workers), ('GPU slots', slots), ('host buffers', host_buffers)):
        if not 1 <= value <= 32:
            raise ValueError(f'{label} must be in [1, 32]')


def validate_backend_resources(backend, workers, slots, host_buffers=DEFAULT_HOST_BUFFERS):
    if backend not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}')
    if backend == 'gpu':
        validate_resources(workers, slots, host_buffers)
    else:
        validate_resources(workers, DEFAULT_GPU_SLOTS)


def validate_capacity(max_events, max_escape_bytes):
    if not 1 <= max_events <= PIXELS * 10_000:
        raise ValueError('event capacity must be in [1, 1000000000]')
    if not 1 <= max_escape_bytes <= 3 * PIXELS * 10_000:
        raise ValueError('escape capacity must be in [1, 3000000000]')


# List pixel indices tile by tile.
def tile_pixel_order(tile):
    import numpy as np

    return np.arange(PIXELS, dtype=np.int32).reshape(
        HEIGHT // tile, tile, WIDTH // tile, tile
    ).transpose(0, 2, 1, 3).ravel()
