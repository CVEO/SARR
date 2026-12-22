"""Create new output files and remove partial products on failure."""

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive_output(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open a new file without overwriting an existing one.
    output = target.open('xb')
    try:
        with output:
            yield output
    except BaseException:
        target.unlink()
        raise
