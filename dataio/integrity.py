"""Streaming hashes and bytewise verification."""
from pathlib import Path
import hashlib
MIB = 1024 * 1024

def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * MIB), b''):
            h.update(block)
    return h.hexdigest()


# Compare both streams in chunks and hash the matching bytes.
def verify_equal(source, restored):
    digest = hashlib.sha256()
    with Path(source).open('rb') as expected, Path(restored).open('rb') as actual:
        while True:
            original = expected.read(4 * MIB)
            if original != actual.read(4 * MIB):
                raise ValueError('restored bytes differ from the input')
            if not original:
                return digest.hexdigest()
            digest.update(original)
