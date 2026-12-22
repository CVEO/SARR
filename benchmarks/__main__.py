"""Measure one or more packed inputs with the SARR codec."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from cli.options import add_encoding, add_resources, decoder_options, encoder_options
from codec.config import PIXELS
from dataio.integrity import MIB, file_sha, verify_equal
from dataio.packed import validate_raw


FIELDS = (
    'round', 'phase', 'input', 'frames', 'raw_bytes', 'compressed_bytes', 'bpp',
    'encode_seconds', 'decode_seconds', 'encode_mib_s', 'decode_mib_s',
    'restored_sha256', 'container_sha256', 'verified', 'products_removed', 'removed_at',
)


# Combine file sizes and timings for a whole round.
def totals(rows):
    frames = sum(row['frames'] for row in rows)
    raw_bytes = sum(row['raw_bytes'] for row in rows)
    compressed_bytes = sum(row['compressed_bytes'] for row in rows)
    encode = sum(row['encode_seconds'] for row in rows)
    decode = sum(row['decode_seconds'] for row in rows)
    return dict(frames=frames, raw_bytes=raw_bytes, compressed_bytes=compressed_bytes,
                bpp=8 * compressed_bytes / (PIXELS * frames),
                encode_seconds=encode, decode_seconds=decode,
                encode_mib_s=raw_bytes / MIB / encode, decode_mib_s=raw_bytes / MIB / decode)


# Encode, decode and verify one recording in a temporary directory.
def evaluate(source, frames, round_number, encoder, decoder, output):
    with TemporaryDirectory(prefix='round-', dir=output) as directory:
        encoded, restored = (Path(directory) / name for name in ('encoded.sarr', 'restored.packed'))
        encode = encoder.encode(source, encoded)
        decoder.prepare(encoded)
        decode = decoder.decode(encoded, restored)
        row = dict(
            round=round_number, phase='warmup' if round_number == 0 else 'measured',
            input=str(source), frames=frames,
            raw_bytes=encode['raw_bytes'], compressed_bytes=encode['compressed_bytes'],
            encode_seconds=encode['wall_seconds'], decode_seconds=decode['wall_seconds'],
            restored_sha256=verify_equal(source, restored), container_sha256=file_sha(encoded),
            verified=True,
        )
        row.update(totals([row]))
    row['products_removed'] = not Path(directory).exists()
    if not row['products_removed']:
        raise OSError('temporary codec products remain')
    row['removed_at'] = datetime.now(timezone.utc).isoformat()
    return row


def benchmark(args):
    if args.rounds < 1:
        raise ValueError('rounds must be positive')
    encode_options = encoder_options(args)
    decode_options = decoder_options(args)
    sources = [(source.resolve(), validate_raw(source)) for source in args.inputs]
    if len({source for source, _ in sources}) != len(sources):
        raise ValueError('each input file may be listed once')

    from codec.decoder import Decoder
    from codec.encoder import Encoder

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rounds = []
    with Encoder(**encode_options) as encoder, Decoder(**decode_options) as decoder:
        with (args.output_dir / 'repeats.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            # Run one warmup before collecting the measured rounds.
            for index in range(args.rounds + 1):
                rows = []
                for source, frames in sources:
                    row = evaluate(source, frames, index, encoder, decoder, args.output_dir)
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                if index:
                    rounds.append(dict(round=index, **totals(rows)))

    result = dict(
        method='SARR', status='VERIFIED', warmups=1, measured_rounds=args.rounds,
        inputs=[str(source) for source, _ in sources],
        configuration=dict(**asdict(encode_options['geometry']), **asdict(encode_options['compression']),
                           backend=args.backend, workers=args.workers,
                           gpu_slots=args.gpu_slots, host_buffers=args.host_buffers,
                           max_events=args.max_events, max_escape_bytes=args.max_escape_bytes),
        rounds=rounds,
        medians={key: median(row[key] for row in rounds)
                 for key in ('compressed_bytes', 'bpp', 'encode_seconds', 'decode_seconds',
                             'encode_mib_s', 'decode_mib_s')},
        timing='per-file wall time including file I/O and codec; setup, verification and cleanup excluded',
        products_removed=True,
    )
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+', help='one or more canonical packed recordings')
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory for benchmark reports')
    parser.add_argument('--rounds', type=int, default=5, help='measured rounds after one warmup')
    add_resources(parser, decoding=True)
    add_encoding(parser)
    try:
        summary = benchmark(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f'error: {error}\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
