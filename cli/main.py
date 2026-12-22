"""SARR command line."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from container.format import container_path, read_container
from dataio.integrity import file_sha, verify_equal
from .options import add_encoding, add_resources, decoder_options, encoder_options


# Define the commands and their arguments.
def build_parser():
    parser = argparse.ArgumentParser(description='SARR lossless spike camera codec')
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='extract canonical packed frames')
    prepare.add_argument('input', type=Path)
    prepare.add_argument('output', type=Path)
    prepare.add_argument('--input-format', choices=('raw', 'header'), required=True)
    for name in ('encode', 'decode'):
        command = commands.add_parser(name)
        command.add_argument('input', type=Path)
        command.add_argument('output', type=Path)
        add_resources(command, decoding=name == 'decode')
        if name == 'encode':
            add_encoding(command)
    verify = commands.add_parser('verify', help='compare restored bytes with the input')
    verify.add_argument('input', type=Path)
    verify.add_argument('decoded', type=Path)
    info = commands.add_parser('info', help='inspect a packed recording or SARR container')
    info.add_argument('input', type=Path)
    return parser


# Dispatch the command and return its result for JSON output.
def run(args):
    if args.command == 'prepare':
        from dataio.packed import prepare

        return prepare(args.input, args.output, args.input_format)
    if args.command == 'encode':
        from codec.encoder import Encoder
        from dataio.packed import validate_raw

        options = encoder_options(args)
        container_path(args.output)
        validate_raw(args.input)
        if args.output.exists():
            raise FileExistsError(args.output)
        with Encoder(**options) as encoder:
            return encoder.encode(args.input, args.output)
    if args.command == 'decode':
        from codec.decoder import Decoder

        options = decoder_options(args)
        if args.output.exists():
            raise FileExistsError(args.output)
        with Decoder(**options) as decoder:
            decoder.prepare(args.input)
            return decoder.decode(args.input, args.output)
    if args.command == 'verify':
        return dict(status='PASS', bytes=args.input.stat().st_size,
                    sha256=verify_equal(args.input, args.decoded))
    if args.input.suffix == '.sarr':
        container = read_container(args.input)
        return dict(format='SARR', version=1, **asdict(container.geometry),
                    zstd_level=container.metadata['zstd_level'], window_log=container.metadata['window_log'],
                    frames=sum(record.frame_count for record in container.records),
                    superframes=len(container.records), compressed_bytes=args.input.stat().st_size)
    if args.input.suffix.lower() in ('.pcs', '.pcs1'):
        raise ValueError('unsupported container; expected SARR v1 (.sarr)')
    from dataio.packed import pulse_count, validate_raw

    return dict(format='packed', frames=validate_raw(args.input), raw_bytes=args.input.stat().st_size,
                pulses=pulse_count(args.input), sha256=file_sha(args.input))


def main():
    parser = build_parser()
    try:
        result = run(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f'error: {error}\n')
    print(json.dumps(result, indent=2))
