"""Restore reviewed data from tracked labels and unchanged original images."""
import argparse
import json
from pathlib import Path
import shutil
from .utils import sha256

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', type=Path, default=Path('annotations/final-v1'))
    parser.add_argument('--source', type=Path, default=Path('test_data/traffic_v5_mini'))
    parser.add_argument('--output', type=Path, default=Path('data/raw/restored-final-v1'))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a new empty output directory')
    hashes = json.loads((args.annotations/'manifest.json').read_text(encoding='utf-8'))
    sources = {}
    for name, digest in hashes.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe manifest path')
        source = (args.source if rel.parts[0] == 'images' else args.annotations)/rel
        if sha256(source) != digest:
            raise ValueError('Checksum mismatch: '+name)
        sources[rel] = source
    for rel, source in sources.items():
        target = args.output/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print('Restored and verified:', args.output)

if __name__ == '__main__':
    main()
