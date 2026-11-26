import argparse
from collections import Counter
import math
from pathlib import Path
from PIL import Image
from .utils import write_json

IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp'}

def parse_labels(text, class_count):
    boxes, errors = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError('expected 5 fields')
            label = int(fields[0])
            x, y, width, height = map(float, fields[1:])
            if not 0 <= label < class_count:
                raise ValueError('unknown class ID')
            if not all(math.isfinite(v) for v in (x, y, width, height)):
                raise ValueError('non-finite coordinates')
            if width <= 0 or height <= 0:
                raise ValueError('non-positive size')
            if min(x-width/2, y-height/2) < -1e-6 or max(x+width/2, y+height/2) > 1+1e-6:
                raise ValueError('box outside image')
            boxes.append((label, x, y, width, height))
        except ValueError as error:
            errors.append({'line': number, 'text': line, 'error': str(error)})
    return boxes, errors

def inspect_dataset(folder):
    folder = Path(folder)
    names = (folder/'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    if not names or len(set(names)) != len(names) or any(not n.strip() for n in names):
        raise ValueError('classes.txt must contain unique nonempty names')
    records, counts, seen = [], Counter(), set()
    images = sorted(p for p in (folder/'images').rglob('*') if p.suffix.lower() in IMAGE_TYPES)
    for image in images:
        rel = image.relative_to(folder/'images')
        key = rel.with_suffix('').as_posix()
        errors = []
        if key in seen:
            errors.append({'error': 'duplicate label stem'})
        seen.add(key)
        width = height = None
        try:
            with Image.open(image) as source:
                source.load()
                width, height = source.size
        except (OSError, ValueError) as error:
            errors.append({'error': 'unreadable image: '+str(error)})
        label = folder/'labels'/rel.with_suffix('.txt')
        boxes = []
        if label.is_file():
            boxes, label_errors = parse_labels(label.read_text(encoding='utf-8-sig'), len(names))
            errors.extend(label_errors)
        else:
            errors.append({'error': 'missing label; not confirmed negative'})
        counts.update(names[b[0]] for b in boxes)
        records.append({'file': rel.as_posix(), 'width': width, 'height': height,
                        'boxes': boxes, 'errors': errors, 'label_present': label.is_file()})
    orphan_labels = [p.relative_to(folder/'labels').as_posix() for p in (folder/'labels').rglob('*.txt')
                     if p.relative_to(folder/'labels').with_suffix('').as_posix() not in seen]
    return {'classes': names, 'images': len(records), 'boxes': sum(counts.values()),
            'class_counts': dict(counts), 'missing_labels': sum(not r['label_present'] for r in records),
            'error_count': sum(len(r['errors']) for r in records)+len(orphan_labels),
            'orphan_labels': orphan_labels, 'records': records}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path('reports/validation.json'))
    args = parser.parse_args()
    report = inspect_dataset(args.input)
    write_json(args.report, report)
    print({k:v for k,v in report.items() if k != 'records'})
    raise SystemExit(1 if report['error_count'] else 0)

if __name__ == '__main__':
    main()
