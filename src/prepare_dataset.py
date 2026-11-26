import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import shutil
import yaml
from PIL import Image, ImageDraw
from .validate_labels import inspect_dataset
from .utils import manifest, sha256, write_json

def group_key(name):
    stem = Path(name).stem
    # Keep consecutive frames of the same day/source together.
    date = re.search(r'20\d{2}-\d{2}-\d{2}|\d{2}-\d{2}-20\d{2}', stem)
    if date:
        return date.group()
    if '170709082023' in stem:
        return '170709082023'
    if '9aug2023' in stem:
        return '9aug2023'
    return stem

def split_records(records, seed=42):
    groups = defaultdict(list)
    for record in records:
        groups[group_key(record['file'])].append(record)
    if len(groups) < 3:
        raise ValueError('At least three independent groups are needed')
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # Assign whole groups, targeting 70/15/15 percent by image count.
    targets = {'train':len(records)*.7, 'val':len(records)*.15, 'test':len(records)*.15}
    result = {name:[] for name in targets}
    for key in keys:
        split = max(targets, key=lambda name: targets[name]-len(result[name]))
        result[split].extend(groups[key])
    if any(not rows for rows in result.values()):
        raise ValueError('Empty split; change seed or grouping')
    return result

def planned_splits(records, plan):
    entries = plan['files']
    if set(entries) != {r['file'] for r in records}:
        raise ValueError('Split plan must cover exactly all dataset images')
    result = {s: [] for s in ('train', 'val', 'test')}
    groups = {}
    for record in records:
        entry = entries[record['file']]
        group, split = entry['group'], entry['split']
        if split not in result or not group:
            raise ValueError('Invalid split or group')
        if group in groups and groups[group] != split:
            raise ValueError('Source group crosses splits')
        groups[group] = split
        result[split].append(record)
    if not all(result.values()):
        raise ValueError('Every split must be nonempty')
    return result

def prepare(source, output, reports, seed=42, split_plan=None):
    source, output, reports = map(Path, (source, output, reports))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be empty; use a new versioned directory')
    report = inspect_dataset(source)
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports/'validation.json', report)
    if report['error_count']:
        raise ValueError('Invalid dataset. See validation.json. No automatic repair performed.')
    plan = json.loads(Path(split_plan).read_text(encoding='utf-8')) if split_plan else None
    splits = planned_splits(report['records'], plan) if plan else split_records(report['records'], seed)
    hashes = {}
    for split, records in splits.items():
        for record in records:
            image = source/'images'/record['file']
            digest = sha256(image)
            if digest in hashes and hashes[digest] != split:
                raise ValueError('Duplicate image crosses splits')
            hashes[digest] = split
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    samples = reports/'samples'
    samples.mkdir(exist_ok=True)
    for split, records in splits.items():
        counts = Counter()
        for index, record in enumerate(records):
            rel = Path(record['file'])
            for directory, relative in [('images',rel),('labels',rel.with_suffix('.txt'))]:
                destination = output/directory/split/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source/directory/relative, destination)
            counts.update(report['classes'][b[0]] for b in record['boxes'])
            if index < 3:
                with Image.open(source/'images'/rel) as image:
                    image = image.convert('RGB')
                draw = ImageDraw.Draw(image)
                w,h = image.size
                for cls,x,y,bw,bh in record['boxes']:
                    box=((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h)
                    draw.rectangle(box, outline='red', width=2)
                    draw.text((box[0],max(0,box[1]-12)),report['classes'][cls],fill='yellow',stroke_width=1,stroke_fill='black')
                image.thumbnail((1280,960))
                image.save(samples/f'{split}-{index}.jpg')
        summary[split] = {'images':len(records),'class_counts':dict(counts),
                          'absent_classes':[n for n in report['classes'] if not counts[n]],
                          'files':[r['file'] for r in records]}
    config = {'train':'images/train','val':'images/val','test':'images/test',
              'names':dict(enumerate(report['classes']))}
    (output/'dataset.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    write_json(output/'split.json', {'seed':seed,'method':'explicit reviewed source groups' if plan else 'source/date groups, target 70/15/15','plan':plan,'splits':summary})
    files = manifest(output)
    (reports/'manifest.sha256').write_text(''.join(f'{digest}  {name}\n' for name,digest in files.items()),encoding='utf-8')
    write_json(reports/'split_statistics.json',summary)
    text = '# Dataset report\n\n'+f'Images: {report["images"]}. Boxes: {report["boxes"]}. Seed: {seed}.\n\n'
    text += ('Groups and splits fixed by the supplied reviewed scene plan. ' if plan else 'Groups inferred from source/date filenames; grouping requires domain review. ')
    text += 'Small sample metrics are unstable. Absent classes cannot be evaluated.\n\n'
    for split, stats in summary.items():
        text += f'## {split}\n\nImages: {stats["images"]}. Classes: {stats["class_counts"]}. Absent: {stats["absent_classes"]}.\n\n'
    (reports/'dataset_report.md').write_text(text,encoding='utf-8')
    return summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/processed'))
    parser.add_argument('--reports',type=Path,default=Path('reports'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--split-plan',type=Path)
    args=parser.parse_args()
    print(prepare(args.input,args.output,args.reports,args.seed,args.split_plan))

if __name__ == '__main__':
    main()
