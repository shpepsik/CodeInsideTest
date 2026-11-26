import argparse
import json
import sqlite3
from pathlib import Path
import shutil
import tempfile
from .utils import write_json

def export_editor(editor, output, allow_partial=False):
    editor, output = Path(editor), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new empty output directory to preserve previous exports')
    names = (editor/'original/classes.txt').read_text(encoding='utf-8-sig').splitlines()
    with tempfile.TemporaryDirectory() as temp:
        snapshot = Path(temp)/'snapshot.sqlite3'
        source = sqlite3.connect((editor/'tram-boxes/review.sqlite3').resolve().as_uri()+'?mode=ro', uri=True)
        db = sqlite3.connect(snapshot)
        try:
            source.backup(db)
            db.row_factory = sqlite3.Row
            rows = db.execute('SELECT * FROM frames ORDER BY path').fetchall()
            pending = sum(row['reviewed'] is None for row in rows)
            if pending and not allow_partial:
                raise ValueError(f'{pending} frames still require visual review. Finish them, or use --allow-partial for a development export.')
            output.mkdir(parents=True, exist_ok=True)
            (output/'classes.txt').write_text('\n'.join(names)+'\n', encoding='utf-8')
            exported = []
            for row in rows:
                if row['reviewed'] is None:
                    continue
                relative = Path(row['path'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe image path')
                image = output/'images'/relative
                label = output/'labels'/relative.with_suffix('.txt')
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(editor/'photos'/relative, image)
                lines = []
                for box in json.loads(row['reviewed'])['boxes']:
                    x1,y1,x2,y2 = box['xyxy']
                    values = ((x1+x2)/2/row['width'], (y1+y2)/2/row['height'],
                              (x2-x1)/row['width'], (y2-y1)/row['height'])
                    lines.append(str(names.index(box['class']))+' '+' '.join(f'{v:.8f}' for v in values))
                label.write_text('\n'.join(lines)+ ('\n' if lines else ''), encoding='utf-8')
                exported.append(relative.as_posix())
            write_json(output/'review-status.json', {'total':len(rows), 'reviewed':len(exported),
                       'pending':pending, 'complete':pending == 0, 'files':exported})
        finally:
            source.close()
            db.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--editor', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/raw/reviewed'))
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    export_editor(args.editor, args.output, args.allow_partial)

if __name__ == '__main__':
    main()
