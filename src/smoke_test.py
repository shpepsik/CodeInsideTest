"""Technical check on synthetic rectangles, not a road-scene quality evaluation."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import uuid
from PIL import Image, ImageDraw
from .prepare_dataset import prepare

def main():
    root = Path('runs') / ('synthetic-check-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
    source = root/'input'
    (source/'images').mkdir(parents=True)
    (source/'labels').mkdir()
    (source/'classes.txt').write_text('car\n', encoding='utf-8')
    for index in range(12):
        image = Image.new('RGB', (160,160), (20+index*10,30,50))
        ImageDraw.Draw(image).rectangle((48,48,112,112), fill=(220,180,80))
        image.save(source/'images'/f'synthetic_{index:02d}.png')
        (source/'labels'/f'synthetic_{index:02d}.txt').write_text('0 0.5 0.5 0.4 0.4\n', encoding='utf-8')
    prepare(source, root/'processed', root/'reports')
    command = [sys.executable,'-m','src.run_experiment','--data',str(root/'processed/dataset.yaml'), '--runs',str(root/'experiments')]
    subprocess.run(command + ['--dry-run'], check=True)
    subprocess.run(command + ['--epochs','1','--device','cpu'], check=True)
    print('SYNTHETIC technical check complete:', root)

if __name__ == '__main__':
    main()
