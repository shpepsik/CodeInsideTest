import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import uuid
import yaml
from PIL import Image
import numpy as np
from .utils import manifest, write_json
from .tensorboard_logger import ExperimentLogger

def git_info():
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        dirty = subprocess.check_output(['git','status','--porcelain'],text=True).strip()
        return {'commit':commit,'dirty':bool(dirty),'status':dirty}
    except (OSError,subprocess.CalledProcessError):
        return {'commit':None,'dirty':None}

def checked_data(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    # Resolve relative paths against dataset.yaml, independent of Ultralytics global settings.
    base = (path.parent / config.get('path','.')).resolve()
    for split in ('train','val','test'):
        folder = (base / config[split]).resolve()
        if not folder.is_dir() or not any(folder.rglob('*')):
            raise ValueError(f'Missing or empty {split}: {folder}')
        config[split] = str(folder)
    config['path'] = str(base)
    return config, base

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('configs/yolo.yaml'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--device')
    parser.add_argument('--runs',type=Path,default=Path('runs'))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.device:
        config['device'] = args.device
    data, base = checked_data(args.data)
    run = args.runs / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    # Only local runtime artifacts contain resolved machine paths.
    runtime_data = run/'dataset.runtime.yaml'
    runtime_data.write_text(yaml.safe_dump(data,allow_unicode=True),encoding='utf-8')
    data_files = {k:v for k,v in manifest(base).items() if Path(k).suffix.lower() in {'.jpg','.jpeg','.png','.webp','.txt','.yaml','.json'}}
    versions = {p:importlib.metadata.version(p) for p in ('ultralytics','torch','torchvision','numpy','Pillow','tensorboard','PyYAML')}
    metadata = {'config':config,'dry_run':args.dry_run,'python':sys.version,'versions':versions,
                'git':git_info(),'data_sha256':hashlib.sha256(json.dumps(data_files,sort_keys=True).encode()).hexdigest()}
    write_json(run/'metadata.json',metadata)
    write_json(run/'data-manifest.json',data_files)
    logger = ExperimentLogger(run/'tensorboard')
    try:
        logger.writer.add_text('experiment/metadata',json.dumps(metadata,ensure_ascii=False,indent=2))
        for split in ('train','val','test'):
            count = sum(p.suffix.lower() in ('.jpg','.jpeg','.png','.webp') for p in Path(data[split]).rglob('*'))
            logger.writer.add_scalar('data/'+split+'_images',count,0)
        if args.dry_run:
            write_json(run/'status.json',{'status':'dry-run-complete','training_performed':False})
            print(f'Dry-run complete: {run}',flush=True)
            return
        # Disable optional external services. Logging is handled by our SummaryWriter.
        os.environ['WANDB_MODE'] = 'disabled'
        os.environ['YOLO_CONFIG_DIR'] = str((run/'.ultralytics').resolve())
        (run/'.ultralytics').mkdir(exist_ok=True)
        from ultralytics import YOLO
        import torch
        seed = config.get('seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = YOLO(config.pop('model'))
        model.add_callback('on_fit_epoch_end',logger.epoch)
        model.train(data=str(runtime_data.resolve()),project=str(run.resolve()),name='train',exist_ok=True,**config)
        checkpoint = run/'train/weights/best.pt'
        trained = YOLO(str(checkpoint))
        metrics = trained.val(data=str(runtime_data.resolve()),split='test',project=str(run.resolve()),
                              name='test',plots=True,device=config.get('device','cpu'),workers=0,
                              imgsz=config.get('imgsz',320),batch=config.get('batch',4))
        write_json(run/'test-metrics.json',{k:float(v) for k,v in metrics.results_dict.items()})
        for name,value in metrics.results_dict.items():
            logger.writer.add_scalar('test/'+name,float(value),config['epochs'])
        trained.predict(source=data['test'],project=str(run.resolve()),name='predictions',save=True,
                        device=config.get('device','cpu'),imgsz=config.get('imgsz',320),verbose=False)
        for folder in ('train','test','predictions'):
            for path in sorted((run/folder).glob('*.png')) + sorted((run/folder).glob('*.jpg')):
                with Image.open(path) as image:
                    image = image.convert('RGB')
                    image.thumbnail((1280,960))
                    logger.writer.add_image(folder+'/'+path.name,np.asarray(image),dataformats='HWC')
        write_json(run/'status.json',{'status':'training-complete','training_performed':True})
        print(f'Experiment complete: {run}',flush=True)
    except Exception as error:
        write_json(run/'status.json',{'status':'failed','error':str(error)})
        raise
    finally:
        logger.close()

if __name__ == '__main__':
    main()
