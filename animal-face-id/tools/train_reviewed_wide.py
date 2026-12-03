"""Run the independent ID-only wider-crop pilot after CPU preparation succeeds."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil

import yaml

from build_reviewed_wide_dataset import ROOT, PLAN, read, sha, verify_inputs
from src.datasets.split_integrity import validate_manifest
from src.datasets.evaluation_subset import select_evaluation_subset


def preflight(plan):
    verify_inputs(plan)
    output,run=Path(plan['output']),Path(plan['run_directory'])
    summary=read(output/'summary.json')
    if (not summary['training_ready'] or summary['exact_narrow_jpeg_recreation'] != len(plan['items'])
            or summary['samples'] != len(plan['items']) or summary['factor'] != 1.5):
        raise ValueError('All reviewed samples must have exactly verified crop geometry.')
    for path,key in [('faces/splits.json','manifest_sha256'),('benchmark.json','benchmark_sha256'),
                     ('train_config.yaml','config_sha256')]:
        if sha(output/path) != summary[key]:
            raise ValueError('Prepared wider dataset/config changed: '+path)
    if read(output/'plan.json') != plan:
        raise ValueError('Prepared dataset belongs to a different frozen experiment plan.')
    cfg=yaml.safe_load((output/'train_config.yaml').read_text())
    baseline=yaml.safe_load(Path(plan['baseline_config']).read_text())
    comparable=copy.deepcopy(cfg)
    comparable['name']=baseline['name'];comparable['inference']=baseline['inference']
    for key in ('raw_root','splits_path','identity_registry','evaluation_subset','evaluation_subset_sha256'):
        comparable['data'][key]=baseline['data'][key]
    if comparable != baseline or cfg['name'] != plan['name']:
        raise ValueError('Only wider image inputs and output names may change.')
    if sha(cfg['data']['identity_registry']) != sha(baseline['data']['identity_registry']):
        raise ValueError('The registry changed.')
    payload=read(cfg['data']['splits_path'])
    validate_manifest(payload,expected_labels=set(read(cfg['data']['identity_registry'])['identities']))
    original={r['baseline']['path']:(r['split'],r['baseline']['id'],r['baseline']['sha256'],r['baseline']['source_group'])
              for r in plan['items']}
    actual={}
    for split,rows in payload.items():
        for row in rows:
            key=row['baseline_face_path']
            if key in actual:
                raise ValueError('Repeated baseline face sample.')
            actual[key]=(split,row['id'],row['baseline_face_sha256'],row['source_group'])
    if actual != original:
        raise ValueError('Samples, identities, camera groups or folds changed.')
    counts={'train':len(payload['train'])}
    classes=sorted(read(cfg['data']['identity_registry'])['identities'])
    for split in ('val','test'):
        rows,_=select_evaluation_subset(payload[split],split,cfg['data']['evaluation_subset'],classes,
                                        cfg['data']['evaluation_subset_sha256'])
        counts[split]=len(rows)
    if counts != plan['effective_train_validation_test']:
        raise ValueError('Evaluation counts changed.')
    checkpoint_dir=Path(cfg['trainer']['checkpoint_dir'])
    if not checkpoint_dir.is_absolute():checkpoint_dir=ROOT/checkpoint_dir
    outputs={k:str(checkpoint_dir/(cfg['name']+'_'+k)) for k in ('best.pt','last.pt','metrics.csv')}
    if run.exists() or any(Path(p).exists() for p in outputs.values()):
        raise FileExistsError('Preserve the existing wider-crop run; do not overwrite it.')
    return cfg,outputs,summary


def run(plan_path,check_only=False):
    plan=read(plan_path)
    cfg,outputs,summary=preflight(plan)
    print(json.dumps({'name':plan['name'],'run_directory':plan['run_directory'],
                      'counts':plan['effective_train_validation_test'],
                      'geometry_summary':summary,'outputs':outputs},indent=2),flush=True)
    if check_only:return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Use the GPU Slurm launcher.')
    checkpoint_dir=Path(outputs['best.pt']).parent
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    with (checkpoint_dir/(cfg['name']+'.training.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,outputs,summary=preflight(plan)
        run_dir=Path(plan['run_directory']);run_dir.mkdir(parents=True)
        comparison=run_dir/'comparison';comparison.mkdir()
        shutil.copy2(cfg['data']['evaluation_subset'],comparison/'benchmark.json')
        cfg['data']['evaluation_subset']=str(comparison/'benchmark.json')
        snapshot=run_dir/'config.yaml';snapshot.write_text(yaml.safe_dump(cfg,sort_keys=False))
        shutil.copy2(plan_path,run_dir/'setup.json')
        os.chdir(ROOT)
        from src.training.train import train_closed_set
        from src.training.evaluate import run_final_evaluation
        from compare_wide_experiment import compare
        train_closed_set(cfg)
        run_final_evaluation(str(snapshot),outputs['best.pt'],device='cuda',tta_mode='mean',
                             tag='reviewed_rot45_wide15',out_dir=run_dir/'eval',
                             make_plots=False,write_report=False)
        compare(run_dir)
        print('Wider-crop training complete: '+str(run_dir),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=PLAN)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    run(args.plan.resolve(),args.check_only)


if __name__ == '__main__':
    main()
