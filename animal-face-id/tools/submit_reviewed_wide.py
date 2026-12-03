"""Freeze the wider-crop experiment and optionally queue CPU prep + dependent GPU training."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import subprocess

from build_reviewed_wide_dataset import ROOT, PLAN, NAME, create_plan, read, sha, write, verify_inputs


def submit(plan_path=PLAN, do_submit=False):
    plan_path=Path(plan_path).resolve()
    plan=create_plan()
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError('Existing plan differs; preserve the frozen experiment.')
    if Path(plan['output']).exists() or Path(plan['run_directory']).exists():
        raise FileExistsError('An experiment output already exists; preserve it.')
    for suffix in ('best.pt','last.pt','metrics.csv'):
        if (ROOT/'artifacts'/(NAME+'_'+suffix)).exists():
            raise FileExistsError('Wider-crop training output already exists.')
    print('Metadata checks passed:',len(plan['items']),'faces;',plan['effective_train_validation_test'],flush=True)
    print('Geometry will be checked for EVERY face before dependent GPU training can start.',flush=True)
    print('New dataset:',plan['output'],flush=True)
    if not do_submit:
        print('No jobs submitted. To queue preparation and training: python tools/submit_reviewed_wide.py --submit',flush=True)
        return
    plan_path.parent.mkdir(parents=True,exist_ok=True)
    receipt=plan_path.with_name(plan_path.stem+'_jobs.json')
    with plan_path.with_suffix('.submission.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            raise FileExistsError('Submission receipt exists; inspect its jobs rather than submitting duplicates: '+str(receipt))
        write(plan_path,plan)
        verify_inputs(plan)
        (ROOT/'artifacts/ltr_logs').mkdir(parents=True,exist_ok=True)
        def queue(script,extra=()):
            command=['sbatch','--parsable',*extra,str(ROOT/'scripts'/script),'--plan',str(plan_path)]
            value=subprocess.check_output(command,cwd=ROOT,text=True).strip().split(';')[0]
            if not value.isdigit():raise ValueError('Unexpected sbatch response: '+value)
            return value
        prep=queue('prepare_reviewed_wide15_cpu.sh')
        record={'plan':str(plan_path),'plan_sha256':sha(plan_path),'preparation_job':prep,
                'training_job':None,'status':'CPU preparation submitted; GPU submission pending.'}
        write(receipt,record)
        print('CPU preparation job:',prep,flush=True)
        gpu=queue('run_reviewed_wide15_gpu.sh',['--dependency=afterok:'+prep,'--kill-on-invalid-dep=yes'])
        record.update(training_job=gpu,status='Submitted; GPU training requires successful CPU preparation.')
        write(receipt,record)
        print('GPU training job:',gpu,'(afterok:'+prep+')',flush=True)
        print('Receipt:',receipt,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=PLAN)
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    submit(args.plan,args.submit)


if __name__ == '__main__':
    main()
