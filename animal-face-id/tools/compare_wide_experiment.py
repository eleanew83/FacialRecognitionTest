"""Compare narrow/wide predictions by explicit reviewed-sample pairing, not new pixels."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from build_reviewed_wide_dataset import RUN, read, sha, write, verify_inputs
from compare_reviewed_results import align_predictions, metrics, paired_accuracy, prediction_rows, save_csv
from compare_sex_experiment import find_evaluation, individual_metrics

BASELINE_RUN = RUN.parent / 'rot45_mean_20261125'


def matched_settings(control, treatment):
    a, b = copy.deepcopy(control), copy.deepcopy(treatment)
    for cfg in (a, b):
        cfg.pop('name')
        cfg.pop('inference')
        for field in ('raw_root', 'splits_path', 'identity_registry', 'evaluation_subset', 'evaluation_subset_sha256'):
            cfg['data'].pop(field)
    if a != b or 'auxiliary_sex' in b['trainer']:
        raise ValueError('The wider-crop comparison must change only image crops and output paths.')
    if sha(control['data']['identity_registry']) != sha(treatment['data']['identity_registry']):
        raise ValueError('Identity registries differ.')


def paired_rows(narrow, wide, old_benchmark, new_benchmark):
    """Verify two distinct pixel cohorts, then join using frozen original crop IDs."""
    classes = old_benchmark['class_names']
    if classes != new_benchmark['class_names']:
        raise ValueError('Canonical taxonomy differs.')
    old = align_predictions(narrow, old_benchmark['splits']['test'], classes)
    new = align_predictions(wide, new_benchmark['splits']['test'], classes)
    if len(old) != len(new):
        raise ValueError('Comparison cohort size differs.')
    mapping = {r['sha256']: r for r in new_benchmark['splits']['test']}
    linked = {}
    for row in new:
        sample = mapping[row['sha256']]
        key = sample['baseline_sha256']
        if key in linked:
            raise ValueError('Repeated reviewed sample in expanded cohort.')
        linked[key] = row
    paired = []
    for row in old:
        match = linked.pop(row['sha256'])
        if (match['true_id'] != row['true_id'] or match['source_group'] != row['source_group']):
            raise ValueError('Reviewed identity or source-photo group changed.')
        # paired_accuracy checks its key named "sha256". Supply a temporary
        # projection keyed by the old reviewed sample; real image hashes remain
        # unchanged in all manifests, prediction files and the returned rows.
        paired.append({**match, 'sha256': row['sha256']})
    if linked:
        raise ValueError('Unpaired expanded samples.')
    return old, paired


def compare(run_dir=RUN, baseline_dir=BASELINE_RUN):
    run_dir, baseline_dir = map(Path, (run_dir, baseline_dir))
    verify_inputs(read(run_dir/'setup.json'))
    cfg = yaml.safe_load((run_dir/'config.yaml').read_text())
    new_path = Path(cfg['data']['evaluation_subset'])
    if sha(new_path) != cfg['data']['evaluation_subset_sha256']:
        raise ValueError('Wider benchmark changed.')
    new_benchmark = read(new_path)
    old_path = Path(new_benchmark['baseline_benchmark'])
    if sha(old_path) != new_benchmark['baseline_benchmark_sha256']:
        raise ValueError('Original comparison cohort changed.')
    old_benchmark = read(old_path)
    summary, candidate = find_evaluation(run_dir, sha(new_path))
    expected = new_benchmark['reference_evaluation']
    reproduced = metrics(candidate, new_benchmark['class_names'])
    if (summary.get('auxiliary_sex') or summary.get('logit_adjust_tau', 0) != 0
            or summary['tta_angles'] != expected['tta_angles']
            or any(abs(reproduced[k]-summary[k]) > 1e-12 for k in ('top1','f1_macro'))
            or summary['num_samples'] != len(new_benchmark['splits']['test'])):
        raise ValueError('Wide predictions and recorded evaluation settings disagree.')

    references = [('historical', prediction_rows(old_path.parent/'baseline_predictions.csv'))]
    baseline_complete = (baseline_dir/'paired_comparison.json').is_file()
    if baseline_complete:
        control = yaml.safe_load((baseline_dir/'config.yaml').read_text())
        matched_settings(control, cfg)
        control_summary, rows = find_evaluation(baseline_dir, sha(old_path))
        reproduced_control = metrics(rows, old_benchmark['class_names'])
        if (control_summary.get('auxiliary_sex') or control_summary.get('logit_adjust_tau',0) != 0
                or control_summary['tta_angles'] != expected['tta_angles']
                or any(abs(reproduced_control[k]-control_summary[k]) > 1e-12 for k in ('top1','f1_macro'))):
            raise ValueError('Clean control predictions or evaluation settings disagree.')
        references.append(('clean_baseline', rows))
    for name, reference in references:
        old, new = paired_rows(reference, candidate, old_benchmark, new_benchmark)
        classes = old_benchmark['class_names']
        a, b = metrics(old, classes), metrics(new, classes)
        result = {'reference': name, 'run_directory': str(run_dir), 'baseline': a, 'wider_crop': b,
                  **paired_accuracy(old,new), 'f1_macro_delta': b['f1_macro']-a['f1_macro'],
                  'baseline_benchmark_sha256': sha(old_path), 'wide_benchmark_sha256': sha(new_path),
                  'crop_factor': new_benchmark['crop_factor'],
                  'pairing': 'Explicit baseline crop SHA / identity / source group; wide image pixels differ.',
                  'matched_training_settings': name == 'clean_baseline',
                  'note': 'One seed; confidence interval resamples camera groups, not training runs.'}
        write(run_dir/(name+'_comparison.json'),result)
        if name == 'clean_baseline':
            a_id,b_id=individual_metrics(old,classes),individual_metrics(new,classes)
            save_csv(run_dir/'per_individual_comparison.csv', [
                {'identity':n,'test_images':a_id[n]['support'],
                 'baseline_recall':a_id[n]['recall'],'wide_recall':b_id[n]['recall'],
                 'recall_delta':b_id[n]['recall']-a_id[n]['recall'],
                 'baseline_false_positives':a_id[n]['false_positives'],
                 'wide_false_positives':b_id[n]['false_positives'],
                 'baseline_f1':a_id[n]['f1'],'wide_f1':b_id[n]['f1']} for n in classes])
        print(f"{name}: ID accuracy change {result['accuracy_delta']:+.4%}",flush=True)
    pending = run_dir/'clean_baseline_comparison_pending.json'
    if baseline_complete:
        pending.unlink(missing_ok=True)
    else:
        write(pending, {'status':'Waiting for the cleaned ID-only baseline.',
                        'command':'python tools/compare_wide_experiment.py'})
        print('After the cleaned baseline finishes: python tools/compare_wide_experiment.py',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=RUN)
    parser.add_argument('--baseline-run',type=Path,default=BASELINE_RUN)
    args=parser.parse_args()
    compare(args.run_dir,args.baseline_run)


if __name__ == '__main__':
    main()
