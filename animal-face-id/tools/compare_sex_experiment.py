"""Pair the cleaned ID-only and ID+sex runs on their frozen test photos."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from pathlib import Path

import yaml

from compare_reviewed_results import (
    ROOT, align_predictions, metrics, paired_accuracy, prediction_rows, read, save_csv, sha, write,
)
from src.training.sex_auxiliary import UNKNOWN_SEX, sex_label_metadata

DEFAULT_BASELINE = ROOT / 'artifacts/reviewed_training/rot45_mean_20261125'
DEFAULT_SEX = ROOT / 'artifacts/reviewed_training/rot45_sex_w01_20261126'


def find_evaluation(run_dir, benchmark_sha):
    matches = []
    for path in (run_dir / 'eval').glob('*_metrics_summary.json'):
        summary = read(path)
        if (summary.get('split') == 'test' and summary.get('tta_mode') == 'mean'
                and summary.get('evaluation_benchmark', {}).get('sha256') == benchmark_sha):
            matches.append((path, summary))
    if len(matches) != 1:
        raise ValueError('Expected one completed frozen mean-TTA test evaluation in ' + str(run_dir))
    path, summary = matches[0]
    predictions = path.with_name(path.name.replace('_metrics_summary.json', '_hard_examples.csv'))
    return summary, prediction_rows(predictions)


def matched_settings(baseline, experiment):
    base, treatment = copy.deepcopy(baseline), copy.deepcopy(experiment)
    auxiliary = treatment['trainer'].pop('auxiliary_sex', None)
    if not auxiliary or not auxiliary.get('enabled') or 'auxiliary_sex' in base['trainer']:
        raise ValueError('Compare an ID-only baseline with an enabled sex-head experiment.')
    for cfg in (base, treatment):
        cfg.pop('name')
        cfg.pop('inference')
        cfg['data'].pop('evaluation_subset')  # Per-run copies have identical hashes.
    if base != treatment:
        raise ValueError('Training settings or evaluation cohorts differ; this is not a matched ablation.')
    return auxiliary


def error_breakdown(rows, label_map):
    result = Counter()
    for row in rows:
        if row['true_id'] == row['pred_id']:
            continue
        a, b = label_map[row['true_id']], label_map[row['pred_id']]
        key = ('unknown_sex_errors' if UNKNOWN_SEX in (a, b) else
               'same_sex_errors' if a == b else 'cross_sex_errors')
        result[key] += 1
    return {key: result[key] for key in ('same_sex_errors', 'cross_sex_errors', 'unknown_sex_errors')}


def individual_metrics(rows, class_names):
    support, predicted, correct = Counter(), Counter(), Counter()
    for row in rows:
        support[row['true_id']] += 1
        predicted[row['pred_id']] += 1
        correct[row['true_id']] += row['true_id'] == row['pred_id']
    return {name: {'support': support[name], 'correct': correct[name],
            'recall': correct[name] / support[name] if support[name] else 0.0,
            'false_positives': predicted[name] - correct[name],
            'f1': 2 * correct[name] / (support[name] + predicted[name]) if support[name] + predicted[name] else 0.0}
            for name in class_names}


def compare_runs(baseline_dir=DEFAULT_BASELINE, sex_dir=DEFAULT_SEX):
    baseline_dir, sex_dir = Path(baseline_dir).resolve(), Path(sex_dir).resolve()
    baseline_cfg, sex_cfg = (yaml.safe_load((p / 'config.yaml').read_text()) for p in (baseline_dir, sex_dir))
    auxiliary = matched_settings(baseline_cfg, sex_cfg)
    benchmark_path = Path(sex_cfg['data']['evaluation_subset'])
    benchmark_sha = sha(benchmark_path)
    if benchmark_sha != sex_cfg['data']['evaluation_subset_sha256']:
        raise ValueError('The sex experiment benchmark changed.')
    benchmark = read(benchmark_path)
    classes, samples = benchmark['class_names'], benchmark['splits']['test']
    baseline_summary, baseline_csv = find_evaluation(baseline_dir, benchmark_sha)
    sex_summary, sex_csv = find_evaluation(sex_dir, benchmark_sha)
    if baseline_summary.get('auxiliary_sex') or not sex_summary.get('auxiliary_sex'):
        raise ValueError('Evaluation files are not the expected ID-only and ID+sex runs.')
    if sex_summary['auxiliary_sex']['used_to_filter_id_predictions']:
        raise ValueError('This comparison requires ID predictions without sex filtering.')
    for summary, rows in ((baseline_summary, baseline_csv), (sex_summary, sex_csv)):
        reproduced = metrics(rows, classes)
        if (len(rows) != len(samples) or len(rows) != summary['num_samples']
                or summary.get('logit_adjust_tau', 0) != 0
                or summary.get('tta_angles') != benchmark['reference_evaluation']['tta_angles']
                or any(abs(reproduced[k] - summary[k]) > 1e-12 for k in ('top1', 'f1_macro'))):
            raise ValueError('Prediction files or evaluation settings do not match their recorded results.')
    baseline = align_predictions(baseline_csv, samples, classes)
    experiment = align_predictions(sex_csv, samples, classes, verify_files=False)
    if [r['image_path'] for r in baseline] != [r['image_path'] for r in experiment]:
        raise ValueError('Both experiments must evaluate the same reviewed image paths.')
    values, info = sex_label_metadata(classes, sex_cfg['data']['identity_registry'])
    label_map = dict(zip(classes, values))
    old, new = metrics(baseline, classes), metrics(experiment, classes)
    result = {'baseline_run': str(baseline_dir), 'sex_run': str(sex_dir),
              'benchmark_sha256': benchmark_sha, 'num_samples': len(samples),
              'baseline': old, 'id_plus_sex': new, 'sex_loss_weight': auxiliary['loss_weight'],
              'f1_macro_delta': new['f1_macro'] - old['f1_macro'],
              **paired_accuracy(baseline, experiment),
              'baseline_error_types': error_breakdown(baseline, label_map),
              'id_plus_sex_error_types': error_breakdown(experiment, label_map),
              'auxiliary_sex': sex_summary['auxiliary_sex'],
              'sex_label_metadata': info, 'matched_training_settings': True,
              'note': 'One matched seed; test confidence interval resamples camera groups, not training runs.'}
    old_individual, new_individual = individual_metrics(baseline, classes), individual_metrics(experiment, classes)
    per_id = [{'identity': name, 'test_images': old_individual[name]['support'],
               'baseline_recall': old_individual[name]['recall'], 'id_plus_sex_recall': new_individual[name]['recall'],
               'recall_delta': new_individual[name]['recall'] - old_individual[name]['recall'],
               'baseline_false_positives': old_individual[name]['false_positives'],
               'id_plus_sex_false_positives': new_individual[name]['false_positives'],
               'baseline_f1': old_individual[name]['f1'], 'id_plus_sex_f1': new_individual[name]['f1']}
              for name in classes]
    write(sex_dir / 'clean_baseline_comparison.json', result)
    save_csv(sex_dir / 'per_individual_comparison.csv', per_id)
    (sex_dir / 'clean_baseline_comparison_pending.json').unlink(missing_ok=True)
    print('Cleaned baseline comparison: ' + str(sex_dir / 'clean_baseline_comparison.json'), flush=True)
    print(f"ID accuracy delta: {result['accuracy_delta']:+.4%}; macro-F1 delta: {result['f1_macro_delta']:+.4%}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--sex-run', type=Path, default=DEFAULT_SEX)
    args = parser.parse_args()
    compare_runs(args.baseline_run, args.sex_run)


if __name__ == '__main__':
    main()
