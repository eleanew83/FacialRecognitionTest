"""Launch the matched ID + sex pilot without modifying the ID-only run."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.evaluation_subset import select_evaluation_subset
from src.datasets.split_integrity import validate_manifest
from src.training.sex_auxiliary import SEX_CLASSES, UNKNOWN_SEX, sex_label_metadata, sex_settings

BASELINE_CONFIG = ROOT / 'configs/compare_after_review.yaml'
DEFAULT_CONFIG = ROOT / 'configs/compare_after_review_sex.yaml'
DEFAULT_RUN = ROOT / 'artifacts/reviewed_training/rot45_sex_w01_20261126'
BASELINE_RUN = ROOT / 'artifacts/reviewed_training/rot45_mean_20261125'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(config_path, run_dir):
    cfg = yaml.safe_load(config_path.read_text())
    baseline = yaml.safe_load(BASELINE_CONFIG.read_text())
    weight = sex_settings(cfg)
    if weight is None:
        raise ValueError('The sex experiment must enable trainer.auxiliary_sex.')
    comparable = copy.deepcopy(cfg)
    comparable['trainer'].pop('auxiliary_sex')
    comparable['name'] = baseline['name']
    comparable['inference'] = baseline['inference']
    if comparable != baseline:
        raise ValueError('Only the sex task and output names may differ from the cleaned baseline.')
    if cfg['name'] == baseline['name']:
        raise ValueError('The sex experiment must have its own output name.')
    data = cfg['data']
    paths = {key: Path(data[key]) for key in ('splits_path', 'identity_registry', 'evaluation_subset')}
    hashes = {str(path): sha(path) for path in paths.values()}
    if hashes[str(paths['evaluation_subset'])] != data['evaluation_subset_sha256']:
        raise ValueError('Frozen evaluation benchmark changed.')
    benchmark = json.loads(paths['evaluation_subset'].read_text())
    if hashes[str(paths['splits_path'])] != benchmark['input_sha256'][str(paths['splits_path'])]:
        raise ValueError('Reviewed splits changed.')
    payload = json.loads(paths['splits_path'].read_text())
    names = benchmark['class_names']
    validate_manifest(payload, expected_labels=set(names))
    values, labels = sex_label_metadata(names, paths['identity_registry'])
    if any(n == 0 for n in labels['identity_counts'].values()):
        raise ValueError('Both sexes need known training labels.')
    label_map = dict(zip(names, values))
    effective, coverage = {}, {}
    for split in ('train', 'val', 'test'):
        rows = payload[split]
        if split != 'train':
            rows, _ = select_evaluation_subset(rows, split, paths['evaluation_subset'], names,
                                               data['evaluation_subset_sha256'])
        counts = Counter(label_map[row['id']] for row in rows)
        effective[split] = len(rows)
        coverage[split] = {**{name: counts[i] for i, name in enumerate(SEX_CLASSES)},
                           'unknown': counts[UNKNOWN_SEX]}
    checkpoint_dir = Path(cfg['trainer']['checkpoint_dir'])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = ROOT / checkpoint_dir
    outputs = {suffix: str(checkpoint_dir / (cfg['name'] + '_' + suffix))
               for suffix in ('best.pt', 'last.pt', 'metrics.csv')}
    if run_dir.exists() or any(Path(path).exists() for path in outputs.values()):
        raise FileExistsError('Sex experiment outputs already exist; choose a new run name.')
    plan = {'config': str(config_path), 'baseline_config': str(BASELINE_CONFIG),
            'baseline_settings_match': True, 'sex_loss_weight': weight,
            'shared_features': 'existing 256-dimensional normalized embedding',
            'checkpoint_selection': 'ID validation accuracy only', 'id_sex_filtering': False,
            'effective_train_validation_test': effective, 'sex_identity_labels': labels,
            'sex_image_labels': coverage, 'input_sha256': {**hashes, str(BASELINE_CONFIG): sha(BASELINE_CONFIG)},
            'config_sha256': sha(config_path), 'outputs': outputs, 'run_directory': str(run_dir)}
    return cfg, plan


def run(config_path, run_dir, check_only=False):
    cfg, plan = preflight(config_path, run_dir)
    print(json.dumps(plan, indent=2), flush=True)
    if check_only:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Submit this experiment to a GPU node through Slurm.')
    checkpoint_dir = Path(plan['outputs']['best.pt']).parent
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (checkpoint_dir / (cfg['name'] + '.training.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, plan = preflight(config_path, run_dir)
        run_dir.mkdir(parents=True)
        comparison_dir = run_dir / 'comparison'
        comparison_dir.mkdir()
        source = Path(cfg['data']['evaluation_subset']).parent
        for name in ('benchmark.json', 'baseline_predictions.csv', 'summary.json'):
            shutil.copy2(source / name, comparison_dir / name)
        shutil.copy2(BASELINE_CONFIG, run_dir / 'id_only_config.yaml')
        cfg['data']['evaluation_subset'] = str(comparison_dir / 'benchmark.json')
        snapshot = run_dir / 'config.yaml'
        snapshot.write_text(yaml.safe_dump(cfg, sort_keys=False))
        for path, expected in plan['input_sha256'].items():
            if sha(path) != expected:
                raise ValueError('Experiment input changed during setup: ' + path)
        (run_dir / 'setup.json').write_text(json.dumps(plan, indent=2) + '\n')
        os.chdir(ROOT)
        from src.training.train import train_closed_set
        from src.training.evaluate import run_final_evaluation
        from compare_reviewed_results import compare
        from compare_sex_experiment import compare_runs
        train_closed_set(cfg)
        result = run_final_evaluation(str(snapshot), plan['outputs']['best.pt'], device='cuda',
            tta_mode='mean', tag='reviewed_rot45_sex', out_dir=run_dir / 'eval',
            make_plots=False, write_report=False)
        prefix = str(result['_per_class_csv']).removesuffix('_per_class_metrics.csv')
        compare(cfg['data']['evaluation_subset'], Path(prefix + '_hard_examples.csv'),
                Path(prefix + '_metrics_summary.json'), run_dir / 'historical_comparison.json')
        if (BASELINE_RUN / 'paired_comparison.json').is_file():
            compare_runs(BASELINE_RUN, run_dir)
        else:
            (run_dir / 'clean_baseline_comparison_pending.json').write_text(json.dumps({
                'status': 'Waiting for the cleaned ID-only baseline to finish.',
                'command': 'python tools/compare_sex_experiment.py'}, indent=2) + '\n')
            print('ID-only baseline is not finished. After both runs: python tools/compare_sex_experiment.py', flush=True)
        print('Sex experiment complete: ' + str(run_dir), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(args.config.resolve(), args.run_dir.resolve(), args.check_only)


if __name__ == '__main__':
    main()
