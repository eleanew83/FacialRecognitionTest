"""Build a paired 1.5x crop experiment without changing the reviewed dataset.

Historical detector boxes were not saved. Recover their location by matching the
approved crop to its exact preserved source, then require a byte-exact recreation
with the original encoder. Manual boxes use their saved normalized coordinates.
Unresolved geometry stops publication; no samples are dropped or redetected.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.split_integrity import fresh_output_directory, file_fingerprint, validate_manifest
from src.datasets.evaluation_subset import select_evaluation_subset

GENERATION = ROOT / 'data/macaque_faces/reviewed_2026-11-25'
OUTPUT = ROOT / 'data/macaque_faces/wide15_2026-12-03'
BASELINE = ROOT / 'configs/compare_after_review.yaml'
PLAN = ROOT / 'artifacts/reviewed_training/wide15_20261203_plan.json'
RUN = ROOT / 'artifacts/reviewed_training/rot45_wide15_20261203'
NAME = 'reviewed_rot45_wide15_common_20261203'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def verify_inputs(plan):
    for path, digest in plan['input_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Experiment input changed: ' + path)


def create_plan(output=OUTPUT, run_dir=RUN):
    cfg = yaml.safe_load(BASELINE.read_text())
    generation = Path(cfg['data']['raw_root']).parent
    inventory_path = generation / 'audit/inputs/inventory.json'
    inventory = read(inventory_path)
    paths = [BASELINE, Path(cfg['data']['splits_path']), Path(cfg['data']['identity_registry']),
             Path(cfg['data']['evaluation_subset']), inventory_path,
             generation / 'audit/retained_faces_provenance.json', generation / 'originals_manifest.json',
             Path(inventory['manifest_path']), Path(inventory['source_manifest_path'])]
    paths += [Path(cfg['data']['evaluation_subset']).parent/name
              for name in ('baseline_predictions.csv','summary.json')]
    if sha(paths[3]) != cfg['data']['evaluation_subset_sha256']:
        raise ValueError('Baseline benchmark changed.')
    benchmark = read(paths[3])
    if sha(paths[1]) != benchmark['input_sha256'][str(paths[1])]:
        raise ValueError('Reviewed manifest changed after benchmark publication.')
    payload = read(paths[1])
    validate_manifest(payload, expected_labels=set(benchmark['class_names']))
    retained = read(paths[5])
    by_crop = {(r['input_path'], r['id'], r['sha256']): r for r in retained}
    historical = {str(Path(inventory['crop_root']) / r['path']): r
                  for rows in read(paths[7]).values() for r in rows}
    source_root = paths[8].parent
    source_rows = {r['path']: r for rows in read(paths[8]).values() for r in rows}
    originals = {r['sha256']: generation / 'originals' / r['path'] for r in read(paths[6])}
    items = []
    for split, rows in payload.items():
        for row in rows:
            record = by_crop[(row['input_path'], row['id'], row['sha256'])]
            fp = record.get('face_provenance')
            if fp:
                if not fp.get('face_box'):
                    raise ValueError('Manual crop lacks verified geometry: ' + row['path'])
                source_sha = fp['source_sha256']
                source = originals[source_sha]
                encoder, box = 'manual_pillow95_444', fp['face_box']
            else:
                old = historical[row['input_path']]
                source_record = source_rows[old['source_path']]
                source_sha = source_record['sha256']
                source = originals.get(source_sha, source_root / old['source_path'])
                encoder, box = 'historical_opencv95', None
            # The CPU stage verifies all source bytes. Avoid thousands of NFS
            # stat calls in the lightweight submission-time metadata check.
            items.append({'split': split, 'baseline': row,
                          'baseline_path': str(Path(cfg['data']['raw_root']) / row['path']),
                          'source_path': str(source), 'source_sha256': source_sha,
                          'encoder': encoder, 'normalized_box': box})
    counts = {}
    for split in ('train', 'val', 'test'):
        rows = payload[split]
        if split != 'train':
            rows, _ = select_evaluation_subset(rows, split, paths[3], benchmark['class_names'], sha(paths[3]))
        counts[split] = len(rows)
    output, run_dir = Path(output).resolve(), Path(run_dir).resolve()
    return {'schema_version': 1, 'name': NAME, 'factor': 1.5,
            'generation': str(generation), 'output': str(output), 'run_directory': str(run_dir),
            'baseline_config': str(BASELINE), 'baseline_benchmark': str(paths[3]),
            'baseline_benchmark_sha256': sha(paths[3]),
            'input_sha256': {str(path): sha(path) for path in paths},
            'effective_train_validation_test': counts, 'items': items,
            'policy': 'Centered 1.5x width/height, clipped to source bounds; exact original encoder; '
                      'same samples/IDs/folds; recover only approved faces; no detector rerun or fallback.'}


def expand_box(box, image_size, factor=1.5):
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError('Expansion factor must be greater than one.')
    left, top, right, bottom = box
    width, height = image_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('Face box is outside the source image.')
    dx, dy = (right-left)*(factor-1)/2, (bottom-top)*(factor-1)/2
    return [max(0, math.floor(left-dx)), max(0, math.floor(top-dy)),
            min(width, math.ceil(right+dx)), min(height, math.ceil(bottom+dy))]


def encode_crop(rgb, box, encoder):
    from PIL import Image
    import cv2
    left, top, right, bottom = box
    crop = rgb[top:bottom, left:right]
    if encoder == 'historical_opencv95':
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError('JPEG encoding failed.')
        return encoded.tobytes()
    if encoder != 'manual_pillow95_444':
        raise ValueError('Unknown crop encoder.')
    stream = io.BytesIO()
    Image.fromarray(crop).save(stream, format='JPEG', quality=95, subsampling=0)
    return stream.getvalue()


def recover_box(rgb, approved, expected_sha, encoder):
    """Coarse template search, local full-resolution refinement, exact JPEG proof."""
    import cv2
    import numpy as np
    height, width = rgb.shape[:2]
    th, tw = approved.shape[:2]
    if tw > width or th > height:
        raise ValueError('Approved face is larger than its preserved source.')
    gray, template = (cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (rgb, approved))
    scale = min(1.0, 768 / max(width, height))
    sw, sh = max(1, round(width*scale)), max(1, round(height*scale))
    sx, sy = sw/width, sh/height
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    small_template = cv2.resize(template, (max(1, round(tw*sx)), max(1, round(th*sy))),
                                interpolation=cv2.INTER_AREA)
    scores = cv2.matchTemplate(small, small_template, cv2.TM_CCOEFF_NORMED)
    ph, pw = min(128, th), min(128, tw)
    anchors = [(x, y) for x in (0, (tw-pw)//2, tw-pw) for y in (0, (th-ph)//2, th-ph)]
    ax, ay = max(anchors, key=lambda xy: float(template[xy[1]:xy[1]+ph, xy[0]:xy[0]+pw].std()))
    patch = template[ay:ay+ph, ax:ax+pw]
    radius = math.ceil(3 / min(sx, sy)) + 4
    proven = set()
    for _ in range(min(3, scores.size)):
        _, score, _, location = cv2.minMaxLoc(scores)
        if score < -1:
            break
        x, y = round(location[0]/sx), round(location[1]/sy)
        x0, y0 = max(0, x+ax-radius), max(0, y+ay-radius)
        x1, y1 = min(width, x+ax+pw+radius), min(height, y+ay+ph+radius)
        if x1-x0 >= pw and y1-y0 >= ph:
            local = cv2.matchTemplate(gray[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
            _, _, _, position = cv2.minMaxLoc(local)
            left, top = x0+position[0]-ax, y0+position[1]-ay
            box = (left, top, left+tw, top+th)
            if 0 <= left <= width-tw and 0 <= top <= height-th:
                if hashlib.sha256(encode_crop(rgb, box, encoder)).hexdigest() == expected_sha:
                    proven.add(box)
        px, py = location
        rx, ry = max(2, small_template.shape[1]//2), max(2, small_template.shape[0]//2)
        scores[max(0,py-ry):py+ry+1, max(0,px-rx):px+rx+1] = -2
    if len(proven) != 1:
        raise ValueError('Could not uniquely recreate the approved face JPEG from this source.')
    return list(proven.pop())


def process_item(item, stage=None, factor=1.5):
    from PIL import Image, ImageOps
    import cv2
    import numpy as np
    source = Path(item['source_path'])
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != item['source_sha256']:
        raise ValueError('Preserved source changed: ' + str(source))
    baseline = item['baseline']
    if sha(item['baseline_path']) != baseline['sha256']:
        raise ValueError('Reviewed face changed: ' + item['baseline_path'])
    if item['encoder'] == 'historical_opencv95':
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Cannot decode preserved source.')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        with Image.open(io.BytesIO(raw)) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    height, width = rgb.shape[:2]
    if item['normalized_box'] is not None:
        x, y, w, h = item['normalized_box']
        box = [math.floor(x*width), math.floor(y*height),
               min(width, math.ceil((x+w)*width)), min(height, math.ceil((y+h)*height))]
        if hashlib.sha256(encode_crop(rgb, box, item['encoder'])).hexdigest() != baseline['sha256']:
            raise ValueError('Manual source/box does not recreate approved JPEG: ' + baseline['path'])
    else:
        with Image.open(item['baseline_path']) as face:
            approved = np.asarray(face.convert('RGB'))
        box = recover_box(rgb, approved, baseline['sha256'], item['encoder'])
    expanded = expand_box(box, (width, height), factor)
    details = {'baseline_path': baseline['path'], 'baseline_sha256': baseline['sha256'],
               'id': baseline['id'], 'split': item['split'], 'source_group': baseline['source_group'],
               'source_path': str(source), 'source_sha256': item['source_sha256'],
               'source_size': [width, height], 'face_box_xyxy': box, 'wide_box_xyxy': expanded,
               'encoder': item['encoder'], 'exact_narrow_jpeg_recreation': True,
               'unclipped': expanded == [math.floor(box[0]-(box[2]-box[0])/4),
                    math.floor(box[1]-(box[3]-box[1])/4), math.ceil(box[2]+(box[2]-box[0])/4),
                    math.ceil(box[3]+(box[3]-box[1])/4)], 'expanded': expanded != box}
    if stage is None:
        return details
    relative = str(Path(baseline['path']).with_suffix('.jpg'))
    target = Path(stage) / 'faces' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(encode_crop(rgb, expanded, item['encoder']))
    fingerprint = file_fingerprint(target)
    metadata = {**baseline, **fingerprint, 'path': relative,
                'baseline_face_path': baseline['path'], 'baseline_face_sha256': baseline['sha256'],
                'crop_factor': factor, 'crop_source_sha256': item['source_sha256'],
                'face_box_xyxy': box, 'crop_box_xyxy': expanded}
    return metadata, details


def build(plan, workers=4):
    import cv2
    # Configure OpenCV once before creating workers; changing this global
    # setting concurrently inside individual image tasks is not thread safe.
    cv2.setNumThreads(1)
    verify_inputs(plan)
    if plan['factor'] != 1.5:
        raise ValueError('This frozen pilot specifies factor 1.5.')
    output = Path(plan['output'])
    with fresh_output_directory(output) as stage:
        payload = {s: [] for s in ('train', 'val', 'test')}
        geometry = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = pool.map(lambda item: process_item(item, stage, plan['factor']), plan['items'])
            for index, (metadata, details) in enumerate(jobs, 1):
                payload[details['split']].append(metadata)
                geometry.append(details)
                if index % 100 == 0:
                    print(f'Expanded and exactly verified {index}/{len(plan["items"])} faces', flush=True)
        registry = Path(yaml.safe_load(Path(plan['baseline_config']).read_text())['data']['identity_registry'])
        (stage/'identity_registry.json').write_bytes(registry.read_bytes())
        (stage/'faces/identity_registry.json').write_bytes(registry.read_bytes())
        validate_manifest(payload, stage/'faces', verify_content=True,
                          expected_labels=set(read(registry)['identities']))
        owners = {}
        for split, rows in payload.items():
            for row in rows:
                for token in [row['source_group'], *row['camera_aliases']]:
                    if owners.setdefault(token, split) != split:
                        raise ValueError('Source-photo derivatives cross splits: ' + token)
        original_benchmark = read(plan['baseline_benchmark'])
        by_old = {(r['id'], r['baseline_face_sha256']): r for rows in payload.values() for r in rows}
        benchmark = {'schema_version': 1, 'name': 'common_wide15_20261203',
                     'class_names': original_benchmark['class_names'],
                     'reference_evaluation': original_benchmark['reference_evaluation'],
                     'baseline_benchmark': plan['baseline_benchmark'],
                     'baseline_benchmark_sha256': plan['baseline_benchmark_sha256'],
                     'crop_factor': plan['factor'], 'splits': {}}
        for split in ('val', 'test'):
            selected = []
            for sample in original_benchmark['splits'][split]:
                row = by_old[(sample['id'], sample['sha256'])]
                if row['path'].split('/')[0] != split or row['source_group'] != sample['source_group']:
                    raise ValueError('Pairing changed source photo or fold.')
                selected.append({**row, 'baseline_current_path': sample['current_path'],
                                 'baseline_sha256': sample['sha256'],
                                 'current_path': str(output/'faces'/row['path']),
                                 'historical_path': sample['historical_path']})
            benchmark['splits'][split] = selected
        write(stage/'faces/splits.json', payload)
        write(stage/'benchmark.json', benchmark)
        cfg = yaml.safe_load(Path(plan['baseline_config']).read_text())
        cfg['name'] = plan['name']
        cfg['data'].update(raw_root=str(output/'faces'), splits_path=str(output/'faces/splits.json'),
                           identity_registry=str(output/'identity_registry.json'),
                           evaluation_subset=str(output/'benchmark.json'),
                           evaluation_subset_sha256=sha(stage/'benchmark.json'))
        cfg['inference'].update(checkpoint='artifacts/'+plan['name']+'_best.pt',
                                gallery_path='artifacts/'+plan['name']+'_gallery.pkl')
        (stage/'train_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        for split in ('val', 'test'):
            select_evaluation_subset(payload[split], split, stage/'benchmark.json', benchmark['class_names'])
        write(stage/'geometry.json', geometry)
        write(stage/'plan.json', plan)
        write(stage/'summary.json', {'training_ready': True, 'factor': plan['factor'],
              'samples': len(geometry), 'physical_splits': {s: len(r) for s,r in payload.items()},
              'effective_train_validation_test': plan['effective_train_validation_test'],
              'exact_narrow_jpeg_recreation': len(geometry),
              'expanded_samples': sum(r['expanded'] for r in geometry),
              'clipped_at_source_edge': sum(not r['unclipped'] for r in geometry),
              'camera_group_leakage': 0, 'policy': plan['policy'],
              'benchmark_sha256': sha(stage/'benchmark.json'),
              'manifest_sha256': sha(stage/'faces/splits.json'),
              'config_sha256': sha(stage/'train_config.yaml')})
        verify_inputs(plan)
    print('Published wider crops: ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    build(read(args.plan), args.workers)


if __name__ == '__main__':
    main()
