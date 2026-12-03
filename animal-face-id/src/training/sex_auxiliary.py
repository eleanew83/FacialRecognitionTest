"""Optional sex supervision; never used to mask or alter ID predictions."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

SEX_CLASSES = ['female', 'male']
UNKNOWN_SEX = -100


def sex_index(value):
    value = '' if value is None else str(value).strip().lower()
    if value in {'female', 'females', 'f'}:
        return 0
    if value in {'male', 'males', 'm'}:
        return 1
    if value in {'', 'unknown', 'unsure', 'unconfirmed', 'none'}:
        return UNKNOWN_SEX
    raise ValueError('Unrecognised sex annotation: ' + value)


def sex_label_metadata(class_names, registry_path):
    raw = Path(registry_path).read_bytes()
    registry = json.loads(raw)['identities']
    values = [sex_index(registry[name].get('sex_label', registry[name].get('gender')))
              for name in class_names]
    counts = Counter(values)
    info = {'class_names': SEX_CLASSES, 'registry_path': str(registry_path),
            'registry_sha256': hashlib.sha256(raw).hexdigest(),
            'identity_counts': {name: counts[i] for i, name in enumerate(SEX_CLASSES)},
            'unknown_identities': [name for name, value in zip(class_names, values) if value == UNKNOWN_SEX],
            'label_source': 'Explicit sex_label override, otherwise canonical registry gender; unknown labels masked.'}
    return values, info


def sex_labels(class_names, registry_path):
    import torch
    values, info = sex_label_metadata(class_names, registry_path)
    return torch.tensor(values, dtype=torch.long), info


def build_sex_head(embedding_dim):
    import torch
    from torch import nn
    # CPU initialization must not consume the baseline's sampler/dropout RNG.
    with torch.random.fork_rng(devices=[]):
        return nn.Linear(embedding_dim, len(SEX_CLASSES))


def auxiliary_sex_loss(logits, targets):
    import torch
    from torch.nn import functional as F
    known = targets != UNKNOWN_SEX
    if known.any():
        return F.cross_entropy(logits[known], targets[known])
    # No gradient/weight decay update for the auxiliary head without labels.
    return torch.zeros((), device=logits.device, dtype=logits.dtype)


def sex_confusion(probabilities, targets):
    import torch
    known = targets != UNKNOWN_SEX
    if not known.any():
        return torch.zeros(2, 2, dtype=torch.long)
    predicted = probabilities.argmax(dim=1)
    return torch.bincount((2 * targets[known] + predicted[known]).detach().cpu(), minlength=4).reshape(2, 2)


def sex_metrics(confusion, total):
    import torch
    matrix = torch.as_tensor(confusion, dtype=torch.long).tolist()
    support = [sum(row) for row in matrix]
    known = sum(support)
    recalls = [matrix[i][i] / support[i] if support[i] else None for i in range(2)]
    return {'sex_accuracy': (matrix[0][0] + matrix[1][1]) / known if known else None,
            'sex_balanced_accuracy': sum(recalls) / 2 if all(r is not None for r in recalls) else None,
            'sex_female_recall': recalls[0], 'sex_male_recall': recalls[1],
            'sex_known_samples': known, 'sex_unknown_samples': total - known,
            'sex_coverage': known / total if total else 0.0, 'sex_confusion_matrix': matrix}


def sex_settings(config):
    spec = config['trainer'].get('auxiliary_sex')
    if spec is None or not spec.get('enabled', False):
        return None
    weight = spec.get('loss_weight', 0.1)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError('Sex loss weight must be finite and nonnegative.')
    if config['data'].get('dataset_name') != 'macaque_faces' or not config['data'].get('identity_registry'):
        raise ValueError('Sex supervision requires a canonical macaque identity registry.')
    return float(weight)
