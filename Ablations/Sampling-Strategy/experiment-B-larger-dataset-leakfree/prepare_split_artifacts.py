"""Build immutable v3 training artifacts from the explicitly requested split."""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
SPLIT_DIR = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree'
DATA = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    from data_loader.sliding_window_dataset import get_indices

    split_ids: dict[str, list[str]] = {s: [] for s in ('train', 'val', 'test')}
    with (SPLIT_DIR / 'split_membership.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            split_ids[row['split']].append(row['filename'])
    if {s: len(ids) for s, ids in split_ids.items()} != {'train': 929, 'val': 116, 'test': 117}:
        raise RuntimeError(f'Unexpected requested split counts: { {s: len(v) for s, v in split_ids.items()} }')
    all_ids = [*split_ids['train'], *split_ids['val'], *split_ids['test']]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError('Requested membership has a source assigned to multiple splits')

    files = {}
    content_split = {}
    feature_sum = np.zeros(18, dtype=np.float64)
    feature_sumsq = np.zeros(18, dtype=np.float64)
    valid_pixels = 0
    for split, ids in split_ids.items():
        for name in ids:
            path = DATA / name
            digest = sha256(path)
            if digest in content_split and content_split[digest] != split:
                raise RuntimeError(f'Identical source pickle crosses splits: {name}')
            content_split[digest] = split
            payload = pickle.loads(path.read_bytes(), encoding='latin1')
            image, mask = payload
            if image.shape != (256, 256, 11) or mask.shape != (256, 256):
                raise RuntimeError(f'Unexpected shape in {name}: {image.shape}, {mask.shape}')
            files[name] = {'sha256': digest, 'shape': list(image.shape)}
            if split == 'train':
                raw = image.astype(np.float32, copy=True)
                finite = np.isfinite(raw).all(axis=2)
                nonzero = np.any(raw != 0, axis=2)
                valid = np.isin(mask, (1, 2)) & finite & nonzero
                if not finite[valid].all():
                    raise RuntimeError(f'Non-finite valid labelled raw input in {name}')
                features = get_indices(raw)
                features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
                selected = features[valid].astype(np.float64, copy=False)
                feature_sum += selected.sum(axis=0)
                feature_sumsq += np.square(selected).sum(axis=0)
                valid_pixels += selected.shape[0]

    split_artifact = {
        'schema_version': 1,
        'crop_size': 128,
        'source_split': str((SPLIT_DIR / 'split_manifest.json').relative_to(ROOT)),
        'source_split_sha256': sha256(SPLIT_DIR / 'split_manifest.json'),
        'membership_csv_sha256': sha256(SPLIT_DIR / 'split_membership.csv'),
        'data_dir': 'Data/AI_ForestWatch/Forest-Dataset/pickle_data',
        'files': files,
        'splits': {
            split: {
                'file_ids': ids,
                # Retain the repository's 256-crop frozen dense reference grid
                # for loader shape compatibility; Experiment B replaces only
                # training sample coordinates with fresh Random-16 origins.
                'samples': ([[i, row, col] for i in range(len(ids))
                             for row in range(0, 128, 8) for col in range(0, 128, 8)]
                            if split == 'train'
                            else [[i, 0, 0] for i in range(len(ids))]),
            }
            for split, ids in split_ids.items()
        },
    }
    split_path = OUT / 'split_manifest.json'
    split_path.write_text(json.dumps(split_artifact, separators=(',', ':'), sort_keys=True), encoding='utf-8')
    split_hash = sha256(split_path)
    means = feature_sum / valid_pixels
    stds = np.sqrt(np.maximum(feature_sumsq / valid_pixels - means * means, 0.0))
    normalization = {
        'schema_version': 1,
        'split_sha256': split_hash,
        'bands': list(range(1, 19)),
        'mean': means.tolist(),
        'std': stds.tolist(),
        'std_ddof': 0,
        'valid_pixels': int(valid_pixels),
        'training_files': len(split_ids['train']),
        'population': 'label_1_or_2_finite_nonzero_training_pixels',
        'sampling': 'each eligible train source pixel once; train sources from temp_split_seed42_leakfree',
        'input_clip': 10.0,
    }
    norm_path = OUT / 'normalization.json'
    norm_path.write_text(json.dumps(normalization, separators=(',', ':'), sort_keys=True), encoding='utf-8')
    result = {
        'source_split_directory': str(SPLIT_DIR.relative_to(ROOT)),
        'source_split_manifest_sha256': split_artifact['source_split_sha256'],
        'membership_csv_sha256': split_artifact['membership_csv_sha256'],
        'resolved_split_manifest_sha256': split_hash,
        'normalization_sha256': sha256(norm_path),
        'counts': {s: len(ids) for s, ids in split_ids.items()},
        'training_valid_pixels': valid_pixels,
        'train_only_normalization_mean': means.tolist(),
        'train_only_normalization_std': stds.tolist(),
        'source_content_cross_split_duplicates': 0,
    }
    (OUT / 'split_artifact_preparation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
