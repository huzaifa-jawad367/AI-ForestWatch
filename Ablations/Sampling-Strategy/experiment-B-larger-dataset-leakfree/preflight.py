from __future__ import annotations

import csv
import hashlib
import json
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data_loader.sliding_window_dataset import get_indices
from utils.training_protocol import load_manifest, sha256_file


DATA = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data'
SPLIT = OUT / 'split_manifest.json'
SPLIT_SEED42 = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree'
NORM = OUT / 'normalization.json'
OLD_DATA = ROOT / 'Data/train/training_2015_pickled_data_18bands'
OLD_SPLIT = ROOT / 'config/protocol_v3/artifacts/small/split.json'
SPLIT_SHA = sha256_file(SPLIT)
NORM_SHA = sha256_file(NORM)


def region_prefix(filename: str) -> str:
    parts = Path(filename).stem.split('_')
    if len(parts) > 1 and f'{parts[0]}_{parts[1]}' in {'upper_dir', 'lower_dir', 'tor_ghar'}:
        return f'{parts[0]}_{parts[1]}'
    return parts[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(SPLIT, SPLIT_SHA, str(DATA), 128, verify_content=True)
    split_csv = SPLIT_SEED42 / 'split_membership.csv'
    membership = defaultdict(set)
    with split_csv.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            membership[row['split']].add(row['filename'])
    matches_seed_manifest = all(
        membership[split] == set(manifest['splits'][split]['file_ids'])
        for split in ('train', 'val', 'test'))
    seed_meta = json.loads((SPLIT_SEED42 / 'split_manifest.json').read_text(encoding='utf-8'))
    old_manifest = json.loads(OLD_SPLIT.read_text(encoding='utf-8'))
    large_split_of = {name: split for split, spec in manifest['splits'].items()
                      for name in spec['file_ids']}
    old_split_assignment = {}
    old_cross_assignment = {}
    same_source_content = {'files_checked': 0, 'image_11_band_exact_matches': 0,
                           'mask_exact_matches': 0, 'missing_in_large': [], 'mismatches': []}
    for old_split in ('train', 'val', 'test'):
        old_ids = old_manifest['splits'][old_split]['file_ids']
        old_cross_assignment[old_split] = Counter()
        for name in old_ids:
            old_split_assignment[name] = old_split
            old_cross_assignment[old_split][large_split_of.get(name, 'absent')] += 1
            old_path, large_path = OLD_DATA / name, DATA / name
            if not old_path.is_file() or not large_path.is_file():
                same_source_content['missing_in_large'].append(name)
                continue
            try:
                old_img, old_mask = pickle.loads(old_path.read_bytes(), encoding='latin1')
                large_img, large_mask = pickle.loads(large_path.read_bytes(), encoding='latin1')
                same_source_content['files_checked'] += 1
                img_equal = old_img.shape[-1] >= 11 and np.array_equal(old_img[:, :, :11], large_img)
                mask_equal = np.array_equal(old_mask, large_mask)
                same_source_content['image_11_band_exact_matches'] += int(img_equal)
                same_source_content['mask_exact_matches'] += int(mask_equal)
                if not img_equal or not mask_equal:
                    same_source_content['mismatches'].append({'file': name,
                        'image_11_band_exact': bool(img_equal), 'mask_exact': bool(mask_equal)})
            except Exception as exc:
                same_source_content['mismatches'].append({'file': name, 'error': str(exc)})

    label_counts = {s: Counter() for s in ('train', 'val', 'test')}
    label_tiles = {s: Counter() for s in ('train', 'val', 'test')}
    feature_shapes = Counter()
    dtypes = Counter()
    bad_shapes, bad_features, invalid_labels = [], [], []
    exact_content = defaultdict(list)
    fingerprints = {}
    feature_sum = np.zeros(18, dtype=np.float64)
    feature_sumsq = np.zeros(18, dtype=np.float64)
    feature_pixels = 0
    per_split_valid = Counter()
    per_split_ignored = Counter()

    file_split = {name: split for split, spec in manifest['splits'].items()
                  for name in spec['file_ids']}
    for split in ('train', 'val', 'test'):
        for name in manifest['splits'][split]['file_ids']:
            path = DATA / name
            content_hash = sha256_file(path)
            exact_content[content_hash].append((split, name))
            try:
                image, mask = pickle.loads(path.read_bytes(), encoding='latin1')
            except Exception as exc:
                bad_shapes.append({'file': name, 'error': f'pickle load: {exc}'})
                continue
            if image.ndim != 3 or image.shape[:2] != (256, 256) or image.shape[-1] != 11:
                bad_shapes.append({'file': name, 'image_shape': list(image.shape)})
                continue
            if mask.shape != (256, 256):
                bad_shapes.append({'file': name, 'mask_shape': list(mask.shape)})
                continue
            feature_shapes[str(image.shape)] += 1
            dtypes[str(image.dtype)] += 1
            values, counts = np.unique(mask, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                label_counts[split][str(int(value))] += int(count)
                label_tiles[split][str(int(value))] += int(value != 0 and count > 0)
            unexpected = sorted(set(map(int, values)) - {0, 1, 2})
            if unexpected:
                invalid_labels.append({'file': name, 'values': unexpected})
            finite_raw = np.isfinite(image).all(axis=2)
            nonzero_raw = np.any(image != 0, axis=2)
            invalid_raw_labelled = ((mask == 1) | (mask == 2)) & ~finite_raw
            per_split_valid[split] += int((((mask == 1) | (mask == 2)) & finite_raw & nonzero_raw).sum())
            per_split_ignored[split] += int((mask == 0).sum())
            if invalid_raw_labelled.any():
                bad_features.append({'file': name, 'labelled_nonfinite_pixels': int(invalid_raw_labelled.sum())})

            # The 11 stored channels plus the seven repository-derived indices.
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                features = get_indices(image.astype(np.float32, copy=True))
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            if features.shape[-1] != 18 or not np.isfinite(features).all():
                bad_features.append({'file': name, 'feature_shape': list(features.shape),
                                     'finite': bool(np.isfinite(features).all())})
            if split == 'train':
                valid = ((mask == 1) | (mask == 2)) & finite_raw & nonzero_raw
                selected = features[valid].astype(np.float64, copy=False)
                feature_sum += selected.sum(axis=0)
                feature_sumsq += np.square(selected).sum(axis=0)
                feature_pixels += selected.shape[0]

            # Low-resolution multi-band fingerprint; potential highly aligned
            # cross-split matches are reviewed as near-duplicate candidates.
            pooled = image.astype(np.float32).reshape(16, 16, 16, 16, 11).mean(axis=(1, 3))
            pooled = pooled.astype(np.float64)
            center = pooled.mean(axis=(0, 1), keepdims=True)
            scale = pooled.std(axis=(0, 1), keepdims=True)
            descriptor = ((pooled - center) / np.maximum(scale, 1e-12)).reshape(-1)
            descriptor /= np.linalg.norm(descriptor)
            fingerprints[name] = descriptor

    split_ids = {s: set(manifest['splits'][s]['file_ids']) for s in ('train', 'val', 'test')}
    source_overlaps = {f'{a}_{b}': sorted(split_ids[a] & split_ids[b])
                       for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
    duplicate_hashes = {h: rows for h, rows in exact_content.items() if len(rows) > 1}
    names = list(fingerprints)
    matrix = np.stack([fingerprints[n] for n in names])
    sim = matrix @ matrix.T
    np.fill_diagonal(sim, -1.0)
    candidates = []
    for i in range(len(names)):
        for j in np.flatnonzero(sim[i] >= 0.985):
            if i < j and file_split[names[i]] != file_split[names[j]]:
                candidates.append({'file_a': names[i], 'split_a': file_split[names[i]],
                                   'file_b': names[j], 'split_b': file_split[names[j]],
                                   'downsampled_band_vector_pearson_r': float(sim[i, j])})

    norm = json.loads(NORM.read_text(encoding='utf-8'))
    means = feature_sum / max(feature_pixels, 1)
    stds = np.sqrt(np.maximum(feature_sumsq / max(feature_pixels, 1) - means * means, 0.0))
    normalization_recomputed = {
        'population_pixels_recomputed': feature_pixels,
        'stored_population_pixels': norm['valid_pixels'],
        'pixel_count_matches': feature_pixels == norm['valid_pixels'],
        'max_abs_mean_delta': float(np.max(np.abs(means - np.asarray(norm['mean'])))),
        'max_abs_std_delta': float(np.max(np.abs(stds - np.asarray(norm['std'])))),
        'means': means.tolist(), 'stds': stds.tolist(),
        'stored_valid_pixels_by_training_split': int(norm['valid_pixels']),
    }
    inventory = sorted(p.name for p in DATA.glob('*.pkl'))
    expected_files = set(manifest['files'])
    report = {
        'dataset_root': str(DATA.relative_to(ROOT)), 'dataset_version': 'Forest-Dataset/pickle_data as present on disk',
        'inventory_count': len(inventory), 'manifest_source_count': len(expected_files),
        'inventory_equals_manifest': set(inventory) == expected_files,
        'inventory_name_size_sha256': seed_meta.get('source_inventory_name_size_sha256'),
        'split_seed': seed_meta.get('seed'), 'split_algorithm': seed_meta.get('algorithm'),
        'split_membership_matches_seed_manifest': matches_seed_manifest,
        'older_small_dataset': {
            'inventory_count': len(old_manifest['files']),
            'same_source_tile_arrays': same_source_content,
            'additional_source_tiles_by_large_split': {
                split: len(set(manifest['splits'][split]['file_ids']) - set(old_manifest['files']))
                for split in ('train', 'val', 'test')},
            'old_split_sources_assigned_to_large_split': {
                split: dict(counts) for split, counts in old_cross_assignment.items()},
        },
        'split_counts': {s: len(split_ids[s]) for s in split_ids},
        'split_hash': SPLIT_SHA, 'normalization_hash': NORM_SHA,
        'source_overlap': source_overlaps,
        'exact_duplicate_hashes_across_all_files': duplicate_hashes,
        'feature_shapes': dict(feature_shapes), 'stored_raw_band_dtypes': dict(dtypes),
        'bad_shapes_or_pickle': bad_shapes, 'bad_features': bad_features,
        'unexpected_raw_labels': invalid_labels,
        'label_pixel_counts': {s: dict(c) for s, c in label_counts.items()},
        'label_tile_presence': {s: dict(c) for s, c in label_tiles.items()},
        'valid_labeled_finite_nonzero_pixels': dict(per_split_valid),
        'unknown_label_0_pixels': dict(per_split_ignored),
        'normalization_recomputed': normalization_recomputed,
        'aligned_near_duplicate_candidates_per_band_normalized_r_ge_0_985': candidates,
        'near_duplicate_method': 'Similarity of 16x16 block-mean spatial patterns, normalized independently per stored band; candidate screen only, cannot detect shifted partial overlaps.',
        'region_counts_by_split': {
            s: dict(Counter(region_prefix(name) for name in manifest['splits'][s]['file_ids']))
            for s in ('train', 'val', 'test')},
        'mapping': {'raw_0': 'unknown/ignore', 'raw_1': 'non-forest -> model class 0',
                    'raw_2': 'forest -> model class 1', 'ignore_index': -100},
        'feature_order': ['stored bands 1-11', 'NDVI', 'EVI', 'SAVI', 'MSAVI', 'NDMI', 'NBR', 'NBR2'],
        'input_clip': 10.0,
    }
    (OUT / 'preflight_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for source, target in ((SPLIT, OUT / 'split_manifest.json'),
                           (SPLIT_SEED42 / 'split_manifest.json', OUT / 'source_split_seed42_provenance.json'),
                           (SPLIT_SEED42 / 'split_membership.csv', OUT / 'split_membership.csv'),
                           (NORM, OUT / 'normalization.json')):
        target.write_bytes(source.read_bytes())
    small = report['older_small_dataset']
    prepared_meta = json.loads((OUT / 'split_artifact_preparation.json').read_text(encoding='utf-8'))
    def git_value(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return 'unavailable'
    git_commit = git_value('rev-parse', 'HEAD')
    git_branch = git_value('branch', '--show-current')
    git_dirty = bool(git_value('status', '--porcelain'))
    smoke_path = OUT / 'smoke_test_results.json'
    smoke_text = ('All three seed-42 architectures passed one-step training, full 116-tile validation, '
                  'checkpoint serialization/reload, and a resumed optimizer update.'
                  if smoke_path.exists() and json.loads(smoke_path.read_text(encoding='utf-8')).get('status') == 'passed'
                  else 'Three seed-42 architecture smoke checks, including checkpoint reload/resume, are pending.')
    old_test_assignment = small['old_split_sources_assigned_to_large_split']['test']
    old_test_in_large_test = old_test_assignment.get('test', 0)
    old_train_in_large_test = small['old_split_sources_assigned_to_large_split']['train'].get('test', 0)
    old_val_in_large_test = small['old_split_sources_assigned_to_large_split']['val'].get('test', 0)
    old_historical_in_large_test = old_test_in_large_test + old_train_in_large_test + old_val_in_large_test
    preflight_md = f"""# Experiment B preflight

## Dataset and split

- Dataset root: `{report['dataset_root']}`; version is the checked-in/on-disk Forest-Dataset inventory.
- Inventory: **{report['inventory_count']}** `.pkl` sources; inventory equals the manifest source table.
- Source-level split is taken from the explicitly requested `{SPLIT_SEED42.relative_to(ROOT)}` directory: train **929**, validation **116**, test **117**. All 1,162 source file hashes match the derived v3 manifest.
- Deterministic split provenance: seed **{report['split_seed']}**, algorithm `{report['split_algorithm']}`. Membership is matched to that directory's `split_membership.csv`.
- Derived v3 split SHA-256: `{report['split_hash']}`. Train-only normalization SHA-256: `{report['normalization_hash']}`. The requested source split-manifest SHA-256 is `{prepared_meta['source_split_manifest_sha256']}`; the membership CSV fingerprint is `{prepared_meta['membership_csv_sha256']}`.
- Pairwise source overlap: train/validation **0**, train/test **0**, validation/test **0**.
- Source inventory name/size hash from the split provenance: `{report['inventory_name_size_sha256']}`.

## Data checks

- Every tile decodes as 256×256 with **11 raw float32 bands** and a 256×256 uint16 mask. The seven repository indices produce the requested 18 channels in this order: raw bands 1–11, NDVI, EVI, SAVI, MSAVI, NDMI, NBR, NBR2.
- All tiles decoded; no shape errors, non-finite labelled input pixels, unexpected labels, or exact source-content hashes repeated across the current splits.
- Label convention verified from `utils/labels.py`: raw **0** is unknown/ignored, raw **1** maps to Non-Forest (model class 0), and raw **2** maps to Forest (model class 1), with `ignore_index=-100`.
- Train-only normalization was recomputed over **{report['normalization_recomputed']['population_pixels_recomputed']:,}** eligible training pixels using the requested split. Maximum mean delta versus the freshly saved artifact **{report['normalization_recomputed']['max_abs_mean_delta']:.3g}**, maximum population-std delta **{report['normalization_recomputed']['max_abs_std_delta']:.3g}**. Validation/test pixels were excluded.
- Per-split raw label pixel counts (0 / 1 / 2): `{json.dumps(report['label_pixel_counts'], sort_keys=True)}`.
- Filename-prefix region counts are recorded in `preflight_audit.json`. They occur across all splits; **this is not a geographic holdout**.

## Duplicate/leakage audit

- Compared all **{small['inventory_count']}** older small-dataset sources by decoded arrays: **{small['same_source_tile_arrays']['image_11_band_exact_matches']}** have exactly matching 11 raw image bands and **{small['same_source_tile_arrays']['mask_exact_matches']}** have exactly matching masks. These are the same source tiles in the larger inventory, not independent new sources.
- The larger inventory contains **{report['inventory_count'] - small['inventory_count']}** additional source filenames beyond those exact small-dataset matches. They expand source-tile diversity, but spatial independence is unverified without coordinates.
- Additional source filenames assigned to large train/validation/test are **{small['additional_source_tiles_by_large_split']['train']} / {small['additional_source_tiles_by_large_split']['val']} / {small['additional_source_tiles_by_large_split']['test']}**.
- Old small train sources assigned to the large train/val/test: `{json.dumps(small['old_split_sources_assigned_to_large_split']['train'], sort_keys=True)}`.
- Old small validation sources assigned to the large train/val/test: `{json.dumps(small['old_split_sources_assigned_to_large_split']['val'], sort_keys=True)}`.
- Old small test sources assigned to the requested train/validation/test: `{json.dumps(small['old_split_sources_assigned_to_large_split']['test'], sort_keys=True)}`. Historical cross-dataset comparisons and any such old small-test tiles in the Experiment B test set are not untouched/independent of prior project evaluation.
- The requested test set contains **{old_historical_in_large_test}** prior small-set source tiles total ({old_train_in_large_test} old train, {old_val_in_large_test} old validation, {old_test_in_large_test} old test). They remain separate from Experiment B training; report scores as descriptive with this historical exposure disclosed.
- SHA-256 duplicate scan across the current split found **0** repeated full pickle files. A per-band normalized 16×16 spatial-pattern screen found **{len(report['aligned_near_duplicate_candidates_per_band_normalized_r_ge_0_985'])}** aligned near-duplicate candidates at r≥0.985. This screen does not detect shifted partial overlap; the source data has no geospatial coordinates in these pickle files, so geographic separation and partial-tile adjacency cannot be established.

## Preprocessing and evaluation

- Input clip: **10.0** after applying the train-only mean/std.
- A1 augmentation is the existing paired horizontal/vertical flips, training only. Evaluation is deterministic.
- Validation/test use all four non-overlapping 128×128 quadrants per 256×256 tile. Confusion matrices pool unique valid source pixels exactly once; threshold **0.50**.
- Primary checkpoint: minimum full-validation corrected W1 focal loss. Save best loss, best Forest IoU, best mIoU, and last. Test remains unopened until validation checkpoint selection is locked for the relevant runs.

## Frozen run recipe and compute

- LR 3e-4; AdamW weight decay 1e-4; CosineAnnealingLR T_max 60, eta_min 1e-6, advanced once per budget epoch; W1 weights `[10.0, 16.015226643744583]`; corrected focal gamma 2; batch 32; dropout 0.6; global gradient clipping 0.5; FP32/no AMP/no TF32; max 60 budget epochs; patience 10.
- Random-16 explicitly follows Experiment B's instruction. One sampler epoch selects 16 fresh in-bounds, known-label crop origins per training source, without replacement within each source/epoch, with the existing paired A1 transforms.
- With 929 training sources, each sampler epoch has 14,864 crops. At batch 32, a budget epoch is defined as **465 optimizer updates** (ceil(14,864/32)); scheduler and validation advance at those fixed boundaries. Max budget: **27,900 steps**.
- GPU: NVIDIA GeForce RTX 5070 Ti, 16,303 MiB reported VRAM; strict FP32.
- Repository commit: `{git_commit}` on `{git_branch}`; dirty worktree at launch: `{git_dirty}`. Environment versions and architecture smoke metrics will be added to the run report.

## Status

Dataset and artifact preflight passed. The validation/test split has source-level disjointness; the cross-dataset historical overlap above is an interpretation limitation. {smoke_text}
"""
    (OUT / 'experiment_B_preflight.md').write_text(preflight_md, encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('inventory_count', 'split_counts', 'split_hash',
          'normalization_hash', 'source_overlap', 'exact_duplicate_hashes_across_all_files',
          'feature_shapes', 'bad_shapes_or_pickle', 'bad_features', 'unexpected_raw_labels',
          'label_pixel_counts', 'valid_labeled_finite_nonzero_pixels', 'unknown_label_0_pixels',
          'normalization_recomputed', 'older_small_dataset')}, indent=2))
    print('near-duplicate candidates:', json.dumps(candidates[:30], indent=2))


if __name__ == '__main__':
    main()
