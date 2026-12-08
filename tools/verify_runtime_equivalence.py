"""Compare checkpoint-bound cache observations with online RGB inference."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc.contracts.sharpa import GROUPS
from bc.contracts.vision import CAMERAS
from bc.data import BCDataset, FeatureCache
from bc.data.vision import DEFAULT_BACKBONE
from bc.runtime.inference import BCRuntime


def matched_rgb(episode, row):
    start_index = np.searchsorted(episode.segment_starts, row, side='right') - 1
    start = int(episode.segment_starts[start_index])
    frames = {}
    for camera in CAMERAS:
        frame = episode.root[f'obs/images/{camera}'][row]
        # At a contiguous row the producer cached the preceding next_obs.
        if row != start:
            endpoint = episode.root[f'next_obs/images/{camera}'][row-1]
            if not np.array_equal(frame, endpoint):
                raise ValueError(f'RGB does not match the cached endpoint: {episode.id} row {row} {camera}')
        frames[camera] = frame
    return frames


def _difference(rows):
    delta = np.concatenate([np.abs(np.asarray(first, dtype=np.float64) - second).ravel()
                            for first, second in rows])
    return {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


@torch.inference_mode()
def compare(runtime, dataset, cache, samples):
    if dataset.fingerprint != runtime.data.get('dataset_fingerprint'):
        raise ValueError('Dataset fingerprint differs from the checkpoint training manifest')
    if cache.identity != runtime.data.get('feature_cache_identity'):
        raise ValueError('Feature cache identity or episode checksums differ from the checkpoint')
    offsets = np.cumsum([0] + [episode.transitions for episode in dataset.episodes])
    rows = np.linspace(0, offsets[-1]-1, min(samples, offsets[-1]), dtype=np.int64)
    feature_pairs = {camera: [] for camera in CAMERAS}
    normalized_pairs = []
    physical_pairs = {group: [] for group in GROUPS}
    recorded = []
    for index in rows:
        source = np.searchsorted(offsets[1:], index, side='right')
        episode, row = dataset.episodes[source], int(index-offsets[source])
        rgb = matched_rgb(episode, row)
        proprio = episode.proprio(np.array([row]))
        cached = cache.current(episode, np.array([row]))
        from_cache = {f'features/{camera}': cached[:, i] for i, camera in enumerate(CAMERAS)}
        from_rgb = runtime.extract_features(rgb)
        for camera in CAMERAS:
            key = f'features/{camera}'
            feature_pairs[camera].append((from_cache[key], from_rgb[key].cpu().numpy()))
        observation = {'proprio': proprio, **from_cache}
        direct = runtime.policy({key: torch.as_tensor(value, device=runtime.device)
                                 for key, value in observation.items()})[0].cpu().numpy()
        offline = runtime.predict_cached(observation)
        if not np.array_equal(direct, offline.normalized):
            raise ValueError('Direct and runtime BC policy predictions differ for identical cached inputs')
        online = runtime.predict_cached({'proprio': proprio, **from_rgb})
        normalized_pairs.append((offline.normalized, online.normalized))
        for group, columns in GROUPS.items():
            physical_pairs[group].append((offline.physical[columns], online.physical[columns]))
        recorded.append({'episode_id': episode.id, 'transition_row': row})
    return {
        'samples': recorded,
        'direct_vs_cached_runtime_bitwise_equal': True,
        'features': _difference([pair for pairs in feature_pairs.values() for pair in pairs]),
        'camera_features': {camera: _difference(pairs) for camera, pairs in feature_pairs.items()},
        'normalized_actions': _difference(normalized_pairs),
        'physical_actions': {group: {**_difference(pairs), 'unit': 'rad' if group.endswith('arm') else '0–100'}
                             for group, pairs in physical_pairs.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', required=True, help='The checkpoint’s original dataset directory or manifest')
    parser.add_argument('--cache', help='Defaults to feature_cache beside the manifest')
    parser.add_argument('--backbone', default=DEFAULT_BACKBONE)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--feature-atol', type=float, default=0.,
                        help='Maximum absolute feature error (default: require equality)')
    parser.add_argument('--action-atol', type=float, default=0.,
                        help='Maximum normalized action error (default: require equality)')
    args = parser.parse_args(argv)
    try:
        if args.samples < 1 or any(not np.isfinite(x) or x < 0 for x in (args.feature_atol, args.action_atol)):
            raise ValueError('Use a positive sample count and finite nonnegative absolute tolerances')
        runtime = BCRuntime(args.checkpoint, backbone_path=args.backbone, device=args.device)
        producer = runtime.producer
        dataset = BCDataset(args.dataset)
        cache = FeatureCache(
            dataset, args.cache, backbone_path=args.backbone,
            producer_torch_version=producer['vision']['preprocessing_torch_version'],
            **{key: producer[key] for key in ('matmul_precision', 'cuda_matmul_tf32', 'cudnn_tf32')},
        )
        report = compare(runtime, dataset, cache, args.samples)
        report.update(dataset_id=dataset.manifest['dataset_id'], device=str(runtime.device),
                      producer_torch=producer['vision']['preprocessing_torch_version'],
                      producer_precision=runtime.producer_precision, feature_atol=args.feature_atol,
                      action_atol=args.action_atol)
        report['within_tolerances'] = (
            report['features']['max_abs'] <= args.feature_atol
            and report['normalized_actions']['max_abs'] <= args.action_atol)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report['within_tolerances'] else 1
    except (ValueError, RuntimeError, KeyError, TypeError, OSError, ImportError) as exc:
        print(f'Runtime equivalence failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
