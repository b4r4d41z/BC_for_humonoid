"""Validate an existing Sharpa dataset and DINOv2 cache without modifying either."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc.contracts.vision import CAMERAS, PROPRIO_DIM
from bc.data import BCBatchSampler, BCDataset, FeatureCache, fit_state_normalizer
from bc.data.splits import SUBSETS
from bc.data.vision import DEFAULT_BACKBONE, FEATURE_DIM


def statistics(episodes):
    outcomes = {name: 0 for name in ('successful', 'failed', 'unknown')}
    for episode in episodes:
        status = {True: 'successful', False: 'failed', None: 'unknown'}[episode.success]
        outcomes[status] += 1
    return {
        'episodes': len(episodes),
        'transitions': sum(ep.transitions for ep in episodes),
        'segments': sum(len(ep.segment_starts) for ep in episodes),
        'outcomes': outcomes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path, help='Dataset directory or manifest JSON')
    parser.add_argument('--cache', type=Path, help='Defaults to feature_cache beside the manifest')
    parser.add_argument('--backbone', type=Path, default=DEFAULT_BACKBONE, help='Local DINOv2-Small model directory')
    parser.add_argument('--split', choices=SUBSETS, default='train')
    parser.add_argument('--successful-only', action='store_true', help='Filter training episodes by recorded success')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--producer-torch-version', help='Known PyTorch version used to build the cache')
    parser.add_argument('--producer-matmul-precision', choices=('highest', 'high', 'medium'))
    parser.add_argument('--producer-cuda-matmul-tf32', action=argparse.BooleanOptionalAction)
    parser.add_argument('--producer-cudnn-tf32', action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    try:
        if args.batch_size < 1:
            raise ValueError('Batch size must be a positive integer')
        dataset = BCDataset(args.dataset)
        cache = FeatureCache(
            dataset, args.cache, backbone_path=args.backbone,
            producer_torch_version=args.producer_torch_version,
            matmul_precision=args.producer_matmul_precision,
            cuda_matmul_tf32=args.producer_cuda_matmul_tf32,
            cudnn_tf32=args.producer_cudnn_tf32,
        )
        sampler = BCBatchSampler(dataset, cache, split=args.split, seed=args.seed,
                                 successful_only=args.successful_only)
        state = fit_state_normalizer(dataset, successful_only=args.successful_only)
        batch = (sampler.sample(args.batch_size) if args.split == 'train'
                 else next(sampler.iter_batches(args.batch_size)))
        report = {
            'dataset_id': dataset.manifest['dataset_id'],
            'dataset_contract': dataset.dataset_contract,
            'schema_version': dataset.schema_version,
            'observation_profile': dataset.observation_profile,
            'dataset_fingerprint': dataset.fingerprint,
            'totals': statistics(dataset.episodes),
            'splits': {split: statistics(dataset.select(split)) for split in SUBSETS},
            'selected_split': args.split,
            'selected_split_statistics': statistics(sampler.episodes),
            'normalization_training_statistics': statistics(
                dataset.select('train', successful_only=args.successful_only)),
            'dimensions': {'proprio': PROPRIO_DIM, 'action': 26,
                           **{f'features/{c}': FEATURE_DIM for c in CAMERAS}},
            'feature_cache': {'status': 'validated', 'path': str(cache.directory),
                              'index_version': cache.version, 'episodes': len(dataset.episodes)},
            'state_normalization': {'mean': state.mean.tolist(), 'std': state.std.tolist()},
            'sample_batch': {name: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                             for name, value in batch.items()},
            'sample_normalized_action_range': {
                'min': batch['action'].amin(dim=0).tolist(),
                'max': batch['action'].amax(dim=0).tolist(),
            },
        }
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f'Dataset validation failed: {args.dataset}: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
