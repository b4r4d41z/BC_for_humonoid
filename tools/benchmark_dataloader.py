"""Measure BC batch loading without model computation or device transfer."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc.data import BCBatchSampler, BCDataset, FeatureCache
from bc.data.batches import DATA_MODES
from bc.data.splits import SUBSETS
from tools._data_options import add_data_options


def _batches(sampler, size):
    if sampler.split == 'train':
        while True:
            yield sampler.sample(size)
    while True:
        yield from sampler.iter_batches(size)


def measure(dataset, cache, args, mode):
    start = perf_counter()
    sampler = BCBatchSampler(dataset, cache, split=args.split, successful_only=args.successful_only,
                             seed=args.seed, data_mode=mode)
    init_time = perf_counter() - start
    batches = _batches(sampler, args.batch_size)
    for _ in range(args.warmup):
        next(batches)
    times = []
    samples = 0
    for _ in range(args.iterations):
        start = perf_counter()
        batch = next(batches)
        times.append(perf_counter() - start)
        samples += len(batch['action'])
    mean = float(np.mean(times))
    return {
        'sampler_initialization_seconds': init_time,
        'ram_preload_seconds': init_time if mode == 'ram' else None,
        'ram_tensor_bytes': sampler.ram_bytes,
        'selected_transitions': len(sampler),
        'mean_batch_ms': 1000 * mean,
        'median_batch_ms': 1000 * float(np.median(times)),
        'p95_batch_ms': 1000 * float(np.percentile(times, 95)),
        'batches_per_second': 1 / mean,
        'samples_per_second': samples / sum(times),
        'estimated_hours_150000_updates': mean * 150_000 / 3600 if sampler.split == 'train' else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_options(parser, dataset_required=True, default=None)
    parser.add_argument('--data-mode', choices=(*DATA_MODES, 'both'), default='both')
    parser.add_argument('--split', choices=SUBSETS, default='train')
    parser.add_argument('--successful-only', action='store_true')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=200)
    args = parser.parse_args(argv)
    try:
        if args.batch_size < 1 or args.iterations < 1 or args.warmup < 0 or args.seed < 0:
            raise ValueError('Use positive batch size and iteration count, and nonnegative warmup and seed')
        start = perf_counter()
        dataset = BCDataset(args.dataset)
        cache_args = {key: getattr(args, key) for key in ('backbone_path', 'producer_torch_version',
                      'matmul_precision', 'cuda_matmul_tf32', 'cudnn_tf32') if getattr(args, key) is not None}
        cache = FeatureCache(dataset, args.cache, **cache_args)
        report = {'dataset': str(dataset.manifest_path), 'dataset_id': dataset.manifest['dataset_id'],
                  'dataset_and_cache_initialization_seconds': perf_counter() - start,
                  'split': args.split, 'successful_only': args.successful_only, 'seed': args.seed,
                  'warmup': args.warmup, 'iterations': args.iterations, 'batch_size': args.batch_size}
        modes = ('lazy', 'ram') if args.data_mode == 'both' else (args.data_mode,)
        report['modes'] = {mode: measure(dataset, cache, args, mode) for mode in modes}
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        print(f'Benchmark failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
