"""Episode assignments for Sharpa manifests, independent of the Zarr contents."""
import json
import math
import os
from pathlib import Path
import random
import tempfile
from fractions import Fraction

import zarr

SUBSETS = ('train', 'validation', 'test')
DEFAULT_RATIO = (0.8, 0.1, 0.1)
SHARPA_SCHEMAS = ('3.0.0', '4.0.0', '4.1.0')


def manifest_path(source):
    path = Path(source)
    return path / 'manifest.json' if path.is_dir() else path


def episode_catalog(path, manifest):
    """Read stable source IDs from the stores explicitly listed by conversion."""
    if (not isinstance(manifest, dict) or manifest.get('schema_version') not in SHARPA_SCHEMAS
            or not manifest.get('dataset_id') or not isinstance(manifest.get('episodes'), list)):
        raise ValueError('Requires an explicit supported Sharpa manifest')
    version = manifest['schema_version']
    catalog, paths = {}, set()
    for entry in manifest['episodes']:
        store = (path.parent / entry['path']).resolve()
        root = zarr.open_group(str(store), mode='r')
        if root.attrs['schema_version'] != version:
            raise ValueError('Mixed/relabeled Sharpa schemas')
        identity = root.attrs['source_episode_id']
        if (not isinstance(identity, str) or not identity or identity in catalog
                or store in paths or entry['split'] not in SUBSETS):
            raise ValueError('Duplicate or invalid source episode/path/split')
        paths.add(store)
        catalog[identity] = (root, entry['split'])
    return catalog


def read_split(path, identities):
    sidecar = path.with_name('split.json')
    if not sidecar.is_file():
        return None
    document = json.loads(sidecar.read_text())
    if not isinstance(document, dict):
        raise ValueError(f'Invalid split file: {sidecar}')
    if document.get('manifest', 'manifest.json') != path.name:
        if path.name == 'manifest.json':
            raise ValueError(f'{sidecar} is associated with another manifest')
        return None
    splits = document.get('splits')
    if not isinstance(splits, dict) or set(splits) != set(SUBSETS):
        raise ValueError(f'Invalid subsets in {sidecar}')
    members = []
    for values in splits.values():
        if not isinstance(values, list) or any(not isinstance(i, str) for i in values):
            raise ValueError(f'Invalid episode list in {sidecar}')
        members.extend(values)
    if (len(members) != len(identities) or set(members) != set(identities)
            or document.get('total_episodes') != len(members)
            or document.get('counts') != {key: len(splits[key]) for key in SUBSETS}):
        raise ValueError(f'Stale or invalid episode assignments in {sidecar}; regenerate with split_dataset.py')
    return document


def episode_counts(total, ratio=None, count=None):
    if ratio is not None and count is not None:
        raise ValueError('Choose either split ratio or split count')
    if count is not None:
        if len(count) != 3 or any(type(n) is not int or n < 0 for n in count) or sum(count) != total:
            raise ValueError(f'Split counts must be three nonnegative integers summing to {total} episodes')
        return tuple(count)

    ratio = DEFAULT_RATIO if ratio is None else ratio
    if (len(ratio) != 3 or any(not math.isfinite(r) or r < 0 for r in ratio)
            or not math.isclose(sum(ratio), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError('Split ratios must be three finite nonnegative values summing to 1')
    # Exact arithmetic keeps ties ordered train, validation, test.
    weights = [Fraction(str(r)) for r in ratio]
    quotas = [total * weight / sum(weights) for weight in weights]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(3), key=lambda i: quotas[i] - counts[i], reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def generate_split(source, *, ratio=None, count=None, seed=None, dataset_name=None, replace=False):
    path = manifest_path(source).resolve()
    catalog = episode_catalog(path, json.loads(path.read_text()))
    if not catalog:
        raise ValueError('No converted episodes to split')
    requested_counts = episode_counts(len(catalog), ratio, count) if count is not None else None
    output = path.with_name('split.json')
    previous = None
    if output.is_file():
        try:
            previous = json.loads(output.read_text())
            if not isinstance(previous, dict):
                raise ValueError(f'Invalid split file: {output}')
        except ValueError:
            if not replace:
                raise
            previous = None
    if previous is not None and previous.get('manifest', 'manifest.json') != path.name:
        raise ValueError(f'{output} is associated with another manifest')
    if previous is not None and not replace:
        read_split(path, catalog)
        if ratio is None and count is None and seed is None and dataset_name in (None, previous.get('dataset_name')):
            return output

    seed = 42 if seed is None else seed
    sizes = requested_counts if requested_counts is not None else episode_counts(len(catalog), ratio)
    shuffled = sorted(catalog)
    random.Random(seed).shuffle(shuffled)
    subsets = {}
    offset = 0
    for key, size in zip(SUBSETS, sizes):
        subsets[key] = shuffled[offset:offset + size]
        offset += size
    document = {
        'dataset_name': dataset_name or (previous or {}).get('dataset_name') or path.parent.name,
        'manifest': path.name,
        'seed': seed,
        'total_episodes': len(catalog),
        'counts': dict(zip(SUBSETS, sizes)),
        'splits': subsets,
    }
    if previous is not None and not replace:
        if document == previous:
            return output
        raise ValueError(f'{output} already exists; regenerate explicitly with split_dataset.py')
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.split-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        if replace:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def add_split_arguments(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--split-ratio', nargs=3, type=float, metavar=('TRAIN', 'VAL', 'TEST'))
    modes.add_argument('--split-count', nargs=3, type=int, metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--split-seed', type=int, help='Default for new assignments: 42')
