"""Episode assignments for Sharpa manifests, independent of the Zarr contents."""
import json
from pathlib import Path

import zarr

SUBSETS = ('train', 'validation', 'test')
SHARPA_SCHEMAS = ('3.0.0', '4.0.0', '4.1.0')


def manifest_path(source):
    path = Path(source)
    return path / 'manifest.json' if path.is_dir() else path


def episode_catalog(path, manifest):
    """Read stable source IDs from the stores explicitly listed by conversion."""
    if (not isinstance(manifest, dict) or manifest.get('schema_version') not in SHARPA_SCHEMAS
            or not isinstance(manifest.get('dataset_id'), str) or not manifest['dataset_id']
            or not isinstance(manifest.get('episodes'), list)):
        raise ValueError('Requires an explicit supported Sharpa manifest')
    version = manifest['schema_version']
    catalog, paths = {}, set()
    for entry in manifest['episodes']:
        if (not isinstance(entry, dict) or not isinstance(entry.get('path'), str)
                or not entry['path'] or entry.get('split') not in SUBSETS):
            raise ValueError(f'Invalid episode path or split in {path}')
        store = (path.parent / entry['path']).resolve()
        root = zarr.open_group(str(store), mode='r')
        if root.attrs.get('schema_version') != version:
            raise ValueError(f'Mixed/relabeled Sharpa schemas: {store}')
        identity = root.attrs.get('source_episode_id')
        if (not isinstance(identity, str) or not identity or identity in catalog
                or store in paths):
            raise ValueError(f'Duplicate or invalid source episode/path: {store}')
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
