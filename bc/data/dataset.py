"""Read-only Sharpa episodes and BFM-compatible feature-cache fingerprints."""
from dataclasses import dataclass, replace
import hashlib
import json

import numpy as np
import zarr

from bc.contracts.sharpa import DECOUPLED_SCHEMA, SharpaDecoupledContract
from bc.contracts.vision import CAMERAS, PROFILE, proprioception
from .sharpa import validate
from .splits import SUBSETS, episode_catalog, manifest_path, read_split

DATASET_CONTRACT = 'sharpa_decoupled_v4'
_BLOCK_ROWS = 4096


@dataclass(frozen=True)
class Episode:
    id: str
    split: str
    root: zarr.Group
    fingerprint: str
    transitions: int
    segment_starts: np.ndarray

    @property
    def metadata(self):
        return dict(self.root.attrs)

    @property
    def success(self):
        return self.root.attrs.get('success')

    def proprio(self, rows, prefix='obs'):
        # Zarr's orthogonal indexer supports slices and batches of row indices.
        return proprioception(
            self.root.attrs['joint_names'],
            self.root[f'{prefix}/joint_position'].oindex[rows, :],
            self.root[f'{prefix}/joint_velocity'].oindex[rows, :],
        )


def _fingerprints(episode, aggregate):
    """Hash in the original BFM byte order using bounded array reads."""
    content = hashlib.sha256()
    fingerprint = hashlib.sha256()

    def update(value):
        fingerprint.update(value)
        aggregate.update(value)
        content.update(value)

    metadata = json.dumps(dict(episode.root.attrs), sort_keys=True).encode()
    fingerprint.update(metadata)
    aggregate.update(metadata)
    root = episode.root
    prefix = root.path + '/' if root.path else ''
    image_prefixes = tuple(f'{prefix}{p}/images/{c}/' for p in ('obs', 'next_obs') for c in CAMERAS)
    images, history = [], []
    for key in root.store:
        if key.startswith(image_prefixes):
            images.append(key)
        elif key.startswith('control_history/'):
            history.append(key)
    for key in sorted(images) + sorted(history):
        update(key.encode())
        update(root.store[key])

    keys = ('obs/state', 'next_obs/state', 'action', 'terminated',
            'truncated', 'timestamp', 'next_timestamp', 'segment_id')
    keys += tuple(key for key in root.array_keys() if key not in keys)
    for key in keys + ('obs/proprio', 'next_obs/proprio'):
        update(key.encode())
        for start in range(0, episode.transitions, _BLOCK_ROWS):
            rows = slice(start, start + _BLOCK_ROWS)
            value = (episode.proprio(rows, key.split('/')[0]) if key.endswith('/proprio')
                     else root[key][rows])
            if key.endswith('/proprio') and not np.isfinite(value).all():
                raise ValueError('Proprioception overflows float32')
            update(value.tobytes())
    return fingerprint.hexdigest(), content.hexdigest()


class BCDataset:
    """Catalog a manifest once and preserve its original source and segment boundaries."""

    observation_profile = PROFILE
    schema_version = DECOUPLED_SCHEMA
    dataset_contract = DATASET_CONTRACT
    contract = SharpaDecoupledContract()

    def __init__(self, source):
        self.manifest_path = manifest_path(source).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        if not isinstance(self.manifest, dict) or self.manifest.get('schema_version') != self.schema_version:
            raise ValueError(f'{self.manifest_path}: {DATASET_CONTRACT} requires schema {self.schema_version}')
        catalog = episode_catalog(self.manifest_path, self.manifest)
        if not catalog:
            raise ValueError(f'{self.manifest_path}: dataset has no episodes')
        self.split_document = read_split(self.manifest_path, catalog)
        assignments = ({identity: split for split, ids in self.split_document['splits'].items()
                        for identity in ids} if self.split_document is not None else {})
        aggregate = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode())
        control = None
        episodes = []
        fingerprints = {}
        sources = {}
        for identity, (root, manifest_split) in catalog.items():
            split = assignments.get(identity, manifest_split)
            try:
                stats = validate(root, check_image_pixels=False)
                attrs = dict(root.attrs)
                if control is not None and control != attrs['control']:
                    raise ValueError('Mixed decoupled controller/physics configurations')
                control = attrs['control']
                source_metadata = attrs['source_metadata']
                if source_metadata['bfm']['episode']['episode_id'] != identity:
                    raise ValueError('Source episode identity differs from recorded metadata')
                success = attrs.get('success')
                if (success is not None and type(success) is not bool
                        or success is not source_metadata.get('success')):
                    raise ValueError('Invalid or inconsistent recorded success outcome')
                segments = np.flatnonzero(np.r_[True, np.diff(root['segment_id'][:]) != 0])
                segments.setflags(write=False)
                episode = Episode(identity, split, root, '', stats['transitions'], segments)
                fingerprint, content = _fingerprints(episode, aggregate)
                conversion_key = attrs.get('conversion_key')
                for label, value, seen in (
                    ('episode data fingerprint', content, fingerprints),
                    ('source conversion fingerprint', conversion_key, sources),
                ):
                    if value is None:
                        continue
                    if not isinstance(value, str) or not value:
                        raise ValueError(f'Invalid {label}')
                    if value in seen:
                        raise ValueError(f'Duplicate {label} shared with {seen[value]}')
                    seen[value] = f'{identity} ({split})'
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
                raise ValueError(f'Episode {identity!r} ({root.store.path}): {exc}') from exc
            episodes.append(replace(episode, fingerprint=fingerprint))
        self.episodes = tuple(episodes)
        self.control_metadata = control
        self.fingerprint = aggregate.hexdigest()

    def select(self, split='train', *, successful_only=False):
        if split not in SUBSETS:
            raise ValueError(f'Unknown split: {split!r}')
        return tuple(episode for episode in self.episodes
                     if episode.split == split and
                     (not successful_only or split != 'train' or episode.success is True))
