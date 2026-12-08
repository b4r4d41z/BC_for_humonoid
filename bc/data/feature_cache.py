"""Read existing, content-addressed BFM DINOv2 feature caches."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bc.contracts.vision import CAMERAS
from .splits import manifest_path
from .vision import DEFAULT_BACKBONE, FEATURE_DIM, UPSTREAM_OBSERVATION_SHA256, local_vision_identity

EXTRACTION_ID = 'a9857f428cff64cbee78832736b7a6fecbc57c40e65b48f31a28dbac33e1adc2'


def default_cache(source):
    return manifest_path(source).resolve().parent / 'feature_cache'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def feature_identity(vision, *, matmul_precision=None, cuda_matmul_tf32=None, cudnn_tf32=None):
    return {
        'version': 1, 'vision': vision, 'dtype': 'float32', 'selection': 'last_hidden_state_cls',
        'implementation_sha256': UPSTREAM_OBSERVATION_SHA256,
        'cache_implementation_sha256': EXTRACTION_ID,
        'matmul_precision': matmul_precision or torch.get_float32_matmul_precision(),
        'cuda_matmul_tf32': (torch.backends.cuda.matmul.allow_tf32 if cuda_matmul_tf32 is None
                             else cuda_matmul_tf32),
        'cudnn_tf32': torch.backends.cudnn.allow_tf32 if cudnn_tf32 is None else cudnn_tf32,
    }


def verify_feature_identity(recorded, expected):
    # The upstream builder resolves the vendored local backbone to an absolute
    # path. Match all remaining fields exactly, including loaded tensor bytes
    # and config. Keep the original producer path in the content-addressed key.
    candidate = copy.deepcopy(recorded)
    try:
        vision = candidate['vision']
        producer = vision['backbone_id']
        config = vision['backbone_config']
        if (not isinstance(producer, str)
                or Path(producer).parts[-2:] != ('models', 'dinov2-small')
                or config['_name_or_path'] != producer):
            raise ValueError('Unrecognized producer DINOv2-Small model location')
        local = expected['vision']['backbone_id']
        vision['backbone_id'] = local
        config['_name_or_path'] = expected['vision']['backbone_config']['_name_or_path']
    except (TypeError, KeyError) as exc:
        raise ValueError('Missing or malformed cache vision identity') from exc
    if digest(candidate) != digest(expected):
        differing = [key for key in sorted(set(candidate) | set(expected))
                     if digest(candidate.get(key)) != digest(expected.get(key))]
        if 'vision' in differing:
            differing.extend(f'vision.{key}' for key in sorted(set(vision) | set(expected['vision']))
                             if digest(vision.get(key)) != digest(expected['vision'].get(key)))
        raise ValueError('Incompatible feature cache producer identity: ' + ', '.join(differing))


def _open_entry(directory, spec):
    metadata = json.loads((directory/'entry.json').read_text())
    if not isinstance(metadata, dict) or digest(metadata.get('specification')) != digest(spec):
        raise ValueError(f'Incompatible feature cache entry specification: {directory}')
    path = directory/'features.npy'
    checksum = file_digest(path)
    if checksum != metadata.get('sha256'):
        raise ValueError(f'Corrupt feature cache checksum: {directory}')
    features = np.load(path, mmap_mode='r', allow_pickle=False)
    if list(features.shape) != spec['shape'] or features.dtype != np.float32:
        raise ValueError(f'Invalid feature cache shape or dtype: {directory}')
    if any(not np.isfinite(features[start:start+4096]).all()
           for start in range(0, len(features), 4096)):
        raise ValueError(f'Nonfinite feature cache values: {directory}')
    return features, checksum


class FeatureCache:
    """Validate the published cache and memory-map the original episode arrays."""

    cameras = CAMERAS

    def __init__(self, dataset, directory=None, *, backbone_path=DEFAULT_BACKBONE,
                 producer_torch_version=None, matmul_precision=None,
                 cuda_matmul_tf32=None, cudnn_tf32=None):
        self.dataset = dataset
        self.directory = Path(directory) if directory is not None else default_cache(dataset.manifest_path)
        index = self.directory/'index.json'
        if not index.is_file():
            raise FileNotFoundError(f'Feature cache index missing: {index}')
        metadata = json.loads(index.read_text())
        if not isinstance(metadata, dict):
            raise ValueError(f'Invalid feature cache index: {index}')
        version = metadata.get('version')
        if type(version) is not int or version not in (1, 2):
            raise ValueError(f'Unsupported feature cache index version: {version!r}')
        field, label = (('dataset_fingerprint', dataset.fingerprint) if version == 1 else
                        ('dataset_id', dataset.manifest['dataset_id']))
        if metadata.get(field) != label:
            raise ValueError(f'Incompatible feature cache {field}: {index}')
        published = metadata.get('entries')
        if (not isinstance(published, list) or
                any(not isinstance(key, str) or len(key) != 64 or
                    any(c not in '0123456789abcdef' for c in key) for key in published)
                or len(set(published)) != len(published)):
            raise ValueError(f'Invalid feature cache index entries: {index}')
        if matmul_precision not in (None, 'highest', 'high', 'medium'):
            raise ValueError('Invalid expected producer matmul precision')
        vision = local_vision_identity(backbone_path, producer_torch_version=producer_torch_version)
        expected = feature_identity(vision, matmul_precision=matmul_precision,
                                    cuda_matmul_tf32=cuda_matmul_tf32, cudnn_tf32=cudnn_tf32)
        recorded = metadata.get('feature_identity')
        verify_feature_identity(recorded, expected)
        self.version = version
        self._features = {}
        entries = set(published)
        bound_entries = {}
        for episode in dataset.episodes:
            spec = {
                'source_episode_id': episode.id,
                'source_fingerprint': episode.fingerprint,
                'feature_identity': recorded,
                'shape': [episode.transitions + len(episode.segment_starts), len(CAMERAS), FEATURE_DIM],
            }
            key = digest(spec)
            if key not in entries:
                raise ValueError(f'Feature cache missing exact episode fingerprint/entry for {episode.id!r}')
            features, checksum = _open_entry(self.directory/'episodes'/key, spec)
            self._features[episode.id] = features
            bound_entries[episode.id] = {'key': key, 'sha256': checksum}
        self.identity = {'version': version, 'feature_identity': recorded, 'episodes': bound_entries}

    def current(self, episode, rows):
        # Each preceding segment adds one extra endpoint to the flat array.
        endpoint = rows + np.searchsorted(episode.segment_starts[1:], rows, side='right')
        return self._features[episode.id][endpoint]
