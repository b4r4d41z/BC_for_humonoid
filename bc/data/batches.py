"""Transition-uniform supervised sampling and RNG-independent split iteration."""
import copy
from operator import index

import numpy as np
import torch

from bc.contracts.sharpa import ActionNormalizer
from bc.contracts.vision import CAMERAS, PROPRIO_DIM
from .vision import FEATURE_DIM


class BCBatchSampler:
    def __init__(self, dataset, cache, *, split='train', successful_only=False, seed=0):
        if cache.dataset is not dataset:
            raise ValueError('Cache must have been validated against this dataset')
        self.episodes = dataset.select(split, successful_only=successful_only)
        if not self.episodes:
            raise ValueError(f'No episodes in the selected {split} split')
        self.cache = cache
        self.split = split
        self._offsets = np.cumsum([0] + [episode.transitions for episode in self.episodes])
        self._rng = np.random.default_rng(seed)
        self._actions = ActionNormalizer()

    def __len__(self):
        return int(self._offsets[-1])

    def batch(self, indices):
        """Read an ordered batch by split-relative transition index."""
        rows = np.asarray(indices)
        if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu'
                or (rows < 0).any() or (rows >= len(self)).any()):
            raise ValueError('Expected a nonempty vector of valid split-relative transition indices')
        sources = np.searchsorted(self._offsets[1:], rows, side='right')
        features = np.empty((len(rows), len(CAMERAS), FEATURE_DIM), dtype=np.float32)
        proprio = np.empty((len(rows), PROPRIO_DIM), dtype=np.float32)
        action = np.empty((len(rows), 26), dtype=np.float64)
        for source in np.unique(sources):
            positions = np.flatnonzero(sources == source)
            local, inverse = np.unique(rows[positions].astype(np.int64) - self._offsets[source],
                                       return_inverse=True)
            episode = self.episodes[source]
            features[positions] = self.cache.current(episode, local)[inverse]
            proprio[positions] = episode.proprio(local)[inverse]
            action[positions] = episode.root['action'].oindex[local, :][inverse]
        if not np.isfinite(features).all() or not np.isfinite(proprio).all():
            raise ValueError('Cached camera features and raw proprioception must be finite')
        batch = {f'features/{camera}': torch.from_numpy(features[:, i].copy())
                 for i, camera in enumerate(CAMERAS)}
        batch['proprio'] = torch.from_numpy(proprio)
        batch['action'] = self._actions.normalize(action)
        return batch

    def sample(self, batch_size):
        """Uniformly sample training transitions with replacement."""
        if self.split != 'train':
            raise ValueError('Use batch() or iter_batches() for deterministic validation/test access')
        return self.batch(self._rng.integers(len(self), size=_batch_size(batch_size)))

    def iter_batches(self, batch_size):
        size = _batch_size(batch_size)
        for first in range(0, len(self), size):
            yield self.batch(np.arange(first, min(first + size, len(self))))

    def state_dict(self):
        return copy.deepcopy(self._rng.bit_generator.state)

    def load_state_dict(self, state):
        self._rng.bit_generator.state = copy.deepcopy(state)


def _batch_size(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Batch size must be a positive integer')
    try:
        size = index(value)
    except TypeError as exc:
        raise ValueError('Batch size must be a positive integer') from exc
    if size < 1:
        raise ValueError('Batch size must be a positive integer')
    return size
