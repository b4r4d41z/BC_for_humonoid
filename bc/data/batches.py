"""Transition-uniform supervised sampling and RNG-independent split iteration."""
import copy
from operator import index

import numpy as np
import torch

from bc.contracts.sharpa import ActionNormalizer
from bc.contracts.vision import CAMERAS, PROPRIO_DIM
from .vision import FEATURE_DIM


DATA_MODES = ('ram', 'lazy')
_BATCH_WIDTHS = {**{f'features/{camera}': FEATURE_DIM for camera in CAMERAS},
                 'proprio': PROPRIO_DIM, 'action': 26}
_PRELOAD_ROWS = 4096


class BCBatchSampler:
    def __init__(self, dataset, cache, *, split='train', successful_only=False, seed=0,
                 data_mode='lazy'):
        if data_mode not in DATA_MODES:
            raise ValueError(f"Unknown data_mode {data_mode!r}; expected 'ram' or 'lazy'")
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
        self.data_mode = data_mode
        self._ram = self._preload() if data_mode == 'ram' else None

    def _preload(self):
        try:
            data = {key: torch.empty((len(self), width), dtype=torch.float32, device='cpu')
                    for key, width in _BATCH_WIDTHS.items()}
            for first in range(0, len(self), _PRELOAD_ROWS):
                last = min(first + _PRELOAD_ROWS, len(self))
                for key, values in self._lazy_batch(np.arange(first, last)).items():
                    data[key][first:last].copy_(values)
        except (MemoryError, OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f'RAM preload of {self.split!r} failed: {exc}. '
                               'Choose lazy mode explicitly if RAM is insufficient.') from exc
        return data

    @property
    def ram_bytes(self):
        if self._ram is None:
            return 0
        return sum(value.numel() * value.element_size() for value in self._ram.values())

    def __len__(self):
        return int(self._offsets[-1])

    def batch(self, indices):
        """Read an ordered batch by split-relative transition index."""
        rows = np.asarray(indices)
        if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu'
                or (rows < 0).any() or (rows >= len(self)).any()):
            raise ValueError('Expected a nonempty vector of valid split-relative transition indices')
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        if self._ram is None:
            return self._lazy_batch(rows)
        index = torch.from_numpy(rows)
        return {key: values.index_select(0, index) for key, values in self._ram.items()}

    def _lazy_batch(self, rows):
        sources = np.searchsorted(self._offsets[1:], rows, side='right')
        features = np.empty((len(rows), len(CAMERAS), FEATURE_DIM), dtype=np.float32)
        proprio = np.empty((len(rows), PROPRIO_DIM), dtype=np.float32)
        action = np.empty((len(rows), 26), dtype=np.float64)
        for source in np.unique(sources):
            positions = np.flatnonzero(sources == source)
            local, inverse = np.unique(rows[positions] - self._offsets[source],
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
