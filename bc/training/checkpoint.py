"""Atomic, portable BC checkpoints and optimizer/sampler resumption."""
from copy import deepcopy
from math import isfinite
import os
from pathlib import Path
import pickle
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from bc.models import BCPolicy, ModelConfig

FORMAT = 'bc_mlp_v1'
_RESUME_FIELDS = ('actor_hidden_dims', 'successful_only', 'batch_size', 'learning_rate',
                  'grad_clip', 'seed', 'device', 'precision', 'deterministic')


def save_checkpoint(path, payload):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}-', suffix='.tmp',
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path):
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError, ValueError) as exc:
        raise ValueError(f'Cannot read BC checkpoint {path}: {exc}') from exc
    try:
        if payload['format'] != FORMAT:
            raise ValueError('unsupported checkpoint format')
        ModelConfig(**payload['model_config'])
        for key in ('config', 'data', 'provenance'):
            if not isinstance(payload[key], dict):
                raise ValueError(f'invalid {key} metadata')
        current, best = payload['current'], payload['best']
        for state in (current,) if best is None else (current, best):
            if type(state['updates']) is not int or state['updates'] < 1:
                raise ValueError('invalid completed update count')
            for key in ('model', 'optimizer', 'sampler', 'rng'):
                if not isinstance(state[key], dict):
                    raise ValueError(f'invalid {key} state')
        if best is not None and (best['updates'] > current['updates'] or
                                 not isfinite(best['validation']['mse']) or best['validation']['mse'] < 0):
            raise ValueError('invalid best validation record')
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'Invalid BC checkpoint {path}: {exc}') from exc
    return payload


def restore_policy(payload, device='cpu'):
    """Reconstruct the model and its fitted state normalizer from a checkpoint."""
    policy = BCPolicy(ModelConfig(**payload['model_config'])).to(device=device, dtype=torch.float32)
    policy.load_state_dict(payload['current']['model'], strict=True)
    normalizer = policy.encoder.normalizer
    if (not torch.isfinite(normalizer.mean).all() or not torch.isfinite(normalizer.std).all()
            or (normalizer.std < 1e-3).any()):
        raise ValueError('Checkpoint has invalid training normalization statistics')
    return policy


def validate_resume(payload, config, data_identity):
    for key, expected in data_identity.items():
        if payload['data'].get(key) != expected:
            raise ValueError(f'Checkpoint is incompatible with the current {key}')
    if payload['model_config'] != {'actor_hidden_dims': config.actor_hidden_dims}:
        raise ValueError('Checkpoint model architecture differs from the requested model')
    for key in _RESUME_FIELDS:
        if payload['config'].get(key) != getattr(config, key):
            raise ValueError(f'Cannot change {key} when resuming')
    if config.updates <= payload['current']['updates']:
        raise ValueError('Resume updates must exceed the number of completed optimizer updates')


def _cpu_copy(value):
    """Clone a snapshot so later optimizer steps cannot mutate saved best state."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_copy(item) for item in value)
    return value


def capture_step(model, optimizer, sampler, device, updates, validation):
    kind, keys, position, cached, gaussian = np.random.get_state()
    return _cpu_copy({
        'updates': updates, 'validation': validation, 'model': model.state_dict(),
        'optimizer': optimizer.state_dict(), 'sampler': sampler.state_dict(),
        'rng': {'python': random.getstate(), 'numpy': (kind, keys.tolist(), position, cached, gaussian),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None},
    })


def restore_step(state, optimizer, sampler, device):
    # Adam handles placement. Clone its tensors because CPU Adam can reuse
    # storage that also belongs to the historical best checkpoint.
    optimizer.load_state_dict(deepcopy(state['optimizer']))
    sampler.load_state_dict(state['sampler'])
    rng = state['rng']
    random.setstate(rng['python'])
    kind, keys, position, cached, gaussian = rng['numpy']
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, cached, gaussian))
    torch.set_rng_state(rng['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(rng['cuda'], device)
