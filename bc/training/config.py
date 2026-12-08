"""Validated configuration for a supervised BC experiment."""
from dataclasses import dataclass
from math import isfinite

import torch

from bc.data.batches import DATA_MODES
from bc.models import ACTOR_PRESETS, ModelConfig


@dataclass(frozen=True)
class TrainingConfig:
    dataset: str
    cache: str | None = None
    backbone_path: str | None = None
    producer_torch_version: str | None = None
    matmul_precision: str | None = None
    cuda_matmul_tf32: bool | None = None
    cudnn_tf32: bool | None = None
    data_mode: str = 'ram'
    actor_hidden_dims: tuple[int, ...] = ACTOR_PRESETS['medium']
    successful_only: bool = False
    batch_size: int = 128
    updates: int = 150_000
    learning_rate: float = .0001
    grad_clip: float = 10.
    seed: int = 0
    device: str = 'cuda'
    precision: str = 'float32'
    validation_interval: int = 5000
    checkpoint_interval: int = 5000
    log_interval: int = 10
    output_dir: str | None = None
    tensorboard: bool = True
    deterministic: bool = False
    resume: str | None = None

    def __post_init__(self):
        for name in ('dataset', 'cache', 'backbone_path', 'producer_torch_version', 'device', 'output_dir', 'resume'):
            value = getattr(self, name)
            if (name in ('dataset', 'device') or value is not None) and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{name} must be a nonempty string')
        object.__setattr__(self, 'actor_hidden_dims', ModelConfig(self.actor_hidden_dims).actor_hidden_dims)
        for name in ('batch_size', 'updates', 'validation_interval', 'checkpoint_interval', 'log_interval'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('learning_rate', 'grad_clip'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        for name in ('successful_only', 'tensorboard', 'deterministic', 'cuda_matmul_tf32', 'cudnn_tf32'):
            value = getattr(self, name)
            if type(value) is not bool and not (name.endswith('_tf32') and value is None):
                raise ValueError(f'{name} must be boolean')
        if self.data_mode not in DATA_MODES:
            raise ValueError("data_mode must be 'ram' or 'lazy'")
        if self.precision != 'float32':
            raise ValueError("The BC baseline requires precision='float32'")
        if self.matmul_precision not in (None, 'highest', 'high', 'medium'):
            raise ValueError('Unknown producer matmul precision')

    def training_device(self):
        try:
            device = torch.device(self.device)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f'Invalid training device {self.device!r}') from exc
        if device.type == 'cpu':
            return torch.device('cpu')
        if device.type != 'cuda':
            raise ValueError('Training device must be cpu, cuda, or cuda:N')
        if not torch.cuda.is_available():
            raise ValueError(f'{self.device} requested but CUDA is unavailable; select --device cpu explicitly')
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device index {index} is unavailable')
        return torch.device('cuda', index)

    def cache_options(self):
        return {key: getattr(self, key) for key in (
            'backbone_path', 'producer_torch_version', 'matmul_precision',
            'cuda_matmul_tf32', 'cudnn_tf32',
        ) if getattr(self, key) is not None}
