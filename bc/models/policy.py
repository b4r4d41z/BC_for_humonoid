"""Deterministic action regression over cached visual observations."""
from dataclasses import dataclass

from torch import nn

from .observation import EMBEDDING_DIM, ObservationEncoder

ACTOR_PRESETS = {'small': (256, 256), 'medium': (512, 512, 256), 'large': (1024, 1024)}
ACTION_DIM = 26


@dataclass(frozen=True)
class ModelConfig:
    actor_hidden_dims: tuple[int, ...] = ACTOR_PRESETS['medium']

    def __post_init__(self):
        dims = self.actor_hidden_dims
        if (not isinstance(dims, (list, tuple)) or not dims
                or any(type(width) is not int or width < 1 for width in dims)):
            raise ValueError('actor_hidden_dims must contain positive integer widths')
        object.__setattr__(self, 'actor_hidden_dims', tuple(dims))


class MLPActor(nn.Sequential):
    def __init__(self, config):
        widths = (EMBEDDING_DIM, *config.actor_hidden_dims)
        layers = []
        for current, following in zip(widths, widths[1:]):
            layers.extend((nn.Linear(current, following), nn.LayerNorm(following), nn.GELU()))
        super().__init__(*layers, nn.Linear(widths[-1], ACTION_DIM), nn.Tanh())


class BCPolicy(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.encoder = ObservationEncoder()
        self.actor = MLPActor(config)

    def forward(self, observation):
        """Predict normalized absolute actions from raw proprioception and CLS features."""
        return self.actor(self.encoder(observation))

    def parameter_counts(self):
        return {'total': sum(value.numel() for value in self.parameters()),
                'trainable': sum(value.numel() for value in self.parameters() if value.requires_grad)}
