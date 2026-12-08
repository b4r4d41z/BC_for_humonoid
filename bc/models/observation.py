"""Trainable encoding of the frozen camera features and measured robot state."""
from torch import cat, float32, nn, Tensor

from bc.contracts.vision import CAMERAS, PROPRIO_DIM
from bc.data.normalization import StateNormalizer
from bc.data.vision import FEATURE_DIM

EMBEDDING_DIM = 256
OBSERVATION_WIDTHS = {**{f'features/{camera}': FEATURE_DIM for camera in CAMERAS},
                      'proprio': PROPRIO_DIM}


def _encoder(in_dim, hidden_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                         nn.Tanh(), nn.Linear(hidden_dim, out_dim))


class ObservationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_projections = nn.ModuleDict({
            camera: nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.Tanh()) for camera in CAMERAS
        })
        self.normalizer = StateNormalizer(PROPRIO_DIM)
        self.proprio = _encoder(PROPRIO_DIM, 64, 64)
        self.fusion = _encoder(256, 256, EMBEDDING_DIM)

    def forward(self, observation):
        if observation.keys() != OBSERVATION_WIDTHS.keys():
            missing = sorted(OBSERVATION_WIDTHS.keys() - observation.keys())
            extra = sorted(observation.keys() - OBSERVATION_WIDTHS.keys())
            raise ValueError(f'Invalid observation keys: missing={missing}, unexpected={extra}')
        batch_size = None
        for key, width in OBSERVATION_WIDTHS.items():
            value = observation[key]
            if (not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != width
                    or value.shape[0] == 0 or value.dtype != float32
                    or (batch_size is not None and value.shape[0] != batch_size)):
                raise ValueError(f'{key} must be a float32 tensor shaped [B, {width}] with a shared nonzero B')
            batch_size = value.shape[0]
        streams = [self.camera_projections[camera](observation[f'features/{camera}'])
                   for camera in CAMERAS]
        streams.append(self.proprio(self.normalizer(observation['proprio'])))
        return self.fusion(cat(streams, dim=-1))
