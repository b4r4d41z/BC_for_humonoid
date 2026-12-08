import torch
from torch import nn


class StateNormalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    @torch.no_grad()
    def fit(self, training_states):
        x = torch.as_tensor(training_states, dtype=torch.float64, device=self.mean.device)
        if x.ndim != 2 or len(x) < 2 or x.shape[-1] != len(self.mean) or not torch.isfinite(x).all():
            raise ValueError("Normalizer needs finite training states [N>=2,D]")
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0, correction=0).clamp_min(1e-3))

    def forward(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


def fit_state_normalizer(dataset, *, successful_only=False):
    """Fit the upstream population moments over selected train obs and next_obs."""
    from bc.contracts.vision import PROPRIO_DIM

    normalizer = StateNormalizer(PROPRIO_DIM)
    count = 0
    mean = torch.zeros(PROPRIO_DIM, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for episode in dataset.select('train', successful_only=successful_only):
        for prefix in ('obs', 'next_obs'):
            for start in range(0, episode.transitions, 4096):
                values = torch.as_tensor(episode.proprio(slice(start, start + 4096), prefix),
                                         dtype=torch.float64)
                variance, block_mean = torch.var_mean(values, dim=0, correction=0)
                block_count = len(values)
                total = count + block_count
                delta = block_mean - mean
                m2 += variance * block_count + delta.square() * (count * block_count / total)
                mean += delta * (block_count / total)
                count = total
    if count < 2 or not torch.isfinite(mean).all() or not torch.isfinite(m2).all():
        raise ValueError('Normalizer needs finite states from at least one selected training transition')
    normalizer.mean.copy_(mean)
    normalizer.std.copy_((m2 / count).sqrt().clamp_min(1e-3))
    return normalizer
