from dataclasses import replace
import json
import random
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from bc.data import BCDataset, fit_state_normalizer
from bc.models import BCPolicy, ModelConfig
from bc.training import TrainingConfig, read_checkpoint, restore_policy, run_training
from bc.training.checkpoint import capture_step, restore_step, save_checkpoint, validate_resume
from bc.training.trainer import train_step, validate
from test_stage02_data_model import observation

ROOT = Path(__file__).resolve().parents[1]


def test_mse_update_updates_only_trainable_modules_and_clips():
    model = BCPolicy(ModelConfig((24,)))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    batch = dict(observation(), action=torch.full((4, 26), .25))
    with torch.no_grad():
        prediction = model({k: v for k, v in batch.items() if k != 'action'})
        expected = (prediction - batch['action']).square().mean()
    before = [p.detach().clone() for p in model.parameters()]
    targets = batch['action'].clone()
    assert [p for group in optimizer.param_groups for p in group['params']] == list(model.parameters())
    stats = train_step(model, optimizer, batch, .01)
    torch.testing.assert_close(stats[0], expected)
    assert stats[2] > .01
    gradients = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert gradients.isfinite().all() and .0099 < gradients.norm() <= .010001
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert torch.equal(targets, batch['action'])


def test_nonfinite_step_fails_without_an_adam_update():
    model = BCPolicy(ModelConfig((12,)))
    optimizer = torch.optim.Adam(model.parameters())
    batch = dict(observation(), action=torch.full((4, 26), float('nan')))
    original = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(FloatingPointError, match='Non-finite'):
        train_step(model, optimizer, batch, 10)
    assert not optimizer.state
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), original, strict=True))


def test_validation_weights_rows_and_restores_training_state():
    class ConstantPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(0.))

        def forward(self, obs):
            assert not self.training and not torch.is_grad_enabled()
            return self.offset.expand(len(obs['proprio']), 26)

    model = ConstantPolicy()
    two_batches = [dict(proprio=torch.zeros(n, 116), action=torch.full((n, 26), target))
                   for n, target in ((2, 0.), (1, 1.))]
    sampler = SimpleNamespace(iter_batches=lambda size: iter(two_batches))
    scores = validate(model, sampler, 2, 'cpu')
    assert model.training and model.offset.item() == 0 and model.offset.grad is None
    assert len(scores) == 7
    assert all(value == pytest.approx(1/3) for value in scores.values())


def test_deterministic_overfit():
    torch.manual_seed(11)
    obs = observation(8)
    target = torch.linspace(-.45, .45, 26) + .1 * torch.tanh(obs['proprio'][:, :26])
    model = BCPolicy(ModelConfig((48, 32)))
    optimizer = torch.optim.Adam(model.parameters(), lr=.004)
    batch = dict(obs, action=target)
    with torch.no_grad():
        initial = (model(obs) - target).square().mean().item()
    for _ in range(100):
        train_step(model, optimizer, batch, 10.)
    with torch.no_grad():
        final = (model(obs) - target).square().mean().item()
    print(f'Overfit fixture MSE {initial:.8f} -> {final:.8f}')
    assert final < initial * .06


def config_for(cache_template, output, **changes):
    return replace(TrainingConfig(
        dataset=str(cache_template[0]), device='cpu', batch_size=3, updates=4, learning_rate=.002,
        successful_only=True, actor_hidden_dims=(32,), checkpoint_interval=2, validation_interval=2,
        log_interval=1, output_dir=str(output), deterministic=True,
    ), **changes)


def test_cpu_smoke_checkpoint_and_resume(cache_template, tmp_path, monkeypatch):
    from transformers import Dinov2Model

    def forbidden(*args, **kwargs):
        raise AssertionError('DINOv2 forward executed during cached training')

    monkeypatch.setattr(Dinov2Model, 'forward', forbidden)
    short = run_training(config_for(cache_template, tmp_path/'short'))
    uninterrupted = run_training(config_for(cache_template, tmp_path/'uninterrupted',
                                            updates=8, tensorboard=False))
    standalone = tmp_path/'standalone.pt'
    shutil.copyfile(short/'checkpoints/last.pt', standalone)
    # The checkpoint alone contains the historical best, even when copied away
    # from other run artifacts. Lazy access must resume the same RAM sequence.
    resumed = run_training(config_for(cache_template, tmp_path/'resumed',
                                      updates=8, resume=str(standalone), data_mode='lazy'))
    assert (short/'checkpoints/step_000002.pt').is_file()
    first = read_checkpoint(standalone)
    left = read_checkpoint(uninterrupted/'checkpoints/last.pt')
    right = read_checkpoint(resumed/'checkpoints/last.pt')
    best = read_checkpoint(resumed/'checkpoints/best.pt')
    assert first['current']['updates'] == 4
    assert left['current']['updates'] == right['current']['updates'] == 8
    assert right['best']['validation']['mse'] == left['best']['validation']['mse']
    assert right['best']['validation']['mse'] <= first['best']['validation']['mse']
    assert best['current']['updates'] == right['best']['updates']
    assert right['current']['sampler'] == left['current']['sampler']
    for key in ('python', 'numpy'):
        assert right['current']['rng'][key] == left['current']['rng'][key]
    assert torch.equal(right['current']['rng']['torch'], left['current']['rng']['torch'])
    for key, value in left['current']['model'].items():
        assert torch.equal(value, right['current']['model'][key]), key
    for key, state in left['current']['optimizer']['state'].items():
        for name, value in state.items():
            assert torch.equal(value, right['current']['optimizer']['state'][key][name]), key
    assert left['current']['optimizer']['param_groups'] == right['current']['optimizer']['param_groups']

    policy = restore_policy(right).eval()
    reference = restore_policy(left).eval()
    assert policy.config.actor_hidden_dims == (32,)
    assert torch.equal(policy(observation()), reference(observation()))
    assert torch.equal(policy.encoder.normalizer.mean, first['current']['model']['encoder.normalizer.mean'])
    dataset = BCDataset(cache_template[0])
    assert torch.equal(policy.encoder.normalizer.std, fit_state_normalizer(dataset, successful_only=True).std)
    metadata = json.loads((resumed/'metadata.json').read_text())
    summary = json.loads((resumed/'training_summary.json').read_text())
    assert metadata['training_episode_ids'] == ['good'] and metadata['training_transitions'] == 3
    assert summary['initial_updates'] == 4 and summary['completed_updates'] == 8
    assert 'feature_cache_identity' in metadata and 'action_contract' in metadata
    first_events = EventAccumulator(str(short/'tensorboard')).Reload()
    rest_events = EventAccumulator(str(resumed/'tensorboard')).Reload()
    tags = {'train/loss', 'train/mse', 'train/mae', 'train/grad_norm', 'train/learning_rate',
            'validation/loss', 'validation/mse', 'validation/mae',
            'performance/updates_per_second', 'performance/samples_per_second',
            'performance/data_loading_ms', 'performance/step_time_ms'}
    assert tags <= set(rest_events.Tags()['scalars'])
    assert [record.step for record in first_events.Scalars('train/mse')] == [1, 2, 3, 4]
    assert [record.step for record in rest_events.Scalars('train/mse')] == [5, 6, 7, 8]
    assert [record.step for record in rest_events.Scalars('validation/mse')] == [6, 8]

    cli = subprocess.run([sys.executable, str(ROOT/'tools/train.py'), '--inspect-checkpoint',
                          str(resumed/'checkpoints/last.pt')], check=True, capture_output=True, text=True)
    assert json.loads(cli.stdout)['completed_updates'] == 8


def test_checkpoint_rejects_metadata_and_atomic_failure(tmp_path, monkeypatch):
    path = tmp_path/'format.pt'
    save_checkpoint(path, {'format': 'unrecognized'})
    original = path.read_bytes()
    with pytest.raises(ValueError, match='unsupported checkpoint format'):
        read_checkpoint(path)

    def partial_write(payload, stream):
        stream.write(b'partial serialization')
        raise OSError('injected write failure')

    monkeypatch.setattr(torch, 'save', partial_write)
    with pytest.raises(OSError, match='injected'):
        save_checkpoint(path, {})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('identity', ['dataset_fingerprint', 'feature_cache_identity', 'action_contract', 'splits'])
def test_resume_rejects_changed_data_identity(identity):
    data = {identity: 'validated-identity'}
    with pytest.raises(ValueError, match=identity):
        validate_resume({'data': {identity: 'other-identity'}}, TrainingConfig(dataset='data'), data)


def test_resumption_restores_global_rng_streams():
    random.seed(39)
    np.random.seed(40)
    torch.manual_seed(41)
    model = BCPolicy(ModelConfig((12,)))
    optimizer = torch.optim.Adam(model.parameters())
    sampler = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda state: None)
    device = torch.device('cpu')
    snapshot = capture_step(model, optimizer, sampler, device, 1, None)
    expected = (random.random(), np.random.random(), torch.rand(()).item())
    random.seed(80)
    np.random.seed(81)
    torch.manual_seed(82)
    restore_step(snapshot, optimizer, sampler, device)
    assert (random.random(), np.random.random(), torch.rand(()).item()) == expected


def test_bad_configuration_and_unavailable_device():
    for kwargs in ({'batch_size': 0}, {'updates': -1}, {'precision': 'float16'},
                   {'actor_hidden_dims': [0]}, {'learning_rate': float('nan')}, {'data_mode': 'auto'}):
        with pytest.raises(ValueError):
            TrainingConfig(dataset='unused', **kwargs)
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match='CUDA is unavailable'):
            TrainingConfig(dataset='unused').training_device()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA device unavailable')
def test_cuda_smoke(cache_template, tmp_path):
    output = run_training(config_for(cache_template, tmp_path/'cuda', updates=2, device='cuda:0',
                                     deterministic=False, tensorboard=False))
    payload = read_checkpoint(output/'checkpoints/last.pt')
    assert payload['current']['updates'] == 2
    assert payload['current']['rng']['cuda'] is not None
    assert payload['provenance']['device'] == 'cuda:0'
