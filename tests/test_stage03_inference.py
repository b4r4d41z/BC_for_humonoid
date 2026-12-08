import copy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bc.contracts.sharpa import HIGH, LOW, ActionNormalizer, SharpaDecoupledContract
from bc.contracts.vision import CAMERAS
from bc.data.vision import preprocess_rgb
from bc.models import ACTOR_PRESETS, BCPolicy, ModelConfig
from bc.runtime import BCRuntime
from bc.training.checkpoint import FORMAT, save_checkpoint
from tools.run_policy_ros import parse_config
from tools.verify_runtime_equivalence import matched_rgb

ROOT = Path(__file__).resolve().parents[1]


def checkpoint(path, identity, dims):
    torch.manual_seed(2026)
    model = BCPolicy(ModelConfig(dims))
    model.encoder.normalizer.mean.copy_(torch.linspace(-1, 1, 116))
    model.encoder.normalizer.std.fill_(2.)
    current = {'model': model.state_dict(), 'updates': 5, 'optimizer': {}, 'sampler': {}, 'rng': {},
               'validation': {'mse': .1}}
    payload = {
        'format': FORMAT, 'current': current, 'best': current,
        'data': {'dataset_contract': 'sharpa_decoupled_v4', 'schema_version': '4.1.0',
                 'observation_profile': 'vision_proprio_v1',
                 'action_contract': SharpaDecoupledContract().to_dict(),
                 'feature_cache_identity': {'feature_identity': identity}},
        'config': {}, 'provenance': {}, 'model_config': {'actor_hidden_dims': dims},
    }
    save_checkpoint(path, payload)
    return model.eval(), payload


def raw_observation():
    return {'proprio': np.linspace(-1, 1, 116, dtype=np.float32),
            **{camera: np.full((2+i, 4, 3), i*50, dtype=np.uint8) for i, camera in enumerate(CAMERAS)}}


class DummyDINO(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('calls', torch.tensor(0))
        self.inputs = None

    def forward(self, pixels):
        assert pixels.shape == (3, 3, 518, 518)
        assert not torch.is_grad_enabled() and not self.training
        self.calls += 1
        self.inputs = pixels
        cls = pixels.mean((1, 2, 3))[:, None].expand(-1, 384)
        return SimpleNamespace(last_hidden_state=cls[:, None])


@pytest.fixture
def fake_backbone(upstream_identity, monkeypatch):
    model = DummyDINO().eval()
    calls = []
    def load(path, **kwargs):
        calls.append(path)
        return model, upstream_identity['vision']
    monkeypatch.setattr('bc.runtime.inference.load_local_backbone', load)
    return model, calls


@pytest.mark.parametrize('name,dims', [
    ('best.pt', ACTOR_PRESETS['small']), ('last.pt', ACTOR_PRESETS['medium']),
    ('step_005000.pt', ACTOR_PRESETS['large']), ('custom.pt', (53, 29, 12)),
])
def test_checkpoint_and_cached_inference_without_data(tmp_path, upstream_identity, fake_backbone, name, dims):
    expected, _ = checkpoint(tmp_path/name, upstream_identity, dims)
    runtime = BCRuntime(tmp_path/name)
    fixture, calls = fake_backbone
    assert len(calls) == 1 and fixture.calls.item() == 0
    assert runtime.policy.config.actor_hidden_dims == dims and not runtime.policy.training
    observed_normalizer_input = []
    hook = runtime.policy.encoder.proprio.register_forward_pre_hook(
        lambda _, args: observed_normalizer_input.append(args[0]))
    obs = {'proprio': torch.ones(1, 116),
           **{f'features/{camera}': torch.full((1, 384), float(i)) for i, camera in enumerate(CAMERAS)}}
    with torch.inference_mode():
        action = expected(obs)[0].numpy()
    predicted = runtime.predict_cached(obs)
    hook.remove()
    np.testing.assert_array_equal(predicted.normalized, action)
    np.testing.assert_array_equal(predicted.physical, ActionNormalizer().physical(action).numpy())
    assert len(observed_normalizer_input) == 1
    torch.testing.assert_close(observed_normalizer_input[0], (obs['proprio'] - expected.encoder.normalizer.mean)/2)
    assert fixture.calls.item() == 0


def test_rgb_pipeline_batches_and_matches_cache_interface(tmp_path, upstream_identity, fake_backbone):
    path = tmp_path/'best.pt'
    checkpoint(path, upstream_identity, (13,))
    runtime = BCRuntime(path, profile=True)
    obs = raw_observation()
    predicted = runtime.predict(obs)
    fixture, calls = fake_backbone
    assert len(calls) == 1 and fixture.calls.item() == 1
    pixels = torch.cat([preprocess_rgb(obs[camera][None], runtime.vision) for camera in CAMERAS])
    torch.testing.assert_close(fixture.inputs, pixels, rtol=0, atol=0)
    cls = pixels.mean((1, 2, 3))[:, None].expand(-1, 384)
    cached = {f'features/{camera}': row[None] for camera, row in zip(CAMERAS, cls)}
    replayed = runtime.predict_cached({'proprio': obs['proprio'], **cached})
    assert set(predicted.timings_ms) == {'preprocessing', 'dinov2', 'bc_policy', 'inference'}
    np.testing.assert_array_equal(predicted.normalized, replayed.normalized)
    np.testing.assert_array_equal(predicted.physical, replayed.physical)


def test_verified_real_backbone_cls_on_synthetic_rgb(tmp_path, upstream_identity):
    path = tmp_path/'best.pt'
    checkpoint(path, upstream_identity, (13,))
    runtime = BCRuntime(path)
    assert not runtime.backbone.training and not any(param.requires_grad for param in runtime.backbone.parameters())
    images = {key: value for key, value in raw_observation().items() if key in CAMERAS}
    actual = runtime.extract_features(images)
    with torch.inference_mode():
        pixels = torch.cat([preprocess_rgb(images[key][None], runtime.vision) for key in CAMERAS])
        expected = runtime.backbone(pixels).last_hidden_state[:, 0]
    for i, key in enumerate(CAMERAS):
        assert actual[f'features/{key}'].shape == (1, 384)
        torch.testing.assert_close(actual[f'features/{key}'], expected[i:i+1], rtol=0, atol=0)


@pytest.mark.parametrize('field,match', [
    ('weights_sha256', 'weights_sha256'), ('preprocessing_torch_version', 'Cache preprocessing requires'),
    ('cameras', 'cameras'),
])
def test_rejects_incompatible_checkpoint_feature_identity(tmp_path, upstream_identity, fake_backbone, field, match):
    path = tmp_path/'bad.pt'
    identity = copy.deepcopy(upstream_identity)
    identity['vision'][field] = 'incompatible'
    checkpoint(path, identity, (13,))
    with pytest.raises(ValueError, match=match):
        BCRuntime(path)


def test_invalid_inputs_actions_and_exact_bridge_rails(tmp_path, upstream_identity, fake_backbone, monkeypatch):
    path = tmp_path/'best.pt'
    checkpoint(path, upstream_identity, (13,))
    runtime = BCRuntime(path)
    obs = raw_observation()
    del obs['head']
    with pytest.raises(ValueError, match='three named'):
        runtime.predict(obs)
    obs = raw_observation()
    obs['proprio'][0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        runtime.predict(obs)
    obs = raw_observation()
    obs['head'] = obs['head'].astype(np.float32)
    with pytest.raises(ValueError, match='uint8 RGB'):
        runtime.predict(obs)
    cached = {'proprio': torch.zeros(1, 116),
              **{f'features/{camera}': torch.zeros(1, 384) for camera in CAMERAS}}
    for invalid in (float('nan'), 1.1):
        monkeypatch.setattr(runtime.policy, 'forward', lambda obs: torch.full((1, 26), invalid))
        with pytest.raises(ValueError, match='finite 26D'):
            runtime.predict_cached(cached)
    rails = torch.tensor(([1., -1.] * 13,))
    monkeypatch.setattr(runtime.policy, 'forward', lambda obs: rails)
    physical = runtime.predict_cached(cached).physical
    np.testing.assert_array_equal(physical, np.where(rails.numpy()[0] == 1, HIGH, LOW))


def test_segment_endpoint_pairing(stores):
    from bc.data import BCDataset
    dataset = BCDataset(stores)
    ep = dataset.episodes[0]
    assert ep.segment_starts.tolist() == [0, 2]
    assert [matched_rgb(ep, n)['head'][0, 0, 0] for n in range(3)] == [0, 1, 3]


def test_cli_shadow_default_and_explicit_closed_loop(tmp_path):
    command = [sys.executable, str(ROOT/'tools/run_policy_ros.py'), '--help']
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert '--mode {shadow,closed-loop}' in result.stdout and '--max-camera-skew-s' in result.stdout
    assert parse_config(['--checkpoint', 'best.pt']).mode == 'shadow'
    cfg = parse_config(['--checkpoint', 'best.pt', '--mode', 'closed-loop', '--policy-hz', '10',
                        '--head-topic', '/synthetic/head', '--max-camera-skew-s', '.1'])
    assert (cfg.mode, cfg.policy_hz, cfg.camera_topics['head'], cfg.max_camera_skew_s) == (
        'closed-loop', 10, '/synthetic/head', .1)
    path = tmp_path/'closed-loop.yaml'
    path.write_text('checkpoint: test.pt\nmode: closed-loop\n')
    with pytest.raises(ValueError, match='explicitly'):
        parse_config(['--config', str(path)])
    with pytest.raises(ValueError, match='distinct'):
        parse_config(['--checkpoint', 'test.pt', '--head-topic', '/clock'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA device unavailable')
def test_cuda_real_inference_on_synthetic_rgb(tmp_path, upstream_identity):
    path = tmp_path/'best.pt'
    checkpoint(path, upstream_identity, (13,))
    runtime = BCRuntime(path, device='cuda:0', profile=True)
    result = runtime.predict(raw_observation())
    assert result.normalized.shape == (26,) and np.isfinite(result.physical).all()
    assert result.timings_ms['dinov2'] > 0
