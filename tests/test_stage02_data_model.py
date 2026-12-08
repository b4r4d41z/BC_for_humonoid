import numpy as np
import pytest
import torch
import zarr

from bc.contracts.vision import CAMERAS
from bc.data import BCBatchSampler, BCDataset, FeatureCache
from bc.models import ACTOR_PRESETS, BCPolicy, ModelConfig
from bc.models.observation import OBSERVATION_WIDTHS


@pytest.fixture(scope='module')
def data(cache_template):
    dataset = BCDataset(cache_template[0])
    return dataset, FeatureCache(dataset)


def assert_batches_equal(first, second):
    assert list(first) == list(second)
    for key in first:
        assert first[key].dtype == second[key].dtype == torch.float32
        assert torch.equal(first[key], second[key]), key


@pytest.mark.parametrize('successful_only', [False, True])
def test_ram_lazy_equivalence(data, successful_only):
    dataset, cache = data
    lazy, ram = (BCBatchSampler(dataset, cache, successful_only=successful_only, seed=17, data_mode=mode)
                 for mode in ('lazy', 'ram'))
    assert [ep.id for ep in ram.episodes] == (['good'] if successful_only else ['good', 'bad', 'unknown'])
    assert ram.ram_bytes == len(ram) * 1294 * 4 and lazy.ram_bytes == 0
    rows = np.array([len(ram)-1, 0, 1, 2, 0], dtype=np.uint64)
    assert_batches_equal(ram.batch(rows), lazy.batch(rows))
    assert ram.batch([1, 2])['features/head'][:, 0].tolist() == [110, 130]
    for size in (9, 4, 21):
        assert_batches_equal(ram.sample(size), lazy.sample(size))
    saved = ram.state_dict()
    expected = ram.sample(13)
    for sampler in (ram, lazy):
        sampler.load_state_dict(saved)
        assert_batches_equal(sampler.sample(13), expected)


@pytest.mark.parametrize('split,episode', [('validation', 'val'), ('test', 'heldout')])
def test_ram_preserves_held_out_order_and_tail(data, split, episode):
    dataset, cache = data
    ram = BCBatchSampler(dataset, cache, split=split, successful_only=True, data_mode='ram')
    lazy = BCBatchSampler(dataset, cache, split=split)
    assert [ep.id for ep in ram.episodes] == [episode]
    saved = ram.state_dict()
    actual = list(ram.iter_batches(2))
    assert [len(batch['action']) for batch in actual] == [2, 1]
    for actual_batch, expected in zip(actual, lazy.iter_batches(2), strict=True):
        assert_batches_equal(actual_batch, expected)
    assert ram.state_dict() == saved


def test_ram_mode_has_no_post_preload_reads(data, monkeypatch):
    dataset, cache = data
    ram = BCBatchSampler(dataset, cache, data_mode='ram')

    def forbidden(*args, **kwargs):
        raise AssertionError('Read from external storage after RAM preload')

    monkeypatch.setattr(FeatureCache, 'current', forbidden)
    monkeypatch.setattr(zarr.Group, '__getitem__', forbidden)
    batch = ram.sample(8)
    pristine = ram.batch([0])['proprio'].clone()
    ram.batch([0])['proprio'].zero_()
    assert torch.equal(pristine, ram.batch([0])['proprio'])
    assert all(value.device.type == 'cpu' for value in batch.values())


def test_ram_rejects_invalid_mode_and_preload_failure(data, monkeypatch):
    dataset, cache = data
    with pytest.raises(ValueError, match='data_mode'):
        BCBatchSampler(dataset, cache, data_mode='invalid')

    def allocation_failed(*args, **kwargs):
        raise RuntimeError('mock allocator failure')

    monkeypatch.setattr(torch, 'empty', allocation_failed)
    with pytest.raises(RuntimeError, match='RAM preload.*mock allocator failure.*lazy mode'):
        BCBatchSampler(dataset, cache, data_mode='ram')


def observation(batch_size=4):
    generator = torch.Generator().manual_seed(505)
    return {key: torch.randn(batch_size, width, generator=generator)
            for key, width in OBSERVATION_WIDTHS.items()}


@pytest.mark.parametrize('preset,parameters', [
    ('small', 357082), ('medium', 752602), ('large', 1561306),
])
def test_policy_presets_forward_and_trainable_parameter_counts(preset, parameters):
    model = BCPolicy(ModelConfig(ACTOR_PRESETS[preset]))
    obs = observation()
    assert model.encoder(obs).shape == (4, 256)
    prediction = model(obs)
    assert prediction.shape == (4, 26)
    assert prediction.abs().le(1).all()
    assert model.parameter_counts() == {'total': parameters, 'trainable': parameters}
    if preset == 'medium':
        assert ACTOR_PRESETS[preset] == BCPolicy().config.actor_hidden_dims
    linear = [layer for layer in model.actor if isinstance(layer, torch.nn.Linear)]
    assert [layer.out_features for layer in linear] == [*ACTOR_PRESETS[preset], 26]


def test_independent_camera_parameters_and_all_trainable_gradients():
    model = BCPolicy(ModelConfig((37, 15)))
    camera_projections = model.encoder.camera_projections
    assert tuple(camera_projections) == CAMERAS
    weights = [camera_projections[camera][0].weight for camera in CAMERAS]
    assert all(value.shape == (64, 384) for value in weights)
    assert len({value.data_ptr() for value in weights}) == len(CAMERAS)
    model(observation()).square().mean().backward()
    assert not list(model.encoder.normalizer.parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.any(), name


@pytest.mark.parametrize('fault', ['missing', 'extra', 'width', 'batch', 'dtype'])
def test_policy_rejects_incompatible_observation(fault):
    obs = observation()
    if fault == 'missing':
        del obs['features/right_wrist']
    elif fault == 'extra':
        obs['action'] = torch.zeros(4, 26)
    elif fault == 'width':
        obs['proprio'] = torch.zeros(4, 115)
    elif fault == 'batch':
        obs['features/head'] = torch.zeros(3, 384)
    else:
        obs['features/head'] = obs['features/head'].double()
    with pytest.raises(ValueError, match='observation keys|proprio|features/'):
        BCPolicy()(obs)


def test_policy_applies_state_normalization_once():
    model = BCPolicy(ModelConfig((16,)))
    model.encoder.normalizer.mean.fill_(3)
    model.encoder.normalizer.std.fill_(2)
    encoder_inputs = []
    model.encoder.proprio.register_forward_pre_hook(lambda _, args: encoder_inputs.append(args[0]))
    obs = observation()
    model(obs)
    assert len(encoder_inputs) == 1
    assert torch.equal(encoder_inputs[0], (obs['proprio'] - 3) / 2)
