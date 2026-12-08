import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zarr

from bc.contracts.sharpa import GROUPS, HIGH, LOW
from bc.contracts.vision import CAMERAS, PROPRIO_JOINTS
from bc.data import ActionNormalizer, BCBatchSampler, BCDataset, FeatureCache, StateNormalizer, fit_state_normalizer
from bc.data.vision import IMAGE_SIZE, MEAN, STD, preprocess_rgb
from conftest import write_json


ROOT = Path(__file__).resolve().parents[1]


def test_imports_block_bfm():
    source = """
import importlib.abc
import pkgutil
import sys
import bc

class RejectBFM(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'bfm':
            raise AssertionError('Active BC imported BFM: ' + name)

sys.meta_path.insert(0, RejectBFM())
for item in pkgutil.walk_packages(bc.__path__, 'bc.'):
    __import__(item.name)
"""
    subprocess.run([sys.executable, '-c', source], cwd=ROOT, check=True)


def test_dataset_and_splits(cached):
    path, expected = cached
    dataset = BCDataset(path)
    assert dataset.fingerprint == expected
    assert dataset.dataset_contract == 'sharpa_decoupled_v4'
    assert dataset.schema_version == '4.1.0'
    assert dataset.observation_profile == 'vision_proprio_v1'
    assert [ep.id for ep in dataset.select()] == ['good', 'bad', 'unknown']
    assert [ep.id for ep in dataset.select(successful_only=True)] == ['good']
    for split, identity in (('validation', 'val'), ('test', 'heldout')):
        assert dataset.select(split) == dataset.select(split, successful_only=True)
        assert dataset.select(split)[0].id == identity
    for ep in dataset.episodes:
        assert ep.root.read_only
        assert ep.transitions == 3
        assert ep.segment_starts.tolist() == [0, 2]
        assert ep.metadata['source_episode_id'] == ep.id


def test_manifest_split_fallback(stores):
    (stores/'split.json').unlink()
    ds = BCDataset(stores)
    assert len(ds.select('train')) == 5 and not ds.select('validation')


@pytest.mark.parametrize('fault', ['manifest_schema', 'episode_contract', 'split_overlap',
                                   'duplicate_id', 'duplicate_fingerprint', 'history',
                                   'bad_action', 'nan', 'provenance', 'camera_sync'])
def test_invalid_dataset(stores, fault):
    manifest_path = stores/'manifest.json'
    root = zarr.open_group(str(stores/'good.zarr'), mode='r+')
    split = stores/'split.json'
    if fault == 'manifest_schema':
        manifest = json.loads(manifest_path.read_text())
        manifest['schema_version'] = '4.0.0'
        write_json(manifest_path, manifest)
    elif fault == 'episode_contract':
        contract = root.attrs['contract']
        contract['groups'].reverse()
        root.attrs['contract'] = contract
    elif fault == 'split_overlap':
        data = json.loads(split.read_text())
        data['splits']['validation'] = ['good']
        write_json(split, data)
    elif fault in ('duplicate_id', 'duplicate_fingerprint'):
        shutil.rmtree(stores/'val.zarr')
        shutil.copytree(stores/'good.zarr', stores/'val.zarr')
        if fault == 'duplicate_fingerprint':
            dupe = zarr.open_group(str(stores/'val.zarr'), mode='r+')
            dupe.attrs['source_episode_id'] = 'val'
            metadata = dupe.attrs['source_metadata']
            metadata['bfm']['episode']['episode_id'] = 'val'
            dupe.attrs['source_metadata'] = metadata
    elif fault == 'history':
        root['control_history/action/payload'][0] = 0
    elif fault == 'bad_action':
        del root.attrs['action_provenance']  # Historical 4.1 store still checks frozen bounds.
        root['action'][0, 7] = 101
    elif fault == 'nan':
        root['obs/joint_position'][0, 0] = np.nan
    elif fault == 'provenance':
        root['action'][0, 7] = 50
    else:
        root['obs/camera_age_sim_ns'][0, 0] = 1
    with pytest.raises(ValueError, match={
        'manifest_schema': 'requires schema', 'episode_contract': 'contract mismatch',
        'split_overlap': 'assignments', 'duplicate_id': 'Duplicate', 'duplicate_fingerprint': 'Duplicate.*fingerprint',
        'history': 'Corrupt control history', 'bad_action': 'outside frozen', 'nan': 'Invalid finite',
        'provenance': 'differs from provenance', 'camera_sync': 'camera simulation freshness',
    }[fault]):
        BCDataset(stores)


def test_cache_v1(cached):
    path, fingerprint = cached
    index = path/'feature_cache/index.json'
    content = json.loads(index.read_text())
    del content['dataset_id']
    write_json(index, dict(content, version=1, dataset_fingerprint=fingerprint))
    assert FeatureCache(BCDataset(path)).version == 1
    write_json(index, dict(content, version=1, dataset_fingerprint='0'*64))
    with pytest.raises(ValueError, match='dataset_fingerprint'):
        FeatureCache(BCDataset(path))


@pytest.mark.parametrize('fault', ['camera', 'weights', 'preprocessing', 'implementation', 'precision',
                                   'missing', 'dataset_edit', 'entry_spec', 'checksum', 'shape', 'dtype', 'nonfinite'])
def test_invalid_cache(cached, fault):
    path, _ = cached
    index = path/'feature_cache/index.json'
    content = json.loads(index.read_text())
    identity = content['feature_identity']
    vision = identity['vision']
    entry = index.parent/'episodes'/content['entries'][0]
    metadata = entry/'entry.json'
    features = entry/'features.npy'
    match = 'producer identity'
    if fault == 'camera':
        vision['cameras'].reverse()
    elif fault == 'weights':
        vision['weights_sha256'] = '0'*64
    elif fault == 'preprocessing':
        vision['preprocessing'] = 'another_algorithm'
    elif fault == 'implementation':
        identity['implementation_sha256'] = '0'*64
    elif fault == 'precision':
        identity['matmul_precision'] = ('medium' if identity['matmul_precision'] != 'medium' else 'highest')
    elif fault == 'missing':
        content['entries'].pop(0)
        match = 'missing exact episode'
    elif fault == 'dataset_edit':
        root = zarr.open_group(str(path/'good.zarr'), mode='r+')
        root['obs/images/head'][0, 0, 0, 0] = 255
        match = 'missing exact episode'
    else:
        data = json.loads(metadata.read_text())
        tensor = np.load(features)
        match = 'shape or dtype'
        if fault == 'entry_spec':
            data['specification']['source_episode_id'] = 'wrong'
            match = 'entry specification'
        elif fault == 'checksum':
            np.save(features, tensor + 1)
            match = 'checksum'
        else:
            if fault == 'shape':
                tensor = tensor[:-1]
            elif fault == 'dtype':
                tensor = tensor.astype(np.float64)
            elif fault == 'nonfinite':
                tensor[0, 0, 0] = np.nan
                match = 'Nonfinite'
            np.save(features, tensor)
            data['sha256'] = hashlib.sha256(features.read_bytes()).hexdigest()
        write_json(metadata, data)
    write_json(index, content)
    with pytest.raises(ValueError, match=match):
        FeatureCache(BCDataset(path))


def test_batch_alignment_and_no_unused_reads(cached, monkeypatch):
    path, _ = cached
    dataset = BCDataset(path)
    cache = FeatureCache(dataset)
    original = zarr.Group.__getitem__

    def restricted(group, key):
        assert key in ('obs/joint_position', 'obs/joint_velocity', 'action'), key
        return original(group, key)

    monkeypatch.setattr(zarr.Group, '__getitem__', restricted)
    sampler = BCBatchSampler(dataset, cache, successful_only=False)
    indices = [5, 0, 1, 0, 2]
    batch = sampler.batch(indices)
    assert list(batch) == [f'features/{cam}' for cam in CAMERAS] + ['proprio', 'action']
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in batch.values())
    for camera, channel in zip(CAMERAS, range(3)):
        tensor = batch[f'features/{camera}']
        assert tensor.shape == (5, 384)
        assert tensor[:, 0].tolist() == [230+channel, 100+channel, 110+channel, 100+channel, 130+channel]
    assert batch['proprio'].shape == (5, 116)
    offset = (len(PROPRIO_JOINTS)-1) / 100
    torch.testing.assert_close(batch['proprio'][:, 0],
                               torch.tensor([23, 10, 11, 10, 13]) + offset)
    assert batch['action'].shape == (5, 26)
    assert (batch['action'].abs() <= 1).all()
    torch.testing.assert_close(ActionNormalizer().physical(batch['action'])[:, 7],
                               torch.tensor([13, 5, 6, 5, 8], dtype=torch.float64), rtol=0, atol=2e-6)
    for indices in ([-1], [len(sampler)], [1.5], [[]], []):
        with pytest.raises(ValueError, match='indices'):
            sampler.batch(indices)


def test_rng_restoration_and_validation_order(cached):
    dataset = BCDataset(cached[0])
    cache = FeatureCache(dataset)
    s1 = BCBatchSampler(dataset, cache, seed=42, successful_only=True)
    s2 = BCBatchSampler(dataset, cache, seed=42, successful_only=True)
    assert len(s1) == 3
    ordered = s2.batch(np.random.default_rng(42).integers(3, size=12))
    independently_sampled = s2.sample(12)
    for name, tensor in s1.sample(12).items():
        assert torch.equal(tensor, ordered[name])
        assert torch.equal(tensor, independently_sampled[name])
    state = json.loads(json.dumps(s1.state_dict()))
    expected = s1.sample(256)
    assert set(expected['features/head'][:, 0].tolist()) == {100, 110, 130}
    s2.load_state_dict(state)
    assert all(torch.equal(expected[name], tensor) for name, tensor in s2.sample(256).items())
    val = BCBatchSampler(dataset, cache, split='validation', seed=999, successful_only=True)
    before = val.state_dict()
    batches = list(val.iter_batches(2))
    assert torch.cat([b['features/head'][:, 0] for b in batches]).tolist() == [400, 410, 430]
    assert val.state_dict() == before
    with pytest.raises(ValueError, match='deterministic'):
        val.sample(2)


@pytest.mark.parametrize('successful_only', [False, True])
def test_state_normalization_uses_selected_training_episodes(stores, successful_only):
    ds = BCDataset(stores)
    states = np.concatenate([ep.proprio(slice(None), prefix) for ep in ds.select('train', successful_only=successful_only)
                             for prefix in ('obs', 'next_obs')])
    expected = StateNormalizer(116)
    expected.fit(states)
    fitted = fit_state_normalizer(ds, successful_only=successful_only)
    assert torch.equal(fitted.mean, expected.mean)
    torch.testing.assert_close(fitted.std, expected.std)
    restored = StateNormalizer(116)
    restored.load_state_dict(fitted.state_dict())
    values = torch.from_numpy(states)
    torch.testing.assert_close(restored.inverse(restored(values)), values)
    if successful_only:
        assert fitted.mean[0].item() == pytest.approx(12.403333, abs=1e-5)


def test_action_contract_and_round_trip():
    assert list(GROUPS.items()) == [('left_arm', slice(0, 7)), ('left_hand', slice(7, 13)),
                                   ('right_arm', slice(13, 20)), ('right_hand', slice(20, 26))]
    a = ActionNormalizer()
    physical = torch.tensor([LOW, HIGH, ((np.asarray(LOW)+HIGH)/2).tolist()], dtype=torch.float64)
    scaled = a.normalize(physical)
    assert scaled[:, 0].tolist() == [-1, 1, 0]
    torch.testing.assert_close(a.physical(scaled), physical)
    with pytest.raises(ValueError):
        a.normalize(torch.full((1, 26), float('nan')))
    with pytest.raises(ValueError):
        a.physical(torch.full((1, 26), 1.1))


def test_letterbox_preprocessing():
    config = SimpleNamespace(image_size=IMAGE_SIZE, mean=MEAN, std=STD)
    rgb = np.broadcast_to(np.array([255, 0, 128], dtype=np.uint8), (1, 2, 4, 3)).copy()
    result = preprocess_rgb(rgb, config)
    assert result.shape == (1, 3, 518, 518)
    torch.testing.assert_close(result[0, :, 259, 259],
                               (torch.tensor([1, 0, 128/255]) - torch.tensor(MEAN))/torch.tensor(STD))
    assert not result[0, :, 0, :].any()
    with pytest.raises(ValueError, match='RGB'):
        preprocess_rgb(rgb.astype(np.float32), config)


def test_cli(cached, tmp_path):
    args = [sys.executable, str(ROOT/'tools/inspect_dataset.py'), '--dataset', str(cached[0]),
            '--split', 'validation', '--successful-only', '--batch-size', '2']
    completed = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, check=True)
    info = json.loads(completed.stdout)
    assert info['totals']['episodes'] == 5
    assert info['feature_cache']['status'] == 'validated'
    assert info['normalization_training_statistics']['episodes'] == 1
    assert info['sample_batch']['proprio'] == {'shape': [2, 116], 'dtype': 'torch.float32'}
    failed = subprocess.run(args + ['--cache', str(tmp_path/'missing')],
                            cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode == 1
    assert 'Feature cache index missing' in failed.stderr
    assert not failed.stdout
