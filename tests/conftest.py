"""Minimal schema 4.1.0 Zarr and v1/v2 cache fixtures, without MCAP or ROS."""
import hashlib
import json
import shutil

import numpy as np
import pytest
import torch
import zarr

from bc.contracts.sharpa import (
    DECOUPLED, FIELDS, GROUPS, HIGH, JOINTS, LOW, MODEL_SHA256, SCHEMA, SLICES,
    SharpaDecoupledContract,
)
from bc.contracts.vision import CAMERAS, PROPRIO_JOINTS
from bc.data.vision import local_vision_identity


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


def episode(path, identity, number, success):
    root = zarr.open_group(str(path), mode='w')
    begin = np.array([0, 1, 3])
    end = begin + 1
    origin = 1_000_000_000 + number * 1_000_000_000
    stamps = np.arange(5, dtype=np.int64) * 10**9 // 15
    record = origin + stamps
    joints = list(reversed(PROPRIO_JOINTS))
    physical = np.tile((np.asarray(LOW) + HIGH) / 2, (5, 1))
    physical[:, 7] = number * 5 + np.arange(5)
    action_names = JOINTS['left'] + JOINTS['right']
    arm_indices = np.r_[0:7, 13:20]
    source = {
        'robot': 'kuavo_s40_sharpa', 'success': success,
        'clock_domains': {
            'camera_image.header.stamp': 'Isaac ROS2CameraHelper simulation time (default useSystemTime=false)',
            '/bfm/action.header.stamp': 'selected /clock sample; decision generation',
        },
        'bfm': {
            'episode': {'episode_id': identity},
            'contract_version': 4, 'control_architecture': DECOUPLED,
            'action_role': 'sampled_operator_target_not_execution_acknowledgement',
            'action_dim': 26, 'action_group_order': list(GROUPS), 'policy_hz': 15, 'policy_dt': 1/15,
            'control': {'execution_acknowledgements': False, 'sampling_independent_of_control': True,
                        'hand_hz': 50, 'hand_clock': 'steady_wall_time', 'physics_hz': 60},
            'arm_target_processing': {'clamping_enabled': True, 'unit': 'rad',
                                      'transformation': 'per_joint_saturation',
                                      'bounds_source_sha256': MODEL_SHA256,
                                      'joint_limits': {name: [LOW[i], HIGH[i]]
                                                       for name, i in zip(action_names, arm_indices)}},
            'policy_clock': {'domain': 'isaac_simulation', 'topic': '/clock',
                             'period_ns_numerator': 10**9, 'period_ns_denominator': 15},
        },
    }
    control = {'control_architecture': DECOUPLED, 'policy_hz': 15, 'physics_hz': 60, 'hand_hz': 50,
               'hand_clock': 'steady_wall_time', 'execution_acknowledgements': False,
               'action_semantics': 'sampled_bounded_operator_target_with_full_rate_history'}
    root.attrs.update(
        schema_name=SCHEMA, schema_version='4.1.0', profile='task56',
        contract=SharpaDecoupledContract().to_dict(), state_order=list(FIELDS),
        state_units={k: unit for k, (_, unit) in FIELDS.items()}, joint_names=joints,
        joint_units={'position': 'rad', 'velocity': 'rad/s', 'effort': 'N*m'},
        source_episode_id=identity, source_metadata=source, collection_commit='a'*40,
        success=success, sync_clock='mcap_log_time_ns', source_columns=['state', 'joints', *CAMERAS],
        control_architecture=DECOUPLED, control=control, sampled_control_approximation=True,
        max_age_ns=[10] * 5, stored_image_encoding='rgb8', image_shapes={c: [2, 3, 3] for c in CAMERAS},
        policy_timing={'domain': 'action_header_simulation_ns', 'period_ns': 1e9/15,
                       'tolerance_ns': 16_666_669, 'tolerance_source': 'recorded_physics_hz_plus_ns_rounding',
                       'physics_hz': 60},
        synchronization_policy={
            'name': 'decoupled_camera_sim_time_v1', 'selection_clock': 'mcap_log_time_ns',
            'camera_freshness_clock': 'action_header_simulation_ns', 'max_camera_age_ns': 100_000_000,
            'non_camera_freshness_clock': 'mcap_log_time_ns', 'epoch_evidence': 'recorded_clock_and_lifecycle_v1',
        },
        policy_origin_ns=0, record_origin_ns=origin, producer_sessions=['test-session'],
    )
    context = record[:, None] - np.array([5, 4, 3, 2])
    arrays = dict(action=physical[begin], duration=(stamps[end]-stamps[begin])/1e9,
                  terminated=np.zeros(3, dtype=bool), truncated=np.array([False, True, True]),
                  segment_id=np.array([0, 0, 1], dtype=np.int64))
    for kind, dim in (('arm', 14), ('hand', 12)):
        arrays[f'intervening_{kind}_max_delta'] = np.zeros((3, dim))
        arrays[f'boundary_controller_{kind}_delta'] = np.zeros((3, dim))
    states = np.zeros((5, 56))
    states[:, SLICES['goal_half_extents']] = .1
    states[:, SLICES['goal_orientation']] = [0, 0, 0, 1]
    q = number * 10 + np.arange(5)[:, None] + np.arange(len(joints)) / 100
    for prefix, view, rows in (('', 'obs', begin), ('next_', 'next_obs', end)):
        arrays.update({prefix+'record_ns': record[rows], prefix+'action_header_ns': stamps[rows],
                       prefix+'timestamp': stamps[rows]/1e9, prefix+'action_id': (rows+1).astype(np.uint64),
                       prefix+'producer_session_index': np.zeros(3, dtype=np.int64),
                       prefix+'command_source_record_ns': context[rows]})
        arrays.update({f'{view}/state': states[rows], f'{view}/joint_position': q[rows],
                       f'{view}/joint_velocity': -q[rows],
                       f'{view}/source_record_ns': np.repeat(record[rows, None]-1, 5, axis=1),
                       f'{view}/source_header_ns': np.repeat(stamps[rows, None], 5, axis=1),
                       f'{view}/sync_age_ns': np.ones((3, 5), dtype=np.int64),
                       f'{view}/camera_age_sim_ns': np.zeros((3, 3), dtype=np.int64)})
        for camera in CAMERAS:
            arrays[f'{view}/images/{camera}'] = np.broadcast_to(rows[:, None, None, None], (3, 2, 3, 3)).astype('uint8')
    topics = {
        'raw_arm': '/robot/command/arm_joint_target', 'raw_hand': '/robot/command/hand_target',
        'mapped_arm': '/bfm/source/arm_joint_target_rad', 'arm': '/robot_arm_joint_command',
        'hand': '/bfm/command/hand_target', 'left_fingers': '/left_hand_joint_command',
        'right_fingers': '/right_hand_joint_command', 'clock': '/clock', 'success': '/bfm/success',
        'episode': '/bfm/episode', 'recording': '/data_collection/recording', 'action': '/bfm/action',
    }
    arm, hand, actions, clocks, associations = [], [], [], [], []
    for i, stamp in enumerate(stamps):
        clock = {'sec': int(stamp // 10**9), 'nanosec': int(stamp % 10**9)}
        header = {'stamp': clock, 'frame_id': 'world'}
        arm.append({'header': header, 'name': list(action_names), 'position': physical[i, arm_indices].tolist()})
        hand.append({'header': header, 'left_hand_position': physical[i, 7:13].tolist(),
                     'right_hand_position': physical[i, 20:26].tolist()})
        action = {'header': header, 'producer_session_id': 'test-session', 'action_id': i+1,
                  **{f'{side}_arm_joint_names': list(ns) for side, ns in JOINTS.items()},
                  **{f'{group}_target': physical[i, sl].tolist() for group, sl in GROUPS.items()}}
        actions.append(action)
        clocks.append({'clock': clock})
        evidence = {}
        for kind, col in (('arm', 0), ('hand', 2)):
            # Arm values are constant, so the preceding input can be equivalent.
            candidates = [i]
            if kind == 'arm' and i:
                candidates.insert(0, i-1)
            evidence[kind] = dict(confidence='unique_recorded_chain' if len(candidates) == 1 else 'equivalent_values_only',
                                  candidates=[dict(source_record_ns=int(context[j, col]),
                                                   controller_record_ns=int(context[j, col+1]),
                                                   header=[0, int(stamps[j]), 'world']) for j in candidates])
        associations.append(dict(index=i, producer_session_id='test-session', action_id=i+1,
                                 record_ns=int(record[i]), action_header_ns=int(stamp),
                                 mode='historical_bounded_value_chain_v1', boundary_record_ns=-1,
                                 evidence=evidence))
    messages = {'raw_arm': (record-6, arm), 'mapped_arm': (context[:, 0], arm), 'arm': (context[:, 1], arm),
                'raw_hand': (context[:, 2], hand), 'hand': (context[:, 3], hand),
                'clock': (record-8, clocks), 'action': (record, actions),
                'left_fingers': (record-2, arm), 'right_fingers': (record-2, arm)}
    history = {}
    for name, topic in topics.items():
        times, records = messages.get(name, (np.empty(0, dtype=np.int64), []))
        blobs = [json.dumps(message, sort_keys=True, separators=(',', ':')).encode() for message in records]
        data = b''.join(blobs)
        history[name] = dict(topic=topic, count=len(records), encoding='canonical_JSON_decoded_ROS_fields_v1',
                             sha256=hashlib.sha256(data).hexdigest())
        fields = {'record_ns': times, 'offsets': np.r_[0, np.cumsum([len(b) for b in blobs])].astype(np.int64),
                  'payload': np.frombuffer(data, dtype=np.uint8),
                  'header_ns': stamps.copy() if records and name != 'clock' else np.full(len(records), -1, dtype=np.int64)}
        for key, rows in (('interval_start', begin), ('interval_stop', end)):
            fields[key] = np.searchsorted(times, record[rows], side='right').astype(np.int64)
        arrays.update({f'control_history/{name}/{key}': value for key, value in fields.items()})
    root.attrs.update(control_history=history, action_provenance=associations)
    for key, value in arrays.items():
        # Match the producer's numeric history chunks. Two-byte payload chunks
        # create thousands of files per tiny episode without testing another contract.
        chunk_rows = 1024 if key.startswith('control_history/') else 2
        root.create_dataset(key, data=value, chunks=(max(1, min(chunk_rows, len(value))), *value.shape[1:]))
    return root


@pytest.fixture(scope='session')
def store_template(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('canonical-stores')
    specs = [('good', 'train', True), ('bad', 'train', False), ('unknown', 'train', None),
             ('val', 'validation', False), ('heldout', 'test', True)]
    manifest = []
    splits = {split: [] for split in ('train', 'validation', 'test')}
    for number, (name, split, success) in enumerate(specs, 1):
        path = tmp_path/f'{name}.zarr'
        episode(path, name, number, success)
        # Deliberately different from the authoritative split sidecar.
        manifest.append({'path': path.name, 'split': 'train'})
        splits[split].append(name)
    write_json(tmp_path/'manifest.json', dict(dataset_id='test-stage01', schema_version='4.1.0', episodes=manifest))
    write_json(tmp_path/'split.json', dict(manifest='manifest.json', total_episodes=len(specs),
                                          counts={split: len(ids) for split, ids in splits.items()}, splits=splits))
    return tmp_path


@pytest.fixture
def stores(tmp_path, store_template):
    return shutil.copytree(store_template, tmp_path/'dataset')


def legacy_payload(root):
    """Independent transcription of the upstream vision-fingerprint byte stream."""
    yield json.dumps(dict(root.attrs), sort_keys=True).encode()
    for key in sorted(k for k in root.store if k.startswith(
            tuple(f'{prefix}/images/{camera}/' for prefix in ('obs', 'next_obs') for camera in CAMERAS))):
        yield key.encode()
        yield root.store[key]
    for key in sorted(k for k in root.store if k.startswith('control_history/')):
        yield key.encode()
        yield root.store[key]
    keys = ['obs/state', 'next_obs/state', 'action', 'terminated', 'truncated', 'timestamp', 'next_timestamp', 'segment_id']
    keys.extend(k for k in root.array_keys() if k not in keys)
    for key in keys:
        yield key.encode()
        yield root[key][:].tobytes()
    names = list(root.attrs['joint_names'])
    ordering = [names.index(name) for name in PROPRIO_JOINTS]
    for prefix in ('obs', 'next_obs'):
        yield f'{prefix}/proprio'.encode()
        yield np.c_[root[f'{prefix}/joint_position'][:][:, ordering],
                    root[f'{prefix}/joint_velocity'][:][:, ordering]].astype(np.float32).tobytes()


@pytest.fixture(scope='session')
def upstream_identity():
    vision = local_vision_identity()
    vision['backbone_id'] = '/producer/workspace/BFM_for_humonoid/models/dinov2-small'
    vision['backbone_config']['_name_or_path'] = vision['backbone_id']
    return {
        'version': 1, 'vision': vision, 'dtype': 'float32', 'selection': 'last_hidden_state_cls',
        'implementation_sha256': 'e827692ac6c28fa455460ee3a072e75d41e48c08831a28d595dc19474a3e1f1b',
        'cache_implementation_sha256': 'a9857f428cff64cbee78832736b7a6fecbc57c40e65b48f31a28dbac33e1adc2',
        'matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
    }


@pytest.fixture(scope='session')
def cache_template(tmp_path_factory, store_template, upstream_identity):
    stores = shutil.copytree(store_template, tmp_path_factory.mktemp('canonical-cache')/'dataset')
    manifest = json.loads((stores/'manifest.json').read_text())
    directory = stores/'feature_cache'
    directory.mkdir()
    entries = []
    aggregate = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for number, entry in enumerate(manifest['episodes'], 1):
        root = zarr.open_group(str(stores/entry['path']), mode='r')
        stream = b''.join(legacy_payload(root))
        aggregate.update(stream)
        spec = dict(source_episode_id=root.attrs['source_episode_id'],
                    source_fingerprint=hashlib.sha256(stream).hexdigest(),
                    feature_identity=upstream_identity, shape=[5, 3, 384])
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        folder = directory/'episodes'/key
        folder.mkdir(parents=True)
        # Distinct row, camera and episode markers make misalignment observable.
        features = np.broadcast_to(number * 100 + np.arange(5)[:, None, None] * 10
                                   + np.arange(3)[None, :, None], (5, 3, 384)).astype(np.float32)
        file = folder/'features.npy'
        np.save(file, features)
        write_json(folder/'entry.json', dict(specification=spec, sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        entries.append(key)
    write_json(directory/'index.json', dict(version=2, dataset_id=manifest['dataset_id'],
                                          feature_identity=upstream_identity, entries=entries))
    return stores, aggregate.hexdigest()


@pytest.fixture
def cached(tmp_path, cache_template):
    template, fingerprint = cache_template
    return shutil.copytree(template, tmp_path/'dataset'), fingerprint
