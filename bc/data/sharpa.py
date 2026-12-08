"""Read-only validation of canonical Sharpa episode stores."""
import numpy as np
import zarr

from bc.contracts.sharpa import (
    SCHEMA, VERSION, PROFILE, FIELDS, JOINTS, ActionNormalizer, validate_states,
)
from bc.contracts.vision import CAMERAS
from .policy_time import continuity_reason

SOURCES = ("state", "joints", *CAMERAS)


def validate(root, *, check_image_pixels=True):
    m = dict(root.attrs)
    if m.get("schema_name") != SCHEMA or m.get("schema_version") not in (VERSION, "4.0.0", "4.1.0"):
        raise ValueError("Requires explicit Sharpa schema 3.0.0, 4.0.0 or 4.1.0; legacy data cannot be reinterpreted")
    from bc.contracts.sharpa import contract_for, execution_configuration
    version=m.get('schema_version');v4=version=='4.0.0';decoupled=version=='4.1.0'
    expected = contract_for(version).to_dict()
    if m.get("contract") != expected or m.get("state_order") != list(FIELDS):
        raise ValueError("State/action contract mismatch")
    if m.get("profile") != PROFILE or m.get("sync_clock") != "mcap_log_time_ns":
        raise ValueError("Unsupported observation profile / clock")
    if m.get("source_columns") != list(SOURCES) or m.get("state_units") != {k: u for k, (_, u) in FIELDS.items()}:
        raise ValueError("State units or source-column ordering mismatch")
    names = m.get("joint_names", [])
    if m.get('joint_units') != {'position': 'rad', 'velocity': 'rad/s', 'effort': 'N*m'}:
        raise ValueError('Measured joint units must be rad, rad/s and N*m')
    if len(set(names)) != len(names) or not set(JOINTS["left"] + JOINTS["right"]) <= set(names):
        raise ValueError("Measured joint names must be unique and include both arms")
    if not m.get("source_episode_id") or not m.get("source_metadata") or len(m.get("collection_commit", "")) != 40:
        raise ValueError("Missing source provenance")
    if m['source_metadata'].get('bfm', {}).get('contract_version') != (4 if v4 or decoupled else 3):
        raise ValueError('Source collection version differs from canonical schema; no relabeling')
    t = len(root["action"])
    shapes = {"action": (t, 26), "action_header_ns": (t,), "timestamp": (t,), "next_timestamp": (t,), "record_ns": (t,), "next_record_ns": (t,),
              "terminated": (t,), "truncated": (t,), "segment_id": (t,)}
    simulation = m['source_metadata']['bfm'].get('policy_clock', {}).get('domain') == 'isaac_simulation'
    if simulation:
        shapes['next_action_header_ns'] = (t,)
    if v4:
        execution_configuration(m['execution'])
        if not m.get('execution_checks') or any(c.get('arm_updates_checked',0)<1 or c.get('controller_config_sha256')!=m['execution']['controller_config_sha256'] for c in m['execution_checks']):raise ValueError('Missing verified executor provenance')
        if m['execution'] != m['source_metadata']['bfm']['execution']:raise ValueError('Executor identity mismatch')
        for prefix in ('','next_'):
            for key in ('acceptance_ns','acceptance_record_ns','action_id','producer_session_index'):shapes[prefix+key]=(t,)
        shapes['duration']=(t,)
    history=set();camera_sync=None
    if 'synchronization_policy' in m:
        from .camera_sync import POLICY
        if not decoupled or m['synchronization_policy']!=POLICY:raise ValueError('Unsupported synchronization policy')
    if decoupled:
        from bc.contracts.sharpa import decoupled_control, DECOUPLED
        from .decoupled import validate_history
        if (m.get('control_architecture')!=DECOUPLED or m.get('control')!=decoupled_control(m['source_metadata'])
                or m.get('sampled_control_approximation') is not True or m['source_metadata'].get('robot')!='kuavo_s40_sharpa'):
            raise ValueError('Decoupled schema/control metadata mismatch')
        history=validate_history(root)
        from .source_provenance import validate_provenance
        validate_provenance(root)
        if 'synchronization_policy' in m:
            from .camera_sync import CameraSync
            camera_sync=CameraSync.from_zarr(root)
            for p in ('obs','next_obs'):shapes[p+'/camera_age_sim_ns']=(t,3)
        shapes.update(duration=(t,),intervening_arm_max_delta=(t,14),intervening_hand_max_delta=(t,12),boundary_controller_arm_delta=(t,14),boundary_controller_hand_delta=(t,12))
        for pre in ('','next_'):
            shapes.update({pre+'action_id':(t,),pre+'producer_session_index':(t,),pre+'command_source_record_ns':(t,4)})
    for p in ("obs", "next_obs"):
        shapes.update({f"{p}/state": (t, 56), f"{p}/joint_position": (t, len(names)), f"{p}/joint_velocity": (t, len(names)),
                       f"{p}/source_record_ns": (t, 5), f"{p}/source_header_ns": (t, 5), f"{p}/sync_age_ns": (t, 5)})
        if m.get("has_effort"):
            shapes[f"{p}/joint_effort"] = (t, len(names))
    if t < 1:
        raise ValueError("Empty episode")
    present = set()
    root.visititems(lambda n, v: present.add(n) if isinstance(v, zarr.Array) else None)
    images = {f"{p}/images/{c}" for p in ("obs", "next_obs") for c in CAMERAS}
    if present != set(shapes) | images | history:
        raise ValueError("Missing/unexpected arrays")
    for k, shape in shapes.items():
        a = root[k][:]
        if a.shape != shape or a.dtype.kind not in "fiub" or not np.isfinite(a).all():
            raise ValueError(f"Invalid finite array {k}, expected {shape}")
        dtype = np.bool_ if k in ("terminated", "truncated") else np.int64 if k.endswith(("_ns", "segment_id")) else np.float64
        if (v4 or decoupled) and k.endswith("action_id"):dtype=np.uint64
        if (v4 or decoupled) and k.endswith("producer_session_index"):dtype=np.int64
        if a.dtype != dtype:
            raise ValueError(f"Wrong dtype for {k}: expected {dtype}")
    ActionNormalizer().normalize(root["action"][:])
    for p in ("obs", "next_obs"):
        validate_states(root[f"{p}/state"][:])
        tick = root["record_ns" if p == "obs" else "next_record_ns"][:]
        age = tick[:, None] - root[f"{p}/source_record_ns"][:]
        limits = np.asarray(m["max_age_ns"])
        checked=age[:,:2] if camera_sync is not None else age
        if limits.shape != (5,) or (limits <= 0).any() or (age < 0).any() or (checked > limits[:checked.shape[1]]).any() or not np.array_equal(age, root[f"{p}/sync_age_ns"][:]):
            raise ValueError("Future/stale source sample or incorrect sync age")
        if camera_sync is not None:
            stamps=root['action_header_ns' if p=='obs' else 'next_action_header_ns'][:]
            for i,(record,stamp) in enumerate(zip(tick,stamps)):
                sim_age,reason=camera_sync.ages(record,stamp,root[p+'/source_record_ns'][i,2:],root[p+'/source_header_ns'][i,2:])
                if reason or not np.array_equal(sim_age,root[p+'/camera_age_sim_ns'][i]):
                    raise ValueError('Invalid camera simulation freshness: '+str(reason or 'incorrect age'))
        for c in CAMERAS:
            arr = root[f"{p}/images/{c}"]
            if arr.dtype != np.uint8 or len(arr.shape) != 4 or arr.shape[0] != t or arr.shape[-1] != 3 or min(arr.shape[1:3]) < 1:
                raise ValueError("Cameras must be RGB uint8 [T,H,W,3]")
            if list(arr.shape[1:]) != m["image_shapes"][c]:
                raise ValueError("Camera shape/metadata mismatch")
    if m.get("stored_image_encoding") != "rgb8":
        raise ValueError("Canonical image encoding must be rgb8")
    r, nr = root["record_ns"][:], root["next_record_ns"][:]
    if (np.diff(r) <= 0).any() or (nr <= r).any():
        raise ValueError('Duplicate/backward action record timestamps')
    if simulation:
        timing = m.get('policy_timing', {})
        period = 1e9/15 if v4 or decoupled else m['source_metadata']['bfm']['policy_clock']['period_ns']
        if (timing.get('domain') != 'action_header_simulation_ns' or timing.get('period_ns') != period
                or type(timing.get('tolerance_ns')) is not int or not 0 <= timing['tolerance_ns'] < period / 2):
            raise ValueError('Invalid stored simulation policy timing')
        p, np_ = root['action_header_ns'][:], root['next_action_header_ns'][:]
        if any(continuity_reason(a, b, timing) for a, b in zip(p, np_)):
            raise ValueError('Invalid simulation policy adjacency')
        if v4:
            from .policy_time import policy_timing
            if timing!=policy_timing(m['source_metadata']['bfm']):raise ValueError('v4 timing metadata mismatch')
            for prefix in ('','next_'):
                ids=root[prefix+'action_id'][:];session=root[prefix+'producer_session_index'][:]
                if (ids==0).any() or (session<0).any() or (session>=len(m['producer_sessions'])).any():raise ValueError('Invalid accepted action identity')
                if (root[prefix+'acceptance_ns'][:]<root[prefix+'action_header_ns'][:]).any():raise ValueError('Acceptance precedes generation')
                obs='obs' if not prefix else 'next_obs'
                if (root[f'{obs}/source_record_ns'][:]>root[prefix+'acceptance_record_ns'][:][:,None]).any():raise ValueError('Future acceptance observation')
            if (root['producer_session_index'][:]!=root['next_producer_session_index'][:]).any() or (root['next_action_id'][:]<=root['action_id'][:]).any():raise ValueError('Invalid v4 transition identity')
            p,np_=root['acceptance_ns'][:],root['next_acceptance_ns'][:]
            if any(continuity_reason(a,b,timing) for a,b in zip(p,np_)):raise ValueError('Invalid acceptance adjacency')
            if not np.allclose(root['duration'][:],(np_-p)/1e9,atol=1e-12,rtol=0):raise ValueError('Invalid v4 duration')
        if decoupled:
            from .policy_time import policy_timing
            if timing!=policy_timing(m['source_metadata']['bfm']):raise ValueError('Decoupled clock metadata mismatch')
            if not np.allclose(root['duration'][:],(np_-p)/1e9,atol=1e-12,rtol=0):raise ValueError('Decoupled duration mismatch')
            for pre in ('','next_'):
                ids=root[pre+'action_id'][:];session=root[pre+'producer_session_index'][:]
                if (ids==0).any() or (session<0).any() or (session>=len(m['producer_sessions'])).any():raise ValueError('Invalid sampled identity')
                if (root[pre+'command_source_record_ns'][:]>root[pre+'record_ns'][:][:,None]).any():raise ValueError('Future command used as sampled action')
            if (root['producer_session_index'][:]!=root['next_producer_session_index'][:]).any() or (root['next_action_id'][:]<=root['action_id'][:]).any():raise ValueError('Invalid sampled transition identity')
            for key in ('intervening_arm_max_delta','intervening_hand_max_delta'):
                if (root[key][:]<0).any():raise ValueError('Negative control change diagnostic')
        origin = m['policy_origin_ns']
    else:
        p, np_, origin = r, nr, m['record_origin_ns']
        if ((nr-r) < 50_000_000).any() or ((nr-r) > 150_000_000).any():
            raise ValueError('Invalid legacy wall policy adjacency')
    if not np.allclose(root['timestamp'][:], (p-origin)/1e9, atol=1e-9, rtol=0) or not np.allclose(root['next_timestamp'][:], (np_-origin)/1e9, atol=1e-9, rtol=0):
        raise ValueError('Relative times differ from policy timestamps')
    term, trunc, seg = root["terminated"][:], root["truncated"][:], root["segment_id"][:]
    # No task terminal event is available in this source version.
    ends = np.r_[seg[1:] != seg[:-1], True]
    if term.any() or not np.array_equal(trunc, ends) or seg[0] != 0 or (np.diff(seg) < 0).any() or (np.diff(seg) > 1).any():
        raise ValueError("Recording/gap boundaries must be truncations, never task-success terminals")
    continuous = ~ends[:-1]
    if not np.array_equal(nr[:-1][continuous], r[1:][continuous]):
        raise ValueError("Transition jumped across a missing tick")
    if simulation and not np.array_equal(np_[:-1][continuous], p[1:][continuous]):
        raise ValueError('Simulation policy timestamps are discontinuous')
    if (nr[:-1][~continuous] >= r[1:][~continuous]).any():
        raise ValueError("Segments overlap")
    if decoupled:
        for key in ('action_id','producer_session_index','command_source_record_ns'):
            if not np.array_equal(root['next_'+key][:-1][continuous],root[key][1:][continuous]):raise ValueError('Sampled identity/provenance continuity failed')
    if v4:
        for key in ('action_id','producer_session_index','acceptance_ns','acceptance_record_ns'):
            if not np.array_equal(root['next_'+key][:-1][continuous],root[key][1:][continuous]):raise ValueError('v4 execution identity continuity failed')
    keys = ["state", "joint_position", "joint_velocity", "source_record_ns", "source_header_ns", "sync_age_ns"]
    if camera_sync is not None:keys.append('camera_age_sim_ns')
    if m.get("has_effort"):
        keys.append("joint_effort")
    for key in keys:
        a, b = root[f"next_obs/{key}"][:-1][continuous], root[f"obs/{key}"][1:][continuous]
        same = np.array_equal(a, b) if a.dtype.kind in 'iu' else np.allclose(a, b, atol=1e-7, rtol=0)
        if not same:
            raise ValueError(f"next_obs continuity failed: {key}")
    if check_image_pixels:
        for c in CAMERAS:
            for i in np.flatnonzero(continuous):
                if not np.array_equal(root[f"next_obs/images/{c}"][i], root[f"obs/images/{c}"][i+1]):
                    raise ValueError(f"Image continuity failed: {c}")
    return {"transitions": t, "segments": int(ends.sum()), "state_dim": 56, "action_dim": 26}
