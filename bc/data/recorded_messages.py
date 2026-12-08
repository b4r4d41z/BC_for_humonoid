"""Message helpers for validating recorded Zarr evidence, independent of ROS."""
from bisect import bisect_right
import json

import numpy as np

from bc.contracts.sharpa import JOINTS


ACTION = "/bfm/action"
HELD = ("/robot_arm_joint_command", "/bfm/command/hand_target")
RAW_ARM = "/bfm/source/arm_joint_target_rad"
EPISODE = '/bfm/episode'
RECORDING = '/data_collection/recording'
CLOCK = '/clock'


def arm_values(message):
    names, values = list(message.name), np.asarray(message.position, dtype=np.float64)
    expected = JOINTS["left"] + JOINTS["right"]
    if len(names) != 14 or set(names) != set(expected) or values.shape != (14,) or not np.isfinite(values).all():
        raise ValueError("Arm command requires 14 unique named finite radian targets")
    return values[[names.index(n) for n in expected]]


def header_ns(msg):
    h = getattr(getattr(msg, "header", None), "stamp", None)
    if h is None:
        return -1
    sec, ns = getattr(h, 'sec', None), getattr(h, 'nanosec', None)
    if not isinstance(sec, (int, np.integer)) or not isinstance(ns, (int, np.integer)) or sec < 0 or not 0 <= ns < 1_000_000_000:
        return -1
    return int(sec) * 1_000_000_000 + int(ns)


def lifecycle(records, episode_id, action_times):
    """Fold schema-v1 explicit events and legacy phases in recorder order.

    Final result fields come from episode.json, never from a provisional event.
    A recording Bool can close/gate an interval, but cannot reopen an explicit
    end request. Each actual boundary increments a generation, even between ticks.
    """
    events = [(t, json.loads(m.data)) for t, m in records.get(EPISODE, [])]
    explicit = any(e.get('event_type') == 'recording_started' for _, e in events)
    controls = [(t, 'episode', e) for t, e in events]
    controls += [(t, 'recording', bool(m.data)) for t, m in records.get(RECORDING, [])]
    controls.sort(key=lambda item: item[0])
    active = not events  # Legacy files without lifecycle evidence.
    if explicit:
        active = False
    recording = not records.get(RECORDING)
    generation, cursor, current_id, boundary_id = 0, 0, episode_id, None
    result = []
    for time in action_times:
        while cursor < len(controls) and controls[cursor][0] <= time:
            _, kind, event = controls[cursor]
            cursor += 1
            if kind == 'recording':
                if recording != event:
                    generation += 1
                recording = event
                continue
            identity = (event.get('episode') or {}).get('episode_id')
            if not identity:
                raise ValueError('Episode lifecycle event is missing episode_id')
            event_type = event.get('event_type')
            if event_type is not None:
                if event.get('event_schema_version') != 1 or event_type not in (
                    'recording_started',
                    'recording_ready',
                    'recording_end_requested',
                    'recording_result'
                ):
                    raise ValueError('Unsupported episode lifecycle event schema/type')

                if event_type == 'recording_ready':
                    if identity != episode_id or identity != current_id:
                        raise ValueError('Recording readiness episode mismatch')
                    continue

                generation += 1
                current_id = identity
                active = event_type == 'recording_started'
            elif 'phase' in event:
                next_active = event['phase'] == 'playing'
                next_boundary = event.get('boundary_id', boundary_id)
                if current_id != identity or active != next_active or next_boundary != boundary_id:
                    generation += 1
                current_id, boundary_id = identity, next_boundary
                if not explicit:
                    active = next_active
                elif not next_active:
                    active = False
            else:
                raise ValueError('Episode lifecycle event has no recognized phase/type')
        reason = ('episode_id_mismatch' if current_id != episode_id else
                  'outside_recording_interval' if not active or not recording else None)
        result.append((generation, reason))
    return result


def asof(samples, time):
    i = bisect_right([s[0] for s in samples], time)-1
    return samples[i] if i >= 0 else None
