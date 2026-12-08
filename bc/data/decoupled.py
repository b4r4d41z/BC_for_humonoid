"""Lossless decoded command history and causal sampled-target evidence (schema 4.1)."""
import json
import hashlib
import numpy as np
from .recorded_messages import ACTION, RAW_ARM, HELD, CLOCK, EPISODE, RECORDING

HISTORY = dict(raw_arm='/robot/command/arm_joint_target',raw_hand='/robot/command/hand_target',
               mapped_arm=RAW_ARM,arm=HELD[0],hand=HELD[1],left_fingers='/left_hand_joint_command',
               right_fingers='/right_hand_joint_command',clock=CLOCK,success='/bfm/success',
               episode=EPISODE,recording=RECORDING,action=ACTION,
               input_provenance='/bfm/source/input_provenance')
REQUIRED = ('raw_arm','raw_hand','mapped_arm','arm','hand','left_fingers','right_fingers','clock','action')


def hand_values(msg):
    a=np.asarray([*msg.left_hand_position,*msg.right_hand_position],dtype=float)
    if a.shape!=(12,) or not np.isfinite(a).all() or (a<0).any() or (a>100).any():raise ValueError('Invalid logical hand input')
    return a


def validate_history(root):
    """Return history array names after checking offsets, interval indices and hash."""
    expected=set();starts,ends=root['record_ns'][:],root['next_record_ns'][:]
    for key,topic in HISTORY.items():
        if key=='input_provenance' and key not in root.attrs['control_history']:continue
        m=root.attrs['control_history'][key]
        if m['topic']!=topic or m['encoding']!='canonical_JSON_decoded_ROS_fields_v1':raise ValueError('Unknown history encoding/topic')
        g=root['control_history/'+key];times=g['record_ns'][:];headers=g['header_ns'][:];offsets=g['offsets'][:];payload=g['payload'][:]
        if (times.dtype!=np.int64 or times.ndim!=1 or (np.diff(times)<0).any() or len(times)!=m['count']
                or headers.dtype!=np.int64 or headers.shape!=times.shape or offsets.dtype!=np.int64
                or offsets.shape!=(len(times)+1,) or offsets[0]!=0 or (np.diff(offsets)<=0).any()
                or offsets[-1]!=len(payload) or payload.dtype!=np.uint8 or payload.ndim!=1
                or hashlib.sha256(payload.tobytes()).hexdigest()!=m['sha256']):raise ValueError('Corrupt control history')
        if key in REQUIRED and not len(times):raise ValueError('Missing required control history')
        for begin,end in zip(offsets[:-1],offsets[1:]):
            try:
                msg=json.loads(payload[begin:end].tobytes(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
                if not isinstance(msg,dict):raise ValueError('Expected ROS message fields')
            except (ValueError,UnicodeError) as exc:raise ValueError('Corrupt history JSON') from exc
        for name,bounds in [('interval_start',starts),('interval_stop',ends)]:
            a=g[name][:]
            if a.dtype!=np.int64 or not np.array_equal(a,np.searchsorted(times,bounds,side='right')):raise ValueError('Incorrect history interval index')
        expected.update(f'control_history/{key}/{n}' for n in ('record_ns','header_ns','offsets','payload','interval_start','interval_stop'))
    return expected
