"""The existing decoupled-v4 direct-policy message, independent of ROS imports."""
import uuid

import numpy as np

from bc.contracts.sharpa import GROUPS, HIGH, JOINTS, LOW

NS = 1_000_000_000


class InvalidAction(ValueError):
    """A prediction that cannot be represented by the bridge action contract."""


def validate_physical(physical):
    action = np.asarray(physical, dtype=np.float64)
    if (action.shape != (26,) or not np.isfinite(action).all()
            or (action < LOW).any() or (action > HIGH).any()):
        raise InvalidAction('Physical action must be a finite 26D target within the bridge bounds')
    return action


def fill_action(physical, message):
    action = validate_physical(physical)
    for side, joints in JOINTS.items():
        setattr(message, side+'_arm_joint_names', list(joints))
    for group, columns in GROUPS.items():
        setattr(message, group+'_target', action[columns].tolist())
    return message


class PolicyIdentity:
    """One monotonic action stream per process, following BFM's direct bridge."""
    def __init__(self):
        self.session = uuid.uuid4().hex
        self.counter = 0
        self.last_ns = None

    def stamp(self, message, simulation_ns):
        if (type(simulation_ns) is not int or not 0 <= simulation_ns < 2**31 * NS
                or (self.last_ns is not None and simulation_ns <= self.last_ns)):
            raise ValueError('Duplicate/backward or invalid policy simulation time')
        if self.counter + 1 >= 2**64:
            raise ValueError('Policy action identity exhausted')
        self.counter += 1
        self.last_ns = simulation_ns
        message.producer_session_id = self.session
        message.action_id = self.counter
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(simulation_ns, NS)
        return message
