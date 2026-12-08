"""Configuration for the decoupled Isaac runtime."""
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from bc.contracts.vision import CAMERAS
from bc.data.vision import DEFAULT_BACKBONE

DEFAULT_CONFIG = Path(__file__).resolve().parents[2]/'configs/runtime/isaac_ros2.yaml'
CAMERA_TOPICS = {camera: f'/sensors/camera/{camera}/image_raw' for camera in CAMERAS}


@dataclass(frozen=True)
class RuntimeConfig:
    checkpoint: str
    backbone: str = str(DEFAULT_BACKBONE)
    device: str = 'cpu'
    mode: str = 'shadow'
    physics_hz: int = 60
    policy_hz: int = 15
    max_age_s: float = 2.0
    max_camera_skew_s: float | None = None
    clock_timeout_s: float = 2.0
    warmup_ticks: int = 10
    max_policy_steps: int = 300
    report_interval_s: float = 1.0
    profile_inference: bool = False
    log_root: str = 'runs/runtime'
    clock_topic: str = '/clock'
    joint_topic: str = '/robot/state/joint_states'
    camera_topics: dict = field(default_factory=CAMERA_TOPICS.copy)
    action_topic: str = '/bfm/action'

    def __post_init__(self):
        for key in ('checkpoint', 'backbone', 'device', 'log_root'):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Supply a nonempty {key}')
        if self.mode not in ('shadow', 'closed-loop'):
            raise ValueError('mode must be shadow or closed-loop')
        for key in ('physics_hz', 'policy_hz', 'max_policy_steps', 'warmup_ticks'):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == 'warmup_ticks' else 1):
                raise ValueError(f'Invalid integer {key}')
        if self.policy_hz > self.physics_hz:
            raise ValueError('policy_hz must not exceed the declared physics_hz')
        for key in ('max_age_s', 'max_camera_skew_s', 'clock_timeout_s', 'report_interval_s'):
            value = getattr(self, key)
            if key == 'max_camera_skew_s' and value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if type(self.profile_inference) is not bool:
            raise ValueError('profile_inference must be boolean')
        if not isinstance(self.camera_topics, dict) or self.camera_topics.keys() != set(CAMERAS):
            raise ValueError('camera_topics must bind the three canonical cameras')
        topics = [self.clock_topic, self.joint_topic, self.action_topic, *self.camera_topics.values()]
        if (any(not isinstance(topic, str) or not topic.startswith('/') or len(topic) < 2
                or any(char.isspace() for char in topic) for topic in topics) or len(set(topics)) != len(topics)):
            raise ValueError('ROS topics must be distinct absolute topic names')
