"""Frozen task56 inference and explicit physical ROS controller messages."""
from collections import namedtuple
from dataclasses import dataclass
from threading import Lock
import time
from types import MappingProxyType

import numpy as np
import torch
from bfm.contracts.sharpa import GROUPS, JOINTS, SLICES, ActionNormalizer, flatten_state
from bfm.fb.checkpoint import load_model


class SharpaRunner:
    def __init__(self, checkpoint, task="object_to_goal", device="cpu", observation_profile="task56", *, expected_vision=None):
        self.model, self.payload = load_model(checkpoint, device, expected_profile=observation_profile,
                                             expected_vision=expected_vision)
        if self.payload["format"] != "vanilla_fb_sharpa_v3":
            raise ValueError("Sharpa runner refuses legacy checkpoints")
        reference = self.payload["reference_states"].to(device)
        a, b = {"object_to_goal": ("object_position", "goal_center"),
                "right_reach_object": ("right_eef_position", "object_position")}[task]
        rewards = -(reference[:, SLICES[a]] - reference[:, SLICES[b]]).norm(dim=-1)
        with torch.no_grad():
            if observation_profile == 'vision_proprio_v1':
                backward = self.payload['reference_backward'].to(device)
                if backward.shape != (len(reference), self.model.cfg.latent_dim) or not torch.isfinite(backward).all():
                    raise ValueError('Invalid visual reward reference embeddings')
                self.z = self.model.project_z((backward * rewards[:, None]).mean(0, keepdim=True))
            else:
                self.z = self.model.reward_inference(reference, rewards)
        self.actions = ActionNormalizer()

    @torch.no_grad()
    def act(self, measured_message):
        if self.model.cfg.observation_profile == 'vision_proprio_v1':
            state = measured_message  # Explicit named RGB/proprio dictionary, no BfmState.
        else:
            state = torch.tensor(flatten_state(measured_message)[None], dtype=torch.float32, device=self.model.device)
        return self.actions.physical(self.model.act(state, self.z, deterministic=True))[0].cpu().numpy()


MeasuredJoints = namedtuple('MeasuredJoints', 'name position velocity')


@dataclass(frozen=True)
class ObservationSnapshot:
    request_id: int
    generation: int
    simulation_ns: int
    created_at: float
    receive_times: MappingProxyType
    observation: MappingProxyType


class VisualObservationBuffer:
    """Latest measurements, timestamped on the same monotonic clock."""
    def __init__(self, max_age_s, cameras, max_camera_skew_s=None):
        if not np.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError('Positive finite runtime freshness required')
        if max_camera_skew_s is not None and (not np.isfinite(max_camera_skew_s) or max_camera_skew_s <= 0):
            raise ValueError('Positive finite camera skew limit required')
        self.max_age, self.cameras, self.max_skew = max_age_s, tuple(cameras), max_camera_skew_s
        self.samples = {}
        self._lock = Lock()

    def receive(self, source, value, receive_time, *, transfer_image=False):
        """transfer_image transfers exclusive ownership of a freshly decoded RGB array."""
        if source not in ('joints', *self.cameras) or not np.isfinite(receive_time):
            raise ValueError('Unknown visual source or invalid receive time')
        if source == 'joints':
            value = MeasuredJoints(tuple(value.name), tuple(value.position), tuple(value.velocity))
        else:
            value = np.asarray(value)
            if not transfer_image:
                value = value.copy()
            elif not value.flags.owndata or not value.flags.c_contiguous:
                raise ValueError('Image ownership transfer requires an owned contiguous array')
            value.flags.writeable = False
        with self._lock:
            if source in self.samples and receive_time < self.samples[source][0]:
                raise ValueError('Receive clock moved backwards')
            self.samples[source] = (receive_time, value)

    def _latest(self):
        with self._lock:
            return self.samples.copy()  # Only copy references while locked.

    def describe(self, times, now):
        sources = ('joints', *self.cameras)
        ages = {key: now-times[key] if key in times else None for key in sources}
        skew = None
        if all(c in times for c in self.cameras):
            stamps = [times[c] for c in self.cameras]
            skew = max(stamps) - min(stamps)
        return dict(source_ages_s=ages, camera_skew_s=skew)

    def diagnostics(self, tick_time):
        return self.describe({k: v[0] for k, v in self._latest().items()}, tick_time)

    def validate(self, diagnostics):
        ages = diagnostics['source_ages_s'].values()
        if None in ages:
            return False
        if not all(np.isfinite(age) and 0 <= age <= self.max_age for age in ages):
            raise RuntimeError('Future/stale visual observation; stopping publication')
        if self.max_skew is not None and diagnostics['camera_skew_s'] > self.max_skew:
            raise RuntimeError('Runtime inter-camera skew exceeds configured limit')
        return True

    def capture(self, tick_time=None, *, request_id, generation, simulation_ns, clock=time.monotonic):
        from bfm.contracts.vision import proprioception
        with self._lock:
            samples = self.samples.copy()
            if tick_time is None:
                tick_time = clock()
        times = {k: v[0] for k, v in samples.items()}
        if not self.validate(self.describe(times, tick_time)):
            return None
        joints = samples['joints'][1]
        q = proprioception(joints.name, joints.position, joints.velocity)
        q.flags.writeable = False
        obs = {'proprio': q[None]}
        obs.update({c: samples[c][1][None] for c in self.cameras})
        return ObservationSnapshot(request_id, generation, simulation_ns, tick_time,
                                   MappingProxyType(times), MappingProxyType(obs))

    def snapshot(self, tick_time):
        snapshot = self.capture(tick_time, request_id=0, generation=0, simulation_ns=0)
        if snapshot is not None:
            return dict(snapshot.observation)


def fill_messages(physical, arm, hand, action):
    # Message instances are injected to keep the contract testable without ROS.
    a = np.asarray(physical)
    ActionNormalizer().normalize(a)
    arm.name = list(JOINTS["left"] + JOINTS["right"])
    arm.position = np.r_[a[GROUPS["left_arm"]], a[GROUPS["right_arm"]]].tolist()
    hand.left_hand_position = np.rint(a[GROUPS["left_hand"]]).astype(int).tolist()
    hand.right_hand_position = np.rint(a[GROUPS["right_hand"]]).astype(int).tolist()
    for side in JOINTS:
        setattr(action, f"{side}_arm_joint_names", list(JOINTS[side]))
        setattr(action, f"{side}_arm_target", a[GROUPS[f"{side}_arm"]].tolist())
        # RobotHandPosition uses integer logical commands. Record what is sent.
        setattr(action, f"{side}_hand_target", [float(x) for x in getattr(hand, f"{side}_hand_position")])
    return arm, hand, action
