"""Latest received ROS measurements and immutable, consistently timed snapshots."""
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType

import numpy as np

from bc.contracts.vision import CAMERAS, PROPRIO_DIM, proprioception

SOURCES = ('joints', *CAMERAS)


def decode_image(msg):
    """Decode the raw Image encodings supported by the BFM recorder/runtime."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    if msg.encoding not in channels:
        raise ValueError(f"Unsupported raw Image encoding: {msg.encoding}; supported: {list(channels)}")
    h, w, step, n = int(msg.height), int(msg.width), int(msg.step), channels[msg.encoding]
    if min(h, w) <= 0 or step < w*n or msg.is_bigendian not in (0, 1):
        raise ValueError("Invalid raw Image dimensions/stride/endianness")
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if len(raw) != h*step:
        raise ValueError("Raw Image data length differs from height*step")
    image = raw.reshape(h, step)[:, :w*n].reshape(h, w, n)
    if n == 1:
        image = np.repeat(image, 3, axis=2)
    else:
        image = image[:, :, :3]
    if msg.encoding in ("bgr8", "bgra8"):
        image = image[:, :, ::-1]
    return image.copy()  # 8-bit channels are independent of byte endianness.


@dataclass(frozen=True)
class Snapshot:
    simulation_ns: int
    captured_at: float
    received_at: MappingProxyType
    observation: MappingProxyType


class ObservationBuffer:
    """Use monotonic receive times for ages and camera skew, as BFM does."""

    def __init__(self, max_age_s=2.0, max_camera_skew_s=None):
        self.max_age = max_age_s
        self.max_skew = max_camera_skew_s
        self._samples = {}
        self._lock = Lock()

    def receive(self, source, message, now):
        if source not in SOURCES or not np.isfinite(now):
            raise ValueError('Unknown observation source or invalid receive time')
        if source == 'joints':
            sample = (tuple(message.name), tuple(message.position), tuple(message.velocity))
        else:
            sample = decode_image(message)
            sample.flags.writeable = False
        with self._lock:
            previous = self._samples.get(source)
            if previous is not None and now < previous[0]:
                raise ValueError('Observation receive clock moved backwards')
            self._samples[source] = (now, sample)

    def _latest(self):
        with self._lock:
            return self._samples.copy()

    @staticmethod
    def describe(times, now):
        ages = {source: now-times[source] if source in times else None for source in SOURCES}
        camera_times = [times[source] for source in CAMERAS if source in times]
        return {'source_ages_s': ages,
                'camera_receive_skew_s': max(camera_times) - min(camera_times) if len(camera_times) == 3 else None,
                'missing_sources': [source for source in SOURCES if source not in times]}

    def diagnostics(self, now):
        return self.describe({key: value[0] for key, value in self._latest().items()}, now)

    def validate(self, diagnostics):
        if diagnostics['missing_sources']:
            return False
        if any(not np.isfinite(age) or not 0 <= age <= self.max_age
               for age in diagnostics['source_ages_s'].values()):
            raise ValueError('Future/stale visual observation')
        if self.max_skew is not None and diagnostics['camera_receive_skew_s'] > self.max_skew:
            raise ValueError('Inter-camera receive skew exceeds configured limit')
        return True

    def capture(self, simulation_ns, clock):
        samples = self._latest()
        now = clock()
        times = {key: value[0] for key, value in samples.items()}
        if not self.validate(self.describe(times, now)):
            return None
        q = proprioception(*samples['joints'][1])
        if q.shape != (PROPRIO_DIM,) or not np.isfinite(q).all():
            raise ValueError('Invalid measured 116D proprioception')
        q.flags.writeable = False
        obs = {'proprio': q, **{camera: samples[camera][1] for camera in CAMERAS}}
        return Snapshot(simulation_ns, now, MappingProxyType(times), MappingProxyType(obs))
