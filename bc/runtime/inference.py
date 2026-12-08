"""Checkpoint-bound visual inference without training data or ROS."""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from bc.contracts.sharpa import ActionNormalizer, DECOUPLED_SCHEMA, HIGH, SharpaDecoupledContract
from bc.contracts.vision import CAMERAS, PROFILE, PROPRIO_DIM
from bc.data.dataset import DATASET_CONTRACT
from bc.data.feature_cache import feature_identity, verify_feature_identity
from bc.data.vision import DEFAULT_BACKBONE, FEATURE_DIM, load_local_backbone, preprocess_rgb
from bc.training.checkpoint import read_checkpoint, restore_policy
from .action import InvalidAction


@contextmanager
def _precision(matmul_precision, cuda_tf32, cudnn_tf32):
    # PyTorch exposes process-wide settings. The ROS runtime has one inference
    # worker and no other PyTorch compute. Restore settings for library callers.
    previous = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision(matmul_precision)
        if torch.backends.cuda.matmul.allow_tf32 != cuda_tf32:
            raise ValueError('Producer TF32 flag conflicts with its recorded matmul precision')
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        yield
    finally:
        torch.set_float32_matmul_precision(previous[0])
        torch.backends.cudnn.allow_tf32 = previous[1]


class _Timings:
    def __init__(self, device, enabled):
        self.device = device
        self.enabled = enabled
        self.events = {}
        self.wall = {}

    @contextmanager
    def stage(self, key):
        if not self.enabled:
            yield
        elif self.device.type == 'cuda':
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            stream = torch.cuda.current_stream(self.device)
            first.record(stream)
            yield
            last.record(stream)
            self.events[key] = first, last
        else:
            start = perf_counter()
            yield
            self.wall[key] = (perf_counter() - start) * 1000

    def completed(self):
        # The action's CPU transfer completes the stream before this is called.
        return {**self.wall, **{key: start.elapsed_time(end) for key, (start, end) in self.events.items()}}


@dataclass(frozen=True)
class Prediction:
    normalized: np.ndarray
    physical: np.ndarray
    timings_ms: dict


def _tensor(value, device):
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        return torch.tensor(value, device=device)
    return torch.as_tensor(value, device=device)


class BCRuntime:
    def __init__(self, checkpoint, *, backbone_path=DEFAULT_BACKBONE, device='cpu', profile=False):
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Runtime device must be cpu, cuda or cuda:N')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA device requested but CUDA is unavailable')
            index = torch.cuda.current_device() if self.device.index is None else self.device.index
            if index >= torch.cuda.device_count():
                raise ValueError(f'CUDA device index {index} is unavailable')
            self.device = torch.device('cuda', index)
        self.profile = profile
        payload = read_checkpoint(checkpoint)
        self.data = payload['data']
        expected = {'dataset_contract': DATASET_CONTRACT, 'schema_version': DECOUPLED_SCHEMA,
                    'observation_profile': PROFILE, 'action_contract': SharpaDecoupledContract().to_dict()}
        for key, value in expected.items():
            if self.data.get(key) != value:
                raise ValueError(f'BC checkpoint {key} is incompatible with the decoupled runtime')
        try:
            self.producer = self.data['feature_cache_identity']['feature_identity']
            producer_torch = self.producer['vision']['preprocessing_torch_version']
            self.producer_precision = (self.producer['matmul_precision'],
                                       self.producer['cuda_matmul_tf32'], self.producer['cudnn_tf32'])
        except (KeyError, TypeError) as exc:
            raise ValueError('BC checkpoint has no compatible feature producer metadata') from exc
        if not isinstance(producer_torch, str) or producer_torch.split('+')[0] != str(torch.__version__).split('+')[0]:
            raise ValueError(f'Cache preprocessing requires PyTorch {producer_torch}, installed {torch.__version__}')
        matmul, cuda_tf32, cudnn_tf32 = self.producer_precision
        if matmul not in ('highest', 'high', 'medium') or type(cuda_tf32) is not bool or type(cudnn_tf32) is not bool:
            raise ValueError('Invalid feature cache producer precision')
        with _precision(*self.producer_precision):
            backbone, vision = load_local_backbone(backbone_path, producer_torch_version=producer_torch)
            verify_feature_identity(self.producer, feature_identity(
                vision, matmul_precision=matmul, cuda_matmul_tf32=cuda_tf32, cudnn_tf32=cudnn_tf32))
        self.backbone = backbone.to(device=self.device, dtype=torch.float32)
        self.vision = SimpleNamespace(image_size=vision['image_size'], mean=vision['mean'], std=vision['std'])
        self.policy = restore_policy(payload, self.device).eval()
        self.updates = payload['current']['updates']
        self.actions = ActionNormalizer()

    def _features(self, images, timings):
        if images.keys() != set(CAMERAS):
            raise ValueError('Expected the head, left_wrist and right_wrist RGB observations')
        with _precision(*self.producer_precision), torch.autocast(self.device.type, enabled=False):
            with timings.stage('preprocessing'):
                inputs = []
                for camera in CAMERAS:
                    rgb = _tensor(images[camera], self.device)
                    if rgb.ndim == 3:
                        rgb = rgb.unsqueeze(0)
                    if rgb.ndim != 4 or rgb.shape[0] != 1:
                        raise ValueError(f'{camera} must contain one RGB uint8 image')
                    inputs.append(preprocess_rgb(rgb, self.vision, self.device))
                pixels = torch.cat(inputs)
            with timings.stage('dinov2'):
                features = self.backbone(pixels).last_hidden_state[:, 0]
        if features.shape != (len(CAMERAS), FEATURE_DIM) or features.dtype != torch.float32:
            raise ValueError('DINOv2 must return three 384D float32 CLS features')
        return dict(zip((f'features/{c}' for c in CAMERAS), features.split(1)))

    def _normalized(self, observation, timings):
        with _precision('highest', False, self.producer_precision[2]), torch.autocast(self.device.type, enabled=False):
            with timings.stage('bc_policy'):
                if not torch.stack([value.isfinite().all() for value in observation.values()]).all():
                    raise ValueError('Runtime observation must be finite')
                action = self.policy(observation)
        if action.shape != (1, 26) or action.dtype != torch.float32:
            raise InvalidAction('Runtime prediction must be a float32 tensor shaped [1, 26]')
        normalized = action[0].cpu().numpy()
        if not np.isfinite(normalized).all() or (np.abs(normalized) > 1).any():
            raise InvalidAction('Runtime prediction must be a finite 26D action in [-1, 1]')
        return normalized

    def _proprio(self, value):
        q = _tensor(value, self.device)
        return q[None] if q.shape == (PROPRIO_DIM,) else q

    def _physical(self, normalized):
        physical = self.actions.physical(normalized).numpy()
        # Evaluate the affine map exactly at +1. Binary64 subtraction/addition
        # can otherwise place an endpoint one ULP above the bridge's strict rail.
        return np.where(normalized == 1, HIGH, physical)

    @torch.inference_mode()
    def extract_features(self, images):
        """Extract the online representation for equivalence checks."""
        features = self._features(images, _Timings(self.device, False))
        if not torch.stack([value.isfinite().all() for value in features.values()]).all():
            raise ValueError('Non-finite DINOv2 features')
        return features

    @torch.inference_mode()
    def predict_cached(self, observation):
        """Infer one action from the policy's cached observation keys."""
        inputs = {key: self._proprio(value) if key == 'proprio' else _tensor(value, self.device)
                  for key, value in observation.items()}
        if inputs.get('proprio') is None or inputs['proprio'].shape != (1, PROPRIO_DIM):
            raise ValueError('Runtime inference needs one 116D proprioception observation')
        normalized = self._normalized(inputs, _Timings(self.device, False))
        return Prediction(normalized, self._physical(normalized), {})

    @torch.inference_mode()
    def predict(self, observation):
        """Infer one action from immutable RGB and raw measured proprioception."""
        if observation.keys() != {'proprio', *CAMERAS}:
            raise ValueError('Runtime observation must contain proprio and the three named RGB cameras')
        start = perf_counter()
        timings = _Timings(self.device, self.profile)
        # ROS snapshots are CPU arrays, so state validation does not sync CUDA.
        raw_q = observation['proprio']
        if isinstance(raw_q, np.ndarray) and not np.isfinite(raw_q).all():
            raise ValueError('Runtime proprioception must be finite')
        q = self._proprio(raw_q)
        if q.shape != (1, PROPRIO_DIM) or q.dtype != torch.float32:
            raise ValueError('Runtime inference needs one float32 116D proprioception observation')
        if not isinstance(raw_q, np.ndarray) and not q.isfinite().all():
            raise ValueError('Runtime proprioception must be finite')
        features = self._features({camera: observation[camera] for camera in CAMERAS}, timings)
        normalized = self._normalized({'proprio': q, **features}, timings)
        physical = self._physical(normalized)
        return Prediction(normalized, physical, {'inference': (perf_counter() - start) * 1000,
                                                 **timings.completed()})
