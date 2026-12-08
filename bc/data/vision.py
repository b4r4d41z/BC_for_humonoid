"""DINOv2-Small cache identity and the upstream image preprocessing contract."""
import hashlib
import importlib.metadata
from pathlib import Path

import torch
from torch.nn import functional as F

from bc.contracts.vision import CAMERAS, PROFILE, PROPRIO_DIM, PROPRIO_JOINTS

FEATURE_DIM = 384
DEFAULT_BACKBONE = Path(__file__).resolve().parents[2] / 'models/dinov2-small'
# SHA-256 of bfm/fb/observation.py at the commit in docs/upstream_commit.txt.
UPSTREAM_OBSERVATION_SHA256 = 'e827692ac6c28fa455460ee3a072e75d41e48c08831a28d595dc19474a3e1f1b'
IMAGE_SIZE = 518
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def preprocess_rgb(images, cfg, device='cpu'):
    """RGB uint8 NHWC -> normalized NCHW; resize whole frame, mean-color padding."""
    x = torch.as_tensor(images, device=device)
    if x.dtype != torch.uint8 or x.ndim != 4 or x.shape[-1] != 3 or min(x.shape[1:3]) < 1:
        raise ValueError('Expected uint8 RGB [N,H,W,3]')
    x = x.permute(0, 3, 1, 2).float() / 255.
    scale = cfg.image_size / max(x.shape[-2:])
    height, width = [max(1, min(cfg.image_size, round(n*scale))) for n in x.shape[-2:]]
    x = F.interpolate(x, size=(height, width), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    mean = x.new_tensor(cfg.mean)[None, :, None, None]
    std = x.new_tensor(cfg.std)[None, :, None, None]
    x = (x-mean)/std
    dh, dw = cfg.image_size-height, cfg.image_size-width
    return F.pad(x, (dw//2, dw-dw//2, dh//2, dh-dh//2))


def weights_digest(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_local_backbone(backbone_path=DEFAULT_BACKBONE, *, producer_torch_version=None):
    """Load the frozen DINOv2 model and identify its verified local weights."""
    from transformers import Dinov2Model

    path = Path(backbone_path).resolve(strict=True)
    backbone, loading = Dinov2Model.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True,
        attn_implementation='eager', output_loading_info=True,
    )
    if (any(loading.values()) or backbone.config.hidden_size != FEATURE_DIM
            or backbone.config.patch_size != 14 or backbone.config.image_size != IMAGE_SIZE):
        raise ValueError(f'Incompatible DINOv2-Small checkpoint: {path}')
    backbone.eval().requires_grad_(False)
    return backbone, {
        'observation_profile': PROFILE,
        'backbone': 'dinov2',
        'backbone_id': str(path),
        'revision': 'main',
        'backbone_config': backbone.config.to_dict(),
        'weights_sha256': weights_digest(backbone),
        'implementation_version': importlib.metadata.version('transformers'),
        'attention_implementation': 'eager',
        'preprocessing_torch_version': producer_torch_version or str(torch.__version__),
        'frozen': True,
        'cameras': list(CAMERAS),
        'proprio_joints': list(PROPRIO_JOINTS),
        'proprio_dim': PROPRIO_DIM,
        'image_size': IMAGE_SIZE,
        'preprocessing': 'rgb_letterbox_bicubic_antialias_imagenet_v1',
        'mean': list(MEAN),
        'std': list(STD),
        'feature_dim': FEATURE_DIM,
    }


def local_vision_identity(backbone_path=DEFAULT_BACKBONE, *, producer_torch_version=None):
    """Verify local architecture and weights without running an encoder forward pass."""
    return load_local_backbone(backbone_path, producer_torch_version=producer_torch_version)[1]
