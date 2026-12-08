# Visual Behavior Cloning for humanoid manipulation

The project trains a deterministic visual Behavioral Cloning policy from existing Sharpa decoupled datasets and their frozen DINOv2-Small feature caches. Stage 02 adds supervised training, checkpointing, and RAM loading to the read-only data infrastructure.

## Install

Use Python 3.11 or 3.12 and install the dependencies in `requirements.txt`. A CPU build of PyTorch is sufficient for tests and CPU training. The laboratory training configuration defaults to CUDA.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The reader uses NumPy, PyTorch, Zarr 2, numcodecs, and Transformers. Pytest runs the suite. DINOv2-Small is loaded from the local `models/dinov2-small` safetensors checkpoint to verify the model identity when opening the cache.

## Inspect a dataset

Pass a dataset directory or its manifest JSON. If supplied, `split.json` provides the authoritative assignments. Otherwise the reader uses the manifest's assignments. Cache lookup defaults to `feature_cache` beside the manifest. An explicit `--cache` can point to a cache elsewhere.

```bash
python tools/inspect_dataset.py \
  --dataset /workspace/BFM_for_humonoid/data/zarr_decoupled_v4/batch5 \
  --split train --batch-size 128

python tools/inspect_dataset.py \
  --dataset /path/to/batch6/manifest.json --cache /path/to/feature_cache \
  --split validation --successful-only --batch-size 128
```

The same interface accepts `batch5_extended` and datasets on other paths. The CLI reports schema, provenance fingerprint, split and outcome counts, dimensions, cache validation, train-only state statistics, and sampled action ranges. A missing or incompatible artifact, empty requested split, or missing eligible training data produces a nonzero exit status.

## Train

```bash
dataset=/workspace/BFM_for_humonoid/data/zarr_decoupled_v4/batch5
python tools/train.py --dataset "$dataset" --device cuda:0 --output-dir runs/bc-medium
python tools/benchmark_dataloader.py --dataset "$dataset" --data-mode both
```

[Training and laboratory verification](docs/training.md) covers model sizes, every default,
data modes, validation, reproducibility, checkpoint inspection and resume, and TensorBoard.

## Run in Isaac Sim

Stage 03 loads existing `bc_mlp_v1` checkpoints and runs RGB-to-action inference against
the Isaac ROS2 decoupled policy bridge. Shadow mode is the default.

```bash
python tools/run_policy_ros.py --config configs/runtime/isaac_ros2.yaml \
  --checkpoint runs/batch5-medium/checkpoints/best.pt --device cuda:0 --mode shadow
```

See the [runtime guide](docs/runtime.md) for the laboratory launch sequence, cache
equivalence checks, timing diagnostics, and the explicit closed-loop command.

## Python data and model interfaces

```python
from bc.data import BCBatchSampler, BCDataset, FeatureCache, fit_state_normalizer
from bc.models import BCPolicy

dataset = BCDataset("/path/to/batch5")
cache = FeatureCache(dataset)
train = BCBatchSampler(dataset, cache, seed=123, successful_only=True, data_mode="ram")
policy = BCPolicy()
policy.encoder.normalizer.load_state_dict(
    fit_state_normalizer(dataset, successful_only=True).state_dict()
)
batch = train.sample(128)
actions = batch.pop("action")
predictions = policy(batch)
```

BC batches contain CPU `torch.float32` tensors in this order.

| Key | Shape | Semantics |
| --- | --- | --- |
| `features/head` | `[B, 384]` | Current head camera CLS feature |
| `features/left_wrist` | `[B, 384]` | Current left wrist camera CLS feature |
| `features/right_wrist` | `[B, 384]` | Current right wrist camera CLS feature |
| `proprio` | `[B, 116]` | Raw measured positions followed by velocities |
| `action` | `[B, 26]` | Expert targets scaled to `[-1, 1]` |

`sample` draws uniform training transitions with replacement. `batch(indices)` accepts explicit split-relative indices, preserving order and repeats. `iter_batches` walks the selected split in manifest and transition order, including a final short batch. Both deterministic methods leave the sampler RNG untouched. `dataset.episodes` exposes source IDs, fingerprints, read-only groups, metadata, and segment starts. `dataset.select(split, successful_only=True)` filters training to episodes with explicit success and preserves the full held-out splits.

**The policy applies state normalization at model input.** Pass raw proprioception from the sampler to `BCPolicy`. The public sampler still defaults to Lazy mode. The training CLI defaults to RAM. Statistics use both proprioceptive endpoints of every selected training transition, matching upstream endpoint weighting, population standard deviation, and the `1e-3` floor. Next proprioception is read when fitting statistics and validating the dataset. Both state statistics are stored in PyTorch buffers.

Expert targets are stored in physical units and normalized once by the sampler. The frozen order is left arm (7), left hand (6), right arm (7), right hand (6). Arm targets are absolute radians. Hand targets are logical controller values from 0 to 100. `bc.data.ActionNormalizer.physical` reverses the scaling for normalized targets.

## Storage and compatibility

`BCDataset` uses the upstream `sharpa_decoupled_v4` schema 4.1.0 validators, including control history, timing, camera identity, declared input provenance, and transition continuity. The internal stored task-state layout remains part of the canonical schema. BC exposes the derived `vision_proprio_v1` observation profile. Source metadata and episode and segment boundaries are retained. During catalog validation, compressed image chunks contribute to the upstream fingerprint without decoding their pixels. Validation takes time proportional to dataset size and may load full numeric and history arrays for one episode at a time. Sampler reads are restricted to current measured joints, current cached features, and matching actions.

Cache validation checks the v2 dataset ID or the v1 full-dataset fingerprint, published content keys, per-episode dataset fingerprints, exact feature specifications, array checksums and finiteness, camera order, and endpoint counts. Version 1 indexes must describe the full manifest. Each feature array is memory-mapped read-only. Sampled current rows use upstream segment endpoint ordering, including the extra endpoint at every segment boundary.

The original producer implementation is pinned to the BFM commit in [docs/upstream_commit.txt](docs/upstream_commit.txt). See [cache compatibility](docs/cache_compatibility.md) for the implementation and relocation checks, supported producer settings, and limitations. The test suite uses small synthetic Zarr stores and cache fixtures. Run the CLI against a real dataset to verify that dataset and its cache.
