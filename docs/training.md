# Model and training

The policy predicts one 26-dimensional normalized absolute target from the current observations. Arm commands retain the Sharpa joint order and radian units. The two hands retain the 0–100 physical command range. The action head uses the Stage 01 ordering of left arm, left hand, right arm, and right hand (7, 6, 7, and 6 dimensions). Use `bc.data.ActionNormalizer.physical` to convert predictions to the original units.

| Component | Dimensions | Layers |
| --- | --- | --- |
| Head, left wrist, right wrist projections | Each 384 → 64 | Independent Linear and Tanh modules in camera order |
| Proprioception | 116 → 64 → 64 | Frozen training-state normalization, then Linear, LayerNorm, Tanh, Linear |
| Fusion | 256 → 256 → 256 | Concatenate the four 64-wide streams, then Linear, LayerNorm, Tanh, Linear |
| Actor | 256 → configured hidden widths → 26 | Linear, LayerNorm, GELU per hidden layer. Final Linear and Tanh |

| Preset | Hidden widths | Total and trainable parameters |
| --- | --- | ---: |
| BC-Small | 256, 256 | 357,082 |
| BC-Medium | 512, 512, 256 | 752,602 |
| BC-Large | 1024, 1024 | 1,561,306 |

The table counts only policy parameters. Normalizer moments are non-trainable buffers. Stage 01 fits them from both proprioception endpoints of the selected training transitions, with population standard deviation and a `1e-3` floor. The policy receives raw proprioception and applies these moments exactly once. DINOv2-Small stays frozen and supplies the precomputed features. Opening the cache loads the local model on the CPU to verify its identity. The training graph uses only cached CLS features and the trainable MLP. See the [cache compatibility contract](cache_compatibility.md) for RGB preprocessing and producer settings.

## Configuration and sampling

`configs/training/bc_medium.json` provides the default experiment. Pass `--config` for a JSON override file. Explicit CLI options take precedence. Relative paths resolve from the current directory. `python tools/train.py --help` lists all options.

| Setting | Default |
| --- | --- |
| Objective | Mean squared error over every normalized action component and training sample |
| Optimizer | Adam, learning rate 0.0001 |
| Batch size and length | 128 transitions per update, 150,000 optimizer updates |
| Global gradient clip | 10.0 |
| Validation and checkpoint intervals | 5,000 updates |
| Logging interval | 10 updates |
| Seed, device, precision | 0, CUDA, float32 |
| Data mode and filtering | RAM, all training demonstrations |
| TensorBoard | Enabled |

Sampling is uniform with replacement. The full validation split is iterated deterministically, with its final short batch, at every validation interval and at the end. Validation reports sample-weighted normalized MSE, MAE, and MAE for each of the four action groups. The test split is excluded from optimization, validation, and checkpoint selection. Successful-only filtering affects the training split and its normalizer.

`--data-mode ram` preloads the selected training and validation tensors into CPU RAM after Stage 01 validation. The persistent batch storage is `1,294 × 4 = 5,176` bytes per selected transition. The theoretical footprint for 13,560 transitions is 70.2 MB, for 16,100 is 83.3 MB, and for 29,660 is 153.5 MB. Actual storage reflects the selected transition counts. Initialization uses bounded temporary buffers and additional memory for validation and file mappings. The trainer transfers one training batch at a time to the GPU. During ordinary sampling RAM mode only indexes the materialized tensors. `--data-mode lazy` reads current rows on demand. The benchmark measures each mode with the same seed, batch size, and validated inputs and reports preload time and tensor bytes separately. A RAM allocation or preload error reports the cause and exits.

## Checkpoints and logs

Each run receives a unique `runs/bc-…` directory by default. `--output-dir` requires a new directory. A run contains `config.json`, `metadata.json`, `checkpoints/`, `tensorboard/` when enabled, and `training_summary.json` on completion. The best checkpoint is chosen by minimum validation MSE. `last.pt` is replaced at checkpoint intervals and on normal completion. The interval also yields numbered snapshots such as `step_005000.pt`. Each checkpoint is written to a temporary file beside its destination and atomically replaced.

The `bc_mlp_v1` checkpoint stores the current policy and its normalization buffers, Adam, completed updates, validation results, sampler and RNG state, resolved configuration, data contract, splits, cache producer and episode checksums, and experiment provenance. It also carries the best snapshot so a copied checkpoint can reproduce and continue the experiment without other files from the run. These snapshots contain the trainable MLP and its state. DINOv2 weights stay in the original local model directory. `read_checkpoint` and `restore_policy` in `bc.training` reconstruct the policy from the saved architecture.

Resume inherits configuration from the checkpoint and starts at its next update in a **new** output directory. Give a total `--updates` larger than the saved update count. The dataset, split assignments, cache content, action contract, architecture, filter, seed, device, batch size, learning rate, gradient clip, deterministic setting, and precision must match. You can override paths to the same artifacts, RAM vs Lazy loading, the update target, intervals, output directory, and TensorBoard. Continuing from an earlier snapshot retains its original timeline and best result. TensorBoard events in the continuation use the restored global step. Inspect the initial and continuation directories separately for their histories.

Python, NumPy, PyTorch, the sampler, and the selected CUDA device are seeded and checkpointed. `--deterministic` asks PyTorch to use deterministic algorithms and can reduce performance. For CUDA operations that require it, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching with this option. Exact CPU resume is covered by a test under identical software and thread settings. Floating-point results can vary with hardware, software, and thread settings. Gradient norm is measured before clipping. Performance scalars average optimizer-update timing over each logged window. Validation and checkpoint time are outside these measurements.

## Laboratory verification

Run the following after applying the patch on the laboratory Stage 01 checkout. The committed baseline has no direct `lark` requirement. The patch adds TensorBoard and preserves the existing dependency constraints. Use the laboratory environment with its installed CUDA-enabled PyTorch.

```bash
cd /workspace/BC_for_humonoid
source venv-bc/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q

datasets=/workspace/BFM_for_humonoid/data/zarr_decoupled_v4
dataset="$datasets/batch5"
python tools/benchmark_dataloader.py --dataset "$dataset" --data-mode both \
  --batch-size 128 --seed 0 --warmup 10 --iterations 200
python tools/train.py --dataset "$dataset" --device cpu --updates 3 \
  --validation-interval 2 --checkpoint-interval 2 --log-interval 1 \
  --output-dir runs/cpu-smoke
python tools/train.py --dataset "$dataset" --device cuda:0 --updates 20 \
  --validation-interval 10 --checkpoint-interval 10 --log-interval 2 \
  --output-dir runs/cuda-smoke
python tools/train.py --inspect-checkpoint runs/cuda-smoke/checkpoints/best.pt
python tools/train.py --inspect-checkpoint runs/cuda-smoke/checkpoints/last.pt
python tools/train.py --resume runs/cuda-smoke/checkpoints/last.pt --updates 30 \
  --output-dir runs/cuda-resume
python tools/train.py --inspect-checkpoint runs/cuda-resume/checkpoints/last.pt
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

In TensorBoard, check `train/mse`, `train/grad_norm`, `validation/mse`, and
`performance/data_loading_ms`. The smoke continuation should advance beyond update 20.

```bash
# Full BC-Medium experiment and alternative configurations.
python tools/train.py --dataset "$dataset" --device cuda:0 --model medium \
  --updates 150000 --batch-size 128 --learning-rate 0.0001 --data-mode ram --seed 0 \
  --output-dir runs/batch5-medium
python tools/train.py --dataset "$dataset" --device cuda:0 --model small --output-dir runs/batch5-small
python tools/train.py --dataset "$dataset" --device cuda:0 --model large --output-dir runs/batch5-large
python tools/train.py --dataset "$dataset" --device cuda:0 --successful-only --output-dir runs/batch5-success
python tools/train.py --dataset "$dataset" --device cuda:0 --data-mode lazy --output-dir runs/batch5-lazy

# Verify alternate datasets, including each cache and a representative batch.
for batch in batch6 batch5_extended; do
  python tools/inspect_dataset.py --dataset "$datasets/$batch" --split train --batch-size 128
  python tools/benchmark_dataloader.py --dataset "$datasets/$batch" --data-mode both
done
```

For a relocated or differently configured producer, add the corresponding `--cache`,
`--backbone`, or `--producer-*` flags. Training, inspection, and benchmarking use
the same Stage 01 compatibility checks. The test suite exercises a synthetic overfit
mapping with a fixed seed and requires final MSE below 6% of its initial value.
This measures regression-pipeline correctness. Real robot success, closed-loop
performance, generalization, and comparison with BFM require separate experiments.
