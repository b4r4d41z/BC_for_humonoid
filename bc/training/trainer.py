"""Supervised transition-level training, validation, and experiment outputs."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import random
import subprocess
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from bc.contracts.sharpa import GROUPS
from bc.data import BCBatchSampler, BCDataset, FeatureCache, fit_state_normalizer
from bc.data.splits import SUBSETS
from bc.data.vision import DEFAULT_BACKBONE
from bc.models import BCPolicy, ModelConfig
from .checkpoint import (
    FORMAT, capture_step, read_checkpoint, restore_policy, restore_step,
    save_checkpoint, validate_resume,
)


def _observation(batch):
    return {key: value for key, value in batch.items() if key != 'action'}


def _to_device(batch, device):
    return {key: value.to(device=device) for key, value in batch.items()}


def train_step(model, optimizer, batch, grad_clip):
    optimizer.zero_grad(set_to_none=True)
    prediction = model(_observation(batch))
    targets = batch['action']
    loss = F.mse_loss(prediction, targets)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # Check before updating Adam. Combining the checks needs one device sync.
    if not torch.isfinite(torch.stack((loss.detach(), norm))).all():
        raise FloatingPointError('Non-finite supervised loss or global gradient norm')
    optimizer.step()
    mae = (prediction.detach() - targets).abs().mean()
    return torch.stack((loss.detach(), mae, norm))


@torch.no_grad()
def validate(model, sampler, batch_size, device):
    was_training = model.training
    model.eval()
    try:
        sums = torch.zeros(2 + len(GROUPS), dtype=torch.float64, device=device)
        rows = 0
        for batch in sampler.iter_batches(batch_size):
            batch = _to_device(batch, device)
            residual = model(_observation(batch)) - batch['action']
            absolute = residual.abs()
            sums += torch.stack((residual.square().sum(dtype=torch.float64), absolute.sum(dtype=torch.float64),
                                 *(absolute[:, group].sum(dtype=torch.float64) for group in GROUPS.values())))
            rows += len(residual)
        if not rows or not torch.isfinite(sums).all():
            raise ValueError('Validation requires a nonempty split and finite metrics')
        squared, absolute, *group_sums = sums.tolist()
        n_actions = rows * batch['action'].shape[1]
        mse = squared / n_actions
        return {'loss': mse, 'mse': mse, 'mae': absolute / n_actions,
                **{f'mae/{name}': value / (rows * (group.stop - group.start))
                   for (name, group), value in zip(GROUPS.items(), group_sums)}}
    finally:
        model.train(was_training)


def _dataset_identity(dataset, cache):
    return {
        'dataset_id': dataset.manifest['dataset_id'],
        'dataset_fingerprint': dataset.fingerprint,
        'dataset_contract': dataset.dataset_contract,
        'schema_version': dataset.schema_version,
        'observation_profile': dataset.observation_profile,
        'action_contract': dataset.contract.to_dict(),
        'splits': {split: [episode.id for episode in dataset.select(split)] for split in SUBSETS},
        'feature_cache_identity': cache.identity,
    }


def _git(*args):
    try:
        result = subprocess.run(['git', *args], cwd=Path(__file__).resolve().parents[2],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _provenance(config, model, device, sampler, parent):
    details = {
        'git_commit': _git('rev-parse', 'HEAD'),
        'git_dirty': None,
        'python': platform.python_version(),
        'pytorch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda'
                       else platform.processor() or platform.machine(),
        'threads': torch.get_num_threads(),
        'model': asdict(model.config),
        'parameters': model.parameter_counts(),
        'seed': config.seed,
        'data_mode': config.data_mode,
        'training_split': 'train',
        'successful_only': config.successful_only,
        'training_episode_ids': [episode.id for episode in sampler.episodes],
        'training_episodes': len(sampler.episodes),
        'training_transitions': len(sampler),
        'training_ram_bytes': sampler.ram_bytes,
        'parent_checkpoint': config.resume,
        'parent_updates': parent['current']['updates'] if parent else 0,
    }
    status = _git('status', '--short')
    details['git_dirty'] = bool(status) if status is not None else None
    return details


def _output_directory(destination):
    if destination is not None:
        directory = Path(destination).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        return directory
    root = Path('runs').resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix='bc-', dir=root))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _metrics(writer, prefix, values, step):
    if writer is not None:
        for name, value in values.items():
            writer.add_scalar(f'{prefix}/{name}', value, step)


def _train_loop(config, device, model, optimizer, train, validation, base_payload, parent, writer):
    output = Path(config.output_dir)
    checkpoints = output/'checkpoints'
    current_step = parent['current']['updates'] if parent else 0
    best = parent['best'] if parent else None
    if best is not None:
        save_checkpoint(checkpoints/'best.pt', {**base_payload, 'current': best, 'best': best})
    model.train()
    totals = torch.zeros(3, device=device)
    steps, data_seconds, update_seconds = 0, 0., 0.
    for step in range(current_step + 1, config.updates + 1):
        start = perf_counter()
        batch = train.sample(config.batch_size)
        loaded = perf_counter()
        try:
            totals += train_step(model, optimizer, _to_device(batch, device), config.grad_clip)
        except FloatingPointError as exc:
            raise FloatingPointError(f'Optimizer update {step}: {exc}') from exc
        finished = step == config.updates
        should_log = finished or step % config.log_interval == 0
        if should_log and device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        steps += 1
        data_seconds += loaded - start
        update_seconds += elapsed
        if should_log:
            mse, mae, norm = (totals / steps).tolist()
            training_metrics = {'loss': mse, 'mse': mse, 'mae': mae, 'grad_norm': norm,
                                'learning_rate': config.learning_rate}
            _metrics(writer, 'train', training_metrics, step)
            _metrics(writer, 'performance', {
                'updates_per_second': steps / update_seconds,
                'samples_per_second': steps * config.batch_size / update_seconds,
                'data_loading_ms': 1000 * data_seconds / steps,
                'step_time_ms': 1000 * update_seconds / steps,
            }, step)
            print(f'update {step}/{config.updates} train/mse={mse:.6g} train/mae={mae:.6g}', flush=True)
            totals.zero_()
            steps, data_seconds, update_seconds = 0, 0., 0.
        validation_metrics = None
        if finished or step % config.validation_interval == 0:
            validation_metrics = validate(model, validation, config.batch_size, device)
            _metrics(writer, 'validation', validation_metrics, step)
            print(f'update {step} validation/mse={validation_metrics["mse"]:.6g} '
                  f'validation/mae={validation_metrics["mae"]:.6g}', flush=True)
        improved = validation_metrics is not None and (
            best is None or validation_metrics['mse'] < best['validation']['mse'])
        periodic = step % config.checkpoint_interval == 0
        if improved or periodic or finished:
            current = capture_step(model, optimizer, train, device, step, validation_metrics)
            if improved:
                best = current
            payload = {**base_payload, 'current': current, 'best': best}
            if improved:
                save_checkpoint(checkpoints/'best.pt', payload)
            if periodic:
                save_checkpoint(checkpoints/f'step_{step:06d}.pt', payload)
            if periodic or finished:
                save_checkpoint(checkpoints/'last.pt', payload)
    _write_json(output/'training_summary.json', {
        'completed_updates': config.updates, 'initial_updates': current_step,
        'final_training': training_metrics, 'final_validation': validation_metrics,
        'best_update': best['updates'], 'best_validation_mse': best['validation']['mse'],
    })


def run_training(config):
    """Run or continue an experiment and return its unique output directory."""
    device = config.training_device()
    if config.output_dir is not None and Path(config.output_dir).exists():
        raise FileExistsError(f'Experiment directory already exists: {config.output_dir}')
    parent = read_checkpoint(config.resume) if config.resume else None
    dataset = BCDataset(config.dataset)
    cache = FeatureCache(dataset, config.cache, **config.cache_options())
    producer = cache.identity['feature_identity']
    config = replace(config, device=str(device), dataset=str(dataset.manifest_path),
                     cache=str(cache.directory.resolve()),
                     backbone_path=str(Path(config.backbone_path or DEFAULT_BACKBONE).resolve()),
                     producer_torch_version=producer['vision']['preprocessing_torch_version'],
                     matmul_precision=producer['matmul_precision'],
                     cuda_matmul_tf32=producer['cuda_matmul_tf32'], cudnn_tf32=producer['cudnn_tf32'],
                     resume=str(Path(config.resume).resolve()) if config.resume else None)
    data_identity = _dataset_identity(dataset, cache)
    if parent is not None:
        validate_resume(parent, config, data_identity)
    train = BCBatchSampler(dataset, cache, successful_only=config.successful_only,
                           seed=config.seed, data_mode=config.data_mode)
    validation = BCBatchSampler(dataset, cache, split='validation', data_mode=config.data_mode)

    previous_precision = torch.get_float32_matmul_precision()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        # The producer precision above describes cache provenance. The MLP
        # always computes in float32 without TF32 matmul.
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(config.deterministic)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(config.seed)
        if parent is None:
            model = BCPolicy(ModelConfig(config.actor_hidden_dims))
            normalizer = fit_state_normalizer(dataset, successful_only=config.successful_only)
            model.encoder.normalizer.load_state_dict(normalizer.state_dict())
            model = model.to(device=device, dtype=torch.float32)
        else:
            model = restore_policy(parent, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        output = _output_directory(config.output_dir)
        config = replace(config, output_dir=str(output))
        (output/'checkpoints').mkdir()
        provenance = _provenance(config, model, device, train, parent)
        base_payload = {'format': FORMAT, 'model_config': asdict(model.config),
                        'config': asdict(config), 'data': data_identity, 'provenance': provenance}
        _write_json(output/'config.json', asdict(config))
        _write_json(output/'metadata.json', {**provenance, **data_identity,
                                           'algorithm': 'behavioral_cloning', 'loss': 'mse',
                                           'optimizer': 'adam', 'validation_ram_bytes': validation.ram_bytes})
        print(f'{config.dataset} | {device} | {config.data_mode} | '
              f'actor={config.actor_hidden_dims} | trainable={provenance["parameters"]["trainable"]:,} | '
              f'{len(train.episodes)} train episodes, {len(train):,} transitions | '
              f'Adam lr={config.learning_rate:g} batch={config.batch_size} updates={config.updates} | {output}',
              flush=True)
        writer_context = nullcontext(None)
        if config.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer_context = SummaryWriter(log_dir=str(output/'tensorboard'))
        with writer_context as writer:
            if parent is not None:
                restore_step(parent['current'], optimizer, train, device)
            _train_loop(config, device, model, optimizer, train, validation, base_payload, parent, writer)
        return output
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn)
