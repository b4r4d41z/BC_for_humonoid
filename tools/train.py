"""Train a supervised BC-MLP or inspect a saved checkpoint."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.data.batches import DATA_MODES
from bc.models import ACTOR_PRESETS
from bc.training import TrainingConfig, read_checkpoint, run_training
from tools._data_options import add_data_options

DEFAULT_CONFIG = ROOT/'configs/training/bc_medium.json'


def _read_config(path):
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ValueError(f'Training config must be a JSON object: {path}')
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', type=Path, help='Training JSON configuration and defaults')
    parser.add_argument('--inspect-checkpoint', type=Path, help='Report checkpoint metadata and exit')
    add_data_options(parser, dataset_required=False, default=argparse.SUPPRESS)
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument('--model', choices=tuple(ACTOR_PRESETS))
    architecture.add_argument('--actor-hidden-dims', type=int, nargs='+', metavar='WIDTH')
    parser.add_argument('--data-mode', choices=DATA_MODES)
    parser.add_argument('--device', help='cpu, cuda, or cuda:N')
    parser.add_argument('--output-dir', help='New experiment directory; defaults to a unique path under runs/')
    parser.add_argument('--resume', help='Portable BC checkpoint to continue from')
    for flag in ('batch-size', 'updates', 'seed', 'validation-interval', 'checkpoint-interval', 'log-interval'):
        parser.add_argument(f'--{flag}', type=int)
    for flag in ('learning-rate', 'grad-clip'):
        parser.add_argument(f'--{flag}', type=float)
    for flag in ('successful-only', 'tensorboard', 'deterministic'):
        parser.add_argument(f'--{flag}', action=argparse.BooleanOptionalAction)
    options = vars(parser.parse_args(argv))
    try:
        if 'inspect_checkpoint' in options:
            checkpoint_path = options.pop('inspect_checkpoint')
            if options:
                raise ValueError('--inspect-checkpoint is used without training options')
            payload = read_checkpoint(checkpoint_path)
            best = payload['best']
            print(json.dumps({
                **{name: payload[name] for name in ('format', 'model_config', 'config', 'provenance')},
                'completed_updates': payload['current']['updates'],
                'validation_at_checkpoint': payload['current']['validation'],
                'best_update': best['updates'] if best is not None else None,
                'best_validation_mse': best['validation']['mse'] if best is not None else None,
                'dataset_fingerprint': payload['data']['dataset_fingerprint'],
            }, indent=2))
            return 0
        config_path = options.pop('config', None)
        overrides = _read_config(config_path) if config_path is not None else {}
        overrides.update(options)
        if 'model' in overrides:
            overrides['actor_hidden_dims'] = ACTOR_PRESETS[overrides.pop('model')]
        resume = overrides.get('resume')
        if resume is not None:
            base = dict(read_checkpoint(resume)['config'])
            base['output_dir'] = None  # Each continuation has separate logs and outputs.
        else:
            base = _read_config(DEFAULT_CONFIG)
        run_training(TrainingConfig(**(base | overrides)))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, FloatingPointError, ImportError) as exc:
        print(f'Training failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
