"""Run BC inference against Isaac's decoupled ROS2 interface."""
import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc.runtime.config import CAMERA_TOPICS, DEFAULT_CONFIG, RuntimeConfig
from bc.runtime.ros2_node import run_ros


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', type=Path)
    for key in ('checkpoint', 'backbone', 'device', 'log-root', 'clock-topic', 'joint-topic', 'action-topic'):
        parser.add_argument(f'--{key}')
    parser.add_argument('--mode', choices=('shadow', 'closed-loop'), help='Explicitly enable closed-loop publishing')
    for key in ('physics-hz', 'policy-hz', 'warmup-ticks', 'max-policy-steps'):
        parser.add_argument(f'--{key}', type=int)
    for key in ('max-age-s', 'max-camera-skew-s', 'clock-timeout-s', 'report-interval-s'):
        parser.add_argument(f'--{key}', type=float)
    for camera in ('head', 'left-wrist', 'right-wrist'):
        parser.add_argument(f'--{camera}-topic')
    parser.add_argument('--profile-inference', action=argparse.BooleanOptionalAction)
    options = vars(parser.parse_args(argv))
    path = options.pop('config', DEFAULT_CONFIG)
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f'Expected a mapping in {path}')
    if config.get('mode') == 'closed-loop' and 'mode' not in options:
        raise ValueError('Pass --mode closed-loop explicitly to enable publication')
    topics = dict(config.get('camera_topics', CAMERA_TOPICS))
    for camera in CAMERA_TOPICS:
        flag = f'{camera}_topic'
        if flag in options:
            topics[camera] = options.pop(flag)
    return RuntimeConfig(**(config | {'camera_topics': topics} | options))


def main(argv=None):
    try:
        run_ros(parse_config(argv))
    except (ValueError, TypeError, RuntimeError, OSError, ImportError, yaml.YAMLError) as exc:
        print(f'BC runtime failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
