"""ROS2 adapter for the existing Isaac decoupled policy bridge."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import mkdtemp

import torch

from .action import NS, PolicyIdentity, fill_action
from .async_runtime import AsyncRuntime
from .inference import BCRuntime


def create_node(config, runtime, *, context=None, on_report=None):
    # ROS is an external environment dependency. Offline packages import freely.
    import rclpy
    from dynamic_biped.msg import BfmAction
    from rclpy.clock import Clock as ROSClock
    from rclpy.clock_type import ClockType
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image, JointState

    if not all(hasattr(BfmAction(), field) for field in ('producer_session_id', 'action_id')):
        raise RuntimeError('Source the decoupled v4 dynamic_biped message workspace')

    class BCNode(Node):
        def __init__(self):
            super().__init__('bc_visual_runtime', context=context,
                             parameter_overrides=[Parameter('use_sim_time', value=True)])
            self.identity = PolicyIdentity()
            self.action_publisher = None
            try:
                if config.mode == 'closed-loop':
                    self.action_publisher = self.create_publisher(BfmAction, config.action_topic, 1)
                self.engine = AsyncRuntime(runtime, config, publish=self._publish,
                                           check_publishers=self._check_publishers)
                qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
                self.create_subscription(JointState, config.joint_topic, self._joints, qos)
                for camera, topic in config.camera_topics.items():
                    self.create_subscription(Image, topic, lambda msg, key=camera: self.engine.receive(key, msg), QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
                self.create_subscription(Clock, config.clock_topic, self._on_clock, qos)
                steady = ROSClock(clock_type=ClockType.STEADY_TIME)
                self.create_timer(.05, self.engine.watchdog, clock=steady)
                self.create_timer(config.report_interval_s, self._report, clock=steady)
            except Exception:
                try:
                    if hasattr(self, 'engine'):
                        self.engine.close('node initialization failed')
                finally:
                    self.destroy_node()
                raise

        def _joints(self, msg):
            self.engine.receive('joints', msg)

        def _on_clock(self, msg):
            ns = msg.clock.sec * NS + msg.clock.nanosec
            if msg.clock.sec < 0 or not 0 <= msg.clock.nanosec < NS:
                self.engine.stop('invalid /clock timestamp')
                raise ValueError('Invalid /clock timestamp')
            self.engine.advance(ns)

        def _check_publishers(self):
            infos = self.get_publishers_info_by_topic(config.action_topic)
            if len(infos) > 1 or any(info.node_name != self.get_name()
                                    or info.node_namespace != self.get_namespace() for info in infos):
                raise RuntimeError(f'Competing publisher on {config.action_topic}; relinquish teleop control')

        def _publish(self, physical, ns):
            if self.action_publisher is None or self.engine.stopped or not rclpy.ok(context=self.context):
                raise RuntimeError('ROS publisher is inactive')
            self.action_publisher.publish(self.identity.stamp(fill_action(physical, BfmAction()), ns))

        def _report(self):
            if on_report is not None:
                on_report(self.engine.report())

    return BCNode()


def run_ros(config):
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from dynamic_biped.msg import BfmAction
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, JointState
    except ImportError as exc:
        raise RuntimeError('Source ROS2 Jazzy and the Synthetic exo2isaacsim custom message workspace') from exc
    runtime = BCRuntime(config.checkpoint, backbone_path=config.backbone,
                        device=config.device, profile=config.profile_inference)
    root = Path(config.log_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='bc-', dir=root))
    metadata = {
        'runtime_config': asdict(config), 'checkpoint_updates': runtime.updates,
        'model_config': asdict(runtime.policy.config),
        'feature_weights_sha256': runtime.producer['vision']['weights_sha256'],
        'dataset_fingerprint': runtime.data.get('dataset_fingerprint'), 'device': str(runtime.device),
        'gpu': torch.cuda.get_device_name(runtime.device) if runtime.device.type == 'cuda' else None,
        'pytorch': str(torch.__version__), 'compiled_cuda': torch.version.cuda,
        'producer_precision': runtime.producer_precision,
    }
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(f'{config.mode} | {runtime.device} | target {config.policy_hz} sim Hz | logs {directory}', flush=True)
    with (directory/'diagnostics.jsonl').open('w', buffering=1) as stream:
        def report(row):
            line = json.dumps(row, allow_nan=False)
            stream.write(line+'\n')
            print(line, flush=True)

        node = None
        reason = 'shutdown'
        rclpy.init(args=[])
        try:
            node = create_node(config, runtime, on_report=report)
            while rclpy.ok() and not node.engine.stopped:
                rclpy.spin_once(node, timeout_sec=.1)
        except (ExternalShutdownException, KeyboardInterrupt):
            reason = 'shutdown requested'
        except Exception as exc:
            reason = f'runtime failure: {exc}'
            raise
        finally:
            try:
                if node is not None:
                    try:
                        node.engine.close(reason)
                    finally:
                        try:
                            summary = node.engine.report()
                            (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
                            report(summary)
                        finally:
                            node.destroy_node()
            finally:
                if rclpy.ok():
                    rclpy.shutdown()
    return directory
