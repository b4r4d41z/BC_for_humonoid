"""Optional DDS smoke test. All test traffic uses unique, non-controller topics."""
from dataclasses import replace
from types import SimpleNamespace
import time
import uuid

import pytest

from bc.runtime import RuntimeConfig
from bc.runtime.ros2_node import create_node
from test_stage03_async import FIRST, message_joints, result


@pytest.mark.parametrize('mode', ['shadow', 'closed-loop'])
def test_ros_node_uses_sensor_topics_and_gates_publishers(mode):
    rclpy = pytest.importorskip('rclpy')
    dynamic_biped = pytest.importorskip('dynamic_biped.msg')
    rosgraph = pytest.importorskip('rosgraph_msgs.msg')
    sensors = pytest.importorskip('sensor_msgs.msg')
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node

    prefix = '/bc_runtime_test_' + uuid.uuid4().hex
    defaults = RuntimeConfig(checkpoint='fixture.pt', mode=mode, warmup_ticks=0, clock_timeout_s=15)
    cfg = replace(defaults, clock_topic=prefix+'/clock', joint_topic=prefix+'/joint',
                  camera_topics={key: prefix+'/'+key for key in defaults.camera_topics},
                  action_topic=prefix+'/action')
    context = Context()
    rclpy.init(context=context)
    node = peer = None
    executor = SingleThreadedExecutor(context=context)
    try:
        node = create_node(cfg, SimpleNamespace(predict=lambda _: result()), context=context)
        peer = Node('test_' + uuid.uuid4().hex, context=context)
        executor.add_node(node)
        executor.add_node(peer)
        clock = peer.create_publisher(rosgraph.Clock, cfg.clock_topic, 1)
        joints = peer.create_publisher(sensors.JointState, cfg.joint_topic, 1)
        cameras = [peer.create_publisher(sensors.Image, path, 1) for path in cfg.camera_topics.values()]
        received = []
        peer.create_subscription(dynamic_biped.BfmAction, cfg.action_topic, received.append, 1)

        def wait_for(predicate):
            limit = time.monotonic() + 5
            while not predicate():
                assert time.monotonic() < limit
                executor.spin_once(timeout_sec=.02)

        wait_for(lambda: all(pub.get_subscription_count() == 1 for pub in (clock, joints, *cameras))
                 and (mode == 'shadow' or node.action_publisher.get_subscription_count() == 1))
        assert node.action_publisher is None if mode == 'shadow' else node.action_publisher is not None
        values = message_joints()
        sample = sensors.JointState(name=values.name, position=list(map(float, values.position)),
                                    velocity=list(map(float, values.velocity)))
        joints.publish(sample)
        for publisher in cameras:
            publisher.publish(sensors.Image(height=1, width=1, step=3, encoding='rgb8', data=[1, 2, 3]))
        wait_for(lambda: not node.engine.report()['observation']['missing_sources'])
        clock.publish(rosgraph.Clock())
        wait_for(lambda: node.engine.scheduler.last_ns == 0)
        tick = rosgraph.Clock()
        tick.clock.nanosec = FIRST
        clock.publish(tick)
        wait_for(lambda: node.engine.pending is not None and node.engine.pending.future.done())
        tick.clock.nanosec = 83_333_333
        clock.publish(tick)
        wait_for(lambda: node.engine.counts['shadow' if mode == 'shadow' else 'published'] == 1)
        if mode == 'closed-loop':
            wait_for(lambda: len(received) == 1)
            assert received[0].action_id == 1 and received[0].header.stamp.nanosec == 83_333_333
        else:
            assert not received
    finally:
        executor.shutdown()
        if node is not None:
            node.engine.close()
            node.destroy_node()
        if peer is not None:
            peer.destroy_node()
        if context.ok():
            context.shutdown()
