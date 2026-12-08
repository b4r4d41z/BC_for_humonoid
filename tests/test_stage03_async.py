from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from bc.contracts.sharpa import GROUPS, HIGH, JOINTS, LOW
from bc.contracts.vision import CAMERAS, PROPRIO_JOINTS
from bc.runtime import RuntimeConfig
from bc.runtime.action import InvalidAction, PolicyIdentity, fill_action
from bc.runtime.async_runtime import AsyncRuntime
from bc.runtime.inference import Prediction
from bc.runtime.observation import ObservationBuffer, decode_image

FIRST = 66_666_667
SECOND = 133_333_333


def message_rgb(pixel=0):
    return SimpleNamespace(encoding='rgb8', height=2, width=3, step=9, is_bigendian=0,
                           data=bytearray([pixel]*18))


def message_joints():
    return SimpleNamespace(name=list(reversed(PROPRIO_JOINTS)),
                           position=list(reversed(range(58))), velocity=list(range(58)))


@pytest.mark.parametrize('encoding,raw,expected', [
    ('rgb8', [1, 2, 3], [1, 2, 3]), ('bgr8', [1, 2, 3], [3, 2, 1]),
    ('rgba8', [1, 2, 3, 4], [1, 2, 3]), ('bgra8', [1, 2, 3, 4], [3, 2, 1]),
    ('mono8', [7], [7, 7, 7]),
])
def test_ros_image_decode_matches_bfm(encoding, raw, expected):
    msg = SimpleNamespace(encoding=encoding, height=2, width=1, step=len(raw)+1, is_bigendian=1,
                          data=bytes((raw+[99])*2))
    image = decode_image(msg)
    assert image.tolist() == [[expected], [expected]]
    assert image.dtype == np.uint8 and image.flags.owndata
    msg.data = msg.data[:-1]
    with pytest.raises(ValueError, match='data length'):
        decode_image(msg)


def test_snapshot_owns_images_and_orders_measured_joints():
    buffer = ObservationBuffer()
    joints = message_joints()
    buffer.receive('joints', joints, 1)
    rgb = message_rgb(11)
    for camera in CAMERAS:
        buffer.receive(camera, rgb, 1)
    joints.position[0] = -999
    rgb.data[:] = bytes(18)
    snapshot = buffer.capture(FIRST, lambda: 1.1)
    assert snapshot.observation['proprio'].shape == (116,)
    assert snapshot.observation['proprio'].dtype == np.float32
    assert snapshot.observation['proprio'].tolist() == list(range(58)) + list(reversed(range(58)))
    assert all(np.all(snapshot.observation[camera] == 11) for camera in CAMERAS)
    buffer.receive('head', rgb, 1.2)
    assert snapshot.observation['head'].max() == 11
    with pytest.raises(ValueError, match='read-only'):
        snapshot.observation['head'].fill(0)
    bad = message_joints()
    bad.name[0] = 'missing_joint'
    buffer.receive('joints', bad, 1.2)
    with pytest.raises(ValueError, match='missing'):
        buffer.capture(FIRST, lambda: 1.2)


def test_serialization_contract_and_stamp():
    message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace()))
    identity = PolicyIdentity()
    values = (np.asarray(LOW)+HIGH)/2 + .125
    values[3] = -.5
    stamp = 1_200_000_000
    identity.stamp(fill_action(values, message), stamp)
    assert message.left_arm_joint_names == list(JOINTS['left'])
    assert message.right_arm_joint_names == list(JOINTS['right'])
    assert message.producer_session_id and message.action_id == 1
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (1, 200_000_000)
    for group, indices in GROUPS.items():
        assert getattr(message, group+'_target') == values[indices].tolist()
    with pytest.raises(ValueError, match='Duplicate'):
        identity.stamp(message, stamp)
    for bad in (np.full(26, np.nan), np.asarray(HIGH)+1e-15, np.zeros(25)):
        with pytest.raises(InvalidAction):
            fill_action(bad, message)


def result():
    return Prediction(np.zeros(26, dtype=np.float32), (np.asarray(LOW)+HIGH)/2, {'inference': 1.0})


class GatedWorker:
    def __init__(self):
        self.started, self.finish = Event(), Event()
        self.observations = []
        self.threads = []
        self.output = result()

    def predict(self, snapshot):
        self.threads.append(get_ident())
        self.observations.append(snapshot)
        self.started.set()
        assert self.finish.wait(5), 'worker gate was not released'
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


@pytest.fixture
def scenario():
    engines = []
    def make(*, mode='closed-loop', with_observations=True, check=lambda: None, **options):
        worker = GatedWorker()
        now = SimpleNamespace(value=1.)
        published = []
        config = RuntimeConfig(checkpoint='fake.pt', mode=mode, **options)
        engine = AsyncRuntime(worker, config, clock=lambda: now.value, check_publishers=check,
                              publish=lambda action, ns: published.append((action, ns, get_ident())))
        engines.append((engine, worker))
        if with_observations:
            present(engine)
        engine.advance(0)
        return engine, worker, now, published
    yield make
    for engine, worker in engines:
        worker.finish.set()
        engine.close('test complete')


def present(engine, pixel=0):
    engine.receive('joints', message_joints())
    for camera in CAMERAS:
        engine.receive(camera, message_rgb(pixel))


@pytest.mark.parametrize('mode', ['shadow', 'closed-loop'])
def test_warmup_before_publishing_and_owner_thread(scenario, mode):
    checked = []
    engine, worker, _, published = scenario(mode=mode, warmup_ticks=1, check=lambda: checked.append(True),
                                             max_policy_steps=2)
    worker.finish.set()
    engine.advance(FIRST)
    engine.pending.future.result(5)
    engine.advance(83_333_333)
    assert engine.counts['warmup'] == 1 and not published and not checked
    engine.advance(SECOND)
    engine.pending.future.result(5)
    engine.advance(150_000_000)
    assert engine.reason == 'max_policy_steps'
    assert engine.counts['completed'] == 2
    assert len(published) == len(checked) == int(mode == 'closed-loop')
    assert engine.counts['shadow'] == int(mode == 'shadow')
    assert len(set(worker.threads)) == 1 and worker.threads[0] != get_ident()
    if published:
        assert published[0][1:] == (150_000_000, get_ident())


def test_missing_camera_and_joints_are_waiting(scenario):
    e, _, _, published = scenario(with_observations=False)
    e.advance(FIRST)
    assert set(e.report()['observation']['missing_sources']) == {'joints', *CAMERAS}
    for camera in ('head', 'left_wrist'):
        e.receive(camera, message_rgb())
    e.advance(SECOND)
    assert e.report()['observation']['missing_sources'] == ['joints', 'right_wrist']
    assert e.counts['missing_observations'] == 2 and e.counts['submitted'] == 0
    assert not published


def test_stale_and_skew_rejected_before_submission(scenario):
    engine, _, now, published = scenario(max_age_s=.01)
    now.value += .02
    with pytest.raises(ValueError, match='stale'):
        engine.advance(FIRST)
    assert engine.stopped and not published and engine.counts['rejected_observations'] == 1
    skewed, _, now, published = scenario(max_camera_skew_s=.01)
    now.value += .02
    skewed.receive('left_wrist', message_rgb())
    with pytest.raises(ValueError, match='skew'):
        skewed.advance(FIRST)
    assert skewed.stopped and not published and skewed.counts['submitted'] == 0


def test_slow_worker_cannot_queue_catch_up_and_expired_result_drops(scenario):
    e, worker, now, sent = scenario(warmup_ticks=0, max_policy_steps=6)
    e.advance(FIRST)
    assert worker.started.wait(5)
    now.value += .01
    present(e, 23)
    e.advance(SECOND)
    e.advance(400_000_000)
    assert len(worker.threads) == 1 and len(worker.observations) == 1
    assert worker.observations[0]['head'].max() == 0
    assert e.counts['busy_deadlines'] == 2 and e.counts['coalesced_periods'] == 3
    worker.finish.set()
    e.pending.future.result(5)
    e.advance(410_000_000)
    assert e.counts['expired'] == 1 and not sent
    e.advance(466_666_667)
    e.pending.future.result(5)
    e.advance(483_333_333)
    assert len(sent) == 1 and worker.observations[1]['head'].max() == 23


def test_old_snapshot_fails_even_after_refresh(scenario):
    engine, worker, now, published = scenario(warmup_ticks=0, max_age_s=.05)
    engine.advance(FIRST)
    assert worker.started.wait(5)
    now.value += .06
    present(engine)
    worker.finish.set()
    engine.pending.future.result(5)
    with pytest.raises(ValueError, match='stale'):
        engine.advance(83_333_333)
    assert not published and engine.stopped


def test_no_result_after_clock_reset_or_shutdown(scenario):
    engine, worker, _, published = scenario(warmup_ticks=0)
    engine.advance(FIRST)
    assert worker.started.wait(5)
    engine.advance(0)
    worker.finish.set()
    engine.close()
    engine.close()
    assert engine.reason == 'simulation_reset' and engine.counts['discarded'] == 1 and not published


def test_watchdog_observes_worker_error_and_clock_timeout(scenario):
    engine, worker, _, published = scenario(warmup_ticks=0)
    worker.output = RuntimeError('injected')
    worker.finish.set()
    engine.advance(FIRST)
    assert isinstance(engine.pending.future.exception(5), RuntimeError)
    with pytest.raises(RuntimeError, match='inference worker failed: injected'):
        engine.watchdog()
    assert not published and engine.counts['worker_failures'] == 1
    waiting, _, now, _ = scenario(with_observations=False)
    now.value += 2
    waiting.watchdog()
    assert waiting.reason == 'clock_progress_timeout'


def test_guard_before_publication_and_invalid_prediction_fail_closed(scenario):
    def competing():
        raise RuntimeError('competing publisher')

    e, worker, _, sent = scenario(warmup_ticks=0, check=competing)
    worker.finish.set()
    e.advance(FIRST)
    e.pending.future.result(5)
    with pytest.raises(RuntimeError, match='competing'):
        e.advance(83_333_333)
    assert e.stopped and not sent
    e, worker, _, sent = scenario(warmup_ticks=0)
    worker.output = Prediction(np.full(26, np.nan), result().physical, {})
    worker.finish.set()
    e.advance(FIRST)
    e.pending.future.result(5)
    with pytest.raises(ValueError, match='Invalid normalized action'):
        e.advance(83_333_333)
    assert e.stopped and e.counts['invalid_predictions'] == 1 and not sent


def test_late_publication_does_not_create_a_burst(scenario):
    engine, worker, _, sent = scenario(warmup_ticks=0, max_policy_steps=2)
    worker.finish.set()
    engine.advance(FIRST)
    engine.pending.future.result(5)
    engine.advance(132_000_000)
    engine.advance(SECOND)
    engine.pending.future.result(5)
    engine.advance(150_000_000)
    assert len(sent) == 1
    engine.advance(200_000_000)
    assert [row[1] for row in sent] == [132_000_000, 200_000_000]
