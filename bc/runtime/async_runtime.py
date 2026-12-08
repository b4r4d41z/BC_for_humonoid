"""BFM-compatible simulation deadlines with one single-flight BC worker."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import numpy as np

from bc.data.policy_time import SimPolicyClock
from .action import InvalidAction, NS, validate_physical
from .observation import ObservationBuffer, Snapshot


@dataclass
class _Request:
    snapshot: Snapshot
    deadline: int
    future: object


class AsyncRuntime:
    """Only inference executes off the ROS executor. Publication stays on its owner."""

    def __init__(self, runtime, config, *, publish=None, check_publishers=None, clock=time.monotonic):
        if config.mode == 'closed-loop' and (publish is None or check_publishers is None):
            raise ValueError('Closed-loop requires a publisher and a publisher-authority check')
        self.runtime = runtime
        self.config = config
        self.publish = publish if config.mode == 'closed-loop' else None
        self.check_publishers = check_publishers if config.mode == 'closed-loop' else None
        self.clock = clock
        self.buffer = ObservationBuffer(config.max_age_s, config.max_camera_skew_s)
        self.scheduler = SimPolicyClock(config.policy_hz)
        self.started_at = self.last_progress = clock()
        self.last_publish_ns = None
        self.ready = 0
        self.pending = None
        self.reason = None
        self.closed = False
        self.counts = Counter({key: 0 for key in (
            'deadlines', 'coalesced_periods', 'missing_observations', 'rejected_observations',
            'busy_deadlines', 'submitted', 'completed', 'expired', 'discarded',
            'worker_failures', 'invalid_predictions', 'warmup', 'shadow', 'published',
        )})
        self.last_result = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bc-inference')

    @property
    def stopped(self):
        return self.reason is not None

    def stop(self, reason):
        if not self.stopped:
            self.reason = reason

    def receive(self, source, message):
        if self.stopped:
            return
        try:
            self.buffer.receive(source, message, self.clock())
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            self.counts['rejected_observations'] += 1
            self.stop(f'observation callback failed: {exc}')
            raise

    def _health(self, diagnostic):
        try:
            return self.buffer.validate(diagnostic)
        except ValueError:
            self.counts['rejected_observations'] += 1
            raise

    def _expired(self, request, ns):
        return (ns-self.scheduler.origin) * self.scheduler.hz > (request.deadline+1) * NS

    def _take(self):
        request, self.pending = self.pending, None
        self.counts['completed'] += 1
        try:
            return request.future.result()
        except Exception as exc:
            self.counts['worker_failures'] += 1
            self.counts['invalid_predictions'] += int(isinstance(exc, InvalidAction))
            self.stop(f'inference worker failed: {exc}')
            raise RuntimeError(self.reason) from exc

    def watchdog(self):
        if self.stopped:
            return
        if self.pending is not None and self.pending.future.done() and self.pending.future.exception() is not None:
            self._take()
        if self.clock() - self.last_progress >= self.config.clock_timeout_s:
            self.stop('clock_progress_timeout')

    def _decide(self, ns):
        request = self.pending
        if request is None or not request.future.done():
            return
        expired = self._expired(request, ns)
        # The next valid completion may follow a late publication. Preserve the
        # upstream minimum publication interval without queueing another request.
        if (not expired and self.last_publish_ns is not None
                and (ns-self.last_publish_ns+1) * self.scheduler.hz < NS
                and request.future.exception() is None):
            return
        prediction = self._take()
        snapshot = request.snapshot
        now = self.clock()
        self.last_result = {
            'timings_ms': prediction.timings_ms,
            'snapshot_simulation_ns': snapshot.simulation_ns,
            'decision_simulation_ns': ns,
            'result_delay_sim_s': (ns-snapshot.simulation_ns) / NS,
            'snapshot_to_decision_ms': (now-snapshot.captured_at) * 1000,
            'status': 'rejected',
        }
        if expired:
            self.last_result['status'] = 'expired'
            self.counts['expired'] += 1
            if self.ready < self.config.warmup_ticks:
                self.ready = 0
            return
        try:
            action = np.asarray(prediction.normalized)
            if action.shape != (26,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
                raise ValueError('Invalid normalized action')
            physical = validate_physical(prediction.physical)
        except (ValueError, TypeError) as exc:
            self.counts['invalid_predictions'] += 1
            raise ValueError(f'Invalid inference result: {exc}') from exc
        warmup = self.ready < self.config.warmup_ticks
        if not warmup and self.publish is not None:
            self.check_publishers()
        now = self.clock()
        original = self.buffer.describe(snapshot.received_at, now)
        if now-self.last_progress >= self.config.clock_timeout_s:
            self.stop('clock_progress_timeout')
            return
        if not self._health(self.buffer.diagnostics(now)) or not self._health(original):
            self.counts['rejected_observations'] += 1
            raise ValueError('Missing observations at decision')
        self.ready += 1
        if warmup:
            status = 'warmup'
        elif self.publish is None:
            status = 'shadow'
        else:
            self.publish(physical, ns)
            self.last_publish_ns = ns
            status = 'published'
        self.counts[status] += 1
        self.last_result.update(status=status, original_observation=original,
                                snapshot_to_decision_ms=(now-snapshot.captured_at)*1000,
                                oldest_observation_to_decision_ms=max(original['source_ages_s'].values())*1000)

    def _submit(self, ns):
        if not self._health(self.buffer.diagnostics(self.clock())):
            self.counts['missing_observations'] += 1
            if self.ready > self.config.warmup_ticks or self.pending is not None:
                self.counts['rejected_observations'] += 1
                raise ValueError('Missing observations after activation')
            self.ready = 0
            return
        if self.pending is not None:
            self.counts['busy_deadlines'] += 1
            return
        try:
            snapshot = self.buffer.capture(ns, self.clock)
            if snapshot is None:
                raise ValueError('Missing observations at capture')
        except ValueError:
            self.counts['rejected_observations'] += 1
            raise
        future = self.executor.submit(self.runtime.predict, snapshot.observation)
        self.pending = _Request(snapshot, self.scheduler.index-1, future)
        self.counts['submitted'] += 1

    def advance(self, ns):
        if self.stopped:
            return
        try:
            if type(ns) is not int or ns < 0:
                raise ValueError('Invalid simulation clock')
            previous = self.scheduler.last_ns
            if previous is not None and ns < previous:
                self.stop('simulation_reset')
                return
            self.watchdog()
            if self.stopped or ns == previous:
                return
            self.last_progress = self.clock()
            before = self.scheduler.index
            due = self.scheduler.advance(ns) and self.counts['deadlines'] < self.config.max_policy_steps
            if due:
                self.counts['deadlines'] += 1
                self.counts['coalesced_periods'] += self.scheduler.index-before-1
            self._decide(ns)
            if self.stopped:
                return
            if due:
                self._submit(ns)
            if self.counts['deadlines'] >= self.config.max_policy_steps and (
                    self.pending is None or self._expired(self.pending, ns)):
                self.stop('max_policy_steps')
        except Exception as exc:
            self.stop(f'{type(exc).__name__}: {exc}')
            raise

    def report(self):
        now = self.clock()
        wall_s = now - self.started_at
        first, last = self.scheduler.origin, self.scheduler.last_ns
        sim_s = (last-first) / NS if first is not None else 0
        return {
            'mode': self.config.mode, 'reason': self.reason, 'counts': dict(self.counts),
            'policy_hz': self.config.policy_hz, 'declared_physics_hz': self.config.physics_hz,
            'simulation_elapsed_s': sim_s, 'wall_elapsed_s': wall_s,
            'inference_hz_wall': self.counts['completed'] / wall_s if wall_s > 0 else 0.,
            'inference_hz_sim': self.counts['completed'] / sim_s if sim_s > 0 else 0.,
            'published_hz_wall': self.counts['published'] / wall_s if wall_s > 0 else 0.,
            'published_hz_sim': self.counts['published'] / sim_s if sim_s > 0 else 0.,
            'observation': self.buffer.diagnostics(now), 'last_result': self.last_result,
        }

    def close(self, reason='shutdown'):
        if self.closed:
            return
        self.stop(reason)
        self.executor.shutdown(wait=True)
        self.closed = True
        if self.pending is not None:
            request = self.pending
            self._take()
            key = ('expired' if self.reason == 'max_policy_steps'
                   and self._expired(request, self.scheduler.last_ns) else 'discarded')
            self.counts[key] += 1
