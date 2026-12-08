"""Decoupled-v4 evaluation. Only act() runs outside the single ROS executor."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from bfm.data.policy_time import SimPolicyClock
from .evaluation import Evaluation

NS = 1_000_000_000
CLOCK_TIMEOUT_S = 2.0


@dataclass
class WorkerResult:
    started: float
    finished: float
    action: object
    profile: dict
    error: Optional[Exception]


class AsyncEvaluation(Evaluation):
    def __init__(self, runtime, buffer, logger, **options):
        if (options.get('control_contract_version') != 4 or
                options.get('control_architecture') != 'decoupled_teleoperation_v1'):
            raise ValueError('Asynchronous evaluation requires decoupled v4')
        super().__init__(runtime, buffer, logger, **options)
        self.scheduler = SimPolicyClock(15)
        self.last_progress = self.clock()
        self.generation = 1
        self.last_publish_ns = None
        self.future = self.snapshot = self.row = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bfm-inference')
        self.reason = None
        self.closed = False
        logger.summary.update(runtime_mode='asynchronous', scheduler_deadlines=0,
                              coalesced_clock_periods=0, submitted_requests=0, completed_requests=0,
                              busy_deadlines=0, expired_results=0, discarded_results=0,
                              worker_exceptions=0, effective_publication_hz_sim=0.0,
                              clock_progress_timeout_s=CLOCK_TIMEOUT_S)

    def _infer(self, snapshot):
        start = self.clock()
        try:
            action = self.runtime.act(dict(snapshot.observation))
        except Exception as exc:
            return WorkerResult(start, self.clock(), None, {}, exc)
        return WorkerResult(start, self.clock(), action, dict(getattr(self.runtime, 'last_profile', {})), None)

    def stop(self, reason, *, invalid_observation=False):
        if not self.stopped:
            self.reason = reason
            self.generation += 1
            self.stopped = True
            self.logger.summary['invalid_stale_observations'] += int(invalid_observation)

    def _health(self, row, now, *, original=False):
        diagnostics = (self.buffer.describe(self.snapshot.receive_times, now) if original
                       else self.buffer.diagnostics(now))
        if original:
            row['original_ages_at_decision_s'] = diagnostics['source_ages_s']
        else:
            row['current_stream_ages_s'] = diagnostics['source_ages_s']
        row.update(diagnostics)
        row['observation_valid'] = False
        row['observation_valid'] = self.buffer.validate(diagnostics)
        return row['observation_valid']

    def _deadline(self, ns, row):
        summary = self.logger.summary
        try:
            if not self._health(row, self.clock()):
                if self.ready > self.warmup_ticks or self.future is not None:
                    raise RuntimeError('Missing observations after activation')
                self.ready = 0
            elif self.future is not None:
                summary['busy_deadlines'] += 1
                row.update(publication_status='busy', active_request_id=self.snapshot.request_id)
            else:
                row['observation_valid'] = False
                snapshot = self.buffer.capture(request_id=summary['submitted_requests']+1,
                                               generation=self.generation, simulation_ns=ns, clock=self.clock)
                if snapshot is None:
                    raise RuntimeError('Missing observations at capture')
                row['observation_valid'] = True
                now = snapshot.created_at
                diagnostics = self.buffer.describe(snapshot.receive_times, now)
                row.update(diagnostics, request_id=snapshot.request_id, request_simulation_ns=ns,
                           snapshot_monotonic_s=now, receive_monotonic_s=dict(snapshot.receive_times),
                           snapshot_ages_s=diagnostics['source_ages_s'])
                self.future = self.executor.submit(self._infer, snapshot)
                self.snapshot, self.row = snapshot, row
                summary['submitted_requests'] += 1
                return
        except Exception as exc:
            row.update(publication_status='failed', error=str(exc))
            self.logger.record(row)
            raise
        self.logger.record(row)

    def _take_result(self):
        # Called only after done(), or after joining the worker during close().
        result = self.future.result()
        self.future = None
        self.logger.summary['completed_requests'] += 1
        self.row.update(result.profile, inference_start_monotonic_s=result.started,
                        inference_completion_monotonic_s=result.finished,
                        inference_latency_s=result.finished-result.started,
                        inference_precision=getattr(self.runtime, 'precision', 'fp32'))
        if result.error is not None:
            self.logger.summary['worker_exceptions'] += 1
            self.row.update(error=f'{type(result.error).__name__}: {result.error}')
        return result

    def _expired(self, ns):
        # Compare integers against the original *nominal* rational deadline.
        return (ns-self.scheduler.origin)*self.scheduler.hz > (self.row['deadline_index']+1)*NS

    def _validate_decision(self, row, snapshot):
        now = self.clock()
        row['decision_monotonic_s'] = now
        if self.stopped or snapshot.generation != self.generation:
            raise RuntimeError('Inference result invalidated before publication')
        if now-self.last_progress >= CLOCK_TIMEOUT_S:
            raise RuntimeError('clock_progress_timeout')
        if not self._health(row, now) or not self._health(row, now, original=True):
            raise RuntimeError('Missing observations at decision')
        return now

    def _finish(self, ns, publish, check_publishers, prepare_message):
        if self.future is None or not self.future.done():
            return
        expired = self._expired(ns)
        # A late result followed by an early one must not create a publication burst.
        if (self.last_publish_ns is not None and not expired and
                (ns-self.last_publish_ns+1)*self.scheduler.hz < NS and
                self.future.result().error is None):
            return
        result = self._take_result()
        row, snapshot = self.row, self.snapshot
        try:
            if result.error is not None:
                raise RuntimeError('Inference worker failed') from result.error
            if self.stopped or snapshot.generation != self.generation:
                self.logger.summary['discarded_results'] += 1
                row['publication_status'] = 'discarded'
                return
            row.update(decision_simulation_ns=ns, result_delay_sim_s=(ns-snapshot.simulation_ns)/NS)
            if expired:
                now = self.clock()
                row.update(decision_monotonic_s=now, current_stream_ages_s=self.buffer.diagnostics(now)['source_ages_s'],
                           original_ages_at_decision_s=self.buffer.describe(snapshot.receive_times, now)['source_ages_s'])
                self.logger.summary['expired_results'] += 1
                row['publication_status'] = 'expired'
                if self.ready < self.warmup_ticks:
                    self.ready = 0
                return
            applied = self.prepare_action(result.action, snapshot.observation, row)

            def checked_publish(physical):
                message = prepare_message(physical)
                check_publishers()
                now = self._validate_decision(row, snapshot)
                publication = publish(message)
                row.update(publication_monotonic_s=now,
                           original_ages_at_publication_s=row['original_ages_at_decision_s'],
                           end_to_end_wall_s=now-snapshot.created_at)
                return publication

            warmup = self.ready < self.warmup_ticks
            if warmup or self.mode == 'shadow':
                self._validate_decision(row, snapshot)
            row['warmup'] = warmup
            self.finish_action(applied, row, checked_publish)
            if row['published']:
                self.last_publish_ns = ns
                row['publication_simulation_ns'] = ns
        except Exception as exc:
            row.update(publication_status='failed')
            row.setdefault('error', str(exc))
            raise
        finally:
            self.logger.record(row)
            self.row = self.snapshot = None

    def watchdog(self):
        """Steady timer also observes errors when /clock is absent or repeating."""
        if self.stopped:
            return
        if self.future is not None and self.future.done() and self.future.result().error is not None:
            result = self._take_result()
            self.row['publication_status'] = 'failed'
            self.logger.record(self.row)
            self.row = self.snapshot = None
            self.stop(f'worker failure: {result.error}')
            raise RuntimeError('Inference worker failed') from result.error
        if self.clock()-self.last_progress >= CLOCK_TIMEOUT_S:
            self.stop('clock_progress_timeout')

    def advance(self, ns, publish, check_publishers, prepare_message):
        if self.stopped:
            return
        try:
            previous = self.scheduler.last_ns
            if previous is not None and ns < previous:
                self.stop('simulation_reset')
                return
            self.watchdog()  # Also catches a long gap immediately before a resumed clock.
            if self.stopped or ns == previous:
                return
            self.last_progress = self.clock()
            before = self.scheduler.index
            deadline = self.scheduler.advance(ns)
            row = None
            if deadline and self.steps < self.maximum:
                self.steps += 1
                summary = self.logger.summary
                summary['scheduler_deadlines'] += 1
                skipped = self.scheduler.index-before-1
                summary['coalesced_clock_periods'] += skipped
                row = self.tick_row()
                row.update(runtime_mode='asynchronous', deadline_clock_ns=ns,
                           deadline_index=self.scheduler.index-1, coalesced_clock_periods=skipped,
                           generation=self.generation)
            try:
                self._finish(ns, publish, check_publishers, prepare_message)
            except Exception:
                if row is not None:
                    row.update(publication_status='stopped_before_submission', observation_valid=None)
                    self.logger.record(row)
                raise
            if row is not None:
                self._deadline(ns, row)
            if self.steps >= self.maximum and (self.future is None or self._expired(ns)):
                self.stop('max_policy_steps')
        except Exception as exc:
            self.stop(f'{type(exc).__name__}: {exc}')
            raise

    def close(self, reason):
        """Owner joins normally completing native inference before releasing ROS/model resources."""
        if self.closed:
            return
        self.stop(reason)
        self.executor.shutdown(wait=True)
        self.closed = True
        error = None
        if self.future is not None:
            result = self._take_result()
            if self.reason == 'max_policy_steps' and self._expired(self.scheduler.last_ns):
                self.logger.summary['expired_results'] += 1
                self.row.update(publication_status='expired', decision_simulation_ns=self.scheduler.last_ns)
            else:
                self.logger.summary['discarded_results'] += 1
                self.row.update(publication_status='discarded', discard_reason=self.reason)
            self.logger.record(self.row)
            self.row = self.snapshot = None
            error = result.error
        summary = self.logger.summary
        summary.update(simulation_origin_ns=self.scheduler.origin, last_simulation_ns=self.scheduler.last_ns)
        if self.scheduler.origin is not None and self.scheduler.last_ns > self.scheduler.origin:
            summary['effective_publication_hz_sim'] = (summary['published_policy_steps']*NS /
                                                       (self.scheduler.last_ns-self.scheduler.origin))
        self.logger.close(self.reason)
        if error is not None:
            raise RuntimeError('Inference worker failed during shutdown') from error
