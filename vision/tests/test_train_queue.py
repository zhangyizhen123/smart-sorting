import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_queue as tq  # noqa: E402


class FakeMachine:
    def __init__(self, root):
        self.root, self.ac, self.pause, self.busy, self.lowmem = root, True, False, False, False
        self.alive, self.reports, self.calls, self.activity = set(), set(), [], None

    def mains(self): return self.ac
    def gpu_busy(self): return self.busy
    def memory_low(self): return self.lowmem
    def paused(self): return self.pause

    def start(self, job, config):
        self.calls.append(('start', job)); self.alive.add(job)

    def running(self, job): return job in self.alive

    def stop(self, job):
        self.calls.append(('stop', job)); self.alive.discard(job)

    def finished(self, config): return config in self.reports

    def last_activity(self, job, config):
        import time
        return time.time() if self.activity is None else self.activity


class TrainQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ('a', 'b'):
            path = self.root / f'configs/{name}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'name': name, 'output': f'runs/experiments/{name}'}), encoding='utf-8')
            tq.add(self.root, f'configs/{name}.json')
        self.m = FakeMachine(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def states(self):
        return [e['state'] for e in tq.load(self.root)]

    def test_runs_jobs_in_order_only_on_mains_power(self):
        self.m.ac = False
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'idle')
        self.m.ac = True
        self.assertEqual(tq.tick(self.root, self.m)['job'], 'a')
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'running')
        self.m.alive.clear(); self.m.reports.add('configs/a.json')
        decision = tq.tick(self.root, self.m)
        self.assertEqual(self.states(), ['done', 'running'])
        self.assertEqual(decision['job'], 'b')

    def test_unplugging_stops_job_and_plugging_in_resumes_it(self):
        tq.tick(self.root, self.m)
        self.m.ac = False
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'stopped')
        self.assertEqual(self.states(), ['pending', 'pending'])
        self.assertEqual(tq.load(self.root)[0]['failures'], 0)      # a pause is not a failure
        self.m.ac = True
        tq.tick(self.root, self.m)
        self.assertEqual(self.m.calls, [('start', 'queue_a'), ('stop', 'queue_a'), ('start', 'queue_a')])

    def test_pause_file_and_busy_gpu_hold_the_queue(self):
        self.m.busy = True
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'gpu_busy')
        self.m.busy = False
        tq.tick(self.root, self.m)
        self.m.pause = True
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'stopped')
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'idle')

    def test_job_that_keeps_dying_is_marked_failed(self):
        for _ in range(tq.MAX_FAILURES):
            tq.tick(self.root, self.m)
            self.m.alive.clear()
        tq.tick(self.root, self.m)
        self.assertEqual(self.states()[0], 'failed')
        tq.retry(self.root, 'a')
        self.assertEqual(self.states()[0], 'pending')

    def test_duplicate_and_missing_configs_are_refused(self):
        with self.assertRaises(ValueError):
            tq.add(self.root, 'configs/a.json')
        with self.assertRaises(FileNotFoundError):
            tq.add(self.root, 'configs/none.json')

    def test_gpu_parsing_ignores_desktop_programs_and_uses_load_and_memory(self):
        self.assertEqual(tq.parse_gpu(['3, 5134, 8151', 'bad line', '5, 5200, 8151']), ([3, 5], 2951))
        self.assertEqual(tq.parse_gpu([]), ([], 0))

    def test_hung_job_is_stopped_and_counted(self):
        tq.tick(self.root, self.m)
        self.m.activity = 0.0
        tq.tick(self.root, self.m)                       # stops the hung job and starts it again
        entry = tq.load(self.root)[0]
        self.assertEqual([h['event'] for h in entry['history']][-2:], ['stalled', 'started'])
        self.assertEqual(self.m.calls[1:], [('stop', 'queue_a'), ('start', 'queue_a')])
        self.assertEqual(entry['failures'], 1)

    def test_job_environment_reads_env_json(self):
        (self.root / 'runs/queue').mkdir(parents=True, exist_ok=True)
        (self.root / 'runs/queue/env.json').write_text(json.dumps({'TEMP': 'D:/sorting/tmp'}))
        env = tq.Machine(self.root).job_env()
        self.assertEqual((env['TEMP'], env['PYTHONUTF8']), ('D:/sorting/tmp', '1'))

    def test_low_host_memory_waits_and_cancelled_jobs_never_run(self):
        self.m.lowmem = True
        self.assertEqual(tq.tick(self.root, self.m)['action'], 'host_memory_low')
        self.m.lowmem = False
        tq.cancel(self.root, 'a')
        self.assertEqual(tq.tick(self.root, self.m)['job'], 'b')

    def test_concurrent_tick_is_skipped(self):
        lock = self.root / 'runs/queue/tick.lock'
        lock.write_text('1')
        self.assertEqual(tq.locked_tick(self.root, self.m)['action'], 'skipped_locked')


if __name__ == '__main__':
    unittest.main()
