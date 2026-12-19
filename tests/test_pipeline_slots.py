"""Bounded local compute and remote waits through the same runtime slot interface."""

import threading
import unittest

from remoteworker.pipeline.slots import Slots


class PipelineSlots(unittest.TestCase):
    def test_next_sampling_runs_during_previous_decode_and_context_is_restored(self):
        state = {"prompt": None}
        slots = Slots(lambda job: dict(state), lambda job, saved: state.update(saved))
        decoding = threading.Event()
        sampled = threading.Event()
        results = []
        failures = []

        def first():
            try:
                with slots.lock, slots.job("A", object()):
                    state["prompt"] = "A"

                    def decode():
                        decoding.set()
                        if not sampled.wait(2):
                            raise RuntimeError("Next sampling blocked by remote decode")
                        return "decoded-A"

                    results.append(slots.remote(decode))
                    self.assertEqual(state["prompt"], "A")
            except BaseException as exc:
                failures.append(exc)

        def second():
            if not decoding.wait(2):
                failures.append(RuntimeError("Decode never started"))
                return
            with slots.lock, slots.job("B", object()):
                state["prompt"] = "B"
                self.assertEqual(len(slots.status()["jobs"]), 2)
                self.assertEqual(slots.status()["local_prompt_id"], "B")
                sampled.set()

        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(failures, [])
        self.assertEqual(results, ["decoded-A"])
        self.assertEqual(slots.status()["jobs"], [])

    def test_remote_failure_reacquires_local_slot_before_unwinding(self):
        restored = []
        slots = Slots(
            lambda job: "saved",
            lambda job, value: restored.append((job.prompt_id, value)),
        )
        with slots.lock, slots.job("A", None):
            with self.assertRaisesRegex(ValueError, "remote failed"):
                slots.remote(lambda: (_ for _ in ()).throw(ValueError("remote failed")))
            self.assertTrue(slots.lock.locked())
            self.assertEqual(slots.status()["local_prompt_id"], "A")
        self.assertEqual(restored, [("A", "saved")])

    def test_cpu_tail_finishes_at_checkpoint_before_sampling_continues(self):
        self.check_cpu_handoff()

    def test_cpu_tail_restore_failure_wakes_parked_sampler(self):
        self.check_cpu_handoff(restore_failure=True)

    def test_cancelled_cpu_tail_wakes_parked_sampler(self):
        self.check_cpu_handoff(cancel=True)

    def check_cpu_handoff(self, *, restore_failure=False, cancel=False):
        state = {"prompt": None}
        ready, remote, sampling, finished = (threading.Event() for _ in range(4))
        failures, captures, order = [], [], []

        def restore(job, saved):
            if job.prompt_id == "A" and restore_failure:
                raise ValueError("restore failed")
            state.update(saved)

        slots = Slots(lambda job: dict(state), restore, capture_yield=lambda job: captures.append(job.prompt_id) or dict(state))
        original = slots.state

        class ReadySignal:
            def __getattr__(self, key):
                return getattr(original, key)

            def completed(self, job):
                original.completed(job)
                ready.set()

        slots.state = ReadySignal()

        def first():
            try:
                with slots.lock, slots.job("A", None) as job:
                    state["prompt"] = "A"
                    job.cpu_tail = True

                    def decode():
                        remote.set()
                        self.assertTrue(sampling.wait(2))
                        return "image"

                    slots.remote(decode)
                    self.assertEqual(state["prompt"], "A")
                    self.assertEqual(slots.ready, 1, "parked sampler must prevent new admission")
                    if cancel:
                        job.cancel.set()
                    order.append("A cancelled" if job.cancel.is_set() else "A saved")
            except BaseException as error:
                failures.append(error)
            finally:
                finished.set()

        def second():
            try:
                self.assertTrue(remote.wait(2))
                with slots.lock, slots.job("B", None):
                    state["prompt"] = "B"
                    sampling.set()
                    self.assertTrue(ready.wait(2))
                    self.assertTrue(slots.checkpoint(lambda: order.append("sync")))
                    self.assertEqual(state["prompt"], "B")
                    self.assertTrue(finished.wait(2))
                    self.assertEqual(slots.active, "B")
                    order.append("B sampled")
            except BaseException as error:
                failures.append(error)

        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(captures, ["B"])
        self.assertEqual(order[0], "sync")
        self.assertEqual(order[-1], "B sampled")
        self.assertEqual([str(error) for error in failures], ["restore failed"] if restore_failure else [])
        self.assertEqual(slots.ready, 0)
        self.assertEqual(slots.status()["jobs"], [])

    def test_checkpoint_skips_unsafe_tail_and_preserves_slot_on_handoff_failure(self):
        slots = Slots(lambda job: {}, lambda job, saved: None)
        with slots.lock, slots.job("B", None) as job:
            from remoteworker._native import Job

            target = Job("A", None)
            slots.state.suspend(job)
            slots.state.start(target)
            slots.state.suspend(target)
            slots.state.completed(target)
            slots.state.completed(job)
            slots.state.reenter(job)
            slots.state.resume(job)
            self.assertFalse(slots.checkpoint(lambda: self.fail("unsafe tail synchronized")))
            target.cpu_tail = True
            with self.assertRaisesRegex(ValueError, "sync failed"):
                slots.checkpoint(lambda: (_ for _ in ()).throw(ValueError("sync failed")))
            self.assertEqual(slots.active, "B")
            self.assertTrue(slots.lock.locked())
            target.finished.wait = lambda: (_ for _ in ()).throw(ValueError("wait failed"))
            with self.assertRaisesRegex(ValueError, "wait failed"):
                slots.checkpoint(lambda: None)
            self.assertEqual(slots.active, "B")
            self.assertEqual(slots.ready, 1, "failed wait must retain the target ready reservation")
            self.assertTrue(slots.lock.locked())
            slots.state.finish(target)


class ModelReuseTests(unittest.TestCase):
    def test_same_signature_reuses_model_but_different_lora_signature_misses(self):
        from remoteworker.pipeline.reuse import ModelReuse

        class Model:
            pass

        reuse = ModelReuse()
        model = Model()
        reuse.remember(("Loader", "lora-A"), [[model], [None]])
        self.assertIs(reuse.recall(("Loader", "lora-A"))[0][0], model)
        self.assertIsNone(reuse.recall(("Loader", "lora-B")))

    def test_weak_entries_do_not_pin_models_or_bypass_native_eviction(self):
        import gc

        from remoteworker.pipeline.reuse import ModelReuse

        class Model:
            pass

        reuse = ModelReuse()
        model = Model()
        reuse.remember("model", [[model]])
        del model
        gc.collect()
        self.assertIsNone(reuse.recall("model"))


class PipelineUX(unittest.TestCase):
    def test_pipeline_status_identifies_local_and_remote_jobs(self):
        from web_harness import run_web

        run_web("""
            import assert from "node:assert/strict";
            import {schedulerText} from "./custom/web/scheduler_view.js";
            const result=schedulerText({}, {enabled:true,local_prompt_id:"BBBBBBBB",jobs:[
              {prompt_id:"AAAAAAAA",phase:"remote"},{prompt_id:"BBBBBBBB",phase:"local"}]});
            assert.match(result.title,/병행/);
            assert.match(result.timing,/AAAAAAAA.*원격/);
            assert.match(result.timing,/BBBBBBBB.*로컬/);
            assert.match(schedulerText({}, {enabled:true,admission:"ram_pressure",jobs:[]}).title,/메모리/);
        """)
