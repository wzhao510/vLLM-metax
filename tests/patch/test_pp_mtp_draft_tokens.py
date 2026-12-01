# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pickle
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm_metax.patch.bugfix.MRV2 import pp_mtp_draft_tokens


def _config(pp_size=2, async_scheduling=False, method="mtp"):
    return SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        speculative_config=SimpleNamespace(method=method),
    )


class _PendingOutput(AsyncModelRunnerOutput):
    def __init__(self, output):
        self.output = output

    def get_output(self):
        return self.output

    def get_kv_connector_output(self):
        return None


def test_sync_pp_drafts_follow_the_sampled_batch(monkeypatch):
    runner = object.__new__(GPUModelRunner)
    runner.vllm_config = _config()
    draft_snapshots = iter(
        [
            DraftTokenIds(["first", "partial", "stale"], [[11], [12], [13]]),
            DraftTokenIds(["second"], [[21]]),
        ]
    )
    monkeypatch.setattr(runner, "take_draft_token_ids", lambda: next(draft_snapshots))

    def runner_output(req_ids, sampled):
        return _PendingOutput(
            ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={req_id: idx for idx, req_id in enumerate(req_ids)},
                sampled_token_ids=sampled,
            )
        )

    pending = iter(
        [
            runner_output(["first", "partial", "stale"], [[1], [], [3]]),
            runner_output(["second"], [[2]]),
        ]
    )
    monkeypatch.setattr(
        pp_mtp_draft_tokens, "_original_sample_tokens", lambda *_: next(pending)
    )
    first = runner.sample_tokens(None)
    second = runner.sample_tokens(None)

    engine = object.__new__(EngineCore)
    engine.vllm_config = _config()
    engine.batch_queue = object()
    post_steps = []
    monkeypatch.setattr(
        pp_mtp_draft_tokens, "_original_post_step", lambda *_: post_steps.append(True)
    )
    engine.post_step(True)
    assert not post_steps

    scheduler = object.__new__(Scheduler)
    scheduler.requests = {
        req_id: SimpleNamespace(
            status=RequestStatus.RUNNING,
            num_stale_output_tokens=int(req_id == "stale"),
            num_in_flight_tokens=1,
            num_output_tokens=0,
            num_computed_tokens=32,
            num_tokens=32,
        )
        for req_id in ("first", "second", "partial", "stale")
    }
    calls = []

    def apply_samples(self, scheduler_output, model_output):
        for req_id, samples in zip(model_output.req_ids, model_output.sampled_token_ids):
            request = self.requests[req_id]
            request.num_in_flight_tokens = 0
            request.num_stale_output_tokens = 0
            request.num_output_tokens += len(samples)
            request.num_tokens += len(samples)
        calls.append("sampled")
        return {}

    def publish_drafts(drafts):
        calls.append(list(zip(drafts.req_ids, drafts.draft_token_ids)))

    monkeypatch.setattr(
        pp_mtp_draft_tokens, "_original_update_from_output", apply_samples
    )
    monkeypatch.setattr(scheduler, "update_draft_token_ids", publish_drafts)
    assert not calls
    for batch in (first, second):
        # The engine gets each output back from its worker through the RPC queue.
        output = pickle.loads(pickle.dumps(batch.get_output()))
        scheduler.update_from_output(SchedulerOutput.make_empty(), output)
    assert calls == ["sampled", [("first", [11])], "sampled", [("second", [21])]]


@pytest.mark.parametrize(
    "config",
    [_config(pp_size=1), _config(async_scheduling=True), _config(method="eagle3")],
)
def test_other_modes_delegate_post_step(monkeypatch, config):
    engine = object.__new__(EngineCore)
    engine.vllm_config = config
    engine.batch_queue = object()
    calls = []
    monkeypatch.setattr(
        pp_mtp_draft_tokens, "_original_post_step", lambda _, executed: calls.append(executed)
    )
    engine.post_step(True)
    assert calls == [True]
