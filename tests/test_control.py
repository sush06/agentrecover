import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

from agentrecover import train


def test_uniform_batches_keep_eval_schedule_and_server_step(monkeypatch):
    sdk = train.train_rl
    client = AsyncMock()
    client.status.return_value.step = 0
    dataset = Mock()
    dataset.batch.return_value = ["a", "b"]
    config = sdk.Config(params=train.SamplingParams(max_tokens=192, temperature=1.0),
                        group_size=2, loss=train.Dapo(), eval_every=2)
    batches = [[0, 0, 1, 1], [0, 1, 1, 1], [1]*4, [1, 1, 1, 0], [1]*4]
    episodes = [[SimpleNamespace(reward=r, metrics={}, stop_reason=None) for r in row] for row in batches]
    monkeypatch.setattr(train, "rollout", AsyncMock(side_effect=episodes))
    monkeypatch.setattr(sdk, "oldest", lambda _: None)
    monkeypatch.setattr(sdk, "evaluate", AsyncMock(return_value={"eval": 1}))
    update = AsyncMock(return_value=(object(), None))
    monkeypatch.setattr(sdk, "train_step", update)
    reports = []
    asyncio.run(train.train_control(client, Mock(), dataset, config, formatter=Mock(),
                                    steps=5, eval_tasks=["dev"], on_step=reports.append))
    assert dataset.batch.call_args_list == [call(i) for i in range(5)]
    assert [c.kwargs["step"] for c in update.await_args_list] == [0, 1]
    assert [r.metrics["updates"] for r in reports] == [0, 0, 1, 1, 2, 2]
    assert [r.step for r in reports if "eval" in r.metrics] == [0, 2, 4, 5]
