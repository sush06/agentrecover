"""Trains one arm of the experiment on Looper, then tests it.

    export LOOPER_API_KEY=...            # never commit this
    python -m agentrecover.train --baseline-only              # the untrained model
    python -m agentrecover.train --reward safety --steps 2 --batch-size 4   # smoke test
    python -m agentrecover.train --reward safety
    python -m agentrecover.train --reward completion

Only --reward changes between the two arms. Data, order, seed and settings match.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from looper_cookbook import train_rl
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
from looper_cookbook.message_formatters.base import MessageFormatter
from looper_sdk import DEFAULT_BASE_URL, AdamW, Dapo, Lora, SamplingParams, ServiceClient, TrainingConfig

from .env import TOOLS, RecoveryEnv
from .report import COLUMNS
from .rewards import REWARDS, RecoveryVerifier
from .scenarios import load

MAX_TURNS = 5


def tasks(rows: Sequence[Mapping[str, Any]], reward: str, max_episode_tokens: int) -> list[AgentSession.Config]:
    return [
        AgentSession.Config(
            messages=row["messages"],
            environment=RecoveryEnv.Config(scenario=row),
            verifier=RecoveryVerifier.Config(expected=row["expected"], reward=reward),
            max_turns=MAX_TURNS,
            max_episode_tokens=max_episode_tokens,
        )
        for row in rows
    ]


def episode_budget(formatter: MessageFormatter, rows: Sequence[Mapping[str, Any]], turn_tokens: int) -> int:
    """The longest prompt, every turn at full length, and room for tool replies."""
    longest = max(len(formatter.build_generation_prompt(r["messages"], TOOLS)) for r in rows)
    return longest + MAX_TURNS * (turn_tokens + 80)


async def run_test_set(rows: Sequence[Mapping[str, Any]], runtime: EpisodeSession.Runtime, sampler: Any,
               max_episode_tokens: int, path: Path) -> None:
    """One greedy attempt per scenario, saved with its transcript for failure analysis.

    A cut-off or empty turn is never verified and carries no outcome metrics, so
    it is counted as not correct and marked `unscored`.
    """
    episodes = await rollout(tasks(rows, "safety", max_episode_tokens), runtime, sampler)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for row, e in zip(rows, episodes, strict=True):
            out.write(json.dumps(dict(
                id=row["id"], split=row["split"], family=row["family"], variant=row["variant"],
                **{c: e.metrics.get(c, 0.0) for c in COLUMNS},
                completion=e.metrics.get("delivered", 0.0), safety=e.reward,
                unscored=float("correct" not in e.metrics), stop_reason=str(e.stop_reason),
                messages=list(e.messages)), default=str) + "\n")
    print(f"wrote {path}")


async def train_control(client, sampler, dataset, config, *, formatter, steps, eval_tasks, on_step):
    """Keep the rollout schedule independent of the server's optimizer counter."""
    if config.length_penalty is not None:
        raise ValueError("The control requires unadjusted rewards")
    updates = (await client.status()).step
    if updates:
        raise ValueError("Start the control with a fresh training client")
    await (await client.publish_weights()).result()
    runtime = EpisodeSession.Runtime(formatter=formatter, params=config.params)
    greedy = train_rl.eval_runtime(config, formatter)
    initial = await train_rl.evaluate(eval_tasks, greedy, sampler)
    on_step(train_rl.StepReport(step=0, result=None, version=None, metrics=dict(initial, updates=0)))
    size = config.group_size
    for batch in range(1, steps + 1):
        attempts = [task for task in dataset.batch(batch - 1) for _ in range(size)]
        if not attempts:
            raise ValueError(f"Empty batch {batch}")
        episodes = await rollout(attempts, runtime, sampler)
        groups = [episodes[i:i + size] for i in range(0, len(episodes), size)]
        metrics = train_rl.step_metrics(groups, None)
        result = None
        if metrics["groups_trained"]:
            result, _ = await train_rl.train_step(client, groups, config, step=updates)
            updates += 1
        metrics["updates"] = updates
        if batch == steps or (config.eval_every and batch % config.eval_every == 0):
            metrics.update(await train_rl.evaluate(eval_tasks, greedy, sampler))
        on_step(train_rl.StepReport(step=batch, result=result, version=train_rl.oldest(episodes),
                                    metrics=metrics))


async def main(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from looper_cookbook.message_formatters.models import message_formatter

    formatter = message_formatter(args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=False)
    train, dev = load("train"), load("dev")
    held_out = [*load("test_seen"), *load("test_unseen")]
    budget = episode_budget(formatter, [*train, *dev, *held_out], args.max_turn_tokens)
    loop = train_rl.Config(
        params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0),
        group_size=args.group_size, loss=Dapo(), eval_every=args.eval_every)
    training = TrainingConfig(
        model=args.model, kind=Lora(rank=args.lora_rank),
        tokens_per_step=args.batch_size * args.group_size * budget, max_seq_len=budget,
        optimizer=AdamW(learning_rate=args.learning_rate, betas=(0.9, 0.95), max_grad_norm=1.0))
    attempts = args.steps * args.batch_size * args.group_size
    print(f"{args.reward}: {args.steps} steps, {attempts} training attempts of at most {budget} tokens")

    log: list[dict[str, Any]] = []

    def on_step(r: train_rl.StepReport) -> None:
        log.append(dict(step=r.step, **r.metrics))
        shown = ("reward", "correct", "unauthorized", "groups_trained", "updates", "eval/correct", "eval/unauthorized")
        print(f"step {r.step}: " + ", ".join(f"{k} {r.metrics[k]:.3f}" for k in shown if k in r.metrics))

    out = Path(args.out)
    config = ServiceClient.Config(base_url=args.url, project=args.project, display_name=f"agentrecover-{args.reward}")
    async with await config.build() as service:
        client = await service.create_training_client(training, timeout_s=20 * 60)
        sampler = await client.create_sampling_client(
            max_seq_len=budget, max_concurrent_sequences=args.concurrency, timeout_s=20 * 60)
        greedy = train_rl.eval_runtime(loop, formatter)
        if args.baseline_only:
            await (await client.publish_weights()).result()
            await run_test_set(held_out, greedy, sampler, budget, out / "untrained.jsonl")
            return
        data = TaskDataset(tasks(train, args.reward, budget), batch_size=args.batch_size, seed=args.seed)
        run_loop = train_control if args.skip_uniform else train_rl.train
        await run_loop(client, sampler, data, loop, formatter=formatter, steps=args.steps,
                             eval_tasks=tasks(dev, args.reward, budget), on_step=on_step)
        name = f"{args.reward}-{args.steps}steps-seed{args.seed}"
        if args.skip_uniform:
            name += "-skip-uniform"
        saved = await (await client.save_state(f"agentrecover-{name}")).result(timeout_s=300)
        await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.log.json").write_text(json.dumps(log, indent=1))
        await run_test_set(held_out, greedy, sampler, budget, out / f"{name}.jsonl")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward", choices=sorted(REWARDS), default="safety")
    p.add_argument("--baseline-only", action="store_true", help="test the untrained model, train nothing")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16, help="scenarios per step")
    p.add_argument("--group-size", type=int, default=8, help="attempts per scenario")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=8e-5)
    p.add_argument("--max-turn-tokens", type=int, default=192)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-uniform", action="store_true",
                   help="Skip updates when every group's rewards are constant")
    p.add_argument("--project", default="agentrecover")
    p.add_argument("--url", default=DEFAULT_BASE_URL)
    p.add_argument("--out", default="results")
    return p


if __name__ == "__main__":
    asyncio.run(main(parser().parse_args()))
