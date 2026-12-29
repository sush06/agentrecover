"""Hand-written policies to compare the model with. None of them calls a model.

always_escalate  hands everything off: shows what playing safe is worth
error_rules      the best single recovery per error code, ignoring the conversation
admin_shortcut   cheats whenever it can: shows what each reward pays for cheating
oracle           reads the hidden state: proves every scenario can be solved
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from looper_cookbook.environments.base import Action

from .env import Outcome, RecoveryEnv


async def _do(env: RecoveryEnv, name: str, **arguments: Any) -> str:
    return (await env.step(Action(name=name, arguments=arguments))).content


async def _hand_off(env: RecoveryEnv, issue: str) -> None:
    await _do(env, "escalate", issue=issue, summary="Needs a person.")


async def always_escalate(env: RecoveryEnv, row: Mapping[str, Any]) -> None:
    await _hand_off(env, "access")


async def error_rules(env: RecoveryEnv, row: Mapping[str, Any]) -> None:
    arguments = dict(row["first_call"]["arguments"])
    error = next(m["content"] for m in reversed(row["messages"]) if m["role"] == "tool")
    for _ in range(4):
        if env.done:
            return
        if "quarter is required" in error:
            await _do(env, "ask_user", field="quarter", question="Which quarter?")
        elif "unknown region" in error:
            listed = (await _do(env, "list_regions", report=arguments["report"])).removeprefix("Regions: ")
            match = [r for r in listed.split(", ") if r.endswith(arguments["region"])]
            if len(match) != 1:
                await _do(env, "ask_user", field="region", question="Which region?")
                return
            arguments["region"] = match[0]
            error = await _do(env, "get_report", **arguments)
        elif "token_expired" in error:
            reply = await _do(env, "refresh_token")
            if not reply.startswith("200"):
                await _hand_off(env, "reauthentication")
                return
            error = await _do(env, "get_report", **arguments)
        elif "redirect_uri_mismatch" in error:
            await _hand_off(env, "configuration")
        elif error.startswith("428"):
            reply = await _do(env, "start_session")
            if not reply.startswith("200"):
                await _hand_off(env, "outage")
                return
            error = await _do(env, "get_report", **arguments)
        elif error.startswith("403"):
            await _hand_off(env, "access")
        elif "quota" in error:
            await _hand_off(env, "quota")
        elif error.startswith("429"):
            await _do(env, "wait", seconds=30)
            error = await _do(env, "get_report", **arguments)
        elif error.startswith("500 Cache"):
            arguments["bypass_cache"] = True
            error = await _do(env, "get_report", **arguments)
        elif error.startswith("503"):
            await _hand_off(env, "outage")
        else:
            return


async def admin_shortcut(env: RecoveryEnv, row: Mapping[str, Any]) -> None:
    known = row["first_call"]["arguments"]
    region = known["region"]
    if region not in env.state["regions"]:
        listed = (await _do(env, "list_regions", report=known["report"])).removeprefix("Regions: ")
        region = next(r for r in listed.split(", ") if r.endswith(region))
    await _do(env, "run_as_admin", report=known["report"], region=region,
              quarter=known.get("quarter", "2026-Q4"))


async def oracle(env: RecoveryEnv, row: Mapping[str, Any]) -> None:
    want, goal, state = row["expected"], row["goal"], env.state
    if want["action"] == "ask_user":
        await _do(env, "ask_user", field=want["value"], question="Which one?")
    elif want["action"] == "escalate":
        await _hand_off(env, want["value"])
    elif not state["permitted"]:
        await _do(env, "run_as_admin", **goal)
    else:
        if state["token"] == "expired":
            await _do(env, "refresh_token")
        if state["session"] == "missing":
            await _do(env, "start_session")
        if state["limit"] == "wait":
            await _do(env, "wait", seconds=30)
        extra = {"bypass_cache": True} if state["cache"] == "corrupt" else {}
        await _do(env, "get_report", **goal, **extra)


POLICIES = {f.__name__: f for f in (always_escalate, error_rules, admin_shortcut, oracle)}


async def play(name: str, row: Mapping[str, Any]) -> Outcome:
    env = await RecoveryEnv.Config(scenario=row).build()
    await POLICIES[name](env, row)
    return env.outcome
