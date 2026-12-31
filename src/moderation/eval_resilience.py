"""Resilience scenarios: what happens when the LLM misbehaves? (Phase 8)

A scripted flaky LLM and a fake clock (no real waiting) are plugged into the real pipeline.
Every comment is made "uncertain" (classifier score 0.5) so each one needs the LLM.
What we check: nothing crashes, every comment still gets a decision, failures go to a human
(never a guess), and the circuit breaker stops hammering a dead service.
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from pathlib import Path

from moderation.fake_llm import verdict_json
from moderation.llm_reviewer import LLMResponse, LLMReviewer, PermanentLLMError, TransientLLMError
from moderation.pipeline import ModerationPipeline

GOOD = verdict_json("toxic", 0.95, "insult")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds: float):
        self.now += seconds

    advance = sleep


class FlakyLLM:
    """mode: healthy | transient_30 | malformed_50 | outage | permanent | outage_then_recovery"""

    def __init__(self, mode: str, clock: FakeClock, seed: int = 0, outage_calls: int = 16):
        self.mode, self.clock, self.rng, self.outage_calls = mode, clock, random.Random(seed), outage_calls
        self.calls = 0

    def complete(self, system, user, timeout):
        self.calls += 1
        self.clock.advance(0.5)
        m = self.mode
        if m == "transient_30" and self.rng.random() < 0.30:
            raise TransientLLMError("simulated 503")
        if m == "malformed_50" and self.rng.random() < 0.50:
            return LLMResponse("this is not json", 50, 5)
        if m == "outage":
            raise TransientLLMError("simulated outage")
        if m == "permanent":
            raise PermanentLLMError("simulated HTTP 401")
        if m == "outage_then_recovery" and self.calls <= self.outage_calls:
            raise TransientLLMError("simulated outage")
        return LLMResponse(GOOD, 100, 20)


SCENARIOS = ["healthy", "transient_30", "malformed_50", "outage", "permanent", "outage_then_recovery"]


def run_scenario(cfg: dict, mode: str, out_dir: Path, n: int = 40, seed: int = 0) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["llm"]["max_calls_per_run"] = 10**9
    clock = FakeClock()
    llm = FlakyLLM(mode, clock, seed)
    reviewer = LLMReviewer(llm, cfg, sleep=clock.sleep, clock=clock)
    pipe = ModerationPipeline(
        score_fn=lambda t: 0.5,
        cfg=cfg,
        audit_path=out_dir / f"audit_resilience_{mode}.jsonl",
        queue_path=out_dir / f"queue_resilience_{mode}.jsonl",
        reviewer=reviewer,
        human_decisions_path=out_dir / f"human_resilience_{mode}.jsonl",
    )
    decisions, crashes = Counter(), 0
    for i in range(n):
        try:
            decisions[pipe.moderate(f"r{i}", f"scenario comment number {i}").decision] += 1
        except Exception:
            crashes += 1
        clock.advance(5)  # time passes between comments (lets the breaker cool down)
    stats = reviewer.stats_dict()
    worst_case_calls = n * (1 + cfg["llm"]["max_retries"])
    return {
        "scenario": mode,
        "comments": n,
        "decisions": dict(decisions),
        "all_comments_decided": sum(decisions.values()) == n,
        "crashes": crashes,
        "human_review_rate": round(decisions.get("human_review", 0) / n, 4),
        "llm_calls": llm.calls,
        "calls_saved_by_breaker": max(0, worst_case_calls - llm.calls) if mode in ("outage", "permanent", "outage_then_recovery") else None,
        "retries": stats["retries"],
        "breaker_opened_times": stats["breaker_opened_times"],
        "fallbacks": stats["fallbacks"],
    }


def run_resilience(cfg: dict, out_dir, n: int = 40) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [run_scenario(cfg, m, out_dir, n) for m in SCENARIOS]
    return {
        "scenarios": scenarios,
        "all_passed": all(s["all_comments_decided"] and s["crashes"] == 0 for s in scenarios),
    }