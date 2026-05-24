"""Token usage ledger — thread-safe accumulator for LLM token counts.

Stores historical token usage keyed by (iteration, agent) so the TUI can plot
a cumulative token-usage curve over time (analogous to the coverage graph).
SLEIGH generation is tracked in its own bucket since it runs once outside
the iteration loop.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any

from agents.events import (
    current_agent_iteration,
    current_agent_name,
    current_cluster_id,
)


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def total(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_tokens
            + self.cache_read_tokens
        )

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.cache_read_tokens += other.cache_read_tokens

    @classmethod
    def from_metadata(cls, meta: dict | None) -> "TokenUsage":
        """Build from LangChain's response.usage_metadata dict.

        LangChain's ChatAnthropic surfaces:
            input_tokens, output_tokens, total_tokens,
            input_token_details: {cache_creation, cache_read}
        """
        if not meta:
            return cls()
        details = meta.get("input_token_details") or {}
        return cls(
            input_tokens=int(meta.get("input_tokens", 0) or 0),
            output_tokens=int(meta.get("output_tokens", 0) or 0),
            cache_creation_tokens=int(details.get("cache_creation", 0) or 0),
            cache_read_tokens=int(details.get("cache_read", 0) or 0),
        )


@dataclass
class ActivityCounters:
    """Call counts for an agent. Parallel to TokenUsage but for counts, not tokens."""

    llm_calls: int = 0
    tool_calls: int = 0

    def add(self, other: "ActivityCounters") -> None:
        self.llm_calls += other.llm_calls
        self.tool_calls += other.tool_calls


@dataclass
class TokenLedger:
    """2D time-series of token usage: iteration → agent → TokenUsage.

    SLEIGH generation has two views on the same data:
      - ``sleigh``: flat per-agent totals (used for grand total / summary)
      - ``sleigh_history``: append-only per-LLM-call log with labels, used by
        the Tokens screen to draw a per-step cumulative graph analogous to
        the pipeline's per-iteration one.
    """

    pipeline: dict[int, dict[str, TokenUsage]] = field(default_factory=dict)
    # Per-cluster attribution — parallel view on the same data as ``pipeline``.
    # Keyed by cluster_id → agent → TokenUsage. Populated by
    # ``record_from_response`` when ``current_cluster_id`` is set.
    cluster: dict[str, dict[str, TokenUsage]] = field(default_factory=dict)
    sleigh: dict[str, TokenUsage] = field(default_factory=dict)
    # Each entry: {"label": str, "usage": TokenUsage}
    sleigh_history: list[dict] = field(default_factory=list)
    # Call counts, tracked orthogonally to tokens. Same two-axis view:
    # per-agent (pipeline-wide) and per-cluster-per-agent.
    agent_activity: dict[str, ActivityCounters] = field(default_factory=dict)
    cluster_activity: dict[str, dict[str, ActivityCounters]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    # ── Recording ──

    def record(self, agent: str, iteration: int, usage: TokenUsage) -> None:
        if usage.total == 0:
            return
        with self._lock:
            bucket = self.pipeline.setdefault(iteration, {})
            entry = bucket.setdefault(agent, TokenUsage())
            entry.add(usage)

    def record_cluster(self, agent: str, cluster_id: str, usage: TokenUsage) -> None:
        """Attribute an LLM call to a specific cluster. Parallel to ``record`` —
        both are typically called together so the pipeline data is queryable
        along either axis (per-iteration or per-cluster).
        """
        if usage.total == 0 or not cluster_id:
            return
        with self._lock:
            bucket = self.cluster.setdefault(cluster_id, {})
            entry = bucket.setdefault(agent, TokenUsage())
            entry.add(usage)

    def record_llm_call(self, agent: str | None = None, cluster_id: str | None = None) -> None:
        """Bump the LLM-call counter for an agent (and cluster if set).

        Reads ``current_agent_name`` and ``current_cluster_id`` when args are
        not supplied, so invoke sites don't have to thread context.
        """
        resolved_agent = agent or current_agent_name.get() or "unknown"
        resolved_cluster = cluster_id if cluster_id is not None else current_cluster_id.get()
        with self._lock:
            self.agent_activity.setdefault(resolved_agent, ActivityCounters()).llm_calls += 1
            if resolved_cluster:
                bucket = self.cluster_activity.setdefault(resolved_cluster, {})
                bucket.setdefault(resolved_agent, ActivityCounters()).llm_calls += 1

    def record_tool_call(self, agent: str | None = None, cluster_id: str | None = None) -> None:
        """Bump the tool-call counter for an agent (and cluster if set)."""
        resolved_agent = agent or current_agent_name.get() or "unknown"
        resolved_cluster = cluster_id if cluster_id is not None else current_cluster_id.get()
        with self._lock:
            self.agent_activity.setdefault(resolved_agent, ActivityCounters()).tool_calls += 1
            if resolved_cluster:
                bucket = self.cluster_activity.setdefault(resolved_cluster, {})
                bucket.setdefault(resolved_agent, ActivityCounters()).tool_calls += 1

    def record_sleigh(self, agent: str, usage: TokenUsage) -> None:
        if usage.total == 0:
            return
        with self._lock:
            entry = self.sleigh.setdefault(agent, TokenUsage())
            entry.add(usage)

    def record_sleigh_step(self, label: str, agent: str, usage: TokenUsage) -> None:
        """Record a single SLEIGH LLM call — updates both the per-agent total
        and the append-only history list used for the step graph.
        """
        if usage.total == 0:
            return
        with self._lock:
            agent_entry = self.sleigh.setdefault(agent, TokenUsage())
            agent_entry.add(usage)
            self.sleigh_history.append({
                "label": label,
                "usage": TokenUsage(**asdict(usage)),
            })

    def record_from_response(
        self,
        response: Any,
        *,
        agent: str | None = None,
        iteration: int | None = None,
        sleigh: bool = False,
        step_label: str | None = None,
    ) -> TokenUsage:
        """Read response.usage_metadata, record it, return the parsed delta.

        When ``sleigh=True`` and ``step_label`` is provided, the call is also
        appended to ``sleigh_history`` so the Tokens screen can graph the
        per-constructor progression. Without a label, SLEIGH calls still
        update the per-agent totals but don't appear in the history graph.
        """
        meta = getattr(response, "usage_metadata", None)
        usage = TokenUsage.from_metadata(meta)
        if usage.total == 0:
            return usage

        resolved_agent = agent or current_agent_name.get() or "unknown"
        if sleigh:
            if step_label is not None:
                self.record_sleigh_step(step_label, resolved_agent, usage)
            else:
                self.record_sleigh(resolved_agent, usage)
        else:
            resolved_iter = iteration if iteration is not None else current_agent_iteration.get()
            self.record(resolved_agent, int(resolved_iter), usage)
            # Also attribute to the current cluster if one is set. Pipeline
            # agents all run inside ``invoke_with_retries`` which sets this
            # contextvar; calls outside that path (if any) silently skip the
            # cluster bucket.
            cluster = current_cluster_id.get()
            if cluster:
                self.record_cluster(resolved_agent, cluster, usage)
        return usage

    # ── Views ──

    def snapshot_for(self, agent: str, iteration: int) -> TokenUsage:
        with self._lock:
            entry = self.pipeline.get(iteration, {}).get(agent)
            return TokenUsage() if entry is None else TokenUsage(**asdict(entry))

    def totals_per_agent(self) -> dict[str, TokenUsage]:
        """Sum across all iterations (excludes sleigh bucket)."""
        result: dict[str, TokenUsage] = {}
        with self._lock:
            for bucket in self.pipeline.values():
                for agent, usage in bucket.items():
                    result.setdefault(agent, TokenUsage()).add(usage)
        return result

    def totals_per_cluster(self) -> dict[str, TokenUsage]:
        """Sum across all agents per cluster."""
        result: dict[str, TokenUsage] = {}
        with self._lock:
            for cluster_id, bucket in self.cluster.items():
                total = TokenUsage()
                for usage in bucket.values():
                    total.add(usage)
                result[cluster_id] = total
        return result

    def tokens_for_cluster(self, cluster_id: str) -> dict[str, TokenUsage]:
        """Per-agent breakdown for a single cluster (empty dict if unknown)."""
        with self._lock:
            bucket = self.cluster.get(cluster_id, {})
            return {agent: TokenUsage(**asdict(u)) for agent, u in bucket.items()}

    def activity_per_agent(self) -> dict[str, ActivityCounters]:
        """Snapshot copy of the per-agent LLM/tool call counts."""
        with self._lock:
            return {
                agent: ActivityCounters(**asdict(c))
                for agent, c in self.agent_activity.items()
            }

    def activity_for_cluster(self, cluster_id: str) -> dict[str, ActivityCounters]:
        """Per-agent LLM/tool call counts for a single cluster."""
        with self._lock:
            bucket = self.cluster_activity.get(cluster_id, {})
            return {agent: ActivityCounters(**asdict(c)) for agent, c in bucket.items()}

    def activity_totals_per_cluster(self) -> dict[str, ActivityCounters]:
        """Sum LLM/tool counts across agents per cluster."""
        result: dict[str, ActivityCounters] = {}
        with self._lock:
            for cid, bucket in self.cluster_activity.items():
                total = ActivityCounters()
                for counters in bucket.values():
                    total.add(counters)
                result[cid] = total
        return result

    def totals_per_iteration(self) -> dict[int, TokenUsage]:
        """Sum across all agents per iteration (excludes sleigh bucket)."""
        result: dict[int, TokenUsage] = {}
        with self._lock:
            for it, bucket in self.pipeline.items():
                total = TokenUsage()
                for usage in bucket.values():
                    total.add(usage)
                result[it] = total
        return result

    def cumulative_per_iteration(self) -> list[tuple[int, int]]:
        """Ordered list of (iteration, cumulative_total_tokens) for plotting."""
        per_iter = self.totals_per_iteration()
        running = 0
        out: list[tuple[int, int]] = []
        for it in sorted(per_iter.keys()):
            running += per_iter[it].total
            out.append((it, running))
        return out

    def sleigh_cumulative_history(self) -> list[tuple[int, str, int]]:
        """Ordered list of (step_index, label, cumulative_total_tokens).

        Step index is 1-based. The label is the instruction id/mnemonic
        passed into ``record_sleigh_step``.
        """
        with self._lock:
            history = list(self.sleigh_history)
        running = 0
        out: list[tuple[int, str, int]] = []
        for i, entry in enumerate(history, start=1):
            usage = entry.get("usage")
            if isinstance(usage, dict):
                total = TokenUsage(**_clean_usage_dict(usage)).total
            elif isinstance(usage, TokenUsage):
                total = usage.total
            else:
                total = 0
            running += total
            out.append((i, entry.get("label", ""), running))
        return out

    def grand_total(self) -> TokenUsage:
        result = TokenUsage()
        with self._lock:
            for bucket in self.pipeline.values():
                for usage in bucket.values():
                    result.add(usage)
            for usage in self.sleigh.values():
                result.add(usage)
        return result

    def sleigh_total(self) -> TokenUsage:
        result = TokenUsage()
        with self._lock:
            for usage in self.sleigh.values():
                result.add(usage)
        return result

    # ── Serialization ──

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "pipeline": {
                    str(it): {agent: asdict(usage) for agent, usage in bucket.items()}
                    for it, bucket in self.pipeline.items()
                },
                "cluster": {
                    cid: {agent: asdict(usage) for agent, usage in bucket.items()}
                    for cid, bucket in self.cluster.items()
                },
                "sleigh": {agent: asdict(usage) for agent, usage in self.sleigh.items()},
                "sleigh_history": [
                    {
                        "label": e.get("label", ""),
                        "usage": asdict(e["usage"]) if isinstance(e.get("usage"), TokenUsage) else dict(e.get("usage") or {}),
                    }
                    for e in self.sleigh_history
                ],
                "agent_activity": {
                    agent: asdict(c) for agent, c in self.agent_activity.items()
                },
                "cluster_activity": {
                    cid: {agent: asdict(c) for agent, c in bucket.items()}
                    for cid, bucket in self.cluster_activity.items()
                },
            }

    def load(self, raw: dict) -> None:
        """Restore ledger state from a dict produced by to_dict()."""
        if not raw:
            return
        with self._lock:
            self.pipeline.clear()
            self.cluster.clear()
            self.sleigh.clear()
            self.sleigh_history.clear()
            self.agent_activity.clear()
            self.cluster_activity.clear()
            for it_str, bucket in (raw.get("pipeline") or {}).items():
                try:
                    it = int(it_str)
                except (TypeError, ValueError):
                    continue
                self.pipeline[it] = {
                    agent: TokenUsage(**_clean_usage_dict(d))
                    for agent, d in bucket.items()
                }
            for cid, bucket in (raw.get("cluster") or {}).items():
                self.cluster[cid] = {
                    agent: TokenUsage(**_clean_usage_dict(d))
                    for agent, d in bucket.items()
                }
            for agent, d in (raw.get("sleigh") or {}).items():
                self.sleigh[agent] = TokenUsage(**_clean_usage_dict(d))
            for entry in raw.get("sleigh_history") or []:
                usage_raw = entry.get("usage") or {}
                self.sleigh_history.append({
                    "label": entry.get("label", ""),
                    "usage": TokenUsage(**_clean_usage_dict(usage_raw)),
                })
            for agent, d in (raw.get("agent_activity") or {}).items():
                self.agent_activity[agent] = ActivityCounters(**_clean_activity_dict(d))
            for cid, bucket in (raw.get("cluster_activity") or {}).items():
                self.cluster_activity[cid] = {
                    agent: ActivityCounters(**_clean_activity_dict(d))
                    for agent, d in bucket.items()
                }


def _clean_usage_dict(d: dict) -> dict:
    """Drop any keys not present on TokenUsage (forward-compat with old checkpoints)."""
    allowed = {"input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens"}
    return {k: v for k, v in d.items() if k in allowed}


def _clean_activity_dict(d: dict) -> dict:
    """Drop any keys not present on ActivityCounters."""
    allowed = {"llm_calls", "tool_calls"}
    return {k: v for k, v in d.items() if k in allowed}


# ── Module-level singleton ──

_LEDGER = TokenLedger()


def get_ledger() -> TokenLedger:
    return _LEDGER


def reset_ledger() -> None:
    global _LEDGER
    _LEDGER = TokenLedger()
