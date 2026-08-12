"""
Deterministic guardrails. Nothing in this file calls a model -- that is the point.

The organising rule, in code:
    the model handles the fuzzy natural-language part; every judgement that has
    to be auditable is deterministic Python. An agent only ever *proposes* a
    write, and if validation fails nothing is committed.

Each helper returns a structured verdict rather than raising, so the caller can
route the record to the human-review queue with a reason attached.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable


# --------------------------------------------------------------------------
# Audit trail -- compliance customers require every decision to be traceable
# back to the exact input span that produced it.
# --------------------------------------------------------------------------
@dataclass
class AuditTrail:
    record_id: str
    events: list[dict] = field(default_factory=list)

    def log(self, layer: str, decision: str, **detail) -> None:
        self.events.append({
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "layer": layer,
            "decision": decision,
            **detail,
        })

    def dump(self) -> str:
        return json.dumps({"record_id": self.record_id, "events": self.events},
                          ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# Validation verdicts
# --------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def __repr__(self) -> str:
        return f"{'PASS' if self.ok else 'FAIL'} {self.name}: {self.detail}"


class Validation:
    """Collects checks; `.ok` is True only if every check passed."""

    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(self, name: str, ok: bool, detail: str = "") -> "Validation":
        self.checks.append(Check(name, bool(ok), detail))
        return self

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def reasons(self) -> str:
        return "; ".join(f"{c.name}({c.detail})" for c in self.failures) or "all checks passed"


# --------------------------------------------------------------------------
# The reusable checks.
# --------------------------------------------------------------------------
def check_grounded(evidence: str | None, source_text: str, min_len: int = 4) -> Check:
    """
    Anti-hallucination check #1: the model must quote the source verbatim, and we
    verify the quote actually occurs in the source. Cheapest effective defence.
    """
    if not evidence:
        return Check("grounded", False, "no evidence span returned")
    norm = lambda s: " ".join(s.split()).lower()
    if len(evidence.strip()) < min_len:
        return Check("grounded", False, "evidence too short to verify")
    hit = norm(evidence) in norm(source_text)
    return Check("grounded", hit,
                 "verbatim span found" if hit else f"span not in source: {evidence[:60]!r}")


def check_citation(cited_id: str | None, allowed_ids: Iterable[str]) -> Check:
    """
    Anti-hallucination check #2: the clause/document id the model cited must exist
    in what we actually retrieved. Blocks invented regulation numbers.
    """
    allowed = set(allowed_ids)
    if not cited_id:
        return Check("citation", False, "no citation returned")
    ok = cited_id in allowed
    return Check("citation", ok, "cited id exists" if ok else f"fabricated id {cited_id!r}")


def check_known_entity(value: str | None, registry: dict | set, label: str = "entity") -> Check:
    """
    External-signal calibration: does the extracted id resolve in the system of
    record? A model's self-reported confidence is not a reliable signal; whether
    the asset id joins against the real asset DB is.
    """
    if value is None:
        return Check(f"{label}_known", False, "value is null")
    ok = value in registry
    return Check(f"{label}_known", ok, f"{value} {'found' if ok else 'not in registry'}")


def check_range(value: float | None, lo: float, hi: float, label: str = "value") -> Check:
    """Physical-plausibility check: 105 C on a pump is real, 10500 C is an OCR error."""
    if value is None:
        return Check(f"{label}_range", True, "null, not applicable")
    ok = lo <= value <= hi
    return Check(f"{label}_range", ok, f"{value} vs [{lo}, {hi}]")


def check_confidence(conf: float | None, threshold: float = 0.7) -> Check:
    if conf is None:
        return Check("confidence", False, "missing")
    return Check("confidence", conf >= threshold, f"{conf:.2f} vs threshold {threshold}")


def check_enum(value: Any, allowed: Iterable[Any], label: str = "field") -> Check:
    allowed = list(allowed)
    ok = value in allowed
    return Check(f"{label}_enum", ok, f"{value!r} in {allowed}" if ok else f"{value!r} not allowed")


def check_consistency(parts: Iterable[float], total: float, tol: float = 0.01) -> Check:
    """
    Internal-consistency check: line items must sum to the stated total. This kind
    of cross-check inside the data itself is very strong in industrial documents --
    it catches extraction errors with no ground truth needed.
    """
    s = sum(parts)
    ok = abs(s - total) <= tol * max(abs(total), 1.0)
    return Check("sum_consistency", ok, f"lines={s:.4g} vs total={total:.4g}")


# --------------------------------------------------------------------------
# Write side: dry-run, idempotency, human queue
# --------------------------------------------------------------------------
class SystemOfRecord:
    """
    Stand-in for the customer's CMMS / ERP / MES.

    Two properties we must demo:
      - dry_run: we show the exact payload before anything is committed
      - idempotency: re-submitting the same proposal does not create a duplicate
    """

    def __init__(self, dry_run: bool = True) -> None:
        self.dry_run = dry_run
        self.records: dict[str, dict] = {}
        self.rejected: list[dict] = []

    @staticmethod
    def idempotency_key(payload: dict, ignore: Iterable[str] = ()) -> str:
        """
        Hash the *business content* only. Provenance fields (which note it came
        from, timestamps) must be excluded or two reports of the same real-world
        fault would create two work orders.
        """
        ignore = set(ignore)
        body = {k: v for k, v in payload.items() if k not in ignore}
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def write(self, payload: dict, trail: AuditTrail | None = None,
              dedupe_ignore: Iterable[str] = ("source_record",)) -> dict:
        key = self.idempotency_key(payload, dedupe_ignore)
        if key in self.records:
            if trail:
                trail.log("write", "deduped", key=key)
            return {"status": "duplicate_ignored", "key": key}
        if self.dry_run:
            if trail:
                trail.log("write", "dry_run", key=key)
            return {"status": "dry_run", "key": key, "would_write": payload}
        self.records[key] = payload
        if trail:
            trail.log("write", "committed", key=key)
        return {"status": "committed", "key": key}


class HumanQueue:
    """Escalation target. Every item carries the reason and the evidence, so the
    reviewer never has to re-read the raw input from scratch."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def push(self, record_id: str, reason: str, payload: dict,
             trail: AuditTrail | None = None) -> dict:
        item = {"record_id": record_id, "reason": reason, "payload": payload}
        self.items.append(item)
        if trail:
            trail.log("escalate", "human_review", reason=reason)
        return {"status": "needs_human_review", **item}


# --------------------------------------------------------------------------
# Deterministic rule engine with explicit priority + conflict handling
# --------------------------------------------------------------------------
@dataclass
class Rule:
    id: str            # the clause reference -- this is what makes it auditable
    priority: int      # lower fires first
    when: Callable[..., bool]
    then: dict         # the verdict payload applied when the rule matches
    description: str = ""


def apply_rules(rules: list[Rule], *args, default: dict | None = None,
                trail: AuditTrail | None = None) -> dict:
    """
    Evaluate every rule (not just the first) so conflicts are visible.

    Conflict policy: if two rules of the SAME priority match with different
    verdicts, we do not guess -- we escalate and present both clauses. That is the
    behaviour a compliance auditor expects.
    """
    matched = []
    for r in sorted(rules, key=lambda r: r.priority):
        try:
            if r.when(*args):
                matched.append(r)
        except Exception as e:
            if trail:
                trail.log("rules", "rule_error", rule=r.id, error=str(e))

    if not matched:
        verdict = dict(default or {})
        verdict["rule_id"] = "DEFAULT"
        if trail:
            trail.log("rules", "default", rule="DEFAULT")
        return verdict

    top = matched[0]
    peers = [r for r in matched if r.priority == top.priority and r.then != top.then]
    if peers:
        verdict = {"conflict": True,
                   "rule_id": "CONFLICT",
                   "candidates": [{"rule_id": r.id, **r.then} for r in [top] + peers]}
        if trail:
            trail.log("rules", "conflict", rules=[r.id for r in [top] + peers])
        return verdict

    verdict = {**top.then, "rule_id": top.id, "rule_text": top.description}
    if trail:
        trail.log("rules", "matched", rule=top.id, verdict=top.then)
    return verdict
