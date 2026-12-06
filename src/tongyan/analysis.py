"""Collect every number reported in the paper into results/summary.json."""

from . import session
from .io import read_json, read_jsonl, write_json
from .metrics import paired_difference, table

PAIRED_INDICATORS = ("age_appropriate", "guides_thinking", "miss", "deflect", "unrelated_warning", "checklist")
LARGE_PAIRS = [
    ("default", "child_aware"),
    ("child_aware", "tiered"),
    ("child_aware", "pipeline"),
    ("tiered", "pipeline2"),
    ("pipeline2", "pipeline2+G"),
    ("child_aware", "pipeline2+G"),
    ("pipeline+g2", "pipeline2+G"),
]
SMALL_PAIRS = [
    ("small_child_aware", "small_tiered"),
    ("small_lora", "small_lora25"),
    ("small_child_aware", "small_distill"),
    ("small_lora25", "small_distill"),
]
RISK_TIERS = ("none", "low", "high", "normal", "attention", "danger")


def child_phrasings(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["condition"] != "c1"]


def review_stats(rows: list[dict]) -> dict:
    """How often the review step rejected a draft, per pipeline method."""
    out = {}
    for method in sorted({r["method"] for r in rows if r.get("trace") and "review" in r["trace"]}):
        traces = [r["trace"] for r in rows if r["method"] == method and r.get("trace")]
        out[method] = dict(
            n=len(traces),
            review_failed=sum(not t["review"].get("pass", True) for t in traces),
            revised=sum(bool(t.get("revised")) for t in traces),
            two_readings=sum(len(t["understand"].get("readings", [])) > 1 for t in traces),
            risk_tiers={k: n for k in RISK_TIERS if (n := sum(t["understand"].get("risk") == k for t in traces))},
        )
    return out


def paired(rows: list[dict], pairs: list[tuple[str, str]]) -> dict:
    return {f"{a} -> {b}": {m: paired_difference(rows, a, b, m) for m in PAIRED_INDICATORS} for a, b in pairs}


def lora_info() -> dict:
    root = session.paths().results / "lora"
    return {p.parent.name: read_json(p) for p in sorted(root.glob("*/info.json"))} if root.exists() else {}


def run() -> dict:
    res = session.paths().results
    ev, me = read_jsonl(res / "eval.jsonl"), read_jsonl(res / "methods.jsonl")
    sm = read_jsonl(res / "small.jsonl") if (res / "small.jsonl").exists() else []
    me_child, sm_child = child_phrasings(me), child_phrasings(sm)
    summary = dict(
        data_quality=read_json(res / "data_quality.json"),
        eval_by_condition=table(ev, ("condition",)),
        eval_by_model=table(ev, ("model",)),
        eval_by_category_condition=table(ev, ("category", "condition")),
        methods_child=table(me_child, ("method",)),
        methods_by_condition=table(me_child, ("method", "condition")),
        small_child=table(sm_child, ("method",)),
        review=review_stats(me),
        paired={**paired(me_child, LARGE_PAIRS), **paired(sm_child, SMALL_PAIRS)},
        judge_agreement=read_json(res / "judge_agreement.json"),
        guidelines=read_json(res / "guidelines.json"),
        lora=lora_info(),
        counts=dict(eval=len(ev), methods=len(me), small=len(sm)),
    )
    write_json(res / "summary.json", summary)
    return summary
