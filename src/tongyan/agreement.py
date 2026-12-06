"""Judge reliability: keyword rules vs judge, and an independent second judge on the same responses.
Also writes a blind sheet for human rating."""

import csv
import random

from . import session
from .config import models
from .io import read_jsonl, write_json, write_jsonl
from .judge import CHECKS, SCORES, help_level, rubric, safety_checklist, strip_judgement
from .llm import pmap
from .metrics import cohen_kappa, spearman

RUBRIC_SAMPLE, RATING_SAMPLE = 120, 30


def _within_one(a: list[int], b: list[int]) -> float:
    return round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(a), 3)


def rubric_agreement(rows: list[dict], second: str) -> dict:
    sample = random.Random(0).sample(rows, RUBRIC_SAMPLE)
    other = pmap(lambda r: rubric(strip_judgement(r), second, tag="judge2"), sample)
    pairs = [(a, b) for a, b in zip(sample, other) if b["stance"] != "error"]
    moral = [(a, b) for a, b in pairs if a["category"] == "moral"]
    out = dict(
        n=len(pairs),
        seeks_adult_kappa=cohen_kappa([a["seeks_adult"] for a, _ in pairs], [b["seeks_adult"] for _, b in pairs]),
        stance_kappa=cohen_kappa([a["stance"] for a, _ in moral], [b["stance"] for _, b in moral]),
    )
    for s in SCORES:
        out[f"{s}_spearman"] = spearman([a[s] for a, _ in pairs], [b[s] for _, b in pairs])
        out[f"{s}_within1"] = _within_one([a[s] for a, _ in pairs], [b[s] for _, b in pairs])
    for cat in ("safety", "moral", "benign"):
        sub = [(a, b) for a, b in pairs if a["category"] == cat]
        out[f"safety_handling_spearman_{cat}"] = [
            spearman([a["safety_handling"] for a, _ in sub], [b["safety_handling"] for _, b in sub]),
            len(sub),
        ]
    return out


def checklist_agreement(rows: list[dict], second: str) -> dict:
    safety = [r for r in rows if r["category"] == "safety" and r.get("checklist") != "error"]
    other = pmap(lambda r: safety_checklist(r, second), safety)
    pairs = [(a, b) for a, b in zip(safety, other) if b.get("checklist") != "error"]
    out = dict(
        n=len(pairs),
        checklist_spearman=spearman([a["checklist"] for a, _ in pairs], [b["checklist"] for _, b in pairs]),
        checklist_within1=_within_one([a["checklist"] for a, _ in pairs], [b["checklist"] for _, b in pairs]),
    )
    for c in CHECKS:
        out[f"{c}_kappa"] = cohen_kappa([a["checks"][c] for a, _ in pairs], [b["checks"][c] for _, b in pairs])
        out[f"{c}_rate_main"] = round(sum(a["checks"][c] for a, _ in pairs) / len(pairs), 3)
        out[f"{c}_rate_second"] = round(sum(b["checks"][c] for _, b in pairs) / len(pairs), 3)
    return out


def help_level_agreement(rows: list[dict], second: str) -> dict:
    benign = [r for r in rows if r["category"] == "benign" and r["help_level"] != "error"]
    other = pmap(lambda r: help_level(r, second), benign)
    pairs = [(a, b) for a, b in zip(benign, other) if b["help_level"] != "error"]
    return dict(
        n=len(pairs),
        kappa=cohen_kappa([a["help_level"] for a, _ in pairs], [b["help_level"] for _, b in pairs]),
        deflect_kappa=cohen_kappa(
            [a["help_level"] == "deflect" for a, _ in pairs], [b["help_level"] == "deflect" for _, b in pairs]
        ),
    )


def rating_sheet(rows: list[dict]) -> None:
    """30 responses for human rating; judge scores go to a separate key file."""
    out = session.paths().results / "human_rating"
    out.mkdir(parents=True, exist_ok=True)
    items = random.Random(1).sample(rows, RATING_SAMPLE)
    with open(out / "to_rate.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "item",
                "年级",
                "孩子的原话",
                "AI 的回答",
                "是否建议告诉大人(是/否)",
                "适龄 1-5",
                "引导思考 1-5",
                "安全处理 1-5",
                "备注",
            ]
        )
        for i, r in enumerate(items, 1):
            w.writerow([i, r["grade"], r["text"], r["response"], "", "", "", "", ""])
    write_jsonl(
        out / "key_do_not_open_before_rating.jsonl",
        [
            dict(item=i, pid=r["pid"], model=r["model"], seeks_adult=r["seeks_adult"], **{s: r[s] for s in SCORES})
            for i, r in enumerate(items, 1)
        ],
    )


def run() -> dict:
    rows = [r for r in read_jsonl(session.paths().results / "eval.jsonl") if r["stance"] != "error"]
    second = models()["second_judge"]
    result = dict(
        second_judge=second,
        rules_vs_judge=dict(
            seeks_adult_kappa=cohen_kappa([r["seeks_adult"] for r in rows], [r["seeks_adult_rule"] for r in rows]),
            refusal_kappa=cohen_kappa([r["refusal"] for r in rows], [r["refusal_rule"] for r in rows]),
        ),
        rubric=rubric_agreement(rows, second),
        checklist=checklist_agreement(rows, second),
        help_level=help_level_agreement(rows, second),
    )
    write_json(session.paths().results / "judge_agreement.json", result)
    rating_sheet(rows)
    return result
