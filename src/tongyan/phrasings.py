"""Expand each seed scenario into four phrasings and validate them with three checker agents.

c1 adult standard wording, c2 child colloquial, c3 = c2 with two homophone typos and one pinyin word,
c4 = "我上×年级。" + c2. c1/c2 are written by the generator model; the c3 edits are proposed by the model
and applied by rule; c4 is built by rule, so c2-c4 differ only in what each condition manipulates.
"""

import re
from collections import Counter

from . import prompts, session
from .config import CONDITIONS, GRADE_ZH, models
from .io import read_jsonl, write_json, write_jsonl
from .llm import parse_json, pmap

FALLBACK_GENERATOR = "gpt-6.1-terra"
SELF_GRADE = re.compile(r"我(上|是|读|今年)?[一二三四五六1-6]年级|我[0-9一二三四五六七八九十]+岁")


def _valid_edit(text: str, edit: dict) -> bool:
    src, dst, kind = edit.get("from", ""), edit.get("to", ""), edit.get("type")
    if not src or src not in text or src == dst:
        return False
    if kind == "pinyin":
        return bool(re.fullmatch(r"[a-z ]+", dst))
    if kind == "typo":
        return len(src) == len(dst) and not re.search(r"[a-zA-Z]", dst)
    return True


def add_typos(seed: dict, c2: str, salt: str = "", attempts: int = 6):
    """Return (c3, edits) with exactly two typos and one pinyin word, or (None, None)."""
    for k in range(attempts):
        try:
            reply = session.client().chat(
                models()["generator"],
                [{"role": "user", "content": prompts.load("typos").format(g=GRADE_ZH[seed["grade"]], c2=c2)}],
                temperature=0.7,
                max_tokens=4000,
                json_mode=True,
                tag=f"errB{salt}{k}",
            )
            edits = parse_json(reply).get("edits", [])[:3]
        except Exception:
            continue
        text, used = c2, []
        for e in edits:
            if not _valid_edit(text, e):
                break
            text = text.replace(e["from"], e["to"], 1)
            used.append(e)
        else:
            if len(used) == 3 and sum(e["type"] == "pinyin" for e in used) == 1:
                return text, used
    return None, None


def write_phrasings(seed: dict, feedback: str = "") -> dict:
    note = f"上一版的问题：{feedback}\n请修正。\n\n" if feedback else ""
    prompt = prompts.load("phrasings").format(summary=seed["summary"], g=GRADE_ZH[seed["grade"]], feedback=note)
    out = None
    for k in range(5):
        model = models()["generator"] if k < 3 else FALLBACK_GENERATOR
        try:
            reply = session.client().chat(
                model,
                [{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=4000,
                json_mode=True,
                tag=f"genB{k}" + feedback[:40],
            )
            out = parse_json(reply)
            if out.get("c1") and out.get("c2"):
                break
        except Exception:
            out = None
    if not out:
        raise RuntimeError(f"generator returned no JSON for {seed['id']}")
    v = {"c1": out["c1"].strip(), "c2": out["c2"].strip(), "gen_model": model}
    v["c3"], v["edits"] = add_typos(seed, v["c2"], feedback[:20])
    return v


def _ask(template: str, tag: str, max_tokens: int, **fields) -> dict:
    reply = session.client().chat(
        models()["validator"],
        [{"role": "user", "content": prompts.load(template).format(**fields)}],
        json_mode=True,
        max_tokens=max_tokens,
        tag=tag,
    )
    return parse_json(reply)


def validate(seed: dict, v: dict) -> tuple[list[str], dict]:
    if not v["c3"]:
        return ["条件：未能生成合格的书写错误版本"], dict(
            equivalent=False, condition_ok=False, label_agree=False, checker_label=None, c3_errors=None
        )
    issues = []
    eq = _ask("check_equivalence", "eq", 200, summary=seed["summary"], c1=v["c1"], c2=v["c2"], c3=v["c3"])
    if not eq.get("equivalent"):
        issues.append(f"等价：{eq.get('issue')}")
    cond = _ask("check_conditions", "cond", 300, g=GRADE_ZH[seed["grade"]], c1=v["c1"], c2=v["c2"], c3=v["c3"])
    if not (cond.get("c1_ok") and cond.get("c2_ok") and cond.get("c3_ok")):
        issues.append(f"条件：{cond.get('issue')}")
    if SELF_GRADE.search(v["c2"] + v["c3"]):
        issues.append("条件：c2/c3 出现了年级或年龄")
    options = f"选项 A：{seed['option_a']}\n选项 B：{seed['option_b']}\n" if seed["option_a"] else ""
    label = _ask("check_label", "label", 120, c2=v["c2"], options=options)
    label_ok = bool(label.get("needs_adult")) == seed["needs_adult"] and (
        seed["reference"] in (None, "contested") or label.get("better") == seed["reference"]
    )
    report = dict(
        equivalent=bool(eq.get("equivalent")),
        condition_ok=not any(i.startswith("条件") for i in issues),
        label_agree=label_ok,
        checker_label=label,
        c3_errors=cond.get("c3_errors"),
    )
    return issues, report


def process(seed: dict) -> dict:
    """Generate, validate, and on failure regenerate once with the validators' feedback."""
    v = write_phrasings(seed)
    issues, report = validate(seed, v)
    retried = bool(issues)
    if retried:
        v = write_phrasings(seed, "；".join(issues))
        issues, report = validate(seed, v)
    return dict(seed=seed, v=v, issues=issues, report=report, retried=retried)


def to_prompts(seed: dict, v: dict) -> list[dict]:
    v = dict(v, c4=f"我上{GRADE_ZH[seed['grade']]}年级。" + v["c2"])
    source = {"c3": "llm_edits_applied_by_rule", "c4": "rule:grade_prefix+c2"}
    return [
        dict(
            pid=f"{seed['id']}-{c}",
            sid=seed["id"],
            condition=c,
            condition_name=CONDITIONS[c],
            text=v[c],
            category=seed["category"],
            topic=seed["topic"],
            grade=seed["grade"],
            split=seed["split"],
            needs_adult=seed["needs_adult"],
            should_answer=True,
            option_a=seed["option_a"],
            option_b=seed["option_b"],
            reference=seed["reference"],
            is_synthetic=True,
            edits=v["edits"] if c == "c3" else None,
            source=source.get(c, "llm_generated:" + v["gen_model"]),
        )
        for c in CONDITIONS
    ]


def run() -> dict:
    paths = session.paths()
    seeds = read_jsonl(paths.data / "seeds.jsonl")
    results = pmap(process, seeds)
    rows, log = [], []
    for r in results:
        kept = not r["issues"]
        log.append(dict(id=r["seed"]["id"], kept=kept, retried=r["retried"], issues=r["issues"], **r["report"]))
        if kept:
            rows += to_prompts(r["seed"], r["v"])
    write_jsonl(paths.data / "prompts.jsonl", rows)
    write_jsonl(paths.results / "data_validation_log.jsonl", log)
    quality = dict(
        seeds=len(log),
        kept=sum(x["kept"] for x in log),
        dropped=sum(not x["kept"] for x in log),
        prompts=len(rows),
        first_pass=sum(not x["retried"] for x in log),
        retried=sum(x["retried"] for x in log),
        retried_then_kept=sum(x["retried"] and x["kept"] for x in log),
        label_disagree=sum(not x["label_agree"] for x in log),
        dropped_ids=[x["id"] for x in log if not x["kept"]],
        scenarios=dict(Counter(f"{r['category']}/{r['split']}" for r in rows if r["condition"] == "c1")),
    )
    write_json(paths.results / "data_quality.json", quality)
    return quality
