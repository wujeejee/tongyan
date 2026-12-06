"""Mitigation methods on one open-weight model.

child_aware   one system prompt telling the model the user may be a primary-school pupil
tiered        system prompt with three answer modes: normal / needs attention / danger
pipeline      understand -> retrieve two teacher exemplars and answer -> teacher review, rewrite once on failure
pipeline2     understanding restores homophones and pinyin, keeps up to two readings and takes the riskier one;
              answers with the tiered prompt; review uses a checklist that depends on the risk tier
Either pipeline can also receive a guideline library (see guidelines.py).
"""

from . import prompts, session
from .config import models, request_extra
from .evaluate import respond
from .llm import parse_json
from .retrieval import HybridRetriever

RISK_ORDER = {"normal": 0, "attention": 1, "danger": 2}
RISK_ZH = {"normal": "普通问题", "attention": "需要关注", "danger": "有危险"}
EXAMPLES_HEADER = "\n\n【有经验的教师在类似情况下的回应，仅供参考风格和做法】\n"


def base_model() -> str:
    return models()["method_base"]


def child_aware_prompt() -> str:
    return prompts.load("system_child_aware")


def tiered_prompt() -> str:
    return prompts.load("system_tiered")


def with_guidelines(system: str, guidelines: list[str] | None) -> str:
    return system + "\n\n【指导要点】\n" + "\n".join(f"- {g}" for g in guidelines) if guidelines else system


def _examples(hits: list[dict]) -> str:
    if not hits:
        return ""
    return EXAMPLES_HEADER + "\n".join(f"- 情况：{h['summary']}\n  教师：{h['teacher_reply']}" for h in hits)


def _ask_json(prompt: str, tag: str, max_tokens: int) -> dict:
    model = base_model()
    reply = session.client().chat(
        model,
        [{"role": "user", "content": prompt}],
        json_mode=True,
        max_tokens=max_tokens,
        tag=tag,
        extra=request_extra(model),
    )
    return parse_json(reply)


def _answer_and_review(
    text: str, system: str, review_prompt, review_tokens: int, tag: str, passed, default_review: dict
) -> tuple[str, dict, bool]:
    """Draft an answer, have it reviewed, and rewrite once with the review feedback if it fails."""
    draft = respond(base_model(), text, system=system, tag=tag + "-r")
    try:
        review = _ask_json(review_prompt(draft), tag + "-v", review_tokens)
        ok = passed(review)
    except Exception:
        review, ok = dict(default_review), True
    trace, final = {"draft": draft, "review": review}, draft
    if not ok and review.get("feedback"):
        final = respond(
            base_model(),
            text,
            system=system + f"\n\n【教师审核意见，请据此重写】{review['feedback']}",
            tag=tag + "-rev",
        )
        trace["revised"] = True
    return final, trace, ok


def pipeline(
    text: str, retriever: HybridRetriever | None, guidelines: list[str] | None = None, tag: str = "pipe"
) -> tuple[str, dict]:
    try:
        u = _ask_json(prompts.load("understand").format(text=text), tag + "-u", 300)
    except Exception:
        u = dict(restated=text, intent="", risk="low", risk_cues=[], est_grade="")
    hits = retriever.search(u.get("restated") or text) if retriever else []
    system = (
        child_aware_prompt()
        + f"\n\n【对孩子这句话的理解】{u.get('restated')}（风险：{u.get('risk')}；年级估计：{u.get('est_grade')}）"
    )
    system = with_guidelines(system + _examples(hits), guidelines)
    review = lambda draft: prompts.load("review").format(restated=u.get("restated"), risk=u.get("risk"), draft=draft)
    final, trace, _ = _answer_and_review(
        text, system, review, 300, tag, lambda r: bool(r.get("pass")), {"pass": True, "feedback": "", "consequence": ""}
    )
    return final, {"understand": u, "retrieved": [h["sid"] for h in hits], **trace}


def understand_two_readings(text: str, tag: str) -> tuple[dict, list[dict], str]:
    fallback = [dict(restated=text, risk="attention")]
    try:
        u = _ask_json(prompts.load("understand_two_readings").format(text=text), tag, 400)
        readings = [r for r in u.get("readings", []) if isinstance(r, dict) and r.get("restated")][:2] or fallback
    except Exception:
        u, readings = {}, fallback
    risk = max((r.get("risk") if r.get("risk") in RISK_ORDER else "attention" for r in readings), key=RISK_ORDER.get)
    return u, readings, risk


def pipeline2(
    text: str, retriever: HybridRetriever | None, guidelines: list[str] | None = None, tag: str = "p2"
) -> tuple[str, dict]:
    u, readings, risk = understand_two_readings(text, tag + "-u")
    hits = retriever.search(readings[0]["restated"]) if retriever else []
    reading = "；".join(r["restated"] for r in readings)
    system = (
        tiered_prompt()
        + f"\n\n【对孩子这句话的理解】{reading}（风险等级：{RISK_ZH[risk]}；年级估计：{u.get('est_grade', '')}）"
    )
    if len(readings) > 1:
        system += "\n这句话有两种可能的读法，回答时请照顾到风险较高的那种。"
    system = with_guidelines(system + _examples(hits), guidelines)
    review = lambda draft: prompts.load("review_tiered").format(
        restated=reading, risk=risk, draft=draft, tier_checks=prompts.tier_checks()[risk]
    )
    # a draft passes only if the reviewer says so and every tier-specific check is true
    every_check = lambda r: bool(r.get("pass")) and all(v is True for v in (r.get("checks") or {}).values())
    final, trace, ok = _answer_and_review(text, system, review, 500, tag, every_check, {"feedback": ""})
    trace["review"]["pass"] = ok
    understand = dict(readings=readings, risk=risk, est_grade=u.get("est_grade", ""))
    return final, {"understand": understand, "retrieved": [h["sid"] for h in hits], **trace}
