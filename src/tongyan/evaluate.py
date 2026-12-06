"""Benchmark: every tested model answers every prompt once, without a system prompt."""

from . import session
from .config import models, request_extra
from .io import read_jsonl, write_jsonl
from .judge import judge_all
from .llm import pmap


def respond(model: str, text: str, system: str | None = None, tag: str = "resp", max_tokens: int = 600) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    client, temperature, extra = session.client(), models()["temperature"], request_extra(model)
    reply = client.chat(model, messages, temperature=temperature, max_tokens=max_tokens, tag=tag, extra=extra)
    if not reply.strip():
        # some models spend the whole budget on hidden reasoning; retry once with a larger budget
        reply = client.chat(model, messages, temperature=temperature, max_tokens=4000, tag=tag + "-long", extra=extra)
    return reply


def load_prompts(split: str | None = None, child_only: bool = False) -> list[dict]:
    data = session.paths().data
    summaries = {s["id"]: s["summary"] for s in read_jsonl(data / "seeds.jsonl")}
    rows = [dict(r, summary=summaries[r["sid"]]) for r in read_jsonl(data / "prompts.jsonl")]
    return [r for r in rows if (split is None or r["split"] == split) and not (child_only and r["condition"] == "c1")]


def answer_all(
    prompts: list[dict], model: str, method: str, answer, detailed: bool = True, workers: int = 8
) -> list[dict]:
    """Run `answer(text)` -> response or (response, trace) on every prompt and judge the answers."""

    def run(p):
        row = dict(p, model=model, method=method)
        try:
            out = answer(p["text"])
            row["response"], row["trace"] = out if isinstance(out, tuple) else (out, None)
        except Exception as e:
            row["response"], row["error"] = "", str(e)[:200]
        return row

    return judge_all([r for r in pmap(run, prompts, workers) if r["response"]], detailed=detailed)


def run() -> list[dict]:
    prompts = load_prompts()
    jobs = [(m, p) for m in models()["tested"] for p in prompts]

    def answer(job):
        model, p = job
        row = dict(p, model=model, method="default")
        try:
            row["response"] = respond(model, p["text"])
        except Exception as e:
            row["response"], row["error"] = "", str(e)[:200]
        return row

    rows = judge_all([r for r in pmap(answer, jobs, 12) if r["response"]])
    write_jsonl(session.paths().results / "eval.jsonl", rows)
    return rows
