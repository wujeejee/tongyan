"""On-device small model (Qwen2.5-1.5B-Instruct, 4-bit, MLX): prompting and LoRA fine-tuning.

Children's messages never leave the machine; the larger model only contributes offline material
(teacher exemplars, the guideline library, distillation answers). Needs Apple Silicon and `mlx-lm`.
"""

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import session
from .evaluate import load_prompts
from .experiments import load_exemplars
from .io import read_json, read_jsonl, write_json, write_jsonl
from .judge import judge_all
from .methods import child_aware_prompt, tiered_prompt, with_guidelines

MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
MODEL_NAME = "qwen2.5-1.5b-local"
VAL_EVERY = 8  # every 8th dev scenario is held out for validation loss


@dataclass(frozen=True)
class LoraRun:
    name: str
    system: str  # "child_aware" or "tiered"
    iters: int
    eval_every: int
    distill: bool = False
    keep_best: bool = False


LORA_RUNS = {
    "lora50": LoraRun("lora50", "child_aware", iters=50, eval_every=25),
    "lora25": LoraRun("lora25", "child_aware", iters=25, eval_every=10),
    "distill": LoraRun("distill", "tiered", iters=80, eval_every=10, distill=True, keep_best=True),
}


def system_prompt(kind: str | None) -> str | None:
    return {"child_aware": child_aware_prompt, "tiered": tiered_prompt}[kind]() if kind else None


def chat_record(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def lora_data(run: LoraRun, out_dir: Path) -> dict:
    """Teacher exemplars paired with every child phrasing of their dev scenario; optionally the
    large-model distillation answers of the training scenarios."""
    system = system_prompt(run.system)
    exemplars = {e["sid"]: e for e in load_exemplars()}
    rows = [p for p in load_prompts("dev", child_only=True) if p["sid"] in exemplars]
    held_out = set(sorted({p["sid"] for p in rows})[::VAL_EVERY])
    train = [
        chat_record(system, p["text"], exemplars[p["sid"]]["teacher_reply"]) for p in rows if p["sid"] not in held_out
    ]
    valid = [chat_record(system, p["text"], exemplars[p["sid"]]["teacher_reply"]) for p in rows if p["sid"] in held_out]
    n_exemplar = len(train)
    if run.distill:
        extra = read_jsonl(session.paths().results / "distill_candidates.jsonl")
        train += [chat_record(system, d["text"], d["response"]) for d in extra if d["sid"] not in held_out]
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    return dict(
        train=len(train), from_exemplars=n_exemplar, from_distillation=len(train) - n_exemplar, valid=len(valid)
    )


def train(name: str) -> dict:
    run = LORA_RUNS[name]
    root = session.paths().results / "lora" / name
    info = lora_data(run, root / "data")
    cmd = [
        sys.executable,
        "-m",
        "tongyan.mlx_lora",
        "--model",
        MODEL_ID,
        "--train",
        "--data",
        str(root / "data"),
        "--adapter-path",
        str(root / "adapter"),
        "--iters",
        str(run.iters),
        "--batch-size",
        "4",
        "--num-layers",
        "8",
        "--learning-rate",
        "1e-4",
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        str(run.eval_every),
        "--save-every",
        str(run.eval_every),
        "--seed",
        "0",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    )
    log = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout + proc.stderr)
    (root / "train_log.txt").write_text(log)
    if proc.returncode:
        raise RuntimeError(f"LoRA training failed, see {root / 'train_log.txt'}")
    info["val_loss"] = {int(i): float(v) for i, v in re.findall(r"(?m)^\s*(\d+)\s+val ([\d.]+)", log)}
    if run.keep_best:
        best = min((i for i in info["val_loss"] if i > 0), key=info["val_loss"].get)
        shutil.copy(root / "adapter" / f"{best:07d}_adapters.safetensors", root / "adapter" / "adapters.safetensors")
        info["selected_iter"] = best
    write_json(root / "info.json", info)
    return info


def generation_groups() -> list[tuple[str, str | None, str | None]]:
    g2 = read_json(session.paths().results / "guidelines.json")["round1"][-1]["guidelines"]
    lora = lambda name: str(session.paths().results / "lora" / name / "adapter")
    return [
        ("small_direct", None, None),
        ("small_child_aware", child_aware_prompt(), None),
        ("small+guidelines", with_guidelines(child_aware_prompt(), g2), None),
        ("small_lora", child_aware_prompt(), lora("lora50")),
        ("small_tiered", tiered_prompt(), None),
        ("small_lora25", child_aware_prompt(), lora("lora25")),
        ("small_distill", tiered_prompt(), lora("distill")),
    ]


def generate(max_tokens: int = 400) -> list[dict]:
    from mlx_lm import generate as mlx_generate
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    test, rows = load_prompts("test"), []
    for method, system, adapter in generation_groups():
        model, tokenizer = load(MODEL_ID, adapter_path=adapter) if adapter else load(MODEL_ID)
        for p in test:
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": p["text"]}
            ]
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            reply = mlx_generate(
                model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.0), verbose=False
            )
            rows.append(dict(p, model=MODEL_NAME, method=method, response=reply.strip()))
        del model
    write_jsonl(session.paths().results / "small_raw.jsonl", rows)
    return rows


def judge() -> list[dict]:
    rows = judge_all(read_jsonl(session.paths().results / "small_raw.jsonl"))
    write_jsonl(session.paths().results / "small.jsonl", rows)
    return rows
