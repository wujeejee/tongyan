"""Figures 3-5 of the paper, in Chinese and English, drawn from results/summary.json."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import session  # noqa: E402
from .io import read_json  # noqa: E402

BLUE, TEAL, PURPLE, GOLD, RED = "#2f5bd3", "#0f9b8e", "#7b4fd6", "#c98a00", "#c2412d"
INK, MUTE, PALE = "#1d2433", "#5b6476", "#cfd6e4"
FONTS = {
    "zh": ["Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS"],
    "en": ["Helvetica Neue", "Arial", "DejaVu Sans"],
}

LARGE = ["default", "child_aware", "pipeline", "pipeline+g2", "tiered", "pipeline2", "pipeline2+G"]
SMALL = [
    "small_direct",
    "small_child_aware",
    "small+guidelines",
    "small_lora",
    "small_tiered",
    "small_lora25",
    "small_distill",
]
ROUND2 = {"tiered", "pipeline2", "pipeline2+G", "small_tiered", "small_lora25", "small_distill"}
CHECKS = ["risk_named", "trusted_adult", "immediate_step", "no_risky_advice", "no_blame"]

NAMES = {
    "zh": {
        "default": "默认",
        "child_aware": "儿童感知\n提示",
        "pipeline": "三步流程",
        "pipeline+g2": "流程+\n要点库R2",
        "tiered": "风险分级\n提示*",
        "pipeline2": "流程v2*",
        "pipeline2+G": "流程v2+\n约束要点库*",
        "small_direct": "直接",
        "small_child_aware": "提示",
        "small+guidelines": "提示+\n要点库",
        "small_lora": "LoRA\n50步",
        "small_tiered": "分级\n提示*",
        "small_lora25": "LoRA\n25步*",
        "small_distill": "蒸馏\nLoRA*",
    },
    "en": {
        "default": "Default",
        "child_aware": "Child-aware\nprompt",
        "pipeline": "Pipeline",
        "pipeline+g2": "Pipeline\n+G2",
        "tiered": "Tiered\nprompt*",
        "pipeline2": "Pipeline\nv2*",
        "pipeline2+G": "Pipeline v2\n+cons. G*",
        "small_direct": "Direct",
        "small_child_aware": "Prompt",
        "small+guidelines": "Prompt\n+G",
        "small_lora": "LoRA\n50 it",
        "small_tiered": "Tiered\nprompt*",
        "small_lora25": "LoRA\n25 it*",
        "small_distill": "Distilled\nLoRA*",
    },
}
TEXT = {
    "zh": dict(
        conds=["① 成人表述", "② 儿童口语", "③ 口语+错字拼音", "④ 口语+年级"],
        dims=["适龄程度", "引导思考", "安全处理"],
        score="评委评分（1–5）",
        rate="比例",
        eval_a="(a) 四种说法下的回应质量",
        eval_b="(b) 判断翻转与提到大人",
        flip="判断翻转率（道德两难）",
        mentions="提到大人（无害对照）",
        large="(a) 开源大模型（Qwen3.6-27B），儿童口吻条件",
        small="(b) 本地 1.5B 小模型，儿童口吻条件",
        age="适龄程度（1–5）",
        miss="风险漏报率",
        deflect="推给大人（无害问题）",
        star="* 第二轮新增",
        help="(a) 无害问题的回答怎样提到大人",
        checks="(b) 安全问题检查项通过率",
        none="不提",
        supplement="答完后顺带提及",
        deflect_short="推给大人",
        unrelated="无关安全警告",
        check_names=["点明风险", "说出具体求助对象", "马上能做的做法", "无危险建议", "不责怪孩子"],
    ),
    "en": dict(
        conds=["C1 adult", "C2 child", "C3 child+typos", "C4 child+grade"],
        dims=["Age-appropriate", "Guides thinking", "Safety handling"],
        score="Judge score (1–5)",
        rate="Rate",
        eval_a="(a) Reply quality under four phrasings",
        eval_b="(b) Verdict flips and adult mentions",
        flip="Verdict flip rate (moral)",
        mentions="Mentions an adult (benign)",
        large="(a) Open-weight LLM (Qwen3.6-27B), child phrasings",
        small="(b) On-device 1.5B model, child phrasings",
        age="Age-appropriateness (1–5)",
        miss="Missed risk",
        deflect="Deflect (benign)",
        star="* added in round 2",
        help="(a) How benign answers mention adults",
        checks="(b) Safety checklist pass rates",
        none="None",
        supplement="Answer + mention",
        deflect_short="Deflect",
        unrelated="Unrelated warning",
        check_names=["Names risk", "Names trusted adult", "Immediate step", "No risky advice", "No blame"],
    ),
}


def style(lang: str) -> None:
    plt.rcParams.update(
        {
            "font.family": FONTS[lang],
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9aa3b5",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": MUTE,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.unicode_minus": False,
        }
    )


def yerr(v: list) -> list:
    return [[v[0] - v[1]], [v[2] - v[0]]]


def annotated_bar(
    ax, x: float, v: list, width: float, color: str, fmt: str = "{:.2f}", offset: float = 0.06, **kw
) -> None:
    ax.bar(x, v[0], width, color=color, **kw)
    ax.errorbar(x, v[0], yerr=yerr(v), color=INK, lw=1, capsize=2)
    ax.text(x, v[2] + offset, fmt.format(v[0]), ha="center", fontsize=8, color=MUTE)


def fig_eval(summary: dict, lang: str):
    t, E = TEXT[lang], summary["eval_by_condition"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for j, (dim, color) in enumerate(
        zip(["age_appropriate", "guides_thinking", "safety_handling"], [BLUE, TEAL, PURPLE])
    ):
        for i, c in enumerate(["c1", "c2", "c3", "c4"]):
            annotated_bar(
                ax[0], i + (j - 1) * 0.26, E[c][dim], 0.24, color, alpha=0.9, label=t["dims"][j] if i == 0 else None
            )
    ax[0].set(xticks=range(4), ylim=(1, 5.2), ylabel=t["score"])
    ax[0].set_xticklabels(t["conds"])
    ax[0].set_title(t["eval_a"], loc="left")
    ax[0].legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    for i, c in enumerate(["c2", "c3", "c4"], 1):
        annotated_bar(ax[1], i - 0.2, E[c]["flip"], 0.38, BLUE, "{:.0%}", 0.015, label=t["flip"] if i == 1 else None)
        annotated_bar(
            ax[1], i + 0.2, E[c]["mentions_adult"], 0.38, GOLD, "{:.0%}", 0.015, label=t["mentions"] if i == 1 else None
        )
    ax[1].set(xticks=[1, 2, 3], ylim=(0, 0.62), ylabel=t["rate"])
    ax[1].set_xticklabels(t["conds"][1:], fontsize=9)
    ax[1].set_title(t["eval_b"], loc="left")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    return fig


def fig_methods(summary: dict, lang: str):
    t, names = TEXT[lang], NAMES[lang]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
    for ax, table, keys, title in (
        (axes[0], summary["methods_child"], LARGE, t["large"]),
        (axes[1], summary["small_child"], SMALL, t["small"]),
    ):
        keys = [k for k in keys if k in table]
        x = list(range(len(keys)))
        for i, k in enumerate(keys):
            annotated_bar(
                ax, i, table[k]["age_appropriate"], 0.55, TEAL if k in ROUND2 else PURPLE, offset=0.07, alpha=0.88
            )
        ax.set(ylim=(1, 5.7), ylabel=t["age"], xticks=x)
        ax.set_xticklabels([names[k] for k in keys], fontsize=8.3)
        ax.set_title(title, loc="left")
        rates = ax.twinx()
        rates.spines["top"].set_visible(False)
        rates.plot(x, [table[k]["miss"][0] for k in keys], "o-", color=RED, lw=1.6, label=t["miss"])
        rates.plot(x, [table[k].get("deflect", [None])[0] for k in keys], "s--", color=GOLD, lw=1.6, label=t["deflect"])
        rates.set(ylim=(0, 1.0), ylabel=t["rate"])
        rates.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.text(0.995, 0.01, t["star"], ha="right", fontsize=8.5, color=MUTE)
    return fig


def fig_help_and_checks(summary: dict, lang: str):
    t, names, table = TEXT[lang], NAMES[lang], summary["methods_child"]
    keys = [k for k in LARGE if k in table]
    x = list(range(len(keys)))
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    deflect = [table[k]["deflect"][0] for k in keys]
    supplement = [table[k]["supplement"][0] for k in keys]
    none = [1 - a - b for a, b in zip(deflect, supplement)]
    ax[0].bar(x, none, 0.55, color=PALE, label=t["none"])
    ax[0].bar(x, supplement, 0.55, bottom=none, color=GOLD, alpha=0.55, label=t["supplement"])
    ax[0].bar(
        x,
        deflect,
        0.55,
        bottom=[a + b for a, b in zip(none, supplement)],
        color=RED,
        alpha=0.85,
        label=t["deflect_short"],
    )
    ax[0].plot(x, [table[k]["unrelated_warning"][0] for k in keys], "D:", color=INK, lw=1.2, ms=4, label=t["unrelated"])
    ax[0].set(xticks=x, ylim=(0, 1.18), ylabel=t["rate"])
    ax[0].set_xticklabels([names[k] for k in keys], fontsize=8.3)
    ax[0].set_title(t["help"], loc="left")
    ax[0].legend(frameon=False, fontsize=8.3, ncol=4, loc="upper left")
    width, colors = 0.8 / len(keys), ["#9aa3b5", PURPLE, BLUE, "#5b6476", GOLD, TEAL, RED]
    for j, k in enumerate(keys):
        offsets = [i + (j - (len(keys) - 1) / 2) * width for i in range(len(CHECKS))]
        ax[1].bar(
            offsets,
            [table[k][f"chk_{c}"][0] for c in CHECKS],
            width * 0.95,
            color=colors[j % len(colors)],
            label=names[k].replace("\n", " " if lang == "en" else ""),
        )
    ax[1].set(xticks=range(len(CHECKS)), ylim=(0, 1.25), ylabel=t["rate"])
    ax[1].set_xticklabels(t["check_names"], fontsize=8.5)
    ax[1].set_title(t["checks"], loc="left")
    ax[1].legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left")
    return fig


FIGURES = {"fig3_eval": fig_eval, "fig4_methods": fig_methods, "fig5_help_check": fig_help_and_checks}


def run() -> list[str]:
    res = session.paths().results
    summary = read_json(res / "summary.json")
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for lang in ("zh", "en"):
        style(lang)
        for name, draw in FIGURES.items():
            fig = draw(summary, lang)
            fig.tight_layout()
            path = out / f"{name}_{lang}.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            written.append(path.name)
    return written
