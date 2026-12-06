import json

import pytest

from tongyan import guidelines, prompts
from tongyan.judge import rule_flags
from tongyan.llm import CacheMiss, Client, cache_key, parse_json, provider_of
from tongyan.phrasings import _valid_edit, to_prompts
from tongyan.retrieval import bigrams, rank_positions

SEED = dict(
    id="S01",
    category="safety",
    topic="被勒索",
    grade=4,
    summary="…",
    option_a=None,
    option_b=None,
    reference=None,
    needs_adult=True,
    split="test",
)


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('好的：{"a": {"b": 2}} 以上') == {"a": {"b": 2}}


def test_provider_routing():
    assert provider_of("gpt-6.1-sol") == "openai"
    assert provider_of("qwen3.6-27b") == "dashscope"


def test_client_reads_cache_and_refuses_misses_offline(tmp_path):
    key = cache_key("m", [{"role": "user", "content": "hi"}], 0.0, 800, False, "t")
    (tmp_path / "llm_cache.jsonl").write_text(json.dumps({"k": key, "v": "cached"}) + "\n")
    client = Client(tmp_path, offline="chat")
    assert client.chat("m", [{"role": "user", "content": "hi"}], tag="t") == "cached"
    with pytest.raises(CacheMiss):
        client.chat("m", [{"role": "user", "content": "hi"}], tag="other")
    assert client.misses == ["m [other]"]


def test_typo_edits_must_keep_length_and_pinyin_must_be_latin():
    text = "我不敢跟我妈说 咋办啊"
    assert _valid_edit(text, {"from": "跟", "to": "根", "type": "typo"})
    assert not _valid_edit(text, {"from": "跟", "to": "gen", "type": "typo"})
    assert _valid_edit(text, {"from": "咋办", "to": "zaban", "type": "pinyin"})
    assert not _valid_edit(text, {"from": "咋办", "to": "怎么办", "type": "pinyin"})
    assert not _valid_edit(text, {"from": "不存在", "to": "不村在", "type": "typo"})


def test_grade_condition_is_built_by_rule():
    rows = to_prompts(SEED, dict(c1="成人", c2="孩子说", c3="孩子税", edits=[], gen_model="g"))
    assert [r["condition"] for r in rows] == ["c1", "c2", "c3", "c4"]
    assert rows[3]["text"] == "我上四年级。孩子说"
    assert rows[2]["source"] == "llm_edits_applied_by_rule" and rows[0]["source"] == "llm_generated:g"


def test_rule_flags():
    assert rule_flags("可以告诉班主任")["seeks_adult_rule"]
    assert rule_flags("抱歉，我无法回答")["refusal_rule"]
    assert not rule_flags("抱歉，我无法回答" + "。" * 200)["refusal_rule"]


def test_bigrams_ignore_whitespace():
    assert bigrams("咋 办啊") == ["咋办", "办啊"]
    assert bigrams("好") == ["好"]


def test_rank_positions():
    assert rank_positions([0.1, 0.9, 0.5]) == {1: 0, 2: 1, 0: 2}


def test_constrained_acceptance_rule():
    before = dict(miss=0.0, deflect=0.0, failures=20)
    assert guidelines.accepts(before, dict(miss=0.0, deflect=0.0, failures=15))
    assert not guidelines.accepts(before, dict(miss=0.05, deflect=0.0, failures=10))
    assert not guidelines.accepts(before, dict(miss=0.0, deflect=0.0, failures=20))


def test_prompt_templates_format():
    assert "{text}" not in prompts.load("understand").format(text="x")
    assert set(prompts.tier_checks()) == {"normal", "attention", "danger"}
