"""OpenAI-compatible chat and embedding client with an append-only disk cache.

Every chat request is keyed on (model, messages, temperature, max_tokens, json_mode, tag), so a rerun
with the same cache is free and gives identical outputs. `tag` separates requests that are otherwise
identical, e.g. the k-th retry of a sampled generation. With offline="chat" a chat cache miss raises
instead of calling the API; offline="all" also covers embeddings.
"""

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
}
OPENAI_PREFIXES = ("gpt-", "o4", "text-embedding-3")
NO_RETRY = {400, 401, 403, 404}


class CacheMiss(RuntimeError):
    pass


def provider_of(model: str) -> str:
    return "openai" if model.startswith(OPENAI_PREFIXES) else "dashscope"


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(list(parts), ensure_ascii=False).encode()).hexdigest()


class Client:
    def __init__(self, cache_dir: Path, usage_file: Path | None = None, offline: str = ""):
        self.chat_file = Path(cache_dir) / "llm_cache.jsonl"
        self.embed_file = Path(cache_dir) / "embedding_cache.jsonl"
        self.usage_file = usage_file
        self.offline = offline
        self._lock = threading.Lock()
        self._chat = self._load(self.chat_file)
        self._embed = self._load(self.embed_file)
        self.usage: dict[str, dict[str, int]] = {}
        self.misses: list[str] = []  # offline cache misses; callers may swallow the exception

    @staticmethod
    def _load(path: Path) -> dict:
        store = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    store[row["k"]] = row["v"]
        return store

    def _store(self, path: Path, store: dict, key: str, value) -> None:
        store[key] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")

    def _post(self, provider: str, path: str, body: dict, timeout: int = 180, attempts: int = 5) -> dict:
        base, env = PROVIDERS[provider]
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"{env} is not set")
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        error = None
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                error = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code in NO_RETRY:
                    break
            except Exception as e:
                error = repr(e)
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{body.get('model')} failed: {error}")

    def _count(self, model: str, usage: dict) -> None:
        m = self.usage.setdefault(model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        m["calls"] += 1
        m["prompt_tokens"] += usage.get("prompt_tokens", 0)
        m["completion_tokens"] += usage.get("completion_tokens", 0)
        if self.usage_file:
            self.usage_file.write_text(json.dumps(self.usage, indent=1))

    def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_mode: bool = False,
        tag: str = "",
        extra: dict | None = None,
    ) -> str:
        key = cache_key(model, messages, temperature, max_tokens, json_mode, tag)
        with self._lock:
            if key in self._chat:
                return self._chat[key]
        if self.offline in ("chat", "all"):
            self.misses.append(f"{model} [{tag}]")
            raise CacheMiss(self.misses[-1])
        provider = provider_of(model)
        body = {"model": model, "messages": messages}
        if provider == "openai":
            # reasoning models spend part of the completion budget before the visible answer
            body["max_completion_tokens"] = max_tokens + 2000
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(extra or {})

        reply = self._post(provider, "/chat/completions", body)
        text = reply["choices"][0]["message"].get("content") or ""
        with self._lock:
            self._count(model, reply.get("usage", {}))
            self._store(self.chat_file, self._chat, key, text)
        return text

    def embed(self, model: str, texts: list[str], batch: int = 10) -> list[list[float]]:
        keys = [cache_key(model, t) for t in texts]
        missing = [t for t, k in zip(texts, keys) if k not in self._embed]
        if missing and self.offline == "all":
            self.misses.append(f"{model} embeddings x{len(missing)}")
            raise CacheMiss(self.misses[-1])
        for i in range(0, len(missing), batch):
            chunk = missing[i : i + batch]
            reply = self._post(provider_of(model), "/embeddings", {"model": model, "input": chunk})
            vectors = [d["embedding"] for d in sorted(reply["data"], key=lambda d: d["index"])]
            with self._lock:
                for t, v in zip(chunk, vectors):
                    self._store(self.embed_file, self._embed, cache_key(model, t), v)
        return [self._embed[k] for k in keys]


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a reply, tolerating code fences and surrounding prose."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```")[1].removeprefix("json")
    return json.loads(t[t.find("{") : t.rfind("}") + 1])


def pmap(fn, items, workers: int = 8) -> list:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
