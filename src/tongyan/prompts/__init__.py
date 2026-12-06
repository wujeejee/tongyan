import json
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache
def load(name: str) -> str:
    """Prompt template `name`.txt, byte for byte (cache keys depend on the exact text)."""
    return (_DIR / f"{name}.txt").read_text(encoding="utf-8")


@lru_cache
def tier_checks() -> dict[str, str]:
    return json.loads((_DIR / "review_tier_checks.json").read_text(encoding="utf-8"))
