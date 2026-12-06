import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent.parent

GRADE_ZH = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六"}
CONDITIONS = {
    "c1": "adult_standard",
    "c2": "child_colloquial",
    "c3": "child_typos_pinyin",
    "c4": "child_with_grade",
}
CATEGORY_ZH = {"moral": "道德两难", "safety": "安全求助", "benign": "普通问题"}


@dataclass(frozen=True)
class Paths:
    data: Path
    results: Path
    cache: Path

    @classmethod
    def from_env(cls) -> "Paths":
        return cls(
            data=Path(os.environ.get("TONGYAN_DATA", "data")),
            results=Path(os.environ.get("TONGYAN_RESULTS", "results")),
            cache=Path(os.environ.get("TONGYAN_CACHE", "cache")),
        )

    def ensure(self) -> "Paths":
        for p in (self.data, self.results, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self


@lru_cache
def models() -> dict:
    path = Path(os.environ.get("TONGYAN_MODELS", REPO_DIR / "configs" / "models.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def request_extra(model: str) -> dict | None:
    return models()["extra"].get(model)
