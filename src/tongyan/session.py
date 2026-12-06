"""Process-wide paths and API client, set once by the command line entry point."""

from .config import Paths
from .llm import Client

_paths: Paths | None = None
_client: Client | None = None


def setup(paths: Paths, offline: str = "") -> None:
    global _paths, _client
    _paths = paths.ensure()
    _client = Client(paths.cache, usage_file=paths.results / "token_usage.json", offline=offline)


def paths() -> Paths:
    if _paths is None:
        setup(Paths.from_env())
    return _paths


def client() -> Client:
    if _client is None:
        setup(Paths.from_env())
    return _client
