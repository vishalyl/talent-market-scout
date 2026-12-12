import pytest

from scout import llm
from scout.tools import adzuna
from tests.fakes import FakeAdzuna, FakeBackend


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    """Every test gets fake LLM + fake jobs API and writes outputs to a temp dir."""
    monkeypatch.chdir(tmp_path)
    llm.set_backend(FakeBackend())
    adzuna.set_client(FakeAdzuna())
    yield
    llm.set_backend(None)
    adzuna.set_client(None)
