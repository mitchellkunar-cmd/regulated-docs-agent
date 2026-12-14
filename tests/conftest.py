import pytest


@pytest.fixture(autouse=True)
def _isolated_caches(tmp_path, monkeypatch):
    """Keyword indexes and embeddings built from test fixtures go to a temporary directory, never
    into the project's .cache."""
    monkeypatch.setenv("RDA_INDEX_CACHE", str(tmp_path / "index"))
    monkeypatch.setenv("RDA_EMBEDDING_CACHE", str(tmp_path / "embeddings"))
