import pytest

from shiplab import store


@pytest.fixture(autouse=True)
def local_store(tmp_path, monkeypatch):
    """Every test gets its own empty folder in place of the buckets."""
    monkeypatch.setattr(store, "ROOT", str(tmp_path / "store"))
    monkeypatch.setattr(store, "S3", False)
