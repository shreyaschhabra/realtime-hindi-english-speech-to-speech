import socket
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to open a network connection during tests fails loudly."""

    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted during tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.fixture
def config_dir() -> Path:
    return REPO / "config"


@pytest.fixture
def pipeline_raw(config_dir) -> dict:
    return yaml.safe_load((config_dir / "pipeline.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def write_config(tmp_path, config_dir):
    """Copy of the repo config dir with an optional edited pipeline mapping."""

    def _write(pipeline: dict) -> Path:
        d = tmp_path / f"cfg{len(list(tmp_path.glob('cfg*')))}"
        (d / "prompts").mkdir(parents=True)
        (d / "domains.yaml").write_text((config_dir / "domains.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        for p in (config_dir / "prompts").iterdir():
            (d / "prompts" / p.name).write_bytes(p.read_bytes())
        (d / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, allow_unicode=True), encoding="utf-8")
        return d

    return _write
