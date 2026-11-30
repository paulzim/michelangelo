"""Tests for the fork-only Mac CA bundle export used by `ma sandbox create`.

Kept out of sandbox_test.py so upstream syncs don't conflict there.
"""

import subprocess
from pathlib import Path
from unittest import mock

import pytest

from michelangelo.cli.sandbox import sandbox

KEYCHAIN_PEM = "-----BEGIN CERTIFICATE-----\nKEYCHAIN\n-----END CERTIFICATE-----"
ZSCALER_PEM = "-----BEGIN CERTIFICATE-----\nZSCALER\n-----END CERTIFICATE-----\n"


@pytest.fixture
def on_mac():
    """Pretend to run on macOS with a `security` export that succeeds."""
    done = subprocess.CompletedProcess([], 0, stdout=KEYCHAIN_PEM, stderr="")
    with (
        mock.patch("platform.system", return_value="Darwin"),
        mock.patch.object(sandbox.subprocess, "run", return_value=done),
    ):
        yield


def _export(tmp_path: Path) -> str:
    with mock.patch.object(sandbox.tempfile, "tempdir", str(tmp_path)):
        path = sandbox._export_mac_ca_bundle()
    assert path is not None
    return Path(path).read_text()


def test_appends_zscaler_pem_from_env(on_mac, tmp_path, monkeypatch):
    """ZSCALER_CA_PEM is appended after the keychain certs."""
    pem = tmp_path / "zscaler.pem"
    pem.write_text(ZSCALER_PEM)
    monkeypatch.setenv("ZSCALER_CA_PEM", str(pem))

    bundle = _export(tmp_path)

    assert bundle == KEYCHAIN_PEM + "\n" + ZSCALER_PEM


def test_missing_env_file_is_ignored(on_mac, tmp_path, monkeypatch, capsys):
    """A ZSCALER_CA_PEM that isn't a file is skipped with a warning."""
    monkeypatch.setenv("ZSCALER_CA_PEM", str(tmp_path / "absent.pem"))

    bundle = _export(tmp_path)

    assert bundle == KEYCHAIN_PEM
    out = capsys.readouterr().out
    assert "is not a file" in out
    assert "gotcha #24" in out


def test_default_path_next_to_repo(on_mac, tmp_path, monkeypatch):
    """Without the env var, the michelangelo-examples sibling PEM is used."""
    monkeypatch.delenv("ZSCALER_CA_PEM", raising=False)
    # Lay out <root>/michelangelo/python/michelangelo/cli/sandbox and the
    # sibling <root>/michelangelo-examples/.docker/zscaler-root-ca.pem.
    sandbox_dir = tmp_path / "michelangelo" / "python" / "michelangelo" / "cli"
    sandbox_dir = sandbox_dir / "sandbox"
    sandbox_dir.mkdir(parents=True)
    docker_dir = tmp_path / "michelangelo-examples" / ".docker"
    docker_dir.mkdir(parents=True)
    (docker_dir / "zscaler-root-ca.pem").write_text(ZSCALER_PEM)
    monkeypatch.setattr(sandbox, "_dir", sandbox_dir)

    bundle = _export(tmp_path)

    assert bundle.endswith(ZSCALER_PEM)


def test_no_pem_anywhere_warns(on_mac, tmp_path, monkeypatch, capsys):
    """With no PEM at all, the bundle is keychain-only and a warning prints."""
    monkeypatch.delenv("ZSCALER_CA_PEM", raising=False)
    monkeypatch.setattr(sandbox, "_zscaler_ca_pem", lambda: None)

    bundle = _export(tmp_path)

    assert bundle == KEYCHAIN_PEM
    assert "no Zscaler root CA found" in capsys.readouterr().out


def test_not_mac_returns_none():
    """Off macOS there is nothing to export."""
    with mock.patch("platform.system", return_value="Linux"):
        assert sandbox._export_mac_ca_bundle() is None
