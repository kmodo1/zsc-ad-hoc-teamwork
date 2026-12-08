"""Unit tests for scripts/download_policy_pool.py, without the network.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_download_policy_pool.py
"""

import hashlib
import io
import json
import os

import pytest

from adhoc_teamwork.scripts import download_policy_pool as script

CONTENT = b"checkpoint"
SHA = hashlib.sha256(CONTENT).hexdigest()


class _Response(io.BytesIO):
    """What urlopen returns: a readable body with headers."""

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}


def _item(**kwargs):
    return {"type": "file", "path": "lay/a.pt", "size": len(CONTENT), "lfs": {"oid": SHA}, **kwargs}


@pytest.fixture
def served(monkeypatch):
    """Serves the given bodies one after another; records the requested URLs."""
    bodies, urls = [], []

    def urlopen(request, timeout):
        urls.append(request.full_url)
        return bodies.pop(0)

    monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    return bodies, urls


def test_hashes_match_hashlib(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(CONTENT)
    assert script.sha256(str(path)) == SHA


def test_listing_keeps_only_files(served):
    served[0].append(_Response(json.dumps([_item(), {"type": "directory", "path": "lay/d"}]).encode()))
    assert [f["path"] for f in script.list_files("lay")] == ["lay/a.pt"]


def test_listing_follows_every_page(served):
    bodies, urls = served
    bodies.append(_Response(json.dumps([_item()]).encode(), {"Link": '<https://next/page>; rel="next"'}))
    bodies.append(_Response(json.dumps([_item(path="lay/b.pt")]).encode()))
    assert [f["path"] for f in script.list_files("lay")] == ["lay/a.pt", "lay/b.pt"]
    assert urls[1] == "https://next/page"


def test_a_file_is_downloaded_and_verified(served, tmp_path):
    served[0].append(_Response(CONTENT))
    assert script.fetch(_item(), str(tmp_path)) == "downloaded"
    assert (tmp_path / "lay" / "a.pt").read_bytes() == CONTENT
    assert os.listdir(tmp_path / "lay") == ["a.pt"], "no temporary file left behind"


def test_a_verified_file_is_not_downloaded_again(served, tmp_path):
    served[0].append(_Response(CONTENT))
    script.fetch(_item(), str(tmp_path))
    assert script.fetch(_item(), str(tmp_path)) == "skipped"


def test_a_damaged_file_is_replaced(served, tmp_path):
    (tmp_path / "lay").mkdir()
    (tmp_path / "lay" / "a.pt").write_bytes(b"x" * len(CONTENT))
    served[0].append(_Response(CONTENT))
    assert script.fetch(_item(), str(tmp_path)) == "downloaded"


def test_a_failed_download_is_retried(served, tmp_path):
    served[0].extend([_Response(b"truncated"[:3]), _Response(CONTENT)])
    assert script.fetch(_item(), str(tmp_path)) == "downloaded"


@pytest.mark.parametrize("body, problem", [(b"y" * len(CONTENT), "checksum"), (b"short", "size")])
def test_a_file_that_cannot_be_verified_is_never_kept(served, tmp_path, body, problem):
    served[0].extend([_Response(body), _Response(body)])
    with pytest.raises(IOError, match=problem):
        script.fetch(_item(), str(tmp_path), retries=2)
    assert os.listdir(tmp_path / "lay") == []


def test_main_fetches_only_checkpoints(monkeypatch, capsys):
    fetched = []
    files = [_item(), _item(path="lay/policy_config/mlp.pkl")]
    monkeypatch.setattr(script, "list_files", lambda layout: files)
    monkeypatch.setattr(script, "fetch", lambda item, root: fetched.append(item["path"]) or "downloaded")
    script.main(["--layout", "lay", "--out", "root"])
    assert fetched == ["lay/a.pt"], "pickles can run arbitrary code when loaded"
    assert "downloaded 1" in capsys.readouterr().out
