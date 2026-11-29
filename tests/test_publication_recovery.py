import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from bfx_lakehouse import kaggle_ops, publication


def test_exact_version_verification_checks_archive_members_and_bytes(tmp_path, monkeypatch):
    def download(ref: str, filename: str, directory: Path) -> Path:
        assert ref == "owner/data/8"
        path = directory / filename
        assert filename == "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def download_archive(ref: str, target: Path, *, filename=None) -> Path:
        assert ref == "owner/data/8" and filename is None
        with ZipFile(target, "w") as archive:
            archive.writestr("data/bars/2020.vortex", payload)
        return target

    payload = b"correct bytes"
    manifest = {"files": {"data/bars/2020.vortex": {
        "sha256": hashlib.sha256(payload).hexdigest(),
    }}}
    monkeypatch.setattr(kaggle_ops, "download_dataset_file", download)
    monkeypatch.setattr(
        kaggle_ops, "_download_public_dataset", download_archive, raising=False,
    )
    assert kaggle_ops.verify_remote_dataset_manifest("owner/data/8", manifest, tmp_path) == manifest
    payload = b"wrong bytes"
    with pytest.raises(RuntimeError, match="SHA256"):
        kaggle_ops.verify_remote_dataset_manifest("owner/data/8", manifest, tmp_path)


def test_public_kaggle_download_is_anonymous_and_waits_for_new_version(
    tmp_path, monkeypatch,
):
    import httpx

    calls = []
    delays = []
    client_type = httpx.Client

    def handle(request):
        assert "authorization" not in request.headers
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(403, headers={"Retry-After": "12"})
        if len(calls) == 2:
            return httpx.Response(404)
        if len(calls) == 3:
            return httpx.Response(302, headers={"Location": "https://files.example/manifest.json"})
        return httpx.Response(200, content=b'{"files":{}}')

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is True
        return client_type(transport=httpx.MockTransport(handle), **kwargs)

    def unexpected_cli(*_args, **_kwargs):
        pytest.fail("Public download used the authenticated CLI")

    monkeypatch.setenv("KAGGLE_API_TOKEN", "unused-test-token")
    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr(kaggle_ops.time, "sleep", delays.append)
    monkeypatch.setattr(kaggle_ops, "_run_cmd", unexpected_cli)
    assert kaggle_ops.read_remote_dataset_manifest("owner/data/8", tmp_path) == {"files": {}}
    assert len(calls) == 4 and len(delays) == 2
    assert delays[0] >= 12
    assert calls[0].url.host == "api.kaggle.com"
    assert json.loads(calls[0].content) == {
        "ownerSlug": "owner", "datasetSlug": "data", "datasetVersionNumber": 8,
        "fileName": "manifest.json",
    }


def test_ambiguous_upload_is_reconciled_before_any_new_submission(tmp_path, monkeypatch):
    previous = {"target_end_ms": 1, "version_label": "old", "files": {}}
    accepted = {"target_end_ms": 2, "version_label": "accepted", "files": {}}
    replacement = {"target_end_ms": 3, "version_label": "replacement", "files": {}}
    journal = publication.PublicationJournal(tmp_path / "journal", "owner/data")
    submissions = []

    def timeout(*_a, **_kw):
        submissions.append("request")
        raise subprocess.TimeoutExpired(["kaggle"], 60)

    monkeypatch.setattr(publication, "publish_dataset_version", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        publication.publish_verified(journal, tmp_path, previous, accepted, 7)
    monkeypatch.setattr(
        publication, "wait_for_dataset_ready", lambda *_a, **_kw: {"current_version_number": 8}
    )
    monkeypatch.setattr(publication, "read_remote_dataset_manifest", lambda *_: accepted)
    monkeypatch.setattr(
        publication, "verify_remote_dataset_manifest", lambda _ref, expected, _tmp: expected,
    )
    assert publication.publish_verified(journal, tmp_path, previous, replacement, 7) == accepted
    assert submissions == ["request"]


def test_definitively_rejected_submission_allows_a_revised_attempt(tmp_path, monkeypatch):
    previous = {"target_end_ms": 1, "version_label": "old", "files": {}}
    candidate = {"target_end_ms": 2, "version_label": "new", "files": {}}
    journal = publication.PublicationJournal(tmp_path / "journal", "owner/data")
    requests = []

    def submit(*_args, **_kwargs):
        requests.append("create-version")
        if len(requests) == 1:
            raise subprocess.CalledProcessError(
                1, ["kaggle"], stderr="400 Client Error: invalid metadata",
            )

    monkeypatch.setattr(publication, "publish_dataset_version", submit)
    with pytest.raises(subprocess.CalledProcessError):
        publication.publish_verified(journal, tmp_path, previous, candidate, 7)
    assert not journal.pending(previous, 8)
    monkeypatch.setattr(
        publication, "wait_for_dataset_ready", lambda *_a, **_kw: {"current_version_number": 8},
    )
    monkeypatch.setattr(
        publication, "verify_remote_dataset_manifest", lambda _ref, expected, _tmp: expected,
    )
    assert publication.publish_verified(journal, tmp_path, previous, candidate, 7) == candidate
    assert len(requests) == 2


def test_kernel_output_downloads_every_page_of_pinned_version(tmp_path, monkeypatch):
    commands = []

    def run(command):
        commands.append(command)
        assert "owner/worker/7" in command
        if "--page-token" not in command:
            return "Next page token: next\n"
        assert command[command.index("--page-token") + 1] == "next"
        return ""

    monkeypatch.setattr(kaggle_ops, "_run_cmd", run)
    kaggle_ops.download_kernel_output("owner/worker", tmp_path, version=7)
    assert len(commands) == 2


def test_masked_kaggle_status_is_only_accepted_for_verified_owner_bootstrap(monkeypatch):
    def masked(_ref):
        raise subprocess.CalledProcessError(
            1, ["kaggle"], stderr="403 Client Error: Forbidden",
        )

    monkeypatch.setattr(kaggle_ops, "_run_cmd", masked)
    monkeypatch.setattr(publication, "get_authenticated_kaggle_owner", lambda: "owner")
    assert publication.current_dataset_version("owner/canary", allow_create=True) is None
    with pytest.raises(PermissionError):
        publication.current_dataset_version("owner/canary")
    with pytest.raises(PermissionError):
        publication.current_dataset_version("different/canary", allow_create=True)


def test_canary_create_uses_private_visibility(tmp_path, monkeypatch):
    target = kaggle_ops.write_dataset_metadata(tmp_path, "owner", "canary", private=True)
    assert json.loads(target.read_text(encoding="utf-8"))["isPrivate"] is True
    commands = []
    monkeypatch.setattr(kaggle_ops, "_run_cmd", lambda command: commands.append(command))
    kaggle_ops.publish_dataset_version(tmp_path, "canary", create_if_missing=True)
    assert commands[0][1:3] == ["datasets", "create"]
    assert "-u" not in commands[0] and "--public" not in commands[0]
