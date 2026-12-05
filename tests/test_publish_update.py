"""Exercise publication with a synthetic Windows build and an in-memory R2 client."""

import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from scripts import publish_update
from src.core import app_update


def test_publishes_web_index_before_activating_matching_manifest(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "PedicleScrewSimulator.exe").write_text("synthetic application")
    update = tmp_path / "update"
    manifest = app_update.build_layers(dist, "0.2.9", update)
    manifest_bytes = (update / "components.json").read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    setup = tmp_path / "RadWright-Screw-0.2.9-Windows-x64-WebSetup.exe"
    setup.write_bytes(b"synthetic installer")

    published = {}

    class MissingObject(Exception):
        pass

    class Client:
        def head_object(self, **kwargs):
            raise MissingObject

        def upload_file(self, source, bucket, key, ExtraArgs):
            published[key] = Path(source).read_bytes()

        def put_object(self, *, Bucket, Key, Body, **kwargs):
            published[Key] = Body

    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *a, **k: Client()))
    monkeypatch.setitem(sys.modules, "botocore", ModuleType("botocore"))
    monkeypatch.setitem(sys.modules, "botocore.exceptions", SimpleNamespace(ClientError=MissingObject))
    monkeypatch.setattr(publish_update, "_credentials", lambda: dict.fromkeys(publish_update.KEYS, "test"))
    monkeypatch.setattr(sys, "argv", ["publish_update.py", str(update), "--downloads", str(setup)])

    publish_update.main()

    prefix = "radwright-screw"
    index_key = f"{prefix}/latest/web-{manifest_hash}.txt"
    latest_key = f"{prefix}/latest/components.json"
    assert list(published)[-2:] == [index_key, latest_key]
    assert f"{prefix}/downloads/0.2.9/{setup.name}" in published
    assert published[latest_key] == manifest_bytes
    assert published[index_key].decode("ascii").splitlines() == [
        manifest["version"],
        *(f"{layer['archive']} {layer['size']} {layer['sha256']}" for layer in manifest["layers"].values()),
    ]
