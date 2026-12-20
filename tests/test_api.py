import hashlib
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest

from pulsewatcher.api import ROOT, create_app
from pulsewatcher.engine import Engine
from pulsewatcher.inputs import MAX_BYTES


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(frontend=ROOT / "unused")) as instance:
        yield instance


def test_research_catalog_and_artifacts(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["release"] == "mitbih-patient-v2"
    assert health.headers["cache-control"] == "no-store"
    data = client.get("/api/study").json()
    assert data["default"] == "lstm"
    assert data["validation_candidate"] == "pca"
    assert data["patients"]["test"] == 21
    assert data["test_size"] == 47555
    for key, row in data["models"].items():
        result = row["test"]
        assert sum(map(sum, result["matrix"])) == data["test_size"]
        assert sum(result["matrix"][1]) == data["test_positive"]
        assert result["threshold"] == data["artifacts"][key]["threshold"]
        assert row["external"]["threshold"] == result["threshold"]


def test_reference_distribution_uses_the_frozen_validation_artifact(client):
    study = client.get("/api/study").json()
    with np.load(ROOT / "artifacts/reference.npz", allow_pickle=False) as reference:
        for model, distribution in study["reference_distribution"].items():
            counts, edges = np.histogram(reference[model], bins=32)
            assert distribution["counts"] == counts.tolist()
            assert distribution["edges"] == edges.tolist()
            assert sum(counts) == len(reference[model])


@pytest.mark.parametrize("model", ["lstm", "cnn", "pca", "patch"])
def test_inference_residual_consistency(client, model):
    response = client.get(f"/api/examples/reference/0?model={model}")
    assert response.status_code == 200
    data = response.json()
    beat, = data["beats"]
    assert data["source"]["record"] == "100"
    assert data["source"]["annotation"] == "N"
    assert len(beat["input"]) == len(beat["reconstruction"]) == len(beat["residual"]) == 187
    expected = np.square(np.asarray(beat["input"]) - beat["reconstruction"])
    np.testing.assert_allclose(beat["residual"], expected, rtol=1e-6)
    assert beat["mse"] == pytest.approx(expected.mean())
    assert beat["flagged"] == (beat["mse"] > data["threshold"])
    assert 0 <= beat["percentile"] <= 100


def test_csv_and_pdf_share_release_pipeline(client):
    source = client.get("/api/examples/reference/0?model=pca").json()["beats"][0]
    sample = "ecg\n" + "\n".join(map(str, source["input"]))
    upload = client.post("/api/analyze?model=pca", content=sample, headers={"Content-Type": "text/csv"})
    assert upload.status_code == 200
    data = upload.json()
    assert data["source"]["kind"] == "beat"
    assert data["timing"] is None
    assert data["beats"][0]["mse"] == pytest.approx(source["mse"])
    pdf = client.post("/api/analyze?model=pca&report=0", content=sample,
                      headers={"Content-Type": "text/csv"})
    assert pdf.content.startswith(b"%PDF-")
    assert pdf.headers["cache-control"] == "no-store"
    assert pdf.headers["content-disposition"].endswith('"pulsewatcher-research.pdf"')
    assert "filename" not in data["source"]
    assert client.get("/api/examples/other/0?model=lstm&report=true").content.startswith(b"%PDF-")


def test_csv_request_boundaries_and_errors(client):
    assert client.post("/api/analyze?model=pca", content="ecg\n1").status_code == 415
    headers = {"Content-Type": "text/csv"}
    assert client.post("/api/analyze?model=pca", content=b"1" * (MAX_BYTES + 1), headers=headers).status_code == 413
    assert client.post("/api/analyze?model=pca", content=b"1\n" * 20, headers=headers).status_code == 422
    assert client.post("/api/analyze?model=pca", content=b"1", headers={**headers, "Content-Encoding": "gzip"}).status_code == 415
    assert client.get("/api/examples/reference/500?model=pca").status_code == 404
    assert client.get("/api/examples/reference/0?model=missing").status_code == 422


def test_streamed_request_size_checked_without_content_length(client):
    def chunks():
        yield b"1" * MAX_BYTES
        yield b"1"
    response = client.post("/api/analyze?model=pca", content=chunks(),
                           headers={"Content-Type": "text/csv"})
    assert response.status_code == 413


def test_checksum_failure_fails_closed(tmp_path):
    artifacts = tmp_path / "artifacts"
    shutil.copytree(ROOT / "artifacts", artifacts)
    manifest = json.loads((artifacts / "integrity.json").read_text())
    weight = artifacts / "lstm-17.pt"
    assert manifest[weight.name] == hashlib.sha256(weight.read_bytes()).hexdigest()
    weight.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checksum mismatch"):
        Engine(artifacts)


def test_patch_reconstruction_and_demo_diversity():
    engine = Engine(ROOT / "artifacts")
    for rows in engine.demo_indices.values():
        assert len(set(engine.demo["record"][rows])) >= 10
    x = engine.demo["x"]
    patch = engine.reconstruct["patch"](x)
    assert patch.shape == x.shape and np.isfinite(patch).all()
    # A repeated decoder input previously erased the entire central peak.
    assert np.median(np.ptp(patch[:, 60:127], axis=1)) > 0.1
    assert np.mean((x - patch) ** 2) < np.mean((x - engine.reconstruct["lstm"](x)) ** 2)
