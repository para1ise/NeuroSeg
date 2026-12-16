import gzip

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import MAX_BODY_BYTES, app
from src.inference import Predictor


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NEUROSEG_BACKEND", "threshold")
    monkeypatch.setenv("NEUROSEG_ARTIFACT", "reports/hw3_smoke/baseline_metrics.json")
    monkeypatch.setenv("NEUROSEG_DEVICE", "cpu")
    with TestClient(app) as session:
        yield session


AFFINE = np.array([[0, -1, 0, 20], [1, 0, 0, -5], [0, 0, 1, 2], [0, 0, 0, 1]], dtype=float)
SHIFTED = AFFINE.copy()
SHIFTED[0, 3] += 1
VOLUME = np.ones((3, 5, 7), dtype=np.float32)
VOLUME[0, 1, 2] = 100


def nifti(values=VOLUME, affine=AFFINE):
    image = nib.Nifti1Image(values, affine)
    image.header["descrip"] = "Example private metadata"
    return image.to_bytes()


@pytest.fixture
def files():
    return {
        "flair": ("flair.nii.gz", gzip.compress(nifti())),
        "t1ce": ("t1ce.nii", nifti()),
    }


def test_health_ready_and_mask(client, files):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {
        "status": "ready",
        "backend": "threshold",
        "device": "cpu",
    }
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/gzip"
    image = nib.Nifti1Image.from_bytes(gzip.decompress(response.content))
    np.testing.assert_array_equal(image.affine, AFFINE)
    assert image.get_data_dtype() == np.uint8
    assert not image.header["descrip"].item()
    expected = np.zeros(VOLUME.shape, dtype=np.uint8)
    expected[0, 1, 2] = 4
    np.testing.assert_array_equal(np.asarray(image.dataobj), expected)


@pytest.mark.parametrize(
    "values, affine",
    [
        (VOLUME[:-1], AFFINE),
        (VOLUME, SHIFTED),
        (VOLUME, AFFINE @ np.diag([1, 1, 2, 1])),
        (np.full_like(VOLUME, np.nan), AFFINE),
        (np.zeros_like(VOLUME), AFFINE),
    ],
)
def test_invalid_volume(client, files, values, affine):
    files["t1ce"] = ("t1ce.nii", nifti(values, affine))
    response = client.post("/predict", files=files)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "INVALID_VOLUME"


def test_invalid_requests(client, files, monkeypatch):
    assert client.post("/predict", json={}).status_code == 415
    assert client.post("/predict", files={"flair": files["flair"]}).status_code == 422
    assert client.post("/predict", files=files, headers={"Content-Length": ""}).status_code == 411
    assert (
        client.post(
            "/predict", files=files, headers={"Content-Length": str(MAX_BODY_BYTES + 1)}
        ).status_code
        == 413
    )
    assert (
        client.post(
            "/predict", headers={"Content-Type": "multipart/form-data"}, content=b"broken"
        ).status_code
        == 400
    )
    broken = dict(files, t1ce=("t1ce.nii", b"broken"))
    assert client.post("/predict", files=broken).status_code == 422
    monkeypatch.setattr("src.inference.MAX_NIFTI_BYTES", 400)
    assert client.post("/predict", files=files).status_code == 413


def test_model_unavailable(monkeypatch):
    monkeypatch.setenv("NEUROSEG_BACKEND", "segresnet")
    monkeypatch.setenv("NEUROSEG_ARTIFACT", "missing-checkpoint.pt")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict").json()["detail"]["code"] == "MODEL_NOT_READY"


def test_memory_error_releases_capacity(client, files, monkeypatch):
    def out_of_memory(*args):
        raise MemoryError

    with monkeypatch.context() as patches:
        patches.setattr(Predictor, "predict", out_of_memory)
        response = client.post("/predict", files=files)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "OUT_OF_MEMORY"
    assert client.post("/predict", files=files).status_code == 200
