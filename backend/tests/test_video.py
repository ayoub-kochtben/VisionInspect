from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.inspection_service import InspectionService
from app.services.video import VideoError, build_montage, extract_frames, sniff_video_type
from scripts.generate_samples import generate_video


@pytest.fixture
def short_video(tmp_path: Path, samples_dir: Path) -> Path:
    images = [
        samples_dir / "road_clean.jpg",
        samples_dir / "road_pothole_transverse.jpg",
        samples_dir / "road_alligator.jpg",
    ]
    return generate_video(images, tmp_path / "drive.mp4", seconds=3.0, fps=4)


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    settings = test_settings.model_copy(update={"video_max_frames": 3})
    app = create_app(settings, InspectionService(settings), warmup=False)
    with TestClient(app) as test_client:
        yield test_client


def test_sniff_video_type() -> None:
    assert sniff_video_type(b"\x00\x00\x00\x18ftypisom\x00\x00") == "video/mp4"
    assert sniff_video_type(b"\x00\x00\x00\x14ftypqt  \x00\x00") == "video/quicktime"
    assert sniff_video_type(b"RIFF\x00\x00\x00\x00AVI LIST") == "video/x-msvideo"
    assert sniff_video_type(b"\x1a\x45\xdf\xa3\x01") == "video/webm"
    assert sniff_video_type(b"\xff\xd8\xff\xe0") is None


def test_extract_frames_one_per_second(short_video: Path, tmp_path: Path) -> None:
    frames, duration = extract_frames(short_video, tmp_path / "frames", 1.0, 10)
    assert duration == pytest.approx(3.0, abs=0.3)
    assert [f.timestamp for f in frames] == [0.0, 1.0, 2.0]
    assert all(f.path.is_file() for f in frames)
    limited, _ = extract_frames(short_video, tmp_path / "f2", 2.0, 2)
    assert len(limited) == 2


def test_extract_frames_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypisom garbage")
    with pytest.raises(VideoError):
        extract_frames(bad, tmp_path / "out")


def test_build_montage() -> None:
    images = [np.zeros((100, 200, 3), np.uint8), np.zeros((50, 100, 3), np.uint8)] * 2
    montage = build_montage(images, width=400, columns=2)
    assert montage.shape == (200, 400, 3)


def test_video_end_to_end(client: TestClient, short_video: Path) -> None:
    with open(short_video, "rb") as handle:
        response = client.post(
            "/api/inspections/video", files={"file": ("drive.mp4", handle, "video/mp4")}
        )
    assert response.status_code == 202, response.text
    inspection_id = response.json()["id"]
    detail = client.get(f"/api/inspections/{inspection_id}").json()
    assert detail["status"] == "done", detail["error"]
    assert detail["kind"] == "video"
    result = detail["result"]
    assert [f["timestamp"] for f in result["frames"]] == [0.0, 1.0, 2.0]
    assert result["anomalies"], "des anomalies doivent être détectées sur la vidéo"
    assert all(a["timestamp"] is not None for a in result["anomalies"])
    assert all(a["id"].startswith("T") for a in result["anomalies"])
    reco_ids = {r["anomaly_id"] for r in result["recommendations"]}
    assert reco_ids == {a["id"] for a in result["anomalies"]}
    assert "image(s) analysée(s)" in detail["progress_note"]
    html = client.get(f"/api/inspections/{inspection_id}/report?format=html").text
    assert "t = 1.0 s" in html or "t = 2.0 s" in html
    pdf = client.get(f"/api/inspections/{inspection_id}/report?format=pdf")
    assert pdf.content.startswith(b"%PDF")
    assert client.get(f"/api/inspections/{inspection_id}/image").status_code == 200


def test_video_rejections(client: TestClient, tmp_path: Path, test_settings: Settings) -> None:
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not a video at all")
    with open(fake, "rb") as handle:
        response = client.post(
            "/api/inspections/video", files={"file": ("fake.mp4", handle, "video/mp4")}
        )
    assert response.status_code == 415
    response = client.post(
        "/api/inspections/video", files={"file": ("x.gif", b"GIF89a", "image/gif")}
    )
    assert response.status_code == 415

    settings = test_settings.model_copy(update={"max_video_upload_mb": 1})
    app = create_app(settings, InspectionService(settings), warmup=False)
    with TestClient(app) as small_client:
        big = b"\x00\x00\x00\x18ftypisom" + b"0" * (1024 * 1024 + 1)
        response = small_client.post(
            "/api/inspections/video", files={"file": ("big.mp4", big, "video/mp4")}
        )
        assert response.status_code == 413


def test_unreadable_video_fails_cleanly(client: TestClient) -> None:
    payload = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 2000
    created = client.post(
        "/api/inspections/video", files={"file": ("broken.mp4", payload, "video/mp4")}
    ).json()
    detail = client.get(f"/api/inspections/{created['id']}").json()
    assert detail["status"] == "failed"
    assert "vidéo" in detail["error"]
