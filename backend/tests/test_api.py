from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.config import Settings
from app.graph.workflow import Agents, build_agents
from app.main import create_app
from app.services.inspection_service import InspectionService, sniff_image_type


@pytest.fixture
def service(test_settings: Settings) -> InspectionService:
    return InspectionService(test_settings)


@pytest.fixture
def client(test_settings: Settings, service: InspectionService) -> Iterator[TestClient]:
    app = create_app(test_settings, service, warmup=False)
    with TestClient(app) as test_client:
        yield test_client


def upload(client: TestClient, path: Path, content_type: str = "image/jpeg"):  # type: ignore[no-untyped-def]
    with open(path, "rb") as handle:
        return client.post(
            "/api/inspections", files={"file": (path.name, handle.read(), content_type)}
        )


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["mock_llm"] is True


def test_end_to_end_image_to_pdf(client: TestClient, samples_dir: Path) -> None:
    response = upload(client, samples_dir / "road_pothole_transverse.jpg")
    assert response.status_code == 202
    created = response.json()
    assert created["status"] == "pending"

    # TestClient exécute la tâche de fond avant de rendre la main
    detail = client.get(f"/api/inspections/{created['id']}").json()
    assert detail["status"] == "done", detail.get("error")
    assert detail["steps_completed"] == ["vision", "classification", "rag", "evaluation", "report"]
    result = detail["result"]
    labels = {a["label"] for a in result["anomalies"]}
    assert {"pothole", "transverse_crack"} <= labels
    assert all(a["severity"] for a in result["anomalies"])
    assert result["evaluation"]["valid"] is True
    assert all(r["sources"] for r in result["recommendations"])
    assert detail["max_severity"] in {"high", "critical"}

    image = client.get(f"/api/inspections/{created['id']}/image")
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"

    pdf = client.get(f"/api/inspections/{created['id']}/report?format=pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    pdf_path = Path(client.app.state.inspection_service.output_file(created["id"], "report.pdf"))  # type: ignore[attr-defined]
    assert "Anomalies détectées" in PdfReader(str(pdf_path)).pages[0].extract_text() + "".join(
        p.extract_text() for p in PdfReader(str(pdf_path)).pages
    )

    html = client.get(f"/api/inspections/{created['id']}/report?format=html")
    assert html.status_code == 200 and "Rapport d'inspection" in html.text

    history = client.get("/api/inspections").json()
    assert history[0]["id"] == created["id"]
    assert history[0]["anomaly_count"] == len(result["anomalies"])


def test_clean_road_reports_no_anomaly(client: TestClient, samples_dir: Path) -> None:
    created = upload(client, samples_dir / "road_clean.jpg").json()
    detail = client.get(f"/api/inspections/{created['id']}").json()
    assert detail["status"] == "done"
    assert detail["result"]["anomalies"] == []
    html = client.get(f"/api/inspections/{created['id']}/report?format=html").text
    assert "Aucune anomalie détectée" in html


def test_rejects_fake_image(client: TestClient, tmp_path: Path) -> None:
    fake = tmp_path / "fake.jpg"
    fake.write_bytes(b"MZ\x90\x00 fake executable")
    response = upload(client, fake)
    assert response.status_code == 415


def test_rejects_wrong_mime(client: TestClient, samples_dir: Path) -> None:
    response = upload(client, samples_dir / "road_clean.jpg", content_type="application/pdf")
    assert response.status_code == 415


def test_rejects_too_large(test_settings: Settings, tmp_path: Path) -> None:
    settings = test_settings.model_copy(update={"max_upload_mb": 1})
    app = create_app(settings, InspectionService(settings), warmup=False)
    with TestClient(app) as client:
        big = tmp_path / "big.jpg"
        big.write_bytes(b"\xff\xd8\xff" + b"0" * (1024 * 1024 + 10))
        assert upload(client, big).status_code == 413


def test_rejects_corrupt_and_empty(client: TestClient, tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage")
    assert upload(client, corrupt, "image/png").status_code == 422
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    assert upload(client, empty).status_code == 400


def test_not_found_routes(client: TestClient) -> None:
    assert client.get("/api/inspections/unknown").status_code == 404
    assert client.get("/api/inspections/unknown/image").status_code == 404
    assert client.get("/api/inspections/unknown/report").status_code == 404
    assert client.get("/api/inspections/x/report?format=docx").status_code == 422


def test_failure_keeps_partial_results(test_settings: Settings, samples_dir: Path) -> None:
    def broken_agents(components):  # type: ignore[no-untyped-def]
        agents = build_agents(test_settings, components)

        def explode(state):  # type: ignore[no-untyped-def]
            raise RuntimeError("base documentaire indisponible")

        return Agents(
            agents.vision, agents.classification, explode, agents.evaluation, agents.report
        )

    service = InspectionService(test_settings, agents_factory=broken_agents)
    app = create_app(test_settings, service, warmup=False)
    with TestClient(app) as client:
        created = upload(client, samples_dir / "road_longitudinal_crack.jpg").json()
        detail = client.get(f"/api/inspections/{created['id']}").json()
        assert detail["status"] == "failed"
        assert "rag" in detail["error"] and "indisponible" in detail["error"]
        assert detail["steps_completed"] == ["vision", "classification"]
        # les résultats des agents précédents sont conservés
        assert detail["result"]["anomalies"]
        assert client.get(f"/api/inspections/{created['id']}/report").status_code == 404
        # image annotée par le Vision Agent toujours disponible
        assert client.get(f"/api/inspections/{created['id']}/image").status_code == 200


def test_unfinished_inspections_marked_failed_on_restart(
    test_settings: Settings, samples_dir: Path
) -> None:
    service = InspectionService(test_settings)
    record = service.create(
        (samples_dir / "road_clean.jpg").read_bytes(), "road_clean.jpg", "image/jpeg"
    )
    app = create_app(test_settings, InspectionService(test_settings), warmup=False)
    with TestClient(app) as client:
        detail = client.get(f"/api/inspections/{record.id}").json()
        assert detail["status"] == "failed" and "redémarrage" in detail["error"]


def test_health_after_components_loaded(client: TestClient, service: InspectionService) -> None:
    _ = service.components
    body = client.get("/api/health").json()
    assert body["components_loaded"] is True
    assert body["detector"] == "opencv-heuristic"
    assert body["documents_indexed"] >= 5


def test_sniff_image_type() -> None:
    assert sniff_image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_image_type(b"GIF89a") is None
