from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import BACKEND_DIR, Settings, get_settings
from app.graph.state import Detection, InspectionState, initial_state

SAMPLES = BACKEND_DIR / "data" / "samples"
DOCS = BACKEND_DIR / "data" / "docs"


@pytest.fixture
def samples_dir() -> Path:
    if not (SAMPLES / "road_longitudinal_crack.jpg").exists():
        from scripts.generate_samples import generate

        generate(SAMPLES)
    return SAMPLES


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        use_mock_llm=True,
        vectorstore="memory",
        embedding_backend="hash",
        vectorstore_path=str(tmp_path / "vs"),
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        upload_dir=str(tmp_path / "uploads"),
        output_dir=str(tmp_path / "outputs"),
        yolo_weights_path=str(tmp_path / "absent.pt"),
        auto_ingest_docs=True,
    )


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_state(tmp_path: Path, image_path: Path | str = "unused.jpg") -> InspectionState:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return initial_state("test-id", str(image_path), str(out), source_filename="test.jpg")


def make_detection(
    det_id: str,
    label: str,
    bbox: tuple[int, int, int, int],
    confidence: float = 0.8,
    length_px: int | None = None,
) -> Detection:
    x1, y1, x2, y2 = bbox
    return Detection(
        id=det_id,
        label=label,
        confidence=confidence,
        bbox=bbox,
        area_px=(x2 - x1) * (y2 - y1),
        length_px=length_px,
    )
