"""Phase 9 : inspection vidéo (drone / caméra embarquée).

- extraction d'images clés (1 image par seconde par défaut, plafonnée) ;
- exécution du graphe sur chaque image (sans rapport individuel) ;
- agrégation en un rapport unique avec la position temporelle des anomalies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.agents.vision_agent import draw_annotations
from app.domain import SEVERITY_ORDER, severity_rank
from app.graph.state import Anomaly, InspectionState
from app.vision.preprocess import load_image, save_image

ALLOWED_VIDEO_TYPES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/webm": ".webm",
}


class VideoError(ValueError):
    pass


def sniff_video_type(data: bytes) -> str | None:
    """Type réel d'après la signature (conteneurs MP4/MOV, AVI, WEBM)."""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/quicktime" if data[8:10] == b"qt" else "video/mp4"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "video/x-msvideo"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return None


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp: float
    path: Path


def extract_frames(
    video_path: Path, out_dir: Path, frames_per_second: float = 1.0, max_frames: int = 12
) -> tuple[list[Frame], float]:
    """Extrait une image toutes les `1 / frames_per_second` secondes.

    Retourne les images extraites et la durée de la vidéo (secondes).
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoError("Vidéo illisible ou codec non supporté.")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or total <= 0:
            raise VideoError("Impossible de déterminer la durée de la vidéo.")
        duration = total / fps
        step = max(1, round(fps / frames_per_second))
        out_dir.mkdir(parents=True, exist_ok=True)
        frames: list[Frame] = []
        for position in range(0, total, step):
            if len(frames) >= max_frames:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, image = capture.read()
            if not ok or image is None:
                continue
            index = len(frames) + 1
            path = save_image(out_dir / f"frame_{index:03d}.jpg", image)
            frames.append(Frame(index=index, timestamp=round(position / fps, 2), path=path))
    finally:
        capture.release()
    if not frames:
        raise VideoError("Aucune image n'a pu être extraite de la vidéo.")
    return frames, round(duration, 2)


def annotated_frame(state: InspectionState, label: str) -> np.ndarray | None:
    """Image d'une frame annotée par gravité, avec son horodatage incrusté."""
    processed = Path(state["output_dir"]) / "processed.jpg"
    if not processed.is_file():
        return None
    image = draw_annotations(load_image(processed), state.get("anomalies", []), by_severity=True)
    cv2.rectangle(image, (0, 0), (200, 38), (20, 20, 20), -1)
    cv2.putText(image, label, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return image


def build_montage(images: list[np.ndarray], width: int = 1280, columns: int = 2) -> np.ndarray:
    """Planche de miniatures (grille) à partir d'images de tailles variables."""
    cell_w = width // columns
    cells = []
    for image in images:
        h, w = image.shape[:2]
        cells.append(cv2.resize(image, (cell_w, max(1, round(h * cell_w / w)))))
    cell_h = max(c.shape[0] for c in cells)
    rows = (len(cells) + columns - 1) // columns
    canvas = np.full((rows * cell_h, columns * cell_w, 3), 245, np.uint8)
    for i, cell in enumerate(cells):
        r, c = divmod(i, columns)
        canvas[r * cell_h : r * cell_h + cell.shape[0], c * cell_w : (c + 1) * cell_w] = cell
    return canvas


def frame_max_rank(state: InspectionState) -> int:
    return max((severity_rank(a.severity) for a in state.get("anomalies", [])), default=-1)


def aggregate(
    frames: list[tuple[Frame, InspectionState]],
    base: InspectionState,
    duration: float,
    frames_per_second: float,
    max_montage: int = 6,
) -> tuple[InspectionState, dict[str, Any]]:
    """Fusionne les états par image en un état unique horodaté."""
    anomalies: list[Anomaly] = []
    references: dict[str, Any] = {}
    recommendations: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    errors: list[str] = []
    descriptions: list[str] = []
    frame_summaries: list[dict[str, Any]] = []
    valid = True
    low_confidence = False
    retry_count = 0

    for frame, state in frames:
        prefix = f"T{frame.index:02d}"
        tag = f"[t = {frame.timestamp:.1f} s]"
        id_map = {a.id: f"{prefix}-{a.id}" for a in state.get("anomalies", [])}
        for anomaly in state.get("anomalies", []):
            anomalies.append(
                anomaly.model_copy(update={"id": id_map[anomaly.id], "timestamp": frame.timestamp})
            )
        for key, refs in state.get("references", {}).items():
            references[id_map.get(key, f"{prefix}-{key}")] = refs
        for reco in state.get("recommendations", []):
            recommendations.append(
                {**reco, "anomaly_id": id_map.get(reco["anomaly_id"], reco["anomaly_id"])}
            )
        evaluation = state.get("evaluation") or {}
        valid = valid and bool(evaluation.get("valid", True))
        for issue in evaluation.get("issues", []):
            anomaly_id = issue.get("anomaly_id")
            issues.append(
                {
                    **issue,
                    "anomaly_id": id_map.get(anomaly_id, anomaly_id) if anomaly_id else None,
                    "message": f"{tag} {issue['message']}",
                }
            )
        errors += [f"{tag} {e}" for e in state.get("errors", [])]
        low_confidence = low_confidence or bool(state.get("low_confidence"))
        retry_count = max(retry_count, int(state.get("retry_count", 0)))
        if state.get("anomalies") and state.get("image_description"):
            descriptions.append(f"{tag} {state['image_description']}")
        frame_summaries.append(
            {
                "index": frame.index,
                "timestamp": frame.timestamp,
                "anomaly_count": len(state.get("anomalies", [])),
            }
        )

    intro = (
        f"Vidéo de {duration:.1f} s : {len(frames)} image(s) analysée(s) "
        f"({frames_per_second:g} image/s). {sum(1 for f in frame_summaries if f['anomaly_count'])} "
        "image(s) présentent au moins une anomalie."
    )
    severities = {s: sum(a.severity == s for a in anomalies) for s in SEVERITY_ORDER}
    sizes = [s.get("image_size") for _, s in frames if s.get("image_size")]
    merged: InspectionState = {
        **base,
        "image_size": sizes[0] if sizes else None,
        "image_description": " ".join([intro, *descriptions[:6]]),
        "anomalies": anomalies,
        "references": references,
        "recommendations": sorted(recommendations, key=lambda r: (r["priority"], r["anomaly_id"])),
        "evaluation": {
            "valid": valid,
            "issues": issues,
            "target": None,
            "action": "report",
            "attempt": retry_count,
        },
        "retry_count": retry_count,
        "low_confidence": low_confidence,
        "errors": errors,
    }

    ranked = sorted(frames, key=lambda fs: (-frame_max_rank(fs[1]), fs[0].index))
    chosen = [fs for fs in ranked if fs[1].get("anomalies")][:max_montage] or ranked[:2]
    chosen.sort(key=lambda fs: fs[0].index)
    images = [
        img
        for frame, state in chosen
        if (img := annotated_frame(state, f"t = {frame.timestamp:.1f} s")) is not None
    ]
    montage_path = None
    if images:
        montage_path = str(
            save_image(Path(base["output_dir"]) / "annotated.jpg", build_montage(images))
        )
    extra = {"frames": frame_summaries, "severities": severities, "montage_path": montage_path}
    return merged, extra
