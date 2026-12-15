"""Prétraitement et mesures OpenCV."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ImageLoadError(ValueError):
    """Image illisible ou format non supporté."""


def load_image(path: str | Path) -> np.ndarray:
    """Charge une image BGR. Lève `ImageLoadError` avec un message clair sinon."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageLoadError(f"Fichier introuvable : {file_path.name}")
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"Format non supporté ({file_path.suffix or 'sans extension'}). "
            "Formats acceptés : JPEG, PNG, WEBP."
        )
    data = np.fromfile(str(file_path), dtype=np.uint8)  # gère les chemins non ASCII
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None or image.size == 0:
        raise ImageLoadError(f"Image illisible ou corrompue : {file_path.name}")
    return image


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1.0:
        return image
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Normalisation du contraste CLAHE sur la luminance (espace LAB)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    merged = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess(image: np.ndarray, max_side: int = 1280) -> np.ndarray:
    return apply_clahe(resize_max_side(image, max_side))


def save_image(path: str | Path, image: np.ndarray, quality: int = 90) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        raise ImageLoadError(f"Impossible d'encoder l'image {file_path.name}")
    buffer.tofile(str(file_path))
    return file_path


def encode_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ImageLoadError("Impossible d'encoder l'image en JPEG")
    return buffer.tobytes()


# --- Mesures -----------------------------------------------------------------


def crack_mask(gray: np.ndarray) -> np.ndarray:
    """Masque binaire des structures fines et sombres (fissures) via black-hat."""
    smoothed = cv2.medianBlur(gray, 5)  # atténue le grain de l'enrobé
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(smoothed, cv2.MORPH_BLACKHAT, kernel)
    # Seuil adaptatif : nettement au-dessus de la texture, avec un minimum absolu.
    threshold = max(25.0, float(blackhat.mean()) + 3.0 * float(blackhat.std()))
    return (blackhat > threshold).astype(np.uint8) * 255


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Squelettisation morphologique (sans opencv-contrib)."""
    skeleton = np.zeros_like(mask)
    work = (mask > 0).astype(np.uint8) * 255
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(work) > 0:
        eroded = cv2.erode(work, element)
        opened = cv2.dilate(eroded, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(work, opened))
        work = eroded
    return skeleton


def measure_region(
    image: np.ndarray, bbox: tuple[int, int, int, int], is_crack: bool
) -> tuple[int, int | None]:
    """Retourne (aire_px, longueur_px) d'une détection.

    - fissures : aire = pixels du masque de fissure, longueur = pixels du squelette ;
    - autres : aire = surface de la boîte englobante, pas de longueur.
    """
    x1, y1, x2, y2 = bbox
    height, width = image.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    if not is_crack or bbox_area == 0:
        return bbox_area, None
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = crack_mask(gray)
    skeleton_len = int(cv2.countNonZero(skeletonize(mask)))
    diagonal = int(round(float(np.hypot(x2 - x1, y2 - y1))))
    area = int(cv2.countNonZero(mask)) or bbox_area
    # Le squelette sous-estime rarement ; on borne par la diagonale de la boîte.
    length = min(max(skeleton_len, max(x2 - x1, y2 - y1)), diagonal) if skeleton_len else diagonal
    return area, length
