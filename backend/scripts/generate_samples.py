"""Génère des images de chaussée synthétiques pour la démo et les tests.

Les images sont artificielles (texture d'enrobé + dégradations dessinées) :
elles ne remplacent pas un jeu de données réel comme RDD2022.

Usage : python scripts/generate_samples.py [--out data/samples]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 720


def asphalt(rng: np.random.Generator, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    base = rng.normal(118, 14, (height, width)).astype(np.float32)
    grain = cv2.GaussianBlur(rng.normal(0, 18, (height, width)).astype(np.float32), (0, 0), 2.5)
    gray = np.clip(base * 0.55 + grain + 118 * 0.45, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Marquage de rive (blanc) à gauche
    cv2.rectangle(image, (60, 0), (78, height), (225, 225, 225), thickness=-1)
    return image


def random_walk(
    rng: np.random.Generator,
    start: tuple[int, int],
    direction: tuple[float, float],
    steps: int,
    step_len: float = 9.0,
    jitter: float = 0.35,
) -> np.ndarray:
    points = [np.array(start, dtype=np.float32)]
    angle = float(np.arctan2(direction[1], direction[0]))
    for _ in range(steps):
        angle += float(rng.normal(0, jitter))
        angle = 0.8 * angle + 0.2 * float(np.arctan2(direction[1], direction[0]))
        points.append(points[-1] + step_len * np.array([np.cos(angle), np.sin(angle)]))
    return np.array(points, dtype=np.int32)


def draw_crack(image: np.ndarray, points: np.ndarray, thickness: int = 3) -> None:
    cv2.polylines(image, [points], isClosed=False, color=(28, 28, 28), thickness=thickness)


def draw_pothole(
    image: np.ndarray, rng: np.random.Generator, center: tuple[int, int], axes: tuple[int, int]
) -> None:
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    noise = rng.normal(0, 8, image.shape[:2])
    dark = np.clip(38 + noise, 0, 255).astype(np.uint8)
    for channel in range(3):
        image[:, :, channel][mask > 0] = dark[mask > 0]
    cv2.ellipse(image, center, axes, 0, 0, 360, (70, 70, 70), 2)


def draw_alligator(
    image: np.ndarray, rng: np.random.Generator, box: tuple[int, int, int, int]
) -> None:
    x1, y1, x2, y2 = box
    for _ in range(9):
        start = (int(rng.uniform(x1, x2)), y1)
        pts = random_walk(rng, start, (rng.uniform(-0.3, 0.3), 1.0), (y2 - y1) // 9, jitter=0.5)
        pts[:, 0] = np.clip(pts[:, 0], x1, x2)
        pts[:, 1] = np.clip(pts[:, 1], y1, y2)
        draw_crack(image, pts, 2)
    for _ in range(9):
        start = (x1, int(rng.uniform(y1, y2)))
        pts = random_walk(rng, start, (1.0, rng.uniform(-0.3, 0.3)), (x2 - x1) // 9, jitter=0.5)
        pts[:, 0] = np.clip(pts[:, 0], x1, x2)
        pts[:, 1] = np.clip(pts[:, 1], y1, y2)
        draw_crack(image, pts, 2)


def generate(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []

    rng = np.random.default_rng(1)
    image = asphalt(rng)
    draw_crack(image, random_walk(rng, (480, 40), (0.05, 1.0), 68))
    files.append(out_dir / "road_longitudinal_crack.jpg")
    cv2.imwrite(str(files[-1]), image)

    rng = np.random.default_rng(2)
    image = asphalt(rng)
    draw_crack(image, random_walk(rng, (150, 230), (1.0, 0.02), 55))
    draw_pothole(image, rng, (640, 520), (85, 55))
    files.append(out_dir / "road_pothole_transverse.jpg")
    cv2.imwrite(str(files[-1]), image)

    rng = np.random.default_rng(3)
    image = asphalt(rng)
    draw_alligator(image, rng, (300, 200, 720, 560))
    files.append(out_dir / "road_alligator.jpg")
    cv2.imwrite(str(files[-1]), image)

    rng = np.random.default_rng(4)
    image = asphalt(rng)
    files.append(out_dir / "road_clean.jpg")
    cv2.imwrite(str(files[-1]), image)

    rng = np.random.default_rng(5)
    image = asphalt(rng)
    draw_crack(image, random_walk(rng, (700, 120), (0.0, 1.0), 12), thickness=2)
    files.append(out_dir / "road_small_crack.jpg")
    cv2.imwrite(str(files[-1]), image)
    return files


def generate_video(
    images: list[Path],
    out_path: Path,
    seconds: float = 8.0,
    fps: int = 8,
    size: tuple[int, int] = (640, 480),
) -> Path:
    """Vidéo « drone » : défilement vertical sur les images empilées."""
    strip = np.vstack([cv2.resize(cv2.imread(str(p)), size) for p in images])
    travel = strip.shape[0] - size[1]
    total = int(seconds * fps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Encodeur vidéo mp4v indisponible")
    for i in range(total):
        top = round(travel * i / max(total - 1, 1))
        writer.write(strip[top : top + size[1]])
    writer.release()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parents[1] / "data" / "samples"
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args()
    files = generate(args.out)
    order = ["road_clean", "road_longitudinal_crack", "road_pothole_transverse", "road_alligator"]
    by_name = {p.stem: p for p in files}
    files.append(generate_video([by_name[n] for n in order], args.out / "road_drive.mp4"))
    for path in files:
        print(f"écrit : {path}")


if __name__ == "__main__":
    main()
