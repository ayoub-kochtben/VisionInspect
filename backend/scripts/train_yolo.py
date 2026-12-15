"""Entraîne un détecteur YOLO (Ultralytics) sur RDD2022 (Road Damage Dataset 2022).

Prérequis : `pip install -e ".[ml]"` et le jeu de données converti au format YOLO :

    datasets/rdd2022/
      images/train/*.jpg   labels/train/*.txt
      images/val/*.jpg     labels/val/*.txt

Les annotations RDD2022 d'origine (Pascal VOC XML) se convertissent avec l'option
`--convert-voc <dossier_xml> <dossier_labels>` ; seules les classes D00, D10, D20 et
D40 sont conservées (fissures longitudinales, transversales, faïençage, nids-de-poule).

Exemple :
    python scripts/train_yolo.py --data datasets/rdd2022 --model yolov8n.pt --epochs 50
Les meilleurs poids sont copiés dans `models/best.pt` (chemin YOLO_WEIGHTS_PATH par défaut).
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["D00", "D10", "D20", "D40"]  # ordre = indices YOLO
BACKEND_DIR = Path(__file__).resolve().parents[1]


def convert_voc(xml_dir: Path, labels_dir: Path) -> int:
    """Convertit des annotations Pascal VOC (RDD2022) en fichiers de labels YOLO."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    for xml_file in sorted(xml_dir.glob("*.xml")):
        root = ET.parse(xml_file).getroot()
        size = root.find("size")
        if size is None:
            continue
        width = float(size.findtext("width", "0"))
        height = float(size.findtext("height", "0"))
        if width <= 0 or height <= 0:
            continue
        lines = []
        for obj in root.iter("object"):
            name = obj.findtext("name", "")
            box = obj.find("bndbox")
            if name not in CLASSES or box is None:
                continue
            x1, y1 = float(box.findtext("xmin", "0")), float(box.findtext("ymin", "0"))
            x2, y2 = float(box.findtext("xmax", "0")), float(box.findtext("ymax", "0"))
            cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
            w, h = (x2 - x1) / width, (y2 - y1) / height
            lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (labels_dir / f"{xml_file.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        converted += 1
    return converted


def write_dataset_yaml(data_dir: Path) -> Path:
    yaml_path = data_dir / "rdd2022.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    yaml_path.write_text(
        f"path: {data_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=BACKEND_DIR / "datasets" / "rdd2022")
    parser.add_argument(
        "--model", default="yolov8n.pt", help="poids de départ (pré-entraînés COCO)"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="ex. 0 pour le GPU, cpu sinon")
    parser.add_argument("--output", type=Path, default=BACKEND_DIR / "models" / "best.pt")
    parser.add_argument("--convert-voc", nargs=2, type=Path, metavar=("XML_DIR", "LABELS_DIR"))
    args = parser.parse_args()

    if args.convert_voc:
        count = convert_voc(*args.convert_voc)
        print(f"{count} fichiers d'annotation convertis")
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics absent : pip install -e '.[ml]'") from exc

    if not (args.data / "images" / "train").is_dir():
        raise SystemExit(f"Jeu de données introuvable : {args.data}/images/train")

    model = YOLO(args.model)
    results = model.train(
        data=str(write_dataset_yaml(args.data)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(BACKEND_DIR / "runs"),
        name="rdd2022",
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.output)
    print(f"Poids copiés dans {args.output}")


if __name__ == "__main__":
    main()
