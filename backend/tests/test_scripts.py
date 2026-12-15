from __future__ import annotations

from pathlib import Path

from scripts.train_yolo import convert_voc, write_dataset_yaml

VOC = """<annotation>
  <size><width>600</width><height>400</height></size>
  <object><name>D40</name><bndbox><xmin>100</xmin><ymin>100</ymin><xmax>200</xmax><ymax>300</ymax></bndbox></object>
  <object><name>Repair</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>
</annotation>"""


def test_convert_voc_keeps_rdd_classes(tmp_path: Path) -> None:
    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    (xml_dir / "img1.xml").write_text(VOC, encoding="utf-8")
    assert convert_voc(xml_dir, tmp_path / "labels") == 1
    label = (tmp_path / "labels" / "img1.txt").read_text(encoding="utf-8")
    assert label == "3 0.250000 0.500000 0.166667 0.500000"


def test_dataset_yaml(tmp_path: Path) -> None:
    content = write_dataset_yaml(tmp_path).read_text(encoding="utf-8")
    assert "0: D00" in content and "3: D40" in content
