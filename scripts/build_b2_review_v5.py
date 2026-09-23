#!/usr/bin/env python3
"""Validate and assemble an offline B2 review package from approved local inputs."""

import argparse
import copy
import hashlib
import json
import shutil
import struct
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
TEMPLATE = BASE / "review_platform_v5"
B1_SHA = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"
VALUES = {
    "laterality": {"left", "right", "isthmus", "bilateral"},
    "location": {"upper", "middle", "lower", "junction", "unspecified"},
    "composition": {"cystic", "spongiform", "mixed", "solid"},
    "echogenicity": {"anechoic", "hyperechoic", "isoechoic", "hypoechoic", "very_hypoechoic", "mixed"},
    "shape": {"wider_than_tall", "taller_than_wide"},
    "margin": {"smooth", "well_defined", "ill_defined", "lobulated", "irregular", "extrathyroidal_extension"},
    "echogenic_foci": {"none", "comet_tail", "macrocalcification", "rim_calcification", "punctate_echogenic_foci"},
    "vascularity": {"none", "minimal", "internal", "peripheral", "mixed", "abundant"},
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative or not relative.startswith("cases/"):
        raise ValueError(f"Unsafe asset path: {relative}")
    return path


def dimensions(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG: {path}")
    return struct.unpack(">II", header[16:24])


def load_preannotation(path):
    contents = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".js":
        prefix = "window.B2_REVIEW_PACKAGE = "
        if not contents.startswith(prefix) or not contents.endswith(";"):
            raise ValueError("Expected a generated B2 review_data.js assignment")
        contents = contents[len(prefix):-1]
    return json.loads(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preannotation", type=Path, required=True, help="AI JSON or existing review_data.js")
    parser.add_argument("--image-root", type=Path, required=True, help="directory containing cases/")
    parser.add_argument("--roi-root", type=Path, required=True, help="directory containing roi_manifest.json and cases/")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the extracted package")
    parser.add_argument("--zip-path", type=Path, required=True, help="new archive path")
    config = parser.parse_args()
    source = config.preannotation
    images = config.image_root
    roi = config.roi_root
    delivery = config.output_dir
    archive_path = config.zip_path
    if delivery.exists() or archive_path.exists():
        parser.error("output directory and ZIP must not exist; refusing to overwrite")
    original = load_preannotation(source)
    remote_manifest = roi / "roi_manifest.json"
    remote = json.loads(remote_manifest.read_text(encoding="utf-8"))
    assert len(original["records"]) == 50 and (
        original.get("source_split", original.get("split")) == "gold_dev"
    )
    assert remote["protocol"] == "b2.review50.frozen-b1-roi.v1"
    assert remote["b1_checkpoint_sha256"] == B1_SHA and len(remote["records"]) == 100
    lookup = {(r["report_id"], r["display_id"], r["image_id"]): r for r in remote["records"]}
    assert len(lookup) == 100
    assert len({r["report_id"] for r in original["records"]}) == 50
    assert len({r["display_id"] for r in original["records"]}) == 50
    delivery.mkdir(parents=True)
    files = []

    def add(source, relative, expected=None):
        relative = str(safe_path(relative)) if relative.startswith("cases/") else relative
        if expected and sha(source) != expected:
            raise ValueError(f"Source SHA256 mismatch: {relative}")
        target = delivery / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files.append({"path": relative.replace("\\", "/"), "bytes": target.stat().st_size, "sha256": sha(target)})

    for name in ("index.html", "app.js", "styles.css", "START_REVIEW.bat",
                 "START_REVIEW.command", "README_DOCTOR.txt", "README_ENGINEER.txt"):
        add(TEMPLATE / name, name)
    records = copy.deepcopy(original["records"])
    count = 0
    for record in records:
        assert len(record["images"]) == 2 and record["source_split"] == "train"
        record.pop("image_references", None)
        for lesion in record["gold_lesions"]:
            for name, allowed in VALUES.items():
                value = lesion["slots"][name]["value"]
                assert value is None or (set(value) <= allowed if isinstance(value, list) else value in allowed), (
                    record["display_id"], name, value
                )
        for image in record["images"]:
            key = (record["report_id"], record["display_id"], image["image_id"])
            entry = lookup.pop(key)
            relative = image["relative_path"]
            assert str(safe_path(relative)).replace("\\", "/") == relative
            assert image["sha256"] == entry["source_image_sha256"]
            add(images / relative, relative, image["sha256"])
            assert [c["rank"] for c in entry["candidates"]] == [1, 2, 3]
            assert all(0 <= c["score"] <= 1 for c in entry["candidates"])
            for c in entry["candidates"]:
                mask = c["mask_path"]
                assert mask.startswith(f"cases/{record['display_id']}/roi/{image['image_id']}-b1-")
                assert dimensions(roi / mask) == (entry["width"], entry["height"])
                add(roi / mask, mask)
            image["width"], image["height"] = entry["width"], entry["height"]
            image["b1_candidates"] = entry["candidates"]
            count += 1
    assert count == 100 and not lookup and len(files) == 407
    identity = hashlib.sha256((sha(source) + sha(remote_manifest)).encode()).hexdigest()[:16]
    pkg = {
        "protocol": "b2r.medical-visual-review-package.v2",
        "package_id": "B2R-GOLD_DEV-V5-" + identity,
        "split": "gold_dev",
        "b1_checkpoint_sha256": B1_SHA,
        "records": records,
    }
    data = "window.B2_REVIEW_PACKAGE = " + json.dumps(pkg, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (delivery / "review_data.js").write_text(data, encoding="utf-8")
    files.append({"path": "review_data.js", "bytes": (delivery / "review_data.js").stat().st_size,
                  "sha256": sha(delivery / "review_data.js")})
    manifest = {
        "package_id": pkg["package_id"], "review_split": "gold_dev", "source_split": "train",
        "records": 50, "images": 100, "b1_masks": 300, "b1_checkpoint_sha256": B1_SHA,
        "source_ai_json_sha256": sha(source),
        "source_roi_manifest_sha256": sha(remote_manifest),
        "files": sorted(files, key=lambda f: f["path"]),
    }
    (delivery / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(delivery.rglob("*")):
            if path.is_file():
                archive.write(path, f"{delivery.name}/{path.relative_to(delivery).as_posix()}")
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files) + 1
    print(json.dumps({"zip": str(archive_path), "package_id": pkg["package_id"],
                      "files": len(files) + 1, "zip_bytes": archive_path.stat().st_size},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
