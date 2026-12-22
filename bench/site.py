# ./bench/site.py
"""
Read every image with several versions of the engine and write a page to compare them, two at a time.

    python bench/site.py --out bench/results/site \
        --version "Original=default@path/to/upstream/checkout" --version "New=path/to/models" \
        --images "Game screenshots=bench/data/real-game" --images "Desktop=bench/data/desktop-raw"

A version is NAME=MODELS[@CODE]: MODELS is a directory with detect.onnx, recognize.onnx and recognize-vertical.onnx, or
"default" for the package's own; CODE is a checkout holding another `meikiocr` package (default: this one). The versions read
each image one after the other in one process, taking turns to go first, so their times compare. The same picture in two
directories is read once, under the first. Images with a <stem>.json (evaluate.py's schema) are also scored.

Open <out>/index.html; it needs no server. It links to the images where they are, and is as private as they are.
Results are saved as they come, and a rerun with the same --out reads only what's missing (--fresh: everything).
"""

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import edit_distance, inside  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
JAPANESE = re.compile(r"[ぁ-ゖァ-ヺー々一-鿿㐀-䶿]")


def japanese(text):
    return "".join(JAPANESE.findall(unicodedata.normalize("NFKC", text)))


def load_engine(models, code):
    """A MeikiOCR of the package in `code`, which may be another version than this checkout's."""
    for name in [m for m in sys.modules if m.split(".")[0] == "meikiocr"]:
        del sys.modules[name]
    sys.path.insert(0, str(code))
    try:
        cls = importlib.import_module("meikiocr").MeikiOCR
    finally:
        sys.path.pop(0)
    assert Path(sys.modules["meikiocr"].__file__).resolve().is_relative_to(Path(code).resolve()), code
    if models == "default":
        return cls(provider="CPUExecutionProvider")
    d = Path(models)
    return cls(provider="CPUExecutionProvider", det_model=str(d / "detect.onnx"), rec_model=str(d / "recognize.onnx"),
               vrec_model=str(d / "recognize-vertical.onnx"))


def read(engine, image):
    t0 = time.perf_counter()
    results = engine.run_ocr(image)
    ms = (time.perf_counter() - t0) * 1000
    lines = []
    for r in results:
        if not r["chars"]:
            continue
        q = np.array([c["bbox"] for c in r["chars"]], dtype=float)
        box = [*q[:, :2].min(0), *q[:, 2:].max(0)]
        lines.append({"t": r["text"], "b": [int(round(v)) for v in box], "v": int(bool(r.get("is_vertical")))})
    return {"ms": round(ms, 1), "lines": lines}


def errors(gt, lines):
    """Japanese characters wrong on the page, its lines joined in reading order."""
    keep = [l for l in lines if not any(inside(l["b"], r) > 0.5 for r in gt.get("ignore") or [])]
    return edit_distance("".join(japanese(l["text"]) for l in gt["lines"]), "".join(japanese(l["t"]) for l in keep))


def save(out, names, items):
    data = json.dumps({"versions": names, "images": items}, ensure_ascii=False, separators=(",", ":"))
    tmp = out / "data.tmp"
    tmp.write_text("window.DATA=" + data.replace("</", "<\\/"), encoding="utf-8")
    tmp.replace(out / "data.js")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="append", required=True, metavar="NAME=MODELS[@CODE]")
    ap.add_argument("--images", action="append", required=True, metavar="GROUP=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="only the first N images of each directory")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "site" / "index.html", out / "index.html")
    names, engines = [], {}
    for spec in a.version:
        name, src = spec.split("=", 1)
        models, _, code = src.partition("@")
        names.append(name)
        engines[name] = load_engine(models, code or HERE.parent)

    old = {}
    if (out / "data.js").exists() and not a.fresh:
        text = (out / "data.js").read_text(encoding="utf-8")
        old = {i["id"]: i for i in json.loads(text[len("window.DATA="):])["images"]}

    todo, seen = [], set()
    for spec in a.images:
        group, d = spec.split("=", 1)
        files = [p for p in sorted(Path(d).iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        for p in files[:a.limit]:
            key = hashlib.md5(p.read_bytes()).hexdigest()[:16]
            if key not in seen:
                seen.add(key)
                todo.append((group, p.resolve(), key))

    warm = np.full((720, 1280, 3), 255, np.uint8)
    for e in engines.values():
        e.run_ocr(warm)
    items, saved = [], time.time()
    for n, (group, p, key) in enumerate(todo):
        item = old.get(key) or {"id": key, "read": {}}
        image = None
        for name in names[n % len(names):] + names[:n % len(names)]:
            if name in item["read"]:
                continue
            if image is None:
                image = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                h, w = image.shape[:2]
                item.update(w=w, h=h)
                s = min(1, 320 / w)
                thumb = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
                cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(out / "thumbs" / f"{key}.jpg")
            item["read"][name] = read(engines[name], image)
        item.update(group=group, name=p.stem, src=Path(os.path.relpath(p, out)).as_posix())
        item["read"] = {k: item["read"][k] for k in names}
        gt_path = p.with_suffix(".json")
        if gt_path.exists():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            item["gt"] = [{"t": l["text"], "b": [round(v) for v in l["bbox"]], "v": int(bool(l["is_vertical"]))} for l in gt["lines"]]
            item["chars"] = sum(len(japanese(l["text"])) for l in gt["lines"])
            for r in item["read"].values():
                r["err"] = errors(gt, r["lines"])
        items.append(item)
        if time.time() - saved > 15:
            save(out, names, items)
            saved = time.time()
            print(f"{n + 1}/{len(todo)}", flush=True)
    save(out, names, items)
    print(f"{len(items)} images: {out / 'index.html'}")


if __name__ == "__main__":
    main()
