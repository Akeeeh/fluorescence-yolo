"""Validate reviewed polygons, split by participant and create a new YOLO dataset."""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

SPLITS = ("train", "val", "test")
TARGET = "visible_fluorescence"
SEED = 42


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")


def read_image(path):
    check(path.suffix.lower() in (".jpg", ".jpeg", ".png"), f"请转为 RGB JPG/PNG 工作副本 {path}")
    with Image.open(path) as im:
        check(im.mode == "RGB" and im.getexif().get(274, 1) == 1 and min(im.size) >= 16,
              f"请在标注前统一为正向、三通道 RGB 图像 {path}")
        im.load()
        return np.asarray(im)


def polygons(path):
    check(path.is_file() and path.suffix.lower() == ".txt", f"缺少标签，不能按阴性处理 {path}")
    result, seen = [], set()
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        loc = f"{path} 第 {i} 行"
        cls, *coords = line.split()
        check(cls == "0" and len(coords) >= 6 and len(coords) % 2 == 0, f"需要单类多边形 {loc}")
        points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
        check(np.isfinite(points).all() and points.min() >= 0 and points.max() <= 1, f"坐标错误 {loc}")
        check(cv2.contourArea(points.astype(np.float32)) > 0, f"退化轮廓 {loc}")
        key = tuple(np.r_[points.min(0), points.max(0)].astype(np.float32))
        check(key not in seen, f"重复外接框，框架可能丢弃标签，请复核 {loc}")
        seen.add(key)
        result.append(points)
    return result


def raster(shapes, width, height):
    result = np.zeros((height, width), np.uint8)
    for poly in shapes:
        coords = np.minimum(poly * [width, height], [width-1, height-1])
        cv2.fillPoly(result, [np.rint(coords * 256).astype(np.int32)], 1, shift=8)
    return result.astype(bool)


def read_manifest(path):
    path = Path(path).resolve(strict=True)
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        required = set("image_id person_id session_id image label status small red_gum split".split())
        check(required <= set(reader.fieldnames or []), "清单表头不全，请使用 manifest.template.csv")
        rows = list(reader)
    check(rows, "清单没有样本")
    ids, hashes, labels = set(), {}, set()
    for r in rows:
        check(None not in r, "清单列数错误，含逗号的备注需加双引号")
        for key in required:
            r[key] = (r[key] or "").strip()
        key = r["image_id"]
        check(re.fullmatch(r"[a-zA-Z0-9_-]+", key) and key.lower() not in ids, f"图像编号无效或重复 {key}")
        ids.add(key.lower())
        check(all(r[k].lower() not in {"", "unknown", "none", "na"} for k in ("person_id", "session_id")),
              f"缺人员或采集批次编号 {key}")
        check(r["status"] in ("positive", "negative"), f"待复核样本 {key}")
        check(r["small"] in ("0", "1") and r["red_gum"] in ("0", "1"), f"场景字段应为 0 或 1 {key}")
        check(r["status"] == "positive" or r["small"] == "0", f"阴性图不应标少量目标 {key}")
        for name in ("image", "label"):
            p = (path.parent / r[name]).resolve()
            check(p.is_relative_to(path.parent) and p.is_file(), f"缺文件或超出数据目录 {p}")
            r[name] = p
        check(r["label"] not in labels, f"标签文件重复引用 {key}")
        labels.add(r["label"])
        arr = read_image(r["image"])
        r["height"], r["width"] = arr.shape[:2]
        digest = hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()
        check(digest not in hashes, f"重复图像 {key} 与 {hashes.get(digest)}")
        hashes[digest] = key
        r["rgb_sha256"] = digest
        shapes = polygons(r["label"])
        check(bool(shapes) == (r["status"] == "positive"), f"标签与复核结论不符 {key}")
        r["objects"] = len(shapes)
    return rows


def counts(rows):
    return Counter(images=len(rows), positive=sum(r["status"] == "positive" for r in rows),
                   negative=sum(r["status"] == "negative" for r in rows),
                   small=sum(int(r["small"]) for r in rows), red_gum=sum(int(r["red_gum"]) for r in rows))


def split_people(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["person_id"]].append(r)
    if any(r["split"] for r in rows):
        check(all(r["split"] in SPLITS for r in rows), "split 必须全空或全部指定 train/val/test")
        check(all(len({r["split"] for r in group}) == 1 for group in groups.values()), "同一人跨集合")
    else:
        people = sorted(groups)
        n = len(people)
        check(n >= 3, "三组独立划分至少需要三人，人数不足时仅做流程调试")
        per = {p: counts(groups[p]) for p in people}
        positive = [p for p in people if per[p]["positive"]]
        check(len(positive) >= 3, "至少三人有目标才能让三组各含阳性，暂不做三组评分")
        total = counts(rows)
        hold = max(1, round(n * 0.15))
        sizes = (n - 2*hold, hold, hold)
        rng = random.Random(SEED)
        best, mapping = float("inf"), {}
        for _ in range(256):
            anchors = rng.sample(positive, 3)
            rest = [p for p in people if p not in anchors]
            rng.shuffle(rest)
            score, candidate = 0.0, {}
            for name, size, first in zip(SPLITS, sizes, anchors):
                group = [first] + [rest.pop() for _ in range(size-1)]
                actual = Counter()
                for p in group:
                    candidate[p] = name
                    actual.update(per[p])
                for k, v in total.items():
                    if v:
                        score += abs(actual[k]/v - size/n) + (1 if actual[k] == 0 else 0)
            if score < best:
                best, mapping = score, candidate
        for r in rows:
            r["split"] = mapping[r["person_id"]]
    report = {}
    for split in SPLITS:
        group = [r for r in rows if r["split"] == split]
        stat = dict(counts(group))
        check(stat["positive"], f"{split} 缺少阳性，无法评价分割")
        stat["people"] = len({r["person_id"] for r in group})
        stat["missing_scenes"] = [s for s in ("negative", "small", "red_gum") if not stat[s]]
        report[split] = stat
    return report


def scale_report(rows, sizes):
    # Estimate on training data only. Geometry is measured before random transformations.
    result = {}
    for size in sizes:
        check(size >= 64 and size % 32 == 0, "尺度必须为 32 的倍数且至少 64")
        stat = dict(objects=0, short_lt_4px=0, short_lt_8px=0, vanished_at_stride4=0)
        for r in rows:
            if r["split"] != "train":
                continue
            w, h = r["width"], r["height"]
            ratio = size / max(w,h)
            scaled = np.array([round(w * ratio), round(h * ratio)])
            for poly in polygons(r["label"]):
                xy = poly * scaled + (size - scaled)//2
                short = float(np.ptp(xy, axis=0).min())
                stat["objects"] += 1
                stat["short_lt_4px"] += int(short < 4)
                stat["short_lt_8px"] += int(short < 8)
                mask = np.zeros((size,size), np.uint8)
                cv2.fillPoly(mask, [xy.astype(np.int32)], 1)
                stat["vanished_at_stride4"] += int(not cv2.resize(mask, (size//4,size//4)).any())
        result[str(size)] = stat
    return result


def prepare(manifest, out, sizes=(320,640,960)):
    out = Path(out).resolve()
    check(not out.exists(), f"请指定新目录 {out}")
    rows = read_manifest(Path(manifest).resolve(strict=True))
    report = dict(seed=SEED, groups=split_people(rows), train_scale_estimate=scale_report(rows, sizes))
    out.mkdir(parents=True, exist_ok=False)
    previews = 0
    for r in rows:
        folder = out/r["split"]
        key = r["image_id"]
        for field, sub in (("image","images"), ("label","labels")):
            src = r[field]
            dst = folder/sub/(key + src.suffix.lower())
            dst.parent.mkdir(exist_ok=True, parents=True)
            if field == "label":
                text = src.read_text(encoding="utf-8-sig").strip()
                dst.write_text(text+"\n" if text else "", encoding="utf8")
            else:
                shutil.copyfile(src, dst)
            r[field] = dst.relative_to(out).as_posix()
            r[field+"_sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
        if r["split"] == "train" and previews < 12:
            previews += 1
            (out/"preview").mkdir(exist_ok=True)
            arr = read_image(out/r["image"]).copy()
            m = raster(polygons(out/r["label"]), r["width"], r["height"])
            arr[m] = arr[m]*0.45 + np.array([255,235,0])*0.55
            Image.fromarray(arr).save(out/"preview"/(key+".png"))
    with (out/"split.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(out/"audit.json", report)
    cfg = {s: s+"/images" for s in SPLITS}
    cfg["names"] = {0: TARGET}
    (out/"data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--sizes", type=int, nargs="+", default=[320,640,960])
    args = ap.parse_args()
    print(json.dumps(prepare(args.manifest, args.output, args.sizes), indent=2))
