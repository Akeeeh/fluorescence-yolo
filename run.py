"""Local, single-device training, evaluation and inference for visible fluorescence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
import numpy as np
from PIL import Image
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.segment.train import SegmentationTrainer
import yaml

from prepare import TARGET, SPLITS, SEED, check, save_json, polygons, raster, read_image, split_people


class CsvTrainer(SegmentationTrainer):
    """Read metrics without the optional Polars CPU extension."""
    def read_results_csv(self):
        with self.csv.open(encoding="utf-8-sig", newline="") as fp:
            rows = list(csv.DictReader(fp, skipinitialspace=True))
        return {k.strip(): [float(row[k]) for row in rows] for k in rows[0]} if rows else {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(root, mode):
    cfg = yaml.safe_load((root/"data.yaml").read_text(encoding="utf8"))
    expected = {s:s+"/images" for s in SPLITS}
    expected["names"] = {0:TARGET}
    check(cfg == expected, "请使用 prepare.py 输出的 data.yaml")
    with (root/"split.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(rows and all(r["split"] in SPLITS for r in rows), "未冻结划分")
    split_people(rows)
    selected = ("train", "val") if mode == "train" else (mode,)
    for s in selected:
        items = [r for r in rows if r["split"] == s]
        for field in ("image","label"):
            folder = root/s/(field+"s")
            check({p.relative_to(root).as_posix() for p in folder.iterdir()} == {r[field] for r in items},
                  f"{folder} 与清单不一致，请重新准备新目录")
            for r in items:
                p = root/r[field]
                check(p.stem == r["image_id"] and sha(p) == r[field+"_sha256"], f"数据已变更 {p}")
    return [r for r in rows if r["split"] == mode]


def predict_one(model, image, out, size, conf, device):
    arr = read_image(image)
    # PIL passes RGB to Ultralytics, which handles its own internal channel order.
    r = model.predict(Image.fromarray(arr), device=device, imgsz=size, conf=conf,
                      iou=0.7, retina_masks=True, verbose=False, save=False,
                      project=str(out.parent), name=out.name, exist_ok=True)[0]
    pred = np.zeros(arr.shape[:2], bool)
    if r.masks is not None:
        pred = r.masks.data.any(dim=0).cpu().numpy().astype(bool)
    check(pred.shape == arr.shape[:2] == r.orig_shape, "预测掩膜尺寸错误")
    Image.fromarray(pred.astype(np.uint8)*255).save(out/(image.stem+".mask.png"))
    r.save(filename=str(out/(image.stem+".overlay.jpg")))
    return pred, dict(image=image.name, count=len(r.boxes), pixels=int(pred.sum()),
                      confidence=r.boxes.conf.cpu().tolist(), boxes_xyxy=r.boxes.xyxy.cpu().tolist())


def stats(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp","fp","fn"))
    pos = [r["dice"] for r in rows if r["dice"] is not None]
    neg = [r["fp"] for r in rows if r["dice"] is None]
    return dict(images=len(rows), positives=len(pos), negatives=len(neg),
                micro_dice=2*tp/(2*tp+fp+fn) if pos else None,
                micro_iou=tp/(tp+fp+fn) if pos else None,
                positive_mean_dice=float(np.mean(pos)) if pos else None,
                pixel_recall=tp/(tp+fn) if pos else None,
                negative_image_fp_rate=sum(n>0 for n in neg)/len(neg) if neg else None)


def score(model, root, items, out, size, conf, device):
    dest = out/"predictions"
    dest.mkdir()
    results = []
    for r in items:
        image = root/r["image"]
        pred, row = predict_one(model, image, dest, size, conf, device)
        h,w = pred.shape
        gt = raster(polygons(root/r["label"]), w,h)
        check(bool(gt.any()) == (r["status"] == "positive"), f"栅格化异常 {image}")
        tp,fp,fn = [int(x.sum()) for x in (pred & gt, pred & ~gt, ~pred & gt)]
        row.update(tp=tp, fp=fp, fn=fn, dice=2*tp/(2*tp+fp+fn) if gt.any() else None,
                   person_id=r["person_id"], small=r["small"], red_gum=r["red_gum"])
        results.append(row)
    by_person = {p:stats([r for r in results if r["person_id"] == p])
                 for p in sorted({r["person_id"] for r in results})}
    scenes = {s:stats([r for r in results if r[s] == "1"]) for s in ("small","red_gum")}
    return dict(overall=stats(results), by_person=by_person, scenes=scenes, rows=results)


def execute(mode, source, weights, output, size=640, device="cpu", batch=4, epochs=30, conf=0.25):
    check(ultralytics.__version__ == "8.3.253", "需要 ultralytics==8.3.253")
    check(size >= 64 and size % 32 == 0 and batch > 0 and epochs > 0 and 0 < conf < 1, "参数无效")
    check(device == "cpu" or (device.isdigit() and int(device) < torch.cuda.device_count()),
          "找不到指定 GPU，请检查云端 CUDA 环境，CPU 调试请显式选 cpu")
    source, weights, out = Path(source).resolve(strict=True), Path(weights).resolve(strict=True), Path(output).resolve()
    check(weights.suffix == ".pt" and weights.is_file(), "请指定可信的本地 .pt 权重")
    check(not out.exists(), f"输出目录已存在，请换新名称 {out}")
    if mode != "predict":
        items = dataset(source, mode)
    model = YOLO(str(weights))
    head = model.model.model[-1]
    check(model.task == "segment" and head.f == [15,18,21] and head.nm == 32 and head.npr == 64,
          "请使用 YOLOv8n-seg")
    if mode != "train":
        check(model.names == {0:TARGET}, "推理或评估需要本项目单类训练权重")
    info = dict(mode=mode, source=str(source), weights_sha256=sha(weights), input_size=size,
                device=device, torch=str(torch.__version__), ultralytics=ultralytics.__version__, seed=SEED)
    if mode == "predict":
        out.mkdir(parents=True)
        _, row = predict_one(model, source, out, size, conf, device)
        save_json(out/"prediction.json", dict(**info, confidence_threshold=conf, result=row))
        return
    info["split_sha256"] = sha(source/"split.csv")
    common = dict(data=str(source/"data.yaml"), device=device, batch=batch, workers=0,
                  imgsz=size, project=str(out.parent), name=out.name, exist_ok=False, plots=False,
                  seed=SEED, deterministic=True, amp=False, mask_ratio=4, overlap_mask=True,
                  save_json=False, save_txt=False)
    if mode == "train":
        model.train(trainer=CsvTrainer, **common, epochs=epochs, optimizer="AdamW", lr0=0.001,
                    lrf=0.01, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, cutmix=0.0,
                    degrees=0.0, shear=0.0, perspective=0.0, scale=0.0, translate=0.0,
                    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0, fliplr=0.5, flipud=0.0,
                    augmentations=[])
        check(model.trainer.best.is_file() and model.names == {0:TARGET}, "检查点或类别异常")
        save_json(out/"run.json", dict(**info, batch=batch, epochs=epochs, best_sha256=sha(model.trainer.best)))
        return
    metrics = model.val(**common, split=mode, conf=0.001, iou=0.7)
    info.update(mask_map50=float(metrics.seg.map50), mask_map50_95=float(metrics.seg.map),
                mask_precision=float(metrics.seg.mp), mask_recall=float(metrics.seg.mr),
                box_map50=float(metrics.box.map50), confidence_threshold=conf)
    info.update(score(model,source,items,out,size,conf,device))
    save_json(out/"scores.json", info)
    print(json.dumps(info["overall"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("train","val","test","predict"))
    ap.add_argument("source", help="prepared folder, or a single image for predict")
    ap.add_argument("weights")
    ap.add_argument("output")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.25)
    execute(**vars(ap.parse_args()))
