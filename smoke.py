"""Offline functional check, using only synthetic geometry and random weights."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from prepare import check, prepare, save_json
from run import YOLO, execute, ultralytics


def fake_data(folder, people=7):
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(people):
        for j in range(2):
            key = f"synthetic_{i}_{j}"
            w,h = 350 + 10*i, 200 + 5*i
            arr = np.zeros((h,w,3), np.uint8)
            arr[:] = (10,20,35+i)
            n = 4 + i%3
            red = (i+j)%2
            arr[:h//4] = (170 if red else 70, 30, 60)
            for t in range(n):
                x = int((t+0.5)*w/n)
                cv2.ellipse(arr, (x,h//2), (w//(2*n)-2,h//3), 0, 0, 360, (60,175,155), -1)
            labels = []
            if j:
                for t in range(1 + i%2):
                    x,y = int((t+0.5)*w/n), h//2
                    d = 4 if i%2 == 0 else 16
                    pts = np.array([[x-d,y],[x,y-d],[x+d,y],[x,y+d]])
                    cv2.fillPoly(arr, [pts], (205,35,150))
                    labels.append("0 " + " ".join(f"{v:.8f}" for v in (pts/[w,h]).ravel()))
            Image.fromarray(arr).save(folder/(key+".png"))
            (folder/(key+".txt")).write_text("\n".join(labels),encoding="utf8")
            rows.append(dict(image_id=key,person_id=f"sim{i}",session_id=f"s{j}",image=key+".png",
                             label=key+".txt",status="positive" if j else "negative",
                             small=int(j and i%2==0),red_gum=red,split=""))
    with (folder/"manifest.csv").open("w",newline="",encoding="utf8") as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return folder/"manifest.csv"


def main(out, size):
    check(not out.exists(), "模拟运行需要新的输出目录")
    out.mkdir(parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    manifest = fake_data(out/"synthetic_raw")
    root = out/"synthetic_prepared"
    report = prepare(manifest, root)
    yolo = YOLO("yolov8n-seg.yaml")
    init = out/"synthetic_random.pt"
    yolo.save(str(init))
    execute("train",root,init,out/"train",size=size,batch=2,epochs=1)
    best = out/"train/weights/best.pt"
    verified = []
    for s in ("val","test"):
        execute(s,root,best,out/s,size=size,batch=2)
        scores = json.loads((out/s/"scores.json").read_text(encoding="utf8"))
        check(scores["overall"]["negatives"] == scores["overall"]["positives"] == 1, s)
        for row in scores["rows"]:
            src = root/s/"images"/row["image"]
            mask = out/s/"predictions"/(src.stem+".mask.png")
            with Image.open(mask) as m, Image.open(src) as im:
                check(m.size == im.size and m.mode == "L" and set(np.unique(m)) <= {0,255}, mask)
            verified.append(mask.name)
    execute("predict",src,best,out/"predict",size=size)
    check((out/"predict/prediction.json").is_file(), "prediction")
    save_json(out/"smoke.json",dict(result="PASS", synthetic_only=True, device="cpu",
              torch=str(torch.__version__),ultralytics=ultralytics.__version__, splits=report["groups"],
              verified_masks=verified, trained_size=size, epochs=1, single_prediction=True))
    print("PASS: synthetic workflow only")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    ap.add_argument("--size",type=int,default=160)
    args = ap.parse_args()
    main(args.output.resolve(), args.size)
