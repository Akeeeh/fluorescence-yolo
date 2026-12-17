"""Offline YOLOv8n-seg graph and gradient check. No dataset or checkpoint needed."""
import json
import os
import tempfile
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "plaque_probe_config"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import torch
import ultralytics
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.cfg import get_cfg


def main():
    if ultralytics.__version__ != "8.3.253":
        raise RuntimeError("This check targets ultralytics==8.3.253")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = SegmentationModel("yolov8n-seg.yaml", ch=3, nc=1, verbose=False)
    net.args = get_cfg(overrides={"task": "segment", "overlap_mask": True, "mask_ratio": 4})
    head = net.model[-1]
    assert (head.nc, head.nm, head.npr, head.reg_max) == (1, 32, 64, 16)
    assert head.f == [15, 18, 21] and head.stride.tolist() == [8, 16, 32]
    shapes = {}
    records = {}
    hooks = [layer.register_forward_hook(
        lambda layer, inputs, out: shapes.update({str(layer.i): list(out.shape)})
    ) for layer in net.model[:-1]]
    net.eval()
    with torch.inference_mode():
        for size in (320, 640, 960):
            decoded, (raw, coeff, proto) = net(torch.zeros(1, 3, size, size))
            edges = [size//d for d in (8,16,32)]
            count = sum(n*n for n in edges)
            features = [shapes[str(k)] for k in head.f]
            assert features == [[1,c,n,n] for c,n in zip((64,128,256),edges)]
            assert [list(t.shape) for t in raw] == [[1,65,n,n] for n in edges]
            assert coeff.shape == (1,32,count) and proto.shape == (1,32,size//4,size//4)
            assert decoded.shape == (1,37,count)
            records[str(size)] = dict(features=features,decoded=list(decoded.shape),
                                      proto=list(proto.shape),coeff=list(coeff.shape))
    for hook in hooks:
        hook.remove()
    # One synthetic square on a random image. No optimizer step.
    net.train()
    masks = torch.zeros(1, 80, 80)
    masks[:, 20:60, 20:60] = 1
    loss, parts = net({"img": torch.rand(1,3,320,320), "batch_idx": torch.tensor([0]),
                       "cls": torch.zeros(1,1), "bboxes": torch.tensor([[.5,.5,.5,.5]]),
                       "masks": masks})
    assert parts.shape == (4,) and torch.isfinite(parts).all() and parts[1] > 0
    loss.sum().backward()
    for branch in (head.proto, head.cv4):
        grads = [p.grad for p in branch.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
    print(json.dumps(dict(ultralytics=ultralytics.__version__, torch=str(torch.__version__),
                          params=sum(p.numel() for p in net.parameters()), scales=records,
                          synthetic_backward_320="PASS", real_data=False)))


if __name__ == "__main__":
    main()
