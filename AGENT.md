# AGENT 运行说明｜自采多牙荧光 YOLOv8n-seg

先读 [采集与标注约定](README.md)。工程独立于公开练习样本和已有 U-Net。只使用本次项目的标注和权重。输出目录要求新建，避免覆盖。模拟检查、真实训练、独立测试分别记账。

## 方法依据和复现范围

- [Ultralytics 8.3.253 原始配置](https://github.com/ultralytics/ultralytics/blob/v8.3.253/ultralytics/cfg/models/v8/yolov8-seg.yaml) 是网络依据。使用官方 nano 档，三通道，单类 visible_fluorescence。主干 Conv、C2f、SPPF，双向融合，15、18、21 层进入 Segment，步长 8、16、32。保留框、掩膜、类别、DFL 原生损失。CsvTrainer 仅用标准库读取历史 CSV，避开本机 Polars 导入问题。
- [Azevedo 等，2026，方法与图 1–2](https://doi.org/10.1007/s13167-025-00432-5) 使用口内照片、专业人员多边形标注、640 RGB、YOLOv8Seg、按人留出和五折开发。借用整图标注和人员隔离。此处改为荧光单类、70/15/15 单次划分，nano 和训练参数是工程选择。该研究的标签还包括牙石，成绩不能直接比较。
- 王成等《基于口腔自体荧光效应和深度学习的牙菌斑的分割及量化》，光学技术 2022，§1.2、2、3、4.1。借鉴 RGB、牙龈混淆分析、前景不均衡和先分割后量化。该文使用改进 U-Net 和 256×256 图。原文中的 R 分支、区域生长、R/B 分级与 P 暂不接入 YOLO。若采用该文的网络作独立对照，使用工作区已有的 multi_tooth_training，沿用同一人员划分，将轮廓并集导为同尺寸 0/255 PNG。
- [YOLO 分割标签规范](https://docs.ultralytics.com/datasets/segment/) · [实例分割接口](https://docs.ultralytics.com/tasks/segment/) · [荧光面积比研究摘要](https://pubmed.ncbi.nlm.nih.gov/40956351/)。以后有牙面标注才做目标与牙面交集除以可见牙面面积，分母为零时不可计算。
- 这里复现可执行的网络和实验流程。没有原论文数据或本项目照片时不报告有效识别精度。

## 1　无数据时验证

从本目录运行。建议云端使用已搭配好 Python 3.10 或 3.11、PyTorch、torchvision 和 NVIDIA 驱动的单 GPU 环境，在隔离环境安装依赖。先记录 GPU 型号、显存及版本。CPU 模拟运行不依赖 GPU。不要从不可信来源加载权重。

```bash
python -m pip install -r requirements.txt
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.cuda.is_available())"
python -m unittest -v test_pipeline
python check_scales.py
python smoke.py outputs/synthetic_640 --size 640
```

smoke.py 在本地生成几何图案与随机初始权重，训练 1 轮，独立加载并验证、测试、预测。输出 smoke.json。仅用于管线检查，禁止将其权重带入真实训练。低配置快速检查可省略 --size 640，默认 160。

| 正方输入 | 第 15、18、21 层空间边长 | 原型张量，省略批次 | 候选位置数 |
|---|---|---|---:|
| 320 | 40、20、10 | 32×80×80 | 2100 |
| 640 | 80、40、20 | 32×160×160 | 8400 |
| 960 | 120、60、30 | 32×240×240 | 18900 |

单类未融合共 3,263,811 个参数，三路通道依次为 64、128、256。每个候选解码后有四个框参数、一个类别分数与 32 个掩膜系数。原型的线性组合经还原、裁剪得到各实例掩膜，在原图坐标求并集。实测见 [scales_verified.json](scales_verified.json) 和 [smoke_verified.json](smoke_verified.json)。

## 2　准备正式数据

```text
raw/
  manifest.csv
  images/img001.png
  images/img002.jpg
  labels/img001.txt
  labels/img002.txt
weights/yolov8n-seg.pt
```

复制 [manifest.template.csv](manifest.template.csv) 为 raw/manifest.csv，删除示例行，使用 UTF-8。每张图一行。模板含 pending 故意不能直接训练。图像与标签路径相对清单目录，必须位于该目录内。按原文件留档，标注前校正方向，工作图为三通道 RGB JPG/JPEG/PNG。人员编号使用固定大小写，禁止用真实姓名。建议云端重新准备数据，或将整个准备目录连同相对路径 YAML 复制过去，排除旧的 .cache 文件。

| 列 | 要求 |
|---|---|
| image_id | 全局唯一英文、数字、下划线或短横线，勿填扩展名 |
| person_id、session_id | 稳定人员编号与采集批次编号，同一人跨批次仍用同一个 person_id |
| image、label | 图片与多边形 txt 的相对路径，文件一一对应 |
| status | positive 有目标且有轮廓，negative 复核无目标且空文件。pending 留在总登记表，复核后再加入训练清单 |
| small、red_gum | 人工标记少量目标和红牙龈，0 或 1，可同时为 1。small 只用于分组复盘，不是额外类别 |
| split | 全空则自动按人分组。固定实验时每行填 train、val 或 test。保留原清单并把 split.csv 的分组按 image_id 回填，后续各实验复用 |
| 其余列 | 设备、曝光、白平衡、光源、其他信息按实填写。可增加滤片、增益、视角、复核者与版本，避免个人身份信息 |

单类标签一行一个多边形，第一列为 0，其后交替写 x/图宽、y/图高，至少三个顶点。以下仅为格式示例。

```text
0 0.28 0.42 0.34 0.40 0.36 0.48 0.30 0.49
```

多块分多行。没有 txt 不能推断阴性。若标注工具省略了空文件，只给人工确认阴性逐张建空 txt。暂不接收 JSON、孔洞、多段实例或局部忽略区。保留原始标注工程，导出时禁用平台增强，核对图片与标签对应。

```bash
python prepare.py raw/manifest.csv data/v1 --sizes 320 640 960
```

- 检查可读性、方向、通道、人员、复核状态、同像素重复图、越界、退化多边形、重复外接框。仍需人工复核同一人不同编号、相邻帧、近重复、轮廓自交和标签含义。只读取清单列出的样本，另核对原图清点数。
- 自动方案按人数近似 70/15/15，种子 42，在 256 个候选里尽量平衡图数及不同场景。每组须有阳性，至少三位有阳性的人员是脚本分成三组的技术下限。样本过少时不作可靠性推断。查看 audit.json 的 missing_scenes 决定补采。不要看测试成绩后再重分。
- data/v1/preview/ 生成最多 12 张训练标签叠加图。检查漏标、方向、边缘和牙龈。split.csv 保存最终人员分组及哈希，data.yaml 指向副本，原文件不改。若照片、标签或划分变更，重新生成新版本。
- audit.json 的 train_scale_estimate 只读训练标签。按长边等比缩放、居中补边，统计缩放后外接框短边不足 4 或 8 像素的数量，估计栅格化并缩至 1/4 后完全消失的实例数。只用于风险筛查，不覆盖框架重采样、增强时的候选过滤或实例覆盖顺序。小区域较多时还要看实际训练标签和验证集漏检。

## 3　云端正式训练

以下假定 CUDA 设备 0 可用。GitHub 源码和 GitHub 的 Download ZIP 均不含权重。正式训练前，从 [Ultralytics 官方 YOLOv8 模型页](https://docs.ultralytics.com/models/yolov8/) 获取 YOLOv8n-seg 的分割权重，放到 `weights/yolov8n-seg.pt`。模拟测试无需下载权重。本机原目录及此前单独打包的离线运行包已经附带初始权重，文件 SHA-256 为 `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c`。这份哈希只校验本地复制一致性。训练前确认权重来源可信。将照片传云端前确认授权和访问控制。各命令输出使用新目录。

```bash
python -m pip freeze > environment.txt
python run.py train data/v1 weights/yolov8n-seg.pt outputs/check320 --device 0 --epochs 1 --size 320 --batch 2
python run.py train data/v1 weights/yolov8n-seg.pt outputs/base640 --device 0 --epochs 30 --size 640 --batch 4
python run.py val data/v1 outputs/base640/weights/best.pt outputs/val640 --device 0 --size 640 --batch 4 --conf 0.25
```

从同一份预训练权重独立开始各实验。显存不足先把 batch 减到 2 或 1。先跑 30 轮看曲线，依据验证表现决定训练预算。默认 AdamW、起始学习率 0.001、种子 42、关闭混合精度和混图，关闭色相、饱和度、亮度、几何扰动和额外 Albumentations，训练时水平翻转概率 0.5。框架负责等比补边和归一化。实际配置保存在 args.yaml。best.pt 由 Ultralytics 联合框与掩膜评分选取。

若小块消失或漏检明显，同划分同初始权重再训练 960，并以 960 验证。训练和验证修改 --size，输出另取名。比较时固定轮数、batch、阈值和种子。先看阳性图平均 Dice、少量组召回和无目标图误报，再看时间及显存。不同阈值只在验证集上试，例如 0.10、0.25、0.40，记录选择理由。

## 4　冻结后评估和预测

下例假定验证后仍选 640 和 0.25。冻结权重哈希、输入尺寸与置信度后才做最终测试。单图预测不需要标签。

```bash
python run.py test data/v1 outputs/base640/weights/best.pt outputs/test640 --device 0 --size 640 --batch 4 --conf 0.25
python run.py predict raw/images/img001.png outputs/base640/weights/best.pt outputs/example --device 0 --size 640 --conf 0.25
```

- 训练保存 weights/best.pt、last.pt、results.csv 和 run.json。评估输出 scores.json、predictions/*.mask.png 与 *.overlay.jpg。单图预测另有 prediction.json。黑白图同原图尺寸，0 为背景，255 为预测目标，未检出则全黑。
- 实例指标用 metrics.seg，框指标另列。AP 候选阈值 0.001，NMS IoU 0.7。展示与像素评分的 --conf 独立可调。预测用 retina_masks=True，原尺寸掩膜合并取并集，不重复计数。真值多边形在原图上栅格化。
- overall 给出像素微平均 Dice、IoU、阳性图平均 Dice、像素召回以及无目标图的误报比例。by_person 是逐人统计，scenes 分别给出 small 和 red_gum，rows 保留每图结果。无阳性时重叠指标记 null，无阴性时误报比例记 null。对外报告同时列出样本数、按人结果和失误样例。

## 5　本次本地验证

Windows CPU，Python 3.10.11，PyTorch 2.14.1+cpu，Ultralytics 8.3.253。三尺度前向、320 合成反向、11 项自动测试通过。用 7 个模拟人员共 14 张几何图做 640 单轮训练、权重复载、验证、测试和单图输出。验证与测试均无检出，测试通过指文件、尺寸与接口正确。未运行真实数据训练、云端 GPU 或临床验证。
