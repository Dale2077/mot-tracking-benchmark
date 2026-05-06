# 基于深度学习的多目标跟踪算法与系统实现

这是一个基于 **MOT17 / MOT20** 数据集的多目标跟踪项目，集成了 **SORT**、**DeepSORT**、**ByteTrack**、**StrongSORT** 四种方法，并提供命令行入口、GUI 界面和实验脚本。仓库中已包含常用模型权重、部分运行结果和绘图输出，便于直接复现实验。

## 项目概览

- **跟踪算法**: SORT、DeepSORT、ByteTrack、StrongSORT
- **数据集支持**: MOT17 和 MOT20，分别提供对应配置
- **检测与 Re-ID**: YOLOv8 检测器 + OSNet 外观特征提取器
- **运行方式**: 命令行、GUI、普通视频跟踪
- **实验内容**: 算法对比、DeepSORT 参数消融、检测器消融
- **输出结果**: 轨迹文件、可视化视频、图表和 MOTChallenge 常用指标

## 算法简介

### SORT (Simple Online and Realtime Tracking)

使用卡尔曼滤波预测目标状态，通过 IoU 和匈牙利算法完成帧间关联。实现简单、速度快，但在遮挡较多的场景下容易出现 ID 切换。

### DeepSORT (Deep SORT)

在 SORT 的基础上加入 Re-ID 外观特征，将运动信息（马氏距离）和外观信息（余弦距离）一起用于关联，并通过级联匹配优先处理最近可见的轨迹。

### ByteTrack

ByteTrack 会保留一部分低置信度检测框。第一阶段先用高分检测和已有轨迹匹配，第二阶段再用低分检测补充未匹配轨迹，在拥挤或遮挡场景中通常更稳定。

### StrongSORT

在 DeepSORT 的基础上加入了 EMA 特征更新和 NSA 自适应卡尔曼滤波。前者用于平滑外观特征，后者根据检测置信度调整测量噪声。

## 实验设计

| 实验 | 内容 | 目的 |
|------|------|------|
| 实验 1 | SORT vs DeepSORT vs ByteTrack vs StrongSORT | 四种核心算法横向对比 |
| 实验 2 | DeepSORT 参数消融 (max_age / max_cosine_distance) | 关键参数对性能的影响 |
| 实验 3 | 检测器消融 (MOT17 Det / YOLOv8 n/s/m) | 检测质量对跟踪的影响 |

## 环境配置

### 安装

```bash
# 创建虚拟环境
conda create -n mot python=3.10 -y
conda activate mot

# 安装依赖
pip install -r requirements.txt
```

### 依赖

- Python ≥ 3.10
- PyTorch ≥ 2.0
- Ultralytics
- OpenCV
- NumPy / SciPy
- filterpy
- lap
- torchreid
- PySide6

## 数据集准备

### MOT17 (主数据集, 用于检测器微调 + 跟踪评测)

从 [MOTChallenge](https://motchallenge.net/data/MOT17/) 下载 MOT17 数据集，解压至 `data/` 目录：

```bash
data/
└── MOT17/
    ├── train/
    │   ├── MOT17-02-SDP/
    │   ├── MOT17-04-SDP/
    │   ├── MOT17-05-SDP/
    │   ├── MOT17-09-SDP/
    │   ├── MOT17-10-SDP/
    │   ├── MOT17-11-SDP/
    │   └── MOT17-13-SDP/
    └── test/
        ├── MOT17-01-SDP/
        ├── MOT17-03-SDP/
        ├── MOT17-06-SDP/
        ├── MOT17-07-SDP/
        ├── MOT17-08-SDP/
        ├── MOT17-12-SDP/
        └── MOT17-14-SDP/
```

> 每个序列包含 `seqinfo.ini`（元信息）、`det/det.txt`（公共检测）、`img1/`（视频帧），训练集还包含 `gt/gt.txt`（标注）。

### MOT20 (拥挤场景, 用于跨域泛化评测)

MOT20 与 MOT17 数据目录结构完全一致 (同为 MOTChallenge 格式), 项目可直接读取。由于 YOLOv8m 仅在 MOT17 上 fine-tune, 在 MOT20 上运行时属于 **跨域测试 (out-of-distribution)**, 可用来观察算法在稠密人群下的鲁棒性。也可使用 `scripts/train_yolov8_mot20.py` 在 MOT20 上单独微调检测器。

从 [MOTChallenge](https://motchallenge.net/data/MOT20/) 下载并解压至 `data/MOT20/`:

```bash
data/
└── MOT20/
    ├── train/                  # MOT20-01 / 02 / 03 / 05
    └── test/                   # MOT20-04 / 06 / 07 / 08
```

## 模型与权重

项目使用 **YOLOv8** 作为检测器，使用 **OSNet x0.25** 作为 Re-ID 外观特征提取器。仓库已经包含常用权重，例如 `models/yolov8m_mot17.pt`、`models/yolov8n_mot20.pt` 和 `models/osnet_x0_25_msmt17.pth`。如果需要重新训练或替换权重，可以参考下面的脚本。

### 1. YOLOv8m 检测器微调 (训练)

#### MOT17

训练脚本位于 [scripts/train_yolov8_mot17.py](scripts/train_yolov8_mot17.py)，默认参数基于 **NVIDIA RTX 5090 (32 GB)** 的训练环境整理。

```bash
# 第一步: 将 MOT17 GT 转换为 Ultralytics YOLO 格式
python scripts/convert_mot17_to_yolo.py \
    --mot-root data/MOT17 \
    --out-root data/MOT17_yolo \
    --val-ratio 0.2           # 每条序列末尾 20% 帧作为验证集

# 第二步: 从 COCO 预训练权重开始微调 YOLOv8m
python scripts/train_yolov8_mot17.py \
    --data data/MOT17_yolo/dataset.yaml \
    --weights models/yolov8m.pt \
    --epochs 50 \
    --batch 16 \
    --imgsz 1280 \
    --device 0
```

训练完成后 `best.pt` 会自动复制到 [models/yolov8m_mot17.pt](models/yolov8m_mot17.pt)，DeepSORT / ByteTrack / StrongSORT 的默认配置会使用该权重。

#### MOT20

```bash
# 第一步: 将 MOT20 GT 转换为 Ultralytics YOLO 格式
python scripts/convert_mot20_to_yolo.py \
    --mot-root data/MOT20 \
    --out-root data/MOT20_yolo \
    --val-ratio 0.2

# 第二步: 微调 YOLOv8m (60 epochs, 密集人群场景)
python scripts/train_yolov8_mot20.py \
    --data data/MOT20_yolo/dataset.yaml \
    --weights models/yolov8m.pt \
    --epochs 60 \
    --batch 16 \
    --imgsz 1280 \
    --device 0
```

训练完成后 `best.pt` 会自动复制到 `models/yolov8m_mot20.pt`。

**默认训练参数**:

| 项目 | 取值 | 说明 |
|------|------|------|
| 初始权重 | `models/yolov8m.pt` (COCO) | 迁移学习起点，person 类已有良好先验 |
| 图像尺寸 | `1280` | MOT17/20 为 1920×1080，保留小目标行人信息 |
| Batch Size | `16` | RTX 5090 32GB 可安全承载；如有余量可调至 24 |
| Epochs | `50` (MOT17) / `60` (MOT20) | MOT20 更密集，需要更多训练轮次 |
| 优化器 | SGD + cosine LR | `lr0=0.01`, `momentum=0.937`, `wd=5e-4` |
| Warmup | `3 epochs` | 稳定早期梯度 |
| 数据增强 | mosaic + mixup + copy-paste | 最后 10 epoch 关闭 mosaic 对齐原分布 |
| AMP | 开启 | 混合精度，利用 5090 FP16 / TF32 Tensor Core |
| 缓存 | `ram` | MOT17/20 体量小，RAM 缓存可大幅加速迭代 |

## 结果可视化

实验运行后，图表会保存在各实验目录下的 `plots/` 子目录中，例如 `outputs/exp1_algorithm_compare/plots/`：

| 图表类型 | 说明 | 来源实验 |
|----------|------|----------|
| 分组柱状图 | MOTA / IDF1 / IDSW 多指标并列对比 | 实验 1 |
| 雷达图 | 算法多维性能归一化蛛网图 | 实验 1 |
| FPS 横向条形图 | 跟踪速度对比 | 实验 1 / 3 |
| 逐序列柱状图 | 各序列下算法表现 | 实验 1 |
| 热力图 | Tracker × Sequence 指标矩阵 | 实验 1 |
| 误差饼图 | FP / FN / IDSW 占比分布 | 实验 1 |
| 消融折线图 | max_age / max_cosine_distance 变化对 MOTA / IDF1 的影响 | 实验 2 |
| 检测器对比柱状图 | 不同检测器下跟踪准确率 | 实验 3 |

## 使用方法

### 快速准备

```bash
# 1. 准备 MOT17 或 MOT20 数据集 (见上文)
# 2. 仓库已包含常用权重，准备好数据后可直接运行跟踪命令
# 3. 如需重新训练检测器，再执行下列脚本
python scripts/convert_mot17_to_yolo.py --mot-root data/MOT17 --out-root data/MOT17_yolo
python scripts/train_yolov8_mot17.py --data data/MOT17_yolo/dataset.yaml --weights models/yolov8m.pt
```

### 运行跟踪

```bash
# 使用 main.py 统一入口 (MOT17)
python main.py track --config configs/deepsort.yaml --sequence MOT17-02-SDP
python main.py track --config configs/sort.yaml --sequence MOT17-09-SDP
python main.py track --config configs/bytetrack.yaml --sequence MOT17-09-SDP
python main.py track --config configs/strongsort.yaml --sequence MOT17-02-SDP

# MOT20: 使用专用配置, 或用 --data-root 覆盖 MOT17 配置
python main.py track --config configs/deepsort_mot20.yaml --sequence MOT20-01
python main.py track --config configs/strongsort_mot20.yaml --sequence MOT20-01
python main.py track --config configs/deepsort.yaml \
    --data-root data/MOT20 --sequence MOT20-01
```

### 运行实验

实验结束后会自动在 `outputs/exp*/plots/` 下生成可视化图表。

```bash
# 实验 1: 算法横向对比 — SORT / DeepSORT / ByteTrack / StrongSORT (MOT17)
python main.py experiment --exp 1

# 实验 2: DeepSORT 参数消融 — max_age / max_cosine_distance
python main.py experiment --exp 2

# 实验 3: 检测器消融
python main.py experiment --exp 3

# 运行全部实验 (MOT17)
python main.py experiment --exp all

# 在 MOT20 上运行实验 (跨域测试)
python main.py experiment --exp 1 --data-root data/MOT20
python main.py experiment --exp all --data-root data/MOT20
```

### 对任意视频做实时跟踪

适用于非 MOTChallenge 格式的测试视频(如 `data/videos/*.mp4`)。使用 YOLOv8 检测器在线检测,配合指定的跟踪器输出带 ID 的可视化视频到 `outputs/videos/{视频名}/`。

```bash
# 单一跟踪器: 默认用 DeepSORT 处理 data/videos/ 下所有视频
python main.py video

# 指定单个视频 + 指定跟踪器
python main.py video --input data/videos/test_video_1.mp4 --tracker bytetrack
python main.py video --input data/videos/test_video_1.mp4 --tracker strongsort

# 四算法横向对比: 输出 SORT/DeepSORT/ByteTrack/StrongSORT 四个独立 mp4 + 一个 comparison.mp4
python main.py video --input data/videos --compare

# 实时预览 (按 ESC 退出)
python main.py video --input data/videos/test_video_1.mp4 --tracker deepsort --show
```

**输出结构:**

```
outputs/videos/test_video_1/
├── DeepSORT.mp4       # 单算法 / --compare 模式下各算法分别输出
├── SORT.mp4           # (仅 --compare 时)
├── ByteTrack.mp4      # (仅 --compare 时)
├── StrongSORT.mp4     # (仅 --compare 时)
├── comparison.mp4     # (仅 --compare 时) 四路并排对比
└── metrics.csv        # 每帧 track 数与瞬时 FPS, 便于后续分析
```

> 视频模式使用 YOLOv8 做在线检测(默认 `models/yolov8m_mot17.pt`);可用 `--detector yolov8s` 或 `--weights your.pt` 切换。

### 启动 GUI

```bash
python main.py gui
```

GUI 支持:

GUI 提供以下功能:
- 切换 `MOT17` / `MOT20`，或手动指定 MOT 根目录
- 选择 SORT / DeepSORT / ByteTrack / StrongSORT
- 载入普通视频文件并使用 YOLOv8 在线检测
- 播放、暂停、单步、调速和拖动进度条
- 导出带跟踪框的视频
