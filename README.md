# 基于深度学习的多目标跟踪算法与系统实现

在 MOT17 和 MOT20 数据集上实现了一套多目标跟踪系统，集成 SORT、DeepSORT、ByteTrack、StrongSORT 四种跟踪算法，并提供完整的对比评估。

## 主要特性

- **四种算法的横向对比**：SORT 作为基线，DeepSORT 为核心方法，同时包含 ByteTrack (ECCV 2022) 和 StrongSORT (TMM 2023)。
- **双数据集评测**：MOT17 用于标准评估，MOT20 检验拥挤场景下的跨域泛化能力。
- **DeepSORT + YOLOv8**：融合 Re-ID 外观特征与卡尔曼滤波，实现高精度跟踪。
- **StrongSORT**：在 DeepSORT 基础上引入 EMA 特征平滑与 NSA 自适应卡尔曼滤波，进一步提升鲁棒性。
- **ByteTrack**：通过高低分检测框的两阶段关联，在遮挡、密集等场景中保持稳定跟踪。
- **GUI 界面**：现代深色主题，支持实时跟踪可视化和视频导出。
- **学术实验框架**：内置算法对比、参数消融、检测器消融等实验脚本。
- **自动图表**：实验结束后生成分组柱状图、雷达图、消融折线图、热力图、误差饼图等。
- **完整评估**：覆盖 MOTA、MOTP、IDF1、HOTA、MT、ML 等 MOTChallenge 标准指标。

## 算法简介

**SORT**  
SORT 使用卡尔曼滤波预测目标运动状态，通过匈牙利算法和 IoU 匹配完成帧间关联，速度很快，但在遮挡发生时容易出现 ID 切换。

**DeepSORT**  
DeepSORT 在 SORT 的基础上加入了 Re-ID 外观特征描述子，将运动信息（马氏距离）和外观信息（余弦距离）融合进行数据关联，并采用级联匹配优先关联最近活跃的轨迹，显著降低了 ID 切换次数。

**ByteTrack**  
ByteTrack 不再丢弃低置信度检测框，而是分两个阶段进行关联：先用高分检测匹配现有轨迹，再将未匹配的轨迹与低分检测做二次关联。这种方法在拥挤和严重遮挡场景下能保持更连续、更稳定的跟踪。

**StrongSORT**  
StrongSORT 对 DeepSORT 做了两项重要增强：引入指数移动平均（EMA）平滑外观特征，提高特征表示的稳定性和抗噪能力；采用噪声尺度自适应（NSA）卡尔曼滤波，根据检测置信度动态调整测量噪声，让高置信度检测获得更大修正权重，在密集人群中表现更佳。

## 实验设计

| 实验 | 内容 | 目的 |
|------|------|------|
| 实验 1 | SORT vs DeepSORT vs ByteTrack vs StrongSORT | 四种核心算法的横向对比 |
| 实验 2 | DeepSORT 参数消融 (max_age / max_cosine_distance) | 关键参数对跟踪性能的影响 |
| 实验 3 | 检测器消融 (MOT17 公共检测 / YOLOv8 n/s/m) | 检测质量对跟踪结果的影响 |

### 评估指标

| 指标 | 说明 |
|------|------|
| **MOTA** | 多目标跟踪准确度，综合 FP / FN / IDSW |
| **MOTP** | 多目标跟踪精确度，衡量检测框与 GT 的重合度 |
| **IDF1** | ID F1 分数，衡量身份保持能力 |
| **HOTA** | 综合检测与关联质量的统一指标 |
| **MT** | Mostly Tracked，≥80% 生命周期被跟踪的目标比例 |
| **ML** | Mostly Lost，≤20% 生命周期被跟踪的目标比例 |
| **FP / FN** | 误检 / 漏检数量 |
| **IDSW** | ID 切换次数 |

## 环境配置

### 硬件

训练设备为 NVIDIA RTX 5090，脚本中的默认超参已针对该显卡进行优化（`batch=16`, `imgsz=1280`, AMP, RAM 缓存）。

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

### MOT17 (主数据集，用于检测器微调和跟踪评测)

从 [MOTChallenge](https://motchallenge.net/data/MOT17/) 下载 MOT17 数据集，解压至 `data/` 目录。

每个序列都包含 `seqinfo.ini`（元信息）、`det/det.txt`（公共检测）和 `img1/`（视频帧），训练集还额外提供 `gt/gt.txt` 标注。

### MOT20 (拥挤场景，用于跨域泛化评测)

MOT20 采用与 MOT17 完全一致的目录结构，项目可直接读取。由于检测器默认只在 MOT17 上微调，在 MOT20 上的测试属于跨域评测，能够观察算法在密集人群下的泛化表现。如需进一步提升精度，也可以运行 `scripts/train_yolov8_mot20.py` 在 MOT20 上单独微调检测器。

从 [MOTChallenge](https://motchallenge.net/data/MOT20/) 下载并解压至 `data/MOT20/`。

## 模型权重准备

本项目使用 YOLOv8m 作为检测器，OSNet x0.25 作为 Re-ID 外观特征提取器。检测器需要在 MOT17 上微调才能达到接近 SOTA 的精度。

### 1. YOLOv8m 检测器微调

#### MOT17

训练脚本位于 [scripts/train_yolov8_mot17.py](scripts/train_yolov8_mot17.py)，默认配置针对 NVIDIA RTX 5090 (32 GB) 调优。

```bash
# 第一步：将 MOT17 GT 转换为 Ultralytics YOLO 格式
python scripts/convert_mot17_to_yolo.py \
    --mot-root data/MOT17 \
    --out-root data/MOT17_yolo \
    --val-ratio 0.2           # 每条序列末尾 20% 帧作为验证集

# 第二步：从 COCO 预训练权重开始微调 YOLOv8m
python scripts/train_yolov8_mot17.py \
    --data data/MOT17_yolo/dataset.yaml \
    --weights models/yolov8m.pt \
    --epochs 50 \
    --batch 16 \
    --imgsz 1280 \
    --device 0
```

训练完成后，最优权重 `best.pt` 会自动复制到 `models/yolov8m_mot17.pt`，DeepSORT、ByteTrack 和 StrongSORT 的配置均已默认指向该文件。

#### MOT20

```bash
# 第一步：将 MOT20 GT 转换为 Ultralytics YOLO 格式
python scripts/convert_mot20_to_yolo.py \
    --mot-root data/MOT20 \
    --out-root data/MOT20_yolo \
    --val-ratio 0.2

# 第二步：微调 YOLOv8m (60 epochs，密集人群场景)
python scripts/train_yolov8_mot20.py \
    --data data/MOT20_yolo/dataset.yaml \
    --weights models/yolov8m.pt \
    --epochs 60 \
    --batch 16 \
    --imgsz 1280 \
    --device 0
```

训练完成后 `best.pt` 将自动复制到 `models/yolov8m_mot20.pt`。

**训练配方要点**：

| 项目 | 取值 | 说明 |
|------|------|------|
| 初始权重 | `models/yolov8m.pt` (COCO) | 迁移学习起点，person 类已有良好先验 |
| 图像尺寸 | `1280` | MOT17/20 为 1920×1080，保留小目标行人信息 |
| Batch Size | `16` | RTX 5090 32GB 可安全承载；如有余量可调至 24 |
| Epochs | `50` (MOT17) / `60` (MOT20) | MOT20 人群更密集，需要更多训练轮次 |
| 优化器 | SGD + cosine LR | `lr0=0.01`, `momentum=0.937`, `wd=5e-4` |
| Warmup | `3 epochs` | 稳定早期梯度 |
| 数据增强 | mosaic + mixup + copy-paste | 最后 10 epoch 关闭 mosaic 以对齐原分布 |
| AMP | 开启 | 混合精度，利用 5090 FP16 / TF32 Tensor Core |
| 缓存 | `ram` | MOT17/20 体量小，RAM 缓存可大幅加速迭代 |

### 2. Re-ID 权重

运行 [scripts/download_reid_weights.py](scripts/download_reid_weights.py) 可以获取 torchreid 官方 OSNet 在 MSMT17 上训练的权重：

```bash
# 默认下载 osnet_x0_25_msmt17 到 models/
python scripts/download_reid_weights.py \
    --model osnet_x0_25_msmt17 \
    --out models/osnet_x0_25_msmt17.pth

# 可选模型: osnet_x0_25_msmt17 / osnet_x0_25_market1501 /
#           osnet_x1_0_msmt17  / osnet_x1_0_market1501
```

脚本会按以下顺序尝试获取权重：  
1. 通过 `torchreid` 自带接口自动拉取；  
2. 使用 `gdown` 从 torchreid Model Zoo 的 Google Drive 直接下载；  
3. 若均失败，打印官方下载链接并提供手工放置指引。

下载完成后 `configs/deepsort.yaml` 已默认指向 `models/osnet_x0_25_msmt17.pth`。

## 数据图表可视化

实验运行完毕后，系统会在 `outputs/plots/` 下自动生成以下图表：

| 图表类型 | 说明 | 来源实验 |
|----------|------|----------|
| 分组柱状图 | MOTA / IDF1 / IDSW 等多指标并列对比 | 实验 1 |
| 雷达图 | 算法多维性能归一化蛛网图 | 实验 1 |
| FPS 横向条形图 | 跟踪速度对比 | 实验 1 / 3 |
| 逐序列柱状图 | 各序列下算法表现 | 实验 1 |
| 热力图 | Tracker × Sequence 指标矩阵 | 实验 1 |
| 误差饼图 | FP / FN / IDSW 占比分布 | 实验 1 |
| 消融折线图 | max_age / max_cosine_distance 变化对 MOTA / IDF1 的影响 | 实验 2 |
| 检测器对比柱状图 | 不同检测器下跟踪准确率 | 实验 3 |

## 使用方法

### 快速准备（首次运行）

```bash
# 1. 下载并放置 MOT17 数据集到 data/MOT17/ (见上文)
# 2. 下载官方 Re-ID 权重
python scripts/download_reid_weights.py --model osnet_x0_25_msmt17
# 3. (可选) 微调 YOLOv8m 检测器
python scripts/convert_mot17_to_yolo.py
python scripts/train_yolov8_mot17.py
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

实验结束后，可视化图表会自动保存到 `outputs/exp*/plots/`。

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

适合非 MOTChallenge 格式的测试视频（如 `data/videos/*.mp4`）。程序会使用 YOLOv8 在线检测，配合指定的跟踪器输出带 ID 的可视化视频，保存到 `outputs/videos/{视频名}/`。

```bash
# 默认用 DeepSORT 处理 data/videos/ 下所有视频
python main.py video

# 指定单个视频和跟踪器
python main.py video --input data/videos/test_video_1.mp4 --tracker bytetrack
python main.py video --input data/videos/test_video_1.mp4 --tracker strongsort

# 四算法横向对比：输出四个独立 mp4 及一个并排 comparison.mp4
python main.py video --input data/videos --compare

# 实时预览（按 ESC 退出）
python main.py video --input data/videos/test_video_1.mp4 --tracker deepsort --show
```

**输出结构：**

```
outputs/videos/test_video_1/
├── DeepSORT.mp4       # 单算法或 --compare 模式下各算法分别输出
├── SORT.mp4           # (仅 --compare 时)
├── ByteTrack.mp4      # (仅 --compare 时)
├── StrongSORT.mp4     # (仅 --compare 时)
├── comparison.mp4     # (仅 --compare 时) 四路并排对比
└── metrics.csv        # 每帧 track 数与瞬时 FPS, 便于后续分析
```

视频模式下默认使用 YOLOv8 在线检测（权重 `models/yolov8m_mot17.pt`），可通过 `--detector yolov8s` 或 `--weights your.pt` 切换。

### 启动 GUI

```bash
python main.py gui
```

GUI 支持：
- 左上角提供 MOT17 / MOT20 切换按钮，也可用“浏览 MOT 根目录…”选择任意路径。
- 四种跟踪器：SORT、DeepSORT、ByteTrack、StrongSORT。
- 视频文件模式：点击“视频文件…”选择 `data/videos/*.mp4` 等任意视频，会自动切换为 YOLOv8m 检测器进行在线跟踪。
- 播放 / 暂停 / 单步 / 调速 / 拖动进度条。
- 导出带跟踪框的视频。
