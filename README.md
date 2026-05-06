# 基于 YOLOv8 与 DeepSORT 的多目标跟踪系统

基于 **MOT17 / MOT20** 数据集的多目标跟踪系统，实现并对比 **SORT**、**DeepSORT**、**ByteTrack**、**StrongSORT** 四种跟踪算法。

## 项目特点

- **四种算法对比**: SORT (基线) / DeepSORT (主算法) / ByteTrack (ECCV 2022) / StrongSORT (TMM 2023)
- **双数据集**: MOT17 (标准评测) + MOT20 (拥挤场景, 跨域泛化)
- **DeepSORT + YOLOv8**: 结合 Re-ID 外观特征与卡尔曼滤波的高精度跟踪
- **StrongSORT**: 在 DeepSORT 基础上引入 EMA 特征平滑与 NSA 自适应卡尔曼滤波
- **ByteTrack**: 利用高/低分检测两阶段关联的高效跟踪
- **GUI 界面**: 现代深色主题界面，支持实时跟踪可视化
- **学术实验框架**: 算法横向对比、参数消融、检测器消融
- **数据图表可视化**: 自动生成分组柱状图、雷达图、消融折线图、热力图、误差饼图等
- **完整评估**: MOTA / MOTP / IDF1 / HOTA / MT / ML 等 MOTChallenge 标准指标

## 项目结构

```
DeepSORT-MOT/
├── README.md
├── requirements.txt
├── configs/                    # 配置文件
│   ├── sort.yaml               # MOT17
│   ├── deepsort.yaml           # MOT17
│   ├── bytetrack.yaml          # MOT17
│   ├── strongsort.yaml         # MOT17
│   ├── sort_mot20.yaml         # MOT20
│   ├── deepsort_mot20.yaml     # MOT20
│   ├── bytetrack_mot20.yaml    # MOT20
│   └── strongsort_mot20.yaml   # MOT20
├── data/
│   ├── MOT17/                  # MOT17 数据集
│   │   ├── train/              # 训练集 (含 gt 标注)
│   │   │   ├── MOT17-02-SDP/
│   │   │   │   ├── seqinfo.ini
│   │   │   │   ├── det/det.txt
│   │   │   │   ├── gt/gt.txt
│   │   │   │   └── img1/
│   │   │   └── ...
│   │   └── test/
│   │       └── ...
│   ├── MOT20/                  # MOT20 数据集 (拥挤场景, 跨域验证)
│   │   ├── train/              # MOT20-01 / 02 / 03 / 05
│   │   └── test/               # MOT20-04 / 06 / 07 / 08
│   └── videos/                 # 任意测试视频 (mp4/mov/avi), 用于 main.py video
├── src/                        # 核心源码
│   ├── detector/               # 检测模块
│   │   ├── yolov8_detector.py
│   │   └── mot_detector.py     # MOT17 公共检测加载
│   ├── tracker/                # 跟踪算法
│   │   ├── sort.py
│   │   ├── deepsort.py
│   │   ├── bytetrack.py
│   │   └── strongsort.py       # StrongSORT (NSA Kalman + EMA 特征)
│   ├── reid/                   # Re-ID 外观特征提取
│   │   └── feature_extractor.py
│   ├── motion/                 # 运动模型
│   │   └── kalman_filter.py
│   ├── association/            # 数据关联
│   │   ├── iou_matching.py
│   │   └── cosine_matching.py
│   └── utils/                  # 工具函数
│       ├── io.py
│       ├── visualization.py
│       ├── metrics.py
│       └── plot_results.py     # 数据图表可视化
├── experiments/                # 实验脚本
│   ├── exp1_algorithm_compare.py
│   ├── exp2_deepsort_ablation.py
│   └── exp3_detector_ablation.py
├── scripts/                    # 训练 / 权重工具脚本
│   ├── convert_mot17_to_yolo.py    # MOT17 GT → YOLO 格式
│   ├── convert_mot20_to_yolo.py    # MOT20 GT → YOLO 格式
│   ├── train_yolov8_mot17.py       # YOLOv8m MOT17 训练
│   ├── train_yolov8_mot20.py       # YOLOv8m MOT20 训练
│   └── download_reid_weights.py    # 下载官方 OSNet Re-ID 权重
├── gui/                        # GUI 可视化界面
│   └── app.py
├── outputs/                    # 输出结果
│   ├── tracks/                 # 跟踪结果 (MOTChallenge 格式)
│   ├── plots/                  # 可视化图表
│   └── videos/                 # 跟踪可视化视频
└── models/                     # 预训练模型权重
    ├── yolov8n.pt
    ├── yolov8s.pt
    ├── yolov8m.pt
    ├── yolov8m_mot17.pt        # MOT17 微调权重 (由训练脚本生成)
    ├── yolov8m_mot20.pt        # MOT20 微调权重 (由训练脚本生成)
    └── osnet_x0_25_msmt17.pth  # 官方 Re-ID 权重 (由下载脚本获取)
```

## 算法简介

### SORT (Simple Online and Realtime Tracking)

基线算法，使用卡尔曼滤波预测目标运动状态，通过 IoU 匹配实现帧间关联，采用匈牙利算法求解最优匹配。优点是速度快，缺点是在遮挡场景下容易产生 ID 切换。

### DeepSORT (Deep SORT)

在 SORT 基础上引入 Re-ID 外观特征描述子，将运动信息（马氏距离）与外观信息（余弦距离）融合进行数据关联，并采用级联匹配策略优先匹配最近可见的轨迹，显著降低了 ID 切换率。

### ByteTrack

创新性地利用低置信度检测框：第一阶段将高分检测与现有轨迹匹配，第二阶段将未匹配轨迹与低分检测进行二次关联，从而在拥挤、遮挡等困难场景中保持更稳定的跟踪。

### StrongSORT

在 DeepSORT 基础上做出两项关键改进：(1) 使用 EMA（指数移动平均）对外观特征进行平滑更新，使特征表示更稳定抗噪；(2) 采用 NSA（Noise Scale Adaptive）卡尔曼滤波，根据检测置信度自适应缩放测量噪声，高置信度检测获得更大的修正权重，在密集人群场景中表现更鲁棒。

## 实验设计

| 实验 | 内容 | 目的 |
|------|------|------|
| 实验 1 | SORT vs DeepSORT vs ByteTrack vs StrongSORT | 四种核心算法横向对比 |
| 实验 2 | DeepSORT 参数消融 (max_age / max_cosine_distance) | 关键参数对性能的影响 |
| 实验 3 | 检测器消融 (MOT17 Det / YOLOv8 n/s/m) | 检测质量对跟踪的影响 |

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

- **训练设备**: NVIDIA RTX 5090
- **训练脚本默认超参已针对该显卡调优** (`batch=16`, `imgsz=1280`, AMP, RAM cache)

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

## 模型权重准备

项目使用 **YOLOv8m** 作为检测器、**OSNet x0.25** 作为 Re-ID 外观特征提取器。检测器需要在 MOT17 上微调以达到 SOTA 附近的精度；Re-ID 无需训练，直接使用官方在 MSMT17 上预训练的权重即可。

### 1. YOLOv8m 检测器微调 (训练)

如果你暂时不想自己训练，也可以直接下载一个公开的 **YOLOv8n MOT20** 现成产物（权重 + 训练曲线 + 原始 notebook），并按本项目目录结构自动落盘：

```bash
python scripts/download_yolov8_mot20_public.py
```

下载完成后会生成：

- `models/yolov8n_mot20.pt`
- `runs/detect/yolov8n_mot20/weights/best.pt`
- `runs/detect/yolov8n_mot20/results.png`
- `runs/detect/yolov8n_mot20/source_notebook.ipynb`

随后可以直接在命令行中使用：

```bash
python main.py track \
    --config configs/deepsort_mot20.yaml \
    --detector yolov8n \
    --weights models/yolov8n_mot20.pt \
    --sequence MOT20-01
```

在 GUI 中选择 `MOT20` + `yolov8n` 时，也会自动优先使用 `models/yolov8n_mot20.pt`（若该文件存在）。

#### MOT17

训练脚本位于 [scripts/train_yolov8_mot17.py](scripts/train_yolov8_mot17.py)，默认配置面向 **NVIDIA RTX 5090 (32 GB)** 调优。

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

训练完成后 `best.pt` 会自动复制到 [models/yolov8m_mot17.pt](models/)，DeepSORT / ByteTrack / StrongSORT 配置已默认指向该权重。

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

**训练配方要点**:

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

### 2. Re-ID 权重 (无需训练, 直接下载)

使用 [scripts/download_reid_weights.py](scripts/download_reid_weights.py) 一键获取 torchreid 官方 OSNet 在 MSMT17 上训练的权重：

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
3. 若以上均失败，打印官方下载链接与手工放置指引。

下载完成后 [configs/deepsort.yaml](configs/deepsort.yaml) 已默认指向 `models/osnet_x0_25_msmt17.pth`。

## 数据图表可视化

实验运行完毕后，系统自动在 `outputs/plots/` 目录生成以下图表：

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

### 快速准备 (首次运行)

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
- **一键切换数据集**: 左上角 `MOT17` / `MOT20` 按钮,或用 `浏览 MOT 根目录...` 选任意路径
- **四种跟踪器**: SORT / DeepSORT / ByteTrack / StrongSORT
- **视频文件模式**: 点 `视频文件...` 选择 `data/videos/*.mp4` 等任意视频, 自动切换到 YOLOv8m 检测器进行在线跟踪
- 播放 / 暂停 / 单步 / 速度 / 拖动进度条
- 导出带跟踪框的视频
