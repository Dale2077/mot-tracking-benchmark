# 基于 YOLOv8 与 DeepSORT 的多目标跟踪系统

基于 **MOT17** 数据集的多目标跟踪系统，实现并对比 **SORT**、**DeepSORT**、**ByteTrack** 三种跟踪算法。

## 项目特点

- **三种算法对比**: SORT (基线) / DeepSORT (主算法) / ByteTrack (ECCV 2022)
- **MOT17 数据集**: 使用 MOTChallenge MOT17 标准数据集训练与评估
- **DeepSORT + YOLOv8**: 结合 Re-ID 外观特征与卡尔曼滤波的高精度跟踪
- **ByteTrack**: 利用高/低分检测两阶段关联的高效跟踪
- **GUI 界面**: 现代主题界面，支持实时跟踪可视化
- **学术实验框架**: 算法横向对比、参数消融、检测器消融
- **数据图表可视化**: 自动生成分组柱状图、雷达图、消融折线图、热力图、误差饼图等
- **完整评估**: MOTA / MOTP / IDF1 / HOTA / MT / ML 等 MOTChallenge 标准指标

## 项目结构

```
DeepSORT-MOT-Claude/
├── README.md
├── requirements.txt
├── configs/                    # 配置文件
│   ├── sort.yaml
│   ├── deepsort.yaml
│   └── bytetrack.yaml
├── data/
│   └── MOT17/                  # MOT17 数据集
│       ├── train/              # 训练集 (含 gt 标注)
│       │   ├── MOT17-02-SDP/
│       │   │   ├── seqinfo.ini
│       │   │   ├── det/det.txt
│       │   │   ├── gt/gt.txt
│       │   │   └── img1/
│       │   └── ...
│       └── test/               # 测试集
│           ├── MOT17-14-SDP/
│           │   ├── seqinfo.ini
│           │   ├── det/det.txt
│           │   └── img1/
│           └── ...
├── src/                        # 核心源码
│   ├── detector/               # 检测模块
│   │   ├── yolov8_detector.py
│   │   └── mot_detector.py     # MOT17 公共检测加载
│   ├── tracker/                # 跟踪算法
│   │   ├── sort.py
│   │   ├── deepsort.py
│   │   └── bytetrack.py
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
    └── reid_model.pth
```

## 算法简介

### SORT (Simple Online and Realtime Tracking)

基线算法，使用卡尔曼滤波预测目标运动状态，通过 IoU 匹配实现帧间关联，采用匈牙利算法求解最优匹配。优点是速度快，缺点是在遮挡场景下容易产生 ID 切换。

### DeepSORT (Deep SORT)

在 SORT 基础上引入 Re-ID 外观特征描述子，将运动信息（马氏距离）与外观信息（余弦距离）融合进行数据关联，并采用级联匹配策略优先匹配最近可见的轨迹，显著降低了 ID 切换率。

### ByteTrack

创新性地利用低置信度检测框：第一阶段将高分检测与现有轨迹匹配，第二阶段将未匹配轨迹与低分检测进行二次关联，从而在拥挤、遮挡等困难场景中保持更稳定的跟踪。

## 实验设计

| 实验 | 内容 | 目的 |
|------|------|------|
| 实验 1 | SORT vs DeepSORT vs ByteTrack | 三种核心算法横向对比 |
| 实验 2 | DeepSORT 参数消融 (max_age / ReID) | 关键参数对性能的影响 |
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
- PyQt5 / PySide6

## 数据集准备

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
| 消融折线图 | 参数值变化对 MOTA / IDF1 的影响 | 实验 2 |
| 消融分组柱状图 | Re-ID 开关等分类变量对比 | 实验 2 |
| 检测器对比柱状图 | 不同检测器下跟踪准确率 | 实验 3 |

## 使用方法

### 运行跟踪

```bash
# 使用 main.py 统一入口
python main.py track --config configs/deepsort.yaml --sequence MOT17-02-SDP
python main.py track --config configs/sort.yaml --sequence MOT17-09-SDP
python main.py track --config configs/bytetrack.yaml --sequence MOT17-09-SDP
```

### 运行实验

实验结束后会自动在 `outputs/exp*/plots/` 下生成可视化图表。

```bash
# 实验 1: 算法横向对比
python main.py experiment --exp 1

# 实验 2: DeepSORT 参数消融
python main.py experiment --exp 2

# 实验 3: 检测器消融
python main.py experiment --exp 3

# 运行全部实验
python main.py experiment --exp all
```

### 启动 GUI

```bash
python main.py gui
```
