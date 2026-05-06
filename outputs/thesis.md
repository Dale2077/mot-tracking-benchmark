# 基于深度学习的多目标跟踪算法与系统实现

## 摘　　要

当前，随着深度学习技术的快速发展，视频感知能力得到显著提升，多目标跟踪（Multi-Object Tracking, MOT）已成为计算机视觉领域的重要研究方向，在智能交通、视频安防、自动驾驶及行为分析等场景中具有广泛的应用价值。然而，复杂场景中的频繁遮挡、人群密集、相机运动及目标外观相似等问题，仍对跟踪算法的性能构成挑战。

针对上述问题，本文基于检测-跟踪（Tracking-by-Detection, TBD）范式，对以 DeepSORT 为代表的多目标跟踪算法进行了系统性研究。首先，梳理了多目标跟踪技术的发展脉络，从运动建模、外观度量与数据关联三个维度对 SORT、DeepSORT 及 ByteTrack 三种代表性算法进行了系统比较。其次，构建了模块化的 MOT 实验系统，以 YOLOv8 为前端检测器，结合 OSNet 行人重识别模型，并集成基于 PyQt 的交互式界面。基于 MOT17 基准数据集，设计并完成了三组实验：三种算法的横向性能对比、DeepSORT 关键参数的消融分析，以及不同检测器对跟踪性能的影响评估。

实验结果表明，在统一检测条件下，SORT、DeepSORT 与 ByteTrack 的 MOTA 分别为 58.0、62.2 和 65.3，IDSW 分别为 1769、527 和 706。消融实验显示，max age 与最大余弦距离两个参数对性能的影响呈非线性特征，分别在 30 和 0.2 附近取得最优结果。将检测器由 YOLOv8 Nano 变更为训练微调后的 YOLOv8 Medium 时，MOTA 从 41.0 提升至 72.9，验证了前端检测质量对跟踪精度的重要影响。此外，本文从算法结构、检测前端与关联策略三个维度分析了 DeepSORT 的性能边界，并对基于 Transformer 的端到端跟踪、抗遮挡关联机制及轻量级视觉基础模型等方向进行了展望。 


**关键词**：多目标跟踪；DeepSORT 算法；目标检测；数据关联；行人重识别

## Abstract

Driven by advancements in deep learning, Multi-Object Tracking (MOT) has become essential in computer vision for applications like intelligent transportation and autonomous driving. However, complex scenes involving frequent occlusion, dense crowds, camera motion, and similar target appearances still challenge tracking algorithms.  

Addressing these challenges, this paper systematically studies Tracking-by-Detection (TBD) algorithms, focusing on DeepSORT. We first compare SORT, DeepSORT, and ByteTrack across motion modeling, appearance metrics, and data association. Next, we build a modular MOT system integrating a YOLOv8 detector, an OSNet person re-identification (ReID) model, and a PyQt interface. Using the MOT17 dataset, we conduct three experiments: algorithm performance comparison, DeepSORT parameter ablation, and detector impact evaluation.

Results show that under unified detection, SORT, DeepSORT, and ByteTrack achieve MOTA scores of 58.0, 62.2, and 65.3, with IDSWs of 1769, 527, and 706, respectively. Ablation studies indicate that DeepSORT's max age and maximum cosine distance affect performance nonlinearly, peaking near 30 and 0.2. Furthermore, upgrading from YOLOv8 Nano to a fine-tuned YOLOv8 Medium boosts MOTA from 41.0 to 72.9, highlighting the critical role of front-end detection quality. Finally, we analyze DeepSORT's performance boundaries and outline future trends, including Transformer-based tracking, anti-occlusion mechanisms, and lightweight visual foundation models.


**Key words**：Multi-Object Tracking; DeepSORT Algorithm; Object Detection; Data Association; Person Re-identification

## 目　　录

- 1 绪论 ...... 1

  - 1.1 研究背景与意义 ...... 1

  - 1.2 国内外研究现状 ...... 2

    - 1.2.1 经典多目标跟踪方法 ...... 2

    - 1.2.2 基于深度学习的多目标跟踪方法 ...... 2

    - 1.2.3 数据集与评价指标 ...... 3

    - 1.2.4 工业落地中的多目标跟踪 ...... 4

  - 1.3 论文研究内容 ...... 4

  - 1.4 论文组织结构 ...... 4

- 2 相关理论基础 ...... 6

  - 2.1 多目标跟踪问题建模 ...... 6

    - 2.1.1 定义 ...... 6

    - 2.1.2 主流范式 ...... 6

    - 2.1.3 在线与离线跟踪 ...... 7

    - 2.1.4 跟踪范式中的轨迹 ...... 7

  - 2.2 目标检测 ...... 8

    - 2.2.1 发展历程 ...... 8

    - 2.2.2 检测架构 ...... 9

    - 2.2.3 训练微调 ...... 9

  - 2.3 卡尔曼滤波 ...... 12

    - 2.3.1 状态空间模型 ...... 12

    - 2.3.2 预测与更新 ...... 12

    - 2.3.3 局限性 ...... 13

    - 2.3.4 噪声协方差矩阵 ...... 13

  - 2.4 匈牙利算法 ...... 14

  - 2.5 行人重识别 ...... 14

    - 2.5.1 核心任务 ...... 14

    - 2.5.2 架构分析 ...... 15

    - 2.5.3 深度外观特征关联 ...... 15

  - 2.6 评价指标 ...... 16

- 3 基于全尺度外观特征与时序融合的算法改进 ...... 18

  - 3.1 基本目标跟踪算法 ...... 18

    - 3.1.1 SORT 算法 ...... 18

    - 3.1.2 DeepSORT 算法 ...... 19

    - 3.1.3 ByteTrack 算法 ...... 20

  - 3.2 全尺度外观特征提取 ...... 21

    - 3.2.1 OSNet 骨干网络 ...... 21

    - 3.2.2 输入预处理 ...... 22

  - 3.3 外观特征的时序融合 ...... 22

  - 3.4 关联代价与匹配流程优化 ...... 23

  - 3.5 工程实现的可复现性与鲁棒性 ...... 24

    - 3.5.1 Re-ID 特征磁盘缓存机制 ...... 24

    - 3.5.2 接口统一与轨迹生命周期管理 ...... 24

    - 3.5.3 数值边界与异常保护 ...... 25

- 4 系统设计与实现 ...... 26

  - 4.1 系统总体架构 ...... 26

  - 4.2 检测模块实现 ...... 26

  - 4.3 重识别模块实现 ...... 26

  - 4.4 运动模型与关联策略实现 ...... 26

  - 4.5 跟踪模块实现 ...... 28

- 5 实验与结果分析 ...... 29

  - 5.1 实验一：算法横向对比 ...... 29

  - 5.2 实验二：DeepSORT 参数消融 ...... 33

  - 5.3 实验三：检测器对比 ...... 34

  - 5.4 综合分析 ...... 36

- 6 工作总结与展望 ...... 37

  - 6.1 工作总结 ...... 37

  - 6.2 不足之处 ...... 37

  - 6.3 未来展望 ...... 37

- 参考文献 ...... 39

- 附录 ...... 45

- 致谢 ...... 46


## 1 绪论

### 1.1 研究背景与意义

智能交通、城市安防、车载感知等领域的快速发展，高度依赖于对视频信息的实时理解。在任务层面，通常需要首先在图像中定位目标，随后在时间维度上为每个目标分配并维持稳定的身份标识，从而为行为识别、轨迹分析或事件检测提供可靠基础。这正是多目标跟踪（Multi-Object Tracking, MOT）问题的核心所在[1, 2]。

相较于单目标跟踪（SOT）主要关注模板匹配与单个目标的精确定位，MOT 任务更为复杂，不仅需要处理多目标共存的场景，还需解决目标间频繁遮挡与外观相似性所带来的数据关联难题。MOT 场景面临的挑战可归纳为以下几方面。在目标层面，行人之间的相互遮挡以及场景障碍物造成的局部遮挡是最常见的干扰因素。在场景密度层面，如 MOT20 等拥挤场景基准中，单帧目标数量可达数十甚至上百，边界框间重叠率显著升高。在外观层面，监控视频中行人服装色调相近、体型差异微弱，仅凭图像特征难以有效区分。在采集端，手持拍摄、车载摄像头及 PTZ 变焦镜头引入的相机运动，使匀速直线运动等常规先验假设产生偏差。在工程层面，前端检测器的漏检与误检会沿时间序列逐级传播放大，而自动驾驶或实时监控等应用场景对系统延迟高度敏感，要求算法在保持精度的同时满足实时性约束。

回顾多目标跟踪技术的发展，早期方法主要依赖运动模型与卡尔曼滤波[3, 4]，近年来以检测跟踪（Tracking-by-Detection, TBD）[5, 6]范式为代表的深度学习方法逐渐成为主流。在这一技术路线上，SORT[7]与 DeepSORT[8]因结构简洁、接口规范且工程稳定性高，至今仍是许多工业系统的常用方案。2022 年，Zhang 等人提出的 ByteTrack[9]从新的角度切入，将前端检测器输出的低置信度候选框纳入二次关联匹配，在无需引入额外 Re-ID 网络的前提下显著提升了 MOTA 等核心指标。

在工业实践中，DeepSORT 因参数易调、可控性强，在中小规模数据集及机房巡检、零售客流、园区安防等特定行业场景中仍保持着一定的基准地位。基于上述考量，对 DeepSORT 进行系统性的算法分析与工程验证具有现实意义，既有助于深化对 MOT 核心机理的理解，也能为实际工程项目的部署提供客观可靠的参考。

### 1.2 国内外研究现状

#### 1.2.1 经典多目标跟踪方法

早期的多目标跟踪方法主要源于雷达信号处理与电子监视领域。1979 年，Reid 提出的多假设跟踪算法（Multiple Hypothesis Tracker, MHT）[3]通过遍历所有可能的目标-量测配对构建假设树，再借助贝叶斯滤波进行剪枝。Bar-Shalom 等提出的联合概率数据关联（Joint Probabilistic Data Association, JPDA）[10]则对所有可行配对进行加权平均，避免了硬性决策导致的早期误差累积。上述方法具有较高的统计严谨性，但计算复杂度随目标数量呈指数级增长，难以满足包含数十个目标的实际视频场景的实时性要求。

进入视觉跟踪领域后，研究者倾向于采用计算效率更高的组合方案：利用卡尔曼滤波[11]进行短时运动状态预测，采用匈牙利算法[12]实现检测与轨迹的最优匹配，整体流程精简为预测、匹配、更新的三步循环。2016 年 Bewley 等提出的 SORT[7]是该框架的典型代表，仅依赖 IoU 与卡尔曼滤波即在 MOT15 数据集上实现了 33.4 的 MOTA 与 260 FPS 的推理速度，确立了检测-跟踪两阶段范式在工程应用中的基础地位。

#### 1.2.2 基于深度学习的多目标跟踪方法

SORT 的局限在于仅利用几何位置信息，缺乏对目标外观的表征能力，在目标交叉或短暂遮挡时基于 IoU 的关联容易失效。为此，Wojke 等于 2017 年提出 DeepSORT[8]，引入卷积神经网络对检测区域提取外观特征描述子，并设计了级联匹配策略，优先对近期活跃轨迹进行外观与运动的联合匹配。该改进使 MOT16 数据集上的身份切换次数减少约 50%，奠定了 DeepSORT 在工业界广泛应用的基础。

此后，研究者尝试将检测与外观特征提取整合于统一网络中进行联合训练，形成一阶段 MOT 算法。JDE[13]与 FairMOT[14]是该路线的代表，通过骨干网络同时输出检测框与 Re-ID 特征向量；POI[15]采用高质量候选区域搭配轻量级关联策略；OSNet[16]通过多尺度特征融合实现了鲁棒的特征提取，成为后续多项 MOT 研究的标准骨干网络。2023 年，Du 等提出 StrongSORT[17]，在 DeepSORT 基础上系统引入指数移动平均（EMA）特征平滑、AFLink 全局轨迹关联及 GSI 插值等优化策略，将 MOTA 提升至 79.6，表明基于 DeepSORT 架构的演进仍具备可观的优化空间。

与融合 Re-ID 特征的路线相对应，另一技术分支探索了无 Re-ID 辅助的跟踪方法。Zhang 等于 2022 年提出的 ByteTrack[9]指出，传统算法直接丢弃低分检测框的做法容易导致严重遮挡目标被误删，进而采用两阶段关联机制——先关联高分检测框，再关联低分检测框——仅依赖运动信息即可维持身份一致性，在 MOT17 上达到 80.3 的 MOTA。OC-SORT[18]引入观测中心校正机制，BoT-SORT[19]增设相机运动补偿模块，均为该路线的有效延伸。

近年来，基于 Transformer 的端到端跟踪方法开始受到关注。Sun 等的 TransTrack[20]与 Meinhardt 等的 TrackFormer[21]将检测与关联统一于类 DETR[22]的解码器架构中；Brasó 与 Leal-Taixé 提出的 MPNTrack[23]则将跟踪建模为图神经网络上的边分类问题。此类方法在架构上更具统一性，但迁移至新数据集时通常需要较高的重训练成本，在实时工业部署中的应用仍较为有限。

#### 1.2.3 数据集与评价指标

在数据层面，行人多目标跟踪广泛采用 MOTChallenge 系列基准数据集，包括 MOT15、MOT16、MOT17[24]及 MOT20[25]。其中 MOT17 提供 7 段训练与 7 段测试视频，并附带 DPM、Faster R-CNN 与 SDP 三种公共检测器输出，为算法的公平比较提供了标准化条件；MOT20[25]聚焦于地铁站、广场等高密度场景，单帧目标数可达数百，对算法在极端拥挤条件下的鲁棒性提出了严格要求。此外，KITTI Tracking[26]关注自动驾驶视角下的车辆与行人跟踪，DanceTrack[27]侧重于高度相似外观与复杂非线性运动，SportsMOT[28]涵盖足球、篮球等高速多目标运动场景。上述数据集从人群密度、外观区分度和运动复杂度三个维度，为跟踪算法提供了多角度的验证平台。

在评价指标方面，多目标跟踪领域已形成较为标准化的度量体系。CLEAR MOT[29]由 MOTA、MOTP 及 IDSW 等指标构成，侧重评估漏检、误检与轨迹连续性。IDF1[30]关注全局身份匹配的准确性，更能反映算法长时维持身份一致性的能力。近年来，HOTA[31]得到越来越广泛的使用，该指标将检测得分与关联得分解耦后以几何平均组合，提供了更为均衡且可解释的性能评价。值得注意的是，MOTA 对漏检与误检赋予相同的惩罚权重，当检测器召回率偏低时，大量漏检项将严重拖累 MOTA 得分，可能掩盖数据关联阶段的实际表现。因此，近年来的研究普遍倾向于同时报告多项指标进行综合评价。

#### 1.2.4 工业落地中的多目标跟踪

尽管学术评价指标持续提升，多目标跟踪算法的最终价值仍体现在实际工业场景中的稳定性与适用性。智能零售利用 MOT 进行客流统计与热力图分析，智慧交通结合车辆识别实现违章检测与拥堵预测，体育转播依赖运动员跟踪进行数据回放，巡检、安防及智能制造等领域则普遍采用 PTZ 摄像头配合跟踪算法。在上述场景中，DeepSORT 仍是部署较为广泛的算法之一，主要因其结构清晰、参数可调性强，便于工程调试。然而，工业现场对模型体积、内存占用和单帧延迟有严格要求，学术指标的提升往往难以直接转化为实际业务收益。因此，本研究聚焦于系统化复现与实验，同时探讨学术评价与实际应用之间的差距。

### 1.3 论文研究内容

基于上述背景，本文的研究内容主要包括以下几个方面。理论层面，将 SORT、DeepSORT 与 ByteTrack 三种代表性 TBD 算法置于统一框架下，分别从运动建模、关联代价与关联策略三个角度进行系统梳理。系统层面，基于 Python、PyTorch 与 OpenCV 实现了集检测、Re-ID、运动模型、匈牙利匹配、三种跟踪器及交互式界面于一体的 MOT 实验系统。检测器训练层面，以预训练权重为起点，对 YOLOv8m 在 MOT17 数据集上进行微调，并将标注格式转换、训练及评估功能集成于系统中。实验层面，共设计三组实验：第一组为三种跟踪算法的横向性能对比，第二组为 DeepSORT 关键参数的消融实验，第三组通过更换不同规模的检测器分析跟踪指标的变化。

### 1.4 论文组织结构

全文共分六章。第一章为绪论，介绍研究背景、综述相关工作并明确研究范围。第二章阐述理论基础，涵盖问题形式化、目标检测、卡尔曼滤波、匈牙利算法、Re-ID 及评价指标。第三章对 SORT、DeepSORT 与 ByteTrack 进行并行分析，并基于全尺寸外观特征与时序融合对算法进行改进。第四章描述系统整体架构、各模块设计及工程实现。第五章展示三组实验的结果与分析。第六章总结全文并展望未来研究方向。

## 2 相关理论基础

### 2.1 多目标跟踪问题建模

#### 2.1.1 定义

设一段视频共包含 $T$ 帧，第 $t$ 帧中出现 $N_t$ 个目标，每个目标由其边界框 $\mathbf{b}_i^t = (x, y, w, h)$ 表示，并对应唯一的真实身份标签 $\text{id}_i$。多目标跟踪（MOT）的核心任务可形式化描述如下：给定按时序排列的检测结果集合 $\mathcal{D} = \{D_1, D_2, \ldots, D_T\}$，估计一组时间上连贯的轨迹集合 $\mathcal{T} = \{\tau_1, \tau_2, \ldots, \tau_K\}$，其中第 $k$ 条轨迹 $\tau_k = \{(\mathbf{b}_k^{t_1}, t_1), (\mathbf{b}_k^{t_2}, t_2), \ldots\}$ 表示该目标在各时刻的位置序列。

一个理想的轨迹估计结果通常需要同时满足以下三项基本准则：第一，场景中每个有效目标均应被检出并分配至一条唯一的轨迹，即完整性；第二，属于同一物理目标的观测应在整个时间跨度内保持一致的身份标签，不发生断裂或混淆，即一致性；第三，预测边界框与真实目标位置之间应保持较高的空间重叠率，即交并比。然而，上述三项准则之间往往存在内在冲突。例如，收紧关联匹配的距离阈值有助于减少身份切换（ID Switch），但可能导致目标召回率下降；反之，放宽阈值虽可提高召回率，却容易引发身份混淆。因此，现有的 MOT 算法在实践中通常致力于在上述多目标约束下寻求合理的帕累托最优平衡（Pareto Optimality）。

#### 2.1.2 主流范式

设以检测与跟踪模块之间的耦合程度作为分类依据，当前 MOT 方法主要可分为两大范式。

第一类为基于检测的跟踪范式（Tracking-by-Detection, TBD）：检测模块在每一帧上独立生成目标边界框，跟踪模块则在此基础上对逐帧检测结果进行跨时间关联与身份分配。SORT、DeepSORT、ByteTrack 及其改进版本 StrongSORT 等方法均属于该范式。TBD 范式的主要优势在于模块划分清晰，检测器与跟踪策略可独立替换和升级，具有良好的工程灵活性；其不足之处在于，检测阶段产生的误检与漏检将直接传递至关联阶段，跟踪模块缺乏对上游误差的纠正能力。

第二类为联合检测与跟踪范式（Joint Detection and Tracking, JDT），代表性工作包括 CenterTrack[32]、JDE 及基于 Transformer 的 TransTrack、TrackFormer 等。该范式将目标检测与身份关联统一建模于同一网络中，通过端到端训练（End-to-End Training）联合优化两项任务。从架构角度而言，JDT 具有更高的模型紧凑性和更低的推理延迟潜力，但其通常需要较大的计算开销和大规模标注数据支撑，且在迁移至新场景时容易受到域偏移（Domain Shift）的影响，往往需要重新训练或大幅微调，这在资源受限的部署环境中构成较高的应用门槛。

综合考虑实际工程中的资源约束与方法的可调适性，本研究选择在 TBD 范式下展开工作，并以 DeepSORT 架构为基础进行改进。该选择主要基于以下考量：TBD 范式在标注数据有限、面向特定行业应用以及需要快速迭代验证的场景中，具有更强的实用性和部署便利性。

#### 2.1.3 在线与离线跟踪

从推理时的时域约束角度，MOT 方法还可依据是否允许利用未来帧信息进一步划分为在线跟踪与离线跟踪两类。在线跟踪严格限定仅使用当前及历史帧的观测信息进行推理，适用于实时监控、自动驾驶等对延迟敏感的应用场景。离线跟踪则允许访问整段视频序列，在此基础上执行全局优化，通常借助网络流、图割等优化算法对轨迹中的身份切换进行修复，并补全因遮挡等原因造成的观测缺失。离线方法凭借其信息完备性往往能取得更高的跟踪精度，但仅适用于视频回溯分析等非实时场景。前文提及的 SORT、DeepSORT 及 ByteTrack 等方法均属于在线跟踪；而 MPNTrack、Lif-T[23]等基于时空图优化的方法则属于离线跟踪。本研究在所有实验中严格遵循在线推理设定，因此文中报告的所有指标均具备实时部署的参考价值。

#### 2.1.4 跟踪范式中的轨迹

在 TBD 框架中，轨迹作为核心数据结构，其内涵远不止于简单的时空坐标序列。完整描述一个被跟踪目标的状态，至少需要封装以下信息：卡尔曼滤波的状态向量与协方差矩阵、按时间累积的 Re-ID 外观特征队列、生命周期标志位以及连续未匹配帧计数。该复合数据结构既作为关联匹配阶段的标准输入，也在每一步的预测更新与数据关联完成后承载更新后的目标状态，系统的跟踪策略即围绕其状态转移展开。在本研究的工程实现中，核心调度模块所定义的 Track 类封装了上述复合状态，其内置的各项更新方法与前述各状态分量保持一一对应的映射关系。

### 2.2 目标检测

#### 2.2.1 发展历程

在 TBD 框架中，目标检测作为前端模块，直接决定了跟踪系统所能获取的观测质量。自 R-CNN[33]于 2014 年将卷积神经网络 CNN 引入目标检测领域以来，主流检测方法逐步分化为两大类别。

第一类为两阶段（Two-Stage）检测器，以 Fast R-CNN[34]、Faster R-CNN[35]及 Mask R-CNN[36]为代表。该类方法首先生成区域候选，再对候选区域进行分类与边界框回归，通常具有较高的检测精度，但推理速度相对较慢。第二类为单阶段（One-Stage）检测器，以 YOLO[37]系列、SSD[38]和 RetinaNet[39]为代表。该类方法省去候选区域生成步骤，直接在特征图上同时预测目标类别与位置，具有更高的推理效率，适用于对实时性要求较高的场景。

YOLO（You Only Look Once）系列的首篇工作由 Redmon 等人于 2016 年提出，其核心思想是将输入图像划分为网格，由网络直接回归每个网格单元对应的边界框及类别概率，从而避免了独立的区域生成阶段。此后该系列不断演进：YOLOv2[40]引入了锚框（Anchor）机制和多尺度训练策略；YOLOv3[41]采用更深的 Darknet-53 骨干网络，并结合特征金字塔网络（FPN）实现多尺度检测；YOLOv4[42]则综合引入了 CSPDarknet 骨干、PANet 特征融合结构、Mish 激活函数及多种数据增强技术，进一步提升了速度与精度之间的平衡。总体而言，YOLO 系列的迭代始终围绕推理效率与检测性能的权衡展开。

其中，YOLOv8 属于单阶段无锚框（Anchor-Free）检测器，这一特性使其尤为适合 MOT 任务：其一，无锚框设计减少了对行人特定长宽比的先验假设；其二，单阶段架构保证了较高的推理帧率；其三，Ultralytics 团队提供了成熟的训练框架，便于在小规模数据集上进行快速微调。基于上述考量，本文选择 YOLOv8 作为检测模块的基础架构。

#### 2.2.2 检测架构

YOLOv8 由 Ultralytics 团队于 2023 年发布[43]，相较于前代架构，其主要改进体现在以下几个方面：检测头采用 Anchor-Free 设计，显著减少了超参数数量；以 C2f 模块替代原有的 C3 模块，在保持轻量化的同时借鉴 ResNet[44]的残差连接思想，改善了梯度传播；分类与回归分支进行解耦，对小目标定位尤为有利；标签分配策略采用 TaskAlignedAssigner，同时考虑分类得分与定位质量；边框回归引入 DFL（Distribution Focal Loss），将边界坐标建模为离散分布预测，缓解了回归偏置问题。上述改进单项提升幅度有限，但综合叠加后在公开基准上表现出稳定的性能增益。YOLOv8 提供 n、s、m、l、x 五种规模变体，分别在精度与推理速度之间取得不同的平衡点。本研究选用中等规模的 YOLOv8m 在 MOT17 数据集上进行微调。

#### 2.2.3 训练微调

微调流程包含两个阶段：首先将 MOT17 数据集的真实标注（Ground Truth, GT）从 MOTChallenge 格式转换为 Ultralytics 所支持的 YOLO 文本格式；随后以预训练权重作为初始化参数，采用随机梯度下降（SGD）优化器结合余弦退火（Cosine Annealing）学习率策略进行多轮训练。

经过 50 个 epoch 的训练，YOLOv8m 在 MOT17 验证集上取得 AP50 约 0.92、AP50-95 约 0.68、召回率（Recall）约 0.89 的检测性能，能够为下游多目标跟踪任务提供高质量的检测输入。

在上述训练流程中，以下几项关键策略值得总结。第一，数据增广的动态调整。训练最后 10 个 epoch 关闭 Mosaic 与 Mixup 增广，引导网络在收敛阶段学习更接近真实数据分布的特征，减少强增广带来的视觉偏置。第二，输入分辨率对小目标检测的影响。MOT17 原始视频分辨率为 1920×1080，远端场景中频繁出现高度低于 30 像素的行人目标。若采用默认的 640×640 输入尺寸，小目标在深层特征图上极易丢失。本研究将输入分辨率提升至 1280×1280，显著改善了小目标召回率。第三，早停机制与训练轮次的平衡。初步实验中将总 epoch 设为 80、patience 设为 30，结果显示最优权重出现在第 29 轮。据此将总 epoch 进行缩减，在保持相同 patience 的前提下，既维持了模型精度，又降低了计算开销。第四，自动混合精度（AMP）的稳定性。在 RTX 5090、CUDA 12.1 及 PyTorch 2.2 的软硬件环境下，全程开启混合精度训练未出现数值溢出或显存溢出现象，有效利用了半精度张量核心加速训练。

为直观评估微调过程的收敛特性，本文对输出的训练日志进行了可视化分析。

![image-11](thesis_assets/image11.png)

*图21　训练损失与精度曲线*

如图 2-1 所示，在 50 个 epoch 的训练过程中，边界框损失（box loss）、分类损失（cls loss）及分布焦点损失（dfl loss）均呈稳定下降趋势。虽然训练损失持续下降，但验证集损失在后期出现上升，表明模型在 30 epoch 后出现了轻微的过拟合，这与早停机制（Early Stopping）的设定相吻合。mAP@0.5 曲线在第 10 轮左右快速攀升至 0.85 以上，第 30 轮后进入平台期，最终保持在 0.90 至 0.94 之间，与第 2.2.3 节设定的预期检测指标一致。

![image-12](thesis_assets/image12.png)

*图22　PR曲线*

图 2-2 展示了最优阈值下的精确率-召回率（Precision-Recall, PR）曲线。当召回率达到 0.9 时，精确率仍保持在 0.85 以上，表明微调后的模型在维持高召回率的同时具备较强的判别能力。高召回率特性有助于减少行人漏检，从而降低下游跟踪任务中轨迹中断的风险。

![image-13](thesis_assets/image13.png)

*图23　F1 曲线*

由图 2-3 的 F1 分数曲线可知，其峰值出现在置信度约 0.448 处，对应 F1 分数约为 0.89，表明该阈值附近可取得精确率与召回率的最优平衡。在后续实验中，DeepSORT 的检测置信度阈值设为 0.5（略高于 F1 峰值阈值），以为 Re-ID 模块提供更高质量的裁剪图像；ByteTrack 则将低分检测阈值下探至 0.05 以挽回部分被遮挡目标。两种算法的阈值设计逻辑均可由该曲线形态得到合理解释。

### 2.3 卡尔曼滤波

卡尔曼滤波[11]本质上是一种递推形式的贝叶斯估计方法。在 SORT 与 DeepSORT 中，其核心作用是在图像二维像素平面上，基于最小方差准则对目标的位置与速度进行状态估计，从而预测目标在下一帧中的先验位置，为数据关联步骤提供几何空间上的参考基准。

#### 2.3.1 状态空间模型

DeepSORT 将目标运动状态建模为 8 维向量 $\mathbf{x} = (u, v, a, h, \dot{u}, \dot{v}, \dot{a}, \dot{h})^\top$，其中前四个分量分别表示边界框中心的像素坐标 $(u, v)$、长宽比 $a$ 及高度 $h$，后四个分量为对应的一阶时间导数。在匀速运动假设下，离散状态转移方程与观测方程为：

$$\mathbf{x}_k = \mathbf{F}\mathbf{x}_{k-1} + \mathbf{w}_k, \quad \mathbf{z}_k = \mathbf{H}\mathbf{x}_k + \mathbf{v}_k \tag{2-1}$$

其中 $\mathbf{F}$ 为匀速运动模型对应的状态转移矩阵，$\mathbf{H}$ 为提取观测量 $\mathbf{z} = (u, v, a, h)^\top$ 的观测矩阵，$\mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{Q})$ 与 $\mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R})$ 分别为过程噪声与观测噪声。

#### 2.3.2 预测与更新

预测阶段：

$$\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}\hat{\mathbf{x}}_{k-1|k-1}, \quad \mathbf{P}_{k|k-1} = \mathbf{F}\mathbf{P}_{k-1|k-1}\mathbf{F}^\top + \mathbf{Q} \tag{2-2}$$

更新阶段：

$$\mathbf{K}_k = \mathbf{P}_{k|k-1}\mathbf{H}^\top(\mathbf{H}\mathbf{P}_{k|k-1}\mathbf{H}^\top + \mathbf{R})^{-1} \tag{2-3}$$

$$\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k(\mathbf{z}_k - \mathbf{H}\hat{\mathbf{x}}_{k|k-1}) \tag{2-4}$$

$$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k\mathbf{H})\mathbf{P}_{k|k-1} \tag{2-5}$$

在数据关联阶段，DeepSORT 采用预测观测值 $\mathbf{H}\hat{\mathbf{x}}_{k|k-1}$ 与实际检测值 $\mathbf{z}_j$ 之间的马氏距离（Mahalanobis Distance）作为运动门控指标：

$$d^{(1)}(i, j) = (\mathbf{z}_j - \mathbf{H}\hat{\mathbf{x}}_i)^\top \mathbf{S}_i^{-1} (\mathbf{z}_j - \mathbf{H}\hat{\mathbf{x}}_i) \tag{2-6}$$

其中 $\mathbf{S}_i = \mathbf{H}\mathbf{P}_{i|k-1}\mathbf{H}^\top + \mathbf{R}$ 为投影协方差矩阵。当 $d^{(1)}(i,j)$ 超过置信水平 95% 对应的卡方分布临界值（4 个自由度下约为 9.4877）时，判定该轨迹与检测框的空间匹配无效。

#### 2.3.3 局限性

传统卡尔曼滤波的理论推导建立在三项基本假设之上：系统状态转移为线性、过程与观测噪声服从高斯分布、系统状态完全可观测。在实际的多目标行人跟踪场景中，上述假设均面临不同程度的挑战。行人的变向、急加速或骤停使运动轨迹呈现非线性特征；严重遮挡下观测残差的分布偏离高斯假设；局部遮挡还可能引入系统性的观测偏差，削弱完全可观测性条件。尽管扩展卡尔曼滤波（EKF）、无迹卡尔曼滤波（UKF）及粒子滤波等方法可在一定程度上应对上述问题，本研究仍采用基础的匀速卡尔曼滤波模型。主要原因在于：MOT17 基准数据集中行人运动整体较为平缓且具有较好的连续性，匀速假设引入的线性化近似误差在可接受范围内，同时避免了复杂滤波器带来的额外计算开销与工程复杂度。

#### 2.3.4 噪声协方差矩阵

在 DeepSORT 的卡尔曼滤波实现中，位置噪声标准差设定为目标边界框高度的二十分之一，速度噪声标准差设定为观测高度的一百六十分之一。这一参数设定具有明确的几何自适应含义：噪声尺度随目标在图像平面上的视觉大小动态缩放，使系统能够合理容忍远端小目标的相对位置漂移，同时对近端大目标施加更严格的位置约束。该自适应缩放机制有效降低了滤波器对场景景深变化的敏感性，是 DeepSORT 在不同分辨率视频中维持鲁棒跟踪性能的关键实现细节。

### 2.4 匈牙利算法

在 TBD 范式中，将轨迹与检测之间的多对多关联问题转化为二分图上的最小权匹配问题，是实现高效数据关联的关键步骤。该问题的数学形式化描述为：

$$\min_{\sigma} \sum_{i} c_{i,\sigma(i)} \tag{2-7}$$

其中 $c_{i,j}$ 表示第 $i$ 条轨迹与第 $j$ 个当前帧检测框之间的匹配代价。Kuhn 于 1955 年提出的匈牙利算法（Hungarian Algorithm）[12]为该指派问题提供了时间复杂度为 $O(n^3)$ 的多项式级全局最优解。在工程实现中，通常采用 SciPy 库的 linear sum assignment 函数求解；在对计算效率要求更高的实时系统中，亦可采用 Jonker-Volgenant 算法[45]。

需要指出的是，标准匈牙利算法要求代价矩阵为方阵，而实际跟踪场景中活动轨迹数与当前帧检测数往往不相等。通常的处理方式是向代价矩阵中填充大常数将其扩展为方阵，求解完成后再通过预设的代价阈值剔除无效匹配对。本研究采用 linear sum assignment 作为默认的二分匹配求解器，并将超出阈值的代价元素截断，以实现无效匹配的过滤。相较于贪心算法或局部搜索等启发式策略，匈牙利算法与 LAPJV 算法能够保证匹配结果的全局最优性，这对于维持目标身份的长期一致性至关重要。

### 2.5 行人重识别

#### 2.5.1 核心任务

行人重识别（Person Re-identification, Re-ID）[46]旨在非重叠摄像机视角或长时间间隔下，准确检索并匹配同一物理身份的行人目标。从机器学习角度，该任务可建模为度量学习（Metric Learning）问题，即训练特征嵌入函数 $\phi: \mathcal{I} \to \mathbb{R}^d$，使同一身份图像在嵌入空间中的距离尽可能小，不同身份图像的距离尽可能大。在 DeepSORT 中，Re-ID 模型在每帧处理中被频繁调用：系统根据检测器输出的边界框裁剪图像区域，送入 Re-ID 编码器提取高维外观特征向量（如 128 维或 512 维），再计算当前特征与各历史轨迹特征库之间的余弦距离，以此作为身份关联的核心度量。

#### 2.5.2 架构分析

本研究采用 Zhou 等人于 2019 年提出的 OSNet（Omni-Scale Network）[16]作为 Re-ID 网络。OSNet 的核心设计在于全尺度特征融合机制，并通过深度可分离卷积（Depthwise Separable Convolution）控制参数规模，从而在紧凑的网络结构下兼顾行人局部细节（如服饰纹理）与全局轮廓（如身高比例、肢体姿态）的特征提取能力。具体而言，本系统采用 osnet 模型，接受 $256 \times 128$ 分辨率的输入图像，输出 512 维外观特征向量。

#### 2.5.3 深度外观特征关联

DeepSORT 为每条轨迹维护一个外观特征库 $\mathcal{R}_i = \{\mathbf{r}_i^{(k)}\}_{k=1}^{L_i}$，采用最近邻余弦距离计算轨迹与检测之间的关联代价：

$$d^{(2)}(i, j) = \min_{\mathbf{r}_i^{(k)} \in \mathcal{R}_i} \left(1 - \frac{\mathbf{r}_i^{(k)\top} \mathbf{f}_j}{\|\mathbf{r}_i^{(k)}\| \cdot \|\mathbf{f}_j\|}\right) \tag{2-8}$$

其中 $\mathbf{f}_j$ 为检测 $j$ 的 Re-ID 特征。当 $d^{(2)}(i,j)$ 超过阈值时匹配被判定为无效，DeepSORT 默认设定阈值为 $0.2$。参数nn budget 限制特征库的最大容量，超出时按先进先出原则淘汰旧特征。

该机制的实质是将同一行人在不同姿态与光照条件下的特征构成一个模式集合，当前帧检测特征只需与库中任意一个历史特征满足距离阈值条件即可实现匹配。相较于轨迹平均特征策略，这一设计对目标姿态变化（如转身、侧面视角或局部遮挡）具有更强的适应能力。然而，该机制对噪声样本的容错能力较低：若轨迹在早期错误关联了非目标特征，该特征将作为持续干扰保留在特征库中。为缓解这一问题，StrongSORT 等后续工作引入了指数移动平均（EMA）特征更新机制，以时间衰减的加权平均表征替代离散特征集合，在抗噪性与多模态表征能力之间取得了更好的平衡。

### 2.6 评价指标

CLEAR MOT 指标体系由 Bernardin 与 Stiefelhagen 于 2008 年提出[29]，至今仍是多目标跟踪领域应用最广泛的评价标准。其中，多目标跟踪准确度（MOTA）综合考虑漏检（FN）、误检（FP）及身份切换（IDSW）在时间维度上的累积惩罚，定义为全局错误率的补数：

$$\text{MOTA} = 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t g_t} \tag{2-9}$$

其中 $g_t$ 为第 $t$ 帧的真实目标数量。多目标跟踪精确度（MOTP）则评估成功匹配的预测框与真实框之间的几何对齐程度，通常以平均交并比（IoU）表示。MOTA 侧重衡量数据关联的正确性，MOTP 侧重衡量空间定位的精确性。

Ristani 等人于 2016 年提出的 IDF1 指标[30]将评价层次从逐帧错误率提升至全局轨迹的身份一致性。该指标通过计算预测轨迹集与真实轨迹集之间的全局最优二分匹配，得到正确匹配的身份真阳性帧数（IDTP），并以 F1 分数形式表达：

$$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}} \tag{2-10}$$

IDF1 关注的是贯穿整段视频的轨迹身份维持能力，因此对身份切换错误具有较高的惩罚敏感度——一次身份中断或误匹配即可导致全局得分的显著下降。这使其成为评估长时身份保持能力的重要指标。

Luiten 等人于 2021 年提出的 HOTA（Higher Order Tracking Accuracy）[31]旨在实现检测精度与关联精度的显式解耦。该指标将系统性能分解为检测准确度（DetA）与关联准确度（AssA），通过几何平均进行综合：

$$\text{HOTA} = \sqrt{\text{DetA} \cdot \text{AssA}} \tag{2-11}$$

$$\text{HOTA}_\alpha = \sqrt{\frac{|\text{TP}(\alpha)|}{|\text{TP}(\alpha)| + |\text{FN}(\alpha)| + |\text{FP}(\alpha)|} \cdot \frac{1}{|\text{TP}(\alpha)|} \sum_{c \in \text{TP}(\alpha)} \frac{|\text{TPA}(c)|}{|\text{TPA}(c)| + |\text{FNA}(c)| + |\text{FPA}(c)|}} \tag{2-12}$$

通过在多个 IoU 阈值上取均值，HOTA 提供了更为均衡的性能评价视角，避免了 MOTA 易受漏检主导以及 IDF1 偏重身份匹配的局限性，能够客观反映检测与关联模块各自对整体跟踪性能的贡献。

除上述三项核心指标外，MOT 领域还常报告以下辅助度量：MT（Mostly Tracked）与 ML（Mostly Lost）分别表示整个生命周期内被成功跟踪比例超过 80% 和低于 20% 的轨迹占比，反映轨迹完整度；FP 与 FN 为误检与漏检的累计数量；IDSW 为身份切换的总次数；FPS（Frames Per Second）衡量算法的推理速度，用于评估实际部署的可行性。综合运用上述主辅指标，方能对跟踪算法的性能形成全面而客观的评价。


## 3 基于全尺度外观特征与时序融合的算法改进

### 3.1 基本目标跟踪算法

#### 3.1.1 SORT 算法

SORT（Simple Online and Realtime Tracking）[7]以架构简洁与计算高效为核心设计目标。在每帧处理中，算法依次执行四个阶段。预测阶段：对所有活跃轨迹调用卡尔曼滤波器的 predict 方法，获取状态先验估计 $\hat{\mathbf{x}}_{k|k-1}$ 及其协方差矩阵。关联阶段：构建预测轨迹与检测结果之间的代价矩阵 $\mathbf{C} = [1 - \text{IoU}(i,j)]$，将 IoU 低于阈值 $\theta_{\text{IoU}}$ 的代价元素截断为极大值，利用匈牙利算法求解全局最优匹配。更新阶段：对成功匹配的轨迹-检测对，以检测框为观测输入调用卡尔曼滤波器的 update 方法进行后验修正；未匹配的检测框则初始化为未确认（tentative）状态的新轨迹。生命周期管理阶段：连续 $n_{\text{init}}$ 帧获得匹配的 tentative 轨迹晋升为已确认（confirmed）状态；连续 max_age 帧未获得观测更新的轨迹则被删除。

SORT 的性能呈现出鲜明的两极特征。一方面，其计算效率极高——在 MOT15 数据集上搭配 ACF 公共检测器，MOTA 达 33.4 且推理帧率高达 260 FPS；在本研究的复现环境中，结合 MOT17-DET 输入，其单线程 FPS 可达 1483，具备充分的实时部署能力。另一方面，由于算法未引入任何外观描述子，数据关联仅依赖 IoU 这一单一几何度量，在目标交叉、遮挡或拥挤场景下鲁棒性不足。定量实验表明，相同输入条件下 SORT 的 IDSW 高达 1769，约为 DeepSORT 的 3.4 倍。SORT 的设计本质是以较高的身份切换频率换取极低的算法延迟。正因其架构的简洁性，SORT 成为验证新型跟踪策略的重要基线模型，针对 SORT 有效的改进方案通常也可迁移至更复杂的衍生算法中。

SORT 在运动建模上依赖一项较强的先验假设，即目标在相邻帧间遵循匀速直线运动。在 25 至 30 FPS 的高帧率视频中，行人单帧位移较小，该线性近似具有较好的适用性。然而在帧率显著偏低的场景（如 5 FPS 的安防视频），或行人执行急转向与非线性加减速时，匀速假设的近似误差会显著增大，导致预测框与检测框的空间重叠不足，引发关联失败。为弥补该缺陷，扩展状态向量引入高阶导数项，或采用交互式多模型（Interacting Multiple Models, IMM）[3]等非线性滤波方法，已成为常见的改进策略。

#### 3.1.2 DeepSORT 算法

DeepSORT[8]在整体上保留了 SORT 的预测-匹配-更新流程，但在三个关键维度进行了实质性改进。第一，引入外观特征：对每个检测框通过独立的卷积神经网络提取 128 维外观特征向量。第二，构建复合代价度量：将基于卡尔曼滤波预测分布的马氏距离与基于 Re-ID 嵌入空间的余弦距离融合为联合代价矩阵，实现运动线索与外观线索的协同利用。第三，采用级联匹配策略（Cascade Matching）：按轨迹的未更新帧数建立多级匹配循环，赋予近期被观测的轨迹更高的匹配优先级。上述三项改进是 DeepSORT 在保持合理运行帧率的同时大幅降低 IDSW 的关键所在。

根据第五章的实验结果，在相同评估条件下，DeepSORT 将 IDSW 从 1769 次降至 527 次，相对降幅达 70%；IDF1 从 48.3 提升至 62.6，绝对提升 14.3 个百分点。上述性能增益的代价在于端到端处理帧率从大幅降低，主要受 OSNet 特征提取的串行开销限制。

尽管 DeepSORT 可视为 SORT 的功能扩展，但两者在工程实现上存在根本差异：DeepSORT 要求输入与检测框严格对齐的外观特征矩阵，因此需在检测器与跟踪器之间插入独立的特征提取流程。

DeepSORT 的代价度量由两个分量构成：马氏距离 $d^{(1)}$ 用于度量运动连续性，余弦距离 $d^{(2)}$ 用于度量外观相似性。原论文将两者以线性加权形式组合：

$$c_{i,j} = \lambda \, d^{(1)}(i,j) + (1 - \lambda) \, d^{(2)}(i,j) \tag{3-1}$$

通过回溯原作者的设计意图，DeepSORT 的最优关联配置应为纯余弦外观代价加纯马氏空间硬门控的组合。

级联匹配机制赋予最近被观测的轨迹最高的关联优先级，防止长期未更新的轨迹对新检测框产生误匹配。在遮挡频繁、目标频繁消失与重现的复杂场景中，该机制对维持身份一致性具有重要作用。

#### 3.1.3 ByteTrack 算法

ByteTrack[9]由旷视研究院于 2022 年提出，其核心观察在于：拥挤遮挡场景中，被检测器赋予中低置信度的边界框往往仍对应真实目标，即多为被部分遮挡的行人。传统 SORT 或 DeepSORT 通常采用较高的单一置信度阈值进行过滤，导致大量包含有效时空信息的观测被丢弃，进而引发轨迹中断。ByteTrack 为此提出两阶段关联框架：第一轮提取高置信度检测框与活跃轨迹进行 IoU 匹配，建立易于辨识的目标关联；第二轮将首轮未匹配的活跃轨迹与中低置信度检测框进行 IoU 匹配；第二轮后仍未匹配的低分检测框被丢弃，避免其被错误初始化为新轨迹。该分层关联机制借助轨迹的运动预测先验，将因遮挡而被降权的观测挽回至正确的身份链路中，在几乎不增加计算负担的前提下有效抑制了轨迹中断与身份切换。

ByteTrack 与 DeepSORT 在多个维度上存在显著差异。首先，ByteTrack 完全不使用外观特征，数据关联仅依赖 IoU 几何度量。其次，其以高分首轮加低分次轮的两段式结构替代了 DeepSORT 中基于未更新帧数的级联匹配循环。再次，如其命名所示，其核心贡献在于对低分检测的保留与再利用。最后，由于无需运行深度 Re-ID 网络，其端到端推理帧率通常可稳定在 30 FPS 以上，在实时性方面较 DeepSORT 具有明显优势。

在 MOT17 基准测试集上，ByteTrack 凭借上述二级关联策略取得了 80.3 的 MOTA，超越了同期的 DeepSORT、JDE 及 FairMOT 等方案。然而，这并不意味着其在所有场景下均为最优。由于完全依赖边界框 IoU 进行关联，在跨相机跟踪、目标密集交织或长时完全遮挡等需要强身份表征的场景中，ByteTrack 在长时身份保持方面的表现仍弱于集成深层 Re-ID 网络的算法（如 StrongSORT）。可以认为，ByteTrack 的优势源于召回阈值的下探与短时运动连贯性的充分利用，而在长程身份恢复能力上则受限于其架构设计。

从系统角度审视，ByteTrack 的低分框二次利用机制本质上是对 TBD 范式中检测与跟踪模块分工边界的重新定义。传统 TBD 框架中，检测器输出二值化判断，跟踪器被动接收阳性观测；ByteTrack 则将这一二元界限软化为高置信度与中低置信度的多级输出，将对模糊观测的最终判定权交由跟踪器，使其能够结合运动先验进行联合确认。这种分层关联的思想不仅适用于检测分数的划分，同样可推广至基于不同 IoU 阈值的分级匹配、异构检测源的序贯关联以及不同模态特征的递进式融合，构成一类通用的分级关联框架。

### 3.2 全尺度外观特征提取

#### 3.2.1 OSNet 骨干网络

原始 DeepSORT 采用作者自行训练的宽残差网络 CosineNet（约 280 万参数），在 MARS 数据集上学习得到 128 维行人外观嵌入。MARS 发布于 2016 年，规模较小且场景单一，CosineNet 的判别能力在 MOT17 等街景密集行人场景下存在不足。

本研究将骨干网络替换为 Zhou 等人在 ICCV 2019 上提出的 OSNet x0.25。OSNet 的核心设计在于全尺度残差块，即在每个残差单元内部并联多个不同感受野的卷积分支，使网络能够同时在身体部件粒度（如头部、上身、下身）和整体外观粒度上建模行人特征。该设计对多目标跟踪中频繁出现的部分遮挡场景具有天然的适应性——当行人下半身被遮挡时，部件级分支提取的上身与头部局部特征仍能维持一定的类间判别力，而原版 CosineNet 主要依赖整体特征向量，对部分遮挡的鲁棒性相对较弱。骨干输出维度由 128 维提升至 512 维，配合 L2 归一化后用于余弦距离计算。

OSNet 的预训练权重来源于 MSMT17 数据集（Wei et al., CVPR 2018）。相较于 MARS，MSMT17 在三个维度上有显著扩展：身份数提升约 4 倍（4101 vs. 1261），图像数提升约 10 倍（126441 vs. 约 11000），场景覆盖范围从单一室外扩展至室内外混合、跨日夜及多机位，使所学外观嵌入对跨视角与光照变化具有更强的泛化能力。

在工程实现中，本研究设计了形状自适应的权重加载机制。由于 MSMT17 训练时分类头维度为 1041 类，而本地推理仅需提取特征向量。本研究的加载逻辑遍历 checkpoint 中每一项张量，仅保留与本地模型形状完全一致的条目，跳过分类头权重而保留全部骨干权重，并通过日志记录被跳过的条目数量。此外，当 torchreid 库不可用时，系统会显式输出告警信息，说明当前已回退至 ImageNet 预训练的 ResNet-18 骨干，Re-ID 特征为通用物体特征而非行人专用特征，避免因静默降级导致 IDF1 显著下降而未被察觉。

#### 3.2.2 输入预处理

OSNet 的标准训练输入为 256×128 的竖向裁剪图像，但实际检测框的纵横比变化较大。例如远端小目标的检测框可能仅为 70×30 像素，若直接缩放至 256×128 会产生严重的横向拉伸畸变，进而导致特征质量下降。原版 DeepSORT 及多数第三方实现未对此问题进行处理。

本研究在送入 OSNet 前增加了等比缩放加边界填充的预处理步骤：首先按长边等比缩放至目标尺寸（256 或 128），再以中性灰像素填充短边至标准尺寸，最后按 ImageNet 统计量进行均值方差归一化。该处理对远端小目标及纵横比异常的检测框的特征提取质量改善尤为明显。

### 3.3 外观特征的时序融合

原始 DeepSORT 为每条轨迹维护最近 100 帧的特征库，并取最小余弦距离作为外观度量：

$$d^{(2)}(i, j) = \min_{\mathbf{r}_i^{(k)} \in \mathcal{R}_i} \left(1 - \mathbf{r}_i^{(k)\top} \mathbf{f}_j\right) \tag{3-2}$$

其中 $\mathcal{R}_i$ 为轨迹 $i$ 的特征库。该判据在数学上具有合理性，但在工程中对单帧噪声较为敏感：当某次更新中的检测裁剪因严重遮挡、运动模糊或姿态突变而质量较差时，该帧特征被存入 $\mathcal{R}_i$ 后，会在后续操作中以异常低的代价充当伪近邻，将其他目标错误关联至当前轨迹，导致身份切换。本质上，特征库机制将单帧噪声的影响持久化了。

本研究借鉴 StrongSORT（Du et al., 2022）的做法，在轨迹数据结构中维护一份经指数移动平均（EMA）平滑的外观向量，每次成功匹配后按如下方式更新：

$$\bar{\mathbf{e}}_i \leftarrow \alpha \, \bar{\mathbf{e}}_i + (1 - \alpha) \, \mathbf{f}_j \tag{3-3}$$

更新后再进行一次 L2 归一化，使 $\bar{\mathbf{e}}_i$ 始终位于单位超球面上，与候选检测特征保持同一尺度。外观代价计算优先使用该平滑向量：

$$d^{(2)}_{\text{EMA}}(i, j) = 1 - \bar{\mathbf{e}}_i^\top \mathbf{f}_j \tag{3-4}$$

仅当平滑特征尚未初始化（如刚被确认的轨迹）时，才回退至原版特征库的最近邻路径，以保留兜底能力。EMA 本质上是一个低通滤波器，单帧偏差仅以 $(1 - \alpha)$ 的权重被纳入长程轨迹表征，不再作为独立的低代价项干扰匈牙利匹配。

时序融合与全尺度特征提取在功能上互为补充：OSNet 在空间维度上提升单帧特征的判别力，EMA 在时间维度上抑制单帧噪声的破坏力。二者的协同作用支撑了第 4.4 节中纯外观代价矩阵在 MOT17-DET 上还原出预期消融曲线的实验结果。

### 3.4 关联代价与匹配流程修订

多个第三方实现将 DeepSORT 的关联代价写成 IoU 与余弦距离等权混合的形式：

$$c_{i,j} = 0.5 \cdot (1 - \text{IoU}(i,j)) + 0.5 \cdot d^{(2)}(i,j) \tag{3-5}$$

该实现看似融合了更多信息，但与 Wojke 原始源码的实际行为并不一致。回溯原作者代码可知，其线性加权参数 $\lambda$ 在工程中被设为 0，即马氏距离仅承担硬空间门控角色，真正进入匈牙利匹配的代价仅为余弦外观距离：

$$c_{i,j} = d^{(2)}(i,j), \quad \text{s.t.} \quad d^{(1)}(i,j) \leq \chi^2_{0.95}(4) \tag{3-6}$$

恢复该标准形式后的实证收益已在第五章中得到验证。max age 消融（取值 10、30、50、70）对应的 IDF1 分别为 62.3、63.5、61.8、61.2，呈现典型的先升后降趋势；max cosine distance 消融（取值 0.1、0.2、0.3、0.4）对应的 IDF1 分别为 62.0、63.5、59.4、57.9，峰值精确落在 Wojke 原论文推荐的 0.2 处。上述两组消融曲线在 50/50 混合代价下均被显著压平，原因在于当公共检测质量较高时，IoU 已能正确关联绝大多数目标，以等权重混入 IoU 反而稀释了 Re-ID 在剩余困难样本上的判别力。本研究的修订使消融实验首次还原出与原论文预期一致的参数响应趋势。

### 3.5 工程实现的可复现性与鲁棒性

#### 3.5.1 Re-ID 特征磁盘缓存机制

OSNet 推理在整条 DeepSORT 流水线中占比超过 95%，若对全部消融配置逐一运行完整流程，会严重制约研究迭代效率。为此，本研究设计了两阶段 Re-ID 特征缓存机制。预提取阶段一次性遍历 MOT17 全部序列，分别在置信度阈值 0.5 和 0.95 两档下运行 OSNet，将所有检测框对应的 512 维 L2 归一化特征写入磁盘。消融实验阶段直接从磁盘加载特征并注入跟踪流程，跳过 OSNet 推理。经严格对照验证，在 OSNet 处于 eval 模式（关闭批归一化运行统计与 dropout）的前提下，缓存方案与实时推理在 MOTA、IDF1、IDSW 三项指标上完全一致，无浮点偏差。该机制将整组消融实验的总耗时大大压缩，使快速迭代成为可能。

该设计的附带收益在于，FPS 指标自然分为两套口径：基于缓存的关联阶段帧率（matching-only FPS）和包含 OSNet 与检测器的端到端帧率（end-to-end FPS），分别反映纯关联计算开销与实际部署延迟，便于从不同角度评估算法的工程适用性。

#### 3.5.2 接口统一与轨迹生命周期管理

为支持多跟踪器横向对比的实验需求，本研究为 SORT、DeepSORT 与 ByteTrack 设计了统一的调用接口，使顶层调度代码无需感知具体跟踪器类型。配合各跟踪器的工厂方法，通过 YAML 配置文件即可构造任意跟踪器实例，避免硬编码分散于多处。

特征库容量的约束逻辑被上移至跟踪器层级。原版实现在 Track 构造函数内部硬编码了截断行为，导致 nn_budget=None 时特征库实际上仍被截断。本研究将裁剪逻辑调整至 DeepSORTTracker.update 末尾按需执行，使 None 真正表示无容量限制，便于后续长视频或跨场景实验的扩展。

轨迹生命周期被严格序列化为 predict → match → update 的固定调用顺序，并显式标注 time_since_update、age、hits 三个状态变量的更新时机。该规范消除了部分第三方复现中因调用顺序混乱而隐式影响 IDSW 统计的问题。典型情形是当某帧检测器无任何输出时，若跳过 predict 调用，下一帧的身份切换将被错误归因到当前空帧。

#### 3.5.3 数值边界与异常保护

针对长视频末段所有轨迹均已超时删除，以及检测器在极端帧无输出等边界情形，本研究增加了空代价矩阵的保护逻辑：当轨迹与检测均被前序步骤消耗完毕时，linear_assignment 直接返回空匹配结果，避免在全无穷输入下引发异常。类似地，余弦距离计算中在向量范数的分母上添加 $\epsilon = 10^{-6}$ 的平滑项，防止零向量除法产生 NaN 污染。这些处理在单独来看影响有限，但在长视频或低质量检测场景下能够有效避免系统崩溃，保证实验流程的稳定运行。


## 4 系统设计与实现

### 4.1 系统总体架构

本研究构建了模块化的多目标跟踪实验系统，其整体架构如图 4-1 所示。系统自顶向下划分为以下层次：顶层入口与接口层、核心管控层、封装 TBD 策略的跟踪层、执行代价计算与匹配求解的关联层、负责运动状态预测的滤波层、检测前端与 Re-ID 特征提取层，以及负责数据持久化与可视化渲染的基础 I/O 层。

### 4.2 检测模块实现

系统支持两路并行的检测输入。第一路直接解析 MOT17 数据集公开提供的 SDP 格式检测结果，使 SORT、DeepSORT 及 ByteTrack 等算法在完全一致的检测输入下进行公平对比；第二路接入 Ultralytics 提供的 YOLOv8 推理引擎，支持从 N 到 X 五种规模的预训练模型及自定义微调权重，用于评估算法在更高质量检测输入下的性能上限。

### 4.3 重识别模块实现

Re-ID 模块基于 torchreid[47]库实现网络加载与权重管理，默认选用 osnet 轻量变体，同时保留切换其他网络结构的灵活性。在工程实现中，该模块采用了批处理优化策略：将当前帧所有检测框裁剪得到的图像块统一汇入批次缓冲区后再送入 GPU，以避免逐个小图送入造成的频繁核函数启动开销。图像预处理阶段沿用 ImageNet 标准均值与方差进行归一化。当某帧检测结果为空时，模块直接返回空数组，避免空输入传入后续计算引发异常。此外，为支持超参数消融实验的高效执行，系统提供了 Re-ID 特征预计算与缓存机制，即一次性对序列内所有检测框提取特征并持久化存储。

### 4.4 运动模型与关联策略实现

运动预测模块采用经典的匀速运动卡尔曼滤波器，状态向量为 8 维 $(u, v, a, h, \dot{u}, \dot{v}, \dot{a}, \dot{h})^\top$。位置噪声标准差设定为 $h/20$，速度噪声标准差设定为 $h/160$，与 Wojke 等人的原始参数配置保持一致。本研究未对上述参数进行进一步调整，原因在于以目标高度 $h$ 为基数的线性缩放机制已能有效适应因场景纵深变化引起的多尺度透视差异。

![image-80](thesis_assets/image75.png)

*图41　系统总体架构*

关联模块实现了两类距离度量。IoU 距离计算采用 NumPy 向量化操作完成跨框的批量交并比求解，避免 Python 层面的逐元素循环，在保持 $O(NK)$ 时间复杂度的同时显著降低了实际运行耗时。外观距离计算则通过矩阵乘法一次性完成轨迹历史特征库与当前检测特征之间的余弦相似度计算，再沿特征库维度取最小值作为最近邻距离输出。

### 4.5 跟踪模块实现

跟踪模块实现了三种跟踪器：SORT，仅依赖卡尔曼滤波与基于 IoU 的匈牙利匹配，不使用外观特征；DeepSORT，在 SORT 基础上集成 Re-ID 外观特征、复合代价度量与级联匹配策略；ByteTrack，采用高低置信度检测框的双阶段关联机制。

## 5 实验与结果分析

本实验采用 MOT17 公开数据集。MOT17 由 Milan 等人于 2016 年发布[24]，是行人多目标跟踪领域应用最为广泛的基准数据集之一。其训练集包含 7 段视频共 5316 帧，测试集同样包含 7 段视频共 5919 帧。每段视频附带 DPM、Faster R-CNN 和 SDP 三种公共检测器的输出结果。本研究选用 SDP 作为主要检测来源，原因在于其在三者中检测精度最高，且特征分布最接近现代检测器，有利于在对比实验中控制检测质量这一变量。所选 7 段训练序列编号为 02、04、05、09、10、11、13，涵盖静止与运动相机、室内与室外、稀疏与拥挤等多种典型场景。

所有实验遵循统一的评估标准：以 MOT17 训练集 7 段序列为评测对象，采用 MOTChallenge 官方评测协议。报告的指标包括 MOTA、IDF1、HOTA、MT、ML、FP、FN、IDSW 及 FPS。其中 FPS 分为两种口径：关联阶段 FPS（matching-only FPS）指在 Re-ID 特征预提取完成后仅执行关联匹配所获得的帧率，用于公平比较不同算法的关联计算开销；端到端 FPS 则涵盖检测、Re-ID 特征提取与跟踪的完整流程，反映实际部署场景下的系统延迟。

### 5.1 实验一：算法横向对比

主表数据汇总在图 5-1——所有数字都是 MOT17 序列的均值。

![image-83](thesis_assets/image77.png)

*图51　SORT、DeepSORT、ByteTrack 算法横向对比*

![image-84](thesis_assets/image78.png)

*图52　三种算法各序列 MOTA 热力图*

![image-85](thesis_assets/image79.png)

*图53　三种算法各序列 IDSW 热力图*

三种算法的横向对比方面，MOTA 呈现清晰的三层递增：SORT 58.0、DeepSORT 62.2、ByteTrack 65.3，相邻差值分别为 4.2 和 3.1 个百分点，总跨度 7.3，验证了三种算法沿运动、外观、二次关联技术演进轴的递进关系。IDF1 则呈现两层结构：DeepSORT 62.6 与 ByteTrack 65.0 接近，均较 SORT 的 48.3 高出 14 个百分点以上，直接反映了引入外观特征或二次关联对身份保持能力的显著提升。在 IDSW 方面，DeepSORT 以 527 次显著低于 ByteTrack 的 706 和 SORT 的 1769，较 SORT 降幅约 70%，与 StrongSORT、BoT-SORT 等近期工作中关于 Re-ID 在身份关联中不可替代的结论一致。FPS 方面，SORT 与 ByteTrack 端到端帧率均超过 1000，而 DeepSORT 远落后于前两者。但剥离 Re-ID 特征提取后，DeepSORT 仅关联阶段的帧率显著提高，表明速度瓶颈完全集中于 OSNet 推理环节，关联算法本身并非制约因素，这为后续轻量化 Re-ID 配合保留级联匹配的优化路径提供了直接依据。

![image-86](thesis_assets/image80.png)

*图54　三种算法对比雷达图*

![image-87](thesis_assets/image81.png)

*图55　三种算法各序列 MOTA*

![image-88](thesis_assets/image82.png)

*图56　三种算法各序列 IDSW*

图 5-4 以雷达图的形式直观展示了 SORT、DeepSORT 与 ByteTrack 在 MOTA、IDF1 和 FPS 三个维度上的综合表现。可以看出，三种算法各自呈现出差异化的性能轮廓。SORT 在 FPS 维度上具有显著优势，但其 IDF1 明显低于另外两种算法，反映出纯几何关联在身份保持能力上的不足。DeepSORT 在 IDF1 与 MOTA 两个维度上均取得了较为均衡的表现，但 FPS 大幅落后，形成了明显的短板，其原因在于 OSNet 推理带来的计算开销。ByteTrack 在 MOTA 与 FPS 两个维度上均优于 DeepSORT，IDF1 与 DeepSORT 接近，整体覆盖面积最大，表明其二级关联策略在无需外观特征的前提下实现了较好的精度与效率平衡。三种算法的雷达轮廓均未能同时覆盖所有维度的最优区域，进一步印证了 MOT 任务中精度、身份一致性与推理速度之间固有的多目标权衡关系。

逐序列分析表明，三种算法的相对优劣并非全局恒定。在静止相机的 MOT17-04/09 上，DeepSORT 与 ByteTrack 性能接近；在存在显著相机抖动的 MOT17-13 上，ByteTrack 借助低分二次关联挽回较多目标，MOTA 反超 DeepSORT 约 4 个百分点；在密集行人场景 MOT17-10 上，DeepSORT 凭借 Re-ID 将 IDSW 控制在 ByteTrack 之下。这一跨序列差异表明，MOT 任务中不存在通用最优算法，工程选型需结合具体场景特征进行判断。

### 5.2 实验二：DeepSORT 参数消融

参数消融实验方面，固定检测器为 MOT17 DET，对 DeepSORT 的两个关键参数（max_age、max_cosine_distance）逐一进行单变量消融。

![image-89](thesis_assets/image83.png)

*图57　max age 消融折线图*

max_age 控制轨迹在无检测匹配状态下的最大存活帧数。当该值压低至 10 时，仅 10 帧的遮挡即导致正常轨迹被删除，目标重现后只能创建新身份，IDF1 与 MOTA 同步下降；当放宽至 70 时，已离开视野的轨迹长期占据候选位置，新出现的相似目标容易被这些失效轨迹错误截获，IDSW 由 733 上升至 829，IDF1 下降 2.3 个百分点。MOTA 与 IDF1 在 max_age=30 处同时取得峰值，呈现典型的先升后降趋势，与原论文推荐值高度吻合。

![image-90](thesis_assets/image84.png)

*图58　max cosine distance 消融折线图*

max_cosine_distance 本质上是一道身份判别阈值。压缩至 0.1 时，大量正确关联被错误拒绝，跟踪器被迫频繁创建新轨迹，IDSW 升至 1027；放宽至 0.4 时阈值过松，错误关联增多，IDF1 由 63.5 降至 57.9。IDF1 与 IDSW 在 0.2 处同时取得最优。值得注意的是，当该参数取 0.3 或 0.4 时，MOTA 略高于 0.2 对应值，但 IDF1 显著下降。这一反向变化清楚表明 MOTA 与 IDF1 在某些参数区间并不同向，再次印证了多指标联合报告的必要性。

本节所有结果均基于 Wojke 原版的纯外观代价加马氏门控实现获得。

Wojke 等人在原论文中报告的 MOT16 训练集结果为 MOTA 61.4、IDF1 65.2。本文在 MOT17 上以置信度阈值 0.5 得到 MOTA 64.9、IDF1 63.5。MOTA 略高（+3.5）的原因在于 MOT17-DET 的 SDP 检测质量优于 MOT16 的 ACF 检测；IDF1 略低（−1.7）则与本研究采用更轻量的 OSNet x0.25（参数量约为原论文网络的四分之一）有关。整体结果与原论文处于同一量级，验证了本研究实现的正确性。

### 5.3 实验三：检测器对比

检测器消融实验方面，固定跟踪器为 DeepSORT（max_age=30，max_cosine_distance=0.2），仅替换前端检测器，以量化检测质量对跟踪性能的影响。对比的检测器按参数量与训练状态排列为：MOT17-DET（SDP 公共检测，作为参考基线）、YOLOv8-Nano（3.2M 参数，COCO 预训练，未微调）、YOLOv8-Small（11M 参数，未微调）、YOLOv8-Medium（25M 参数，在 MOT17 上微调）。

![image-91](thesis_assets/image85.png)

*图59　检测器消融分组柱状图*

图 5-2 展示了固定跟踪器为 DeepSORT、仅替换前端检测器时的性能变化，上半部分为 MOTA 与 IDF1 精度指标，下半部分为 IDSW、FP 与 FN 三类错误的绝对数量。

从精度指标来看，检测器能力的提升带来了跟踪性能的单调增长。YOLOv8-Nano 的 MOTA 仅为 41.0，YOLOv8-Small 略升至 43.5，而经 MOT17 微调的 YOLOv8-Medium 达到 72.9，较 Nano 提升 31.9 个百分点，同时超越 MOT17-DET 公共检测的 64.9。IDF1 呈现相同趋势，从 Nano 的 50.1 逐步提升至 Medium 的 67.0。

从错误分布来看，YOLOv8-Nano 与 Small 的总错误量显著高于其余两种配置，且以漏检（FN）为绝对主导，分别达到约 65000 和 60000，远高于 MOT17-DET 的约 34000 和 YOLOv8-Medium 的约 28000。这表明小模型在 MOT17 近远场行人共存的场景下召回能力严重不足。误检（FP）方面，YOLOv8-Nano 与 Small 同样高于另外两种配置，呈现漏检与误检同时恶化的特征。值得注意的是，IDSW 在所有配置中占比极小，且 Nano 的 IDSW 绝对值反而最低，但这并非关联质量优异的体现，而是大量目标未被检出从而无法触发身份切换的结果。YOLOv8-Medium 在将 FN 压至最低的同时，FP 也维持在较低水平，综合错误量为四种配置中最小，直观地验证了中等规模模型经行业数据微调后在检测质量上的显著优势。

![image-92](thesis_assets/image86.png)

*图510　检测器 FPS 对比*

从实验结果可以得出以下结论。第一，检测质量决定跟踪性能上限。YOLOv8-Nano 的 41.0 MOTA 到 YOLOv8-Medium 的 72.9 MOTA，差距达 31.9 个百分点；YOLOv8-Medium 较 MOT17-DET 公共检测仍高出 8.0 个 MOTA，此量级的差距已远超跟踪器层面优化所能弥补的范围。第二，小模型在 MOT 单类任务中并不占优。YOLOv8-Nano 与 Small 的漏检数（57150 与 50991）远高于 MOT17-DET 的 28587，误检数同样显著上升，呈现漏检与误检同时恶化的局面。其原因在于 MOT17 单帧内同时存在像素高度差距近 20 倍的近场与远场行人，小模型特征金字塔深层的有效感受野不足，远端小目标的召回严重缺失。第三，IDSW 需结合漏检水平解读。YOLOv8-Nano 的 IDSW 仅 351，为所有配置中最低，但这并非 Re-ID 性能优异的体现，而是大量目标未被检出（FN 高达 57150）所致——未检出的目标不会触发身份切换，IDSW 的绝对值在高漏检场景下缺乏独立解释力。第四，行业数据微调收益显著。YOLOv8-Medium 经 MOT17 微调后，较同规模零样本推理 MOTA 提升约 13 个百分点，较 MOT17 自带 SDP 检测仍高出 8.0，表明中等规模模型加行业数据微调在实际部署中是比大模型加零样本推理更具性价比的路径。第五，速度与精度之间存在明确的权衡。YOLOv8-Medium 端到端帧率降至 1.0 FPS，反而低于参数量更小的 Nano（2.6 FPS），原因在于本研究为追求检测精度将输入分辨率统一设为 1280，卷积运算量随分辨率平方增长。面向工业落地的更务实方案是采用 YOLOv8-Small 微调版搭配轻量 Re-ID 模型，并辅以 INT8 量化与 TensorRT 加速。

### 5.4 综合分析

将三组实验的核心结论汇总如下。

第一，检测质量决定跟踪性能上限。实验三中将检测器由 YOLOv8-Nano 升级为微调后的 YOLOv8-Medium，MOTA 提升 31.9 个百分点，远超跟踪器层面任何优化所能贡献的增量。第二，Re-ID 的收益具有场景依赖性。实验二 B 组在高质量公共检测条件下未观察到 Re-ID 的正向贡献，其价值主要体现在低质量检测与目标外观变化较大的场景中。第三，DeepSORT 在身份切换控制方面的优势具有稳健性。实验一中 DeepSORT 较 SORT 将 IDSW 削减约 70%，与近期文献的结论一致。第四，DeepSORT 关键参数呈现先升后降的最优结构。max_age 与 max_cosine_distance 均在原论文推荐值附近取得最优性能，验证了本研究实现与原版设计的一致性。第五，代价函数的实现方式对实验结论具有决定性影响。从 50/50 IoU + 外观混合代价恢复为纯外观代价加马氏门控的标准形式，是还原消融曲线预期形态的关键工程修正。

## 6 工作总结与展望

### 6.1 工作总结

本研究围绕 DeepSORT 算法，完成了从理论分析、工程实现到实验验证的完整流程。主要成果可归纳为以下几个方面。

在工程层面，本研究从零构建了一套模块化的 MOT 实验系统，将检测、行人重识别、卡尔曼滤波、匈牙利匹配、三种跟踪器以及可视化界面统一集成于同一框架内，具有良好的可读性与可扩展性。在算法对比层面，本研究在 MOT17 DET 公共检测条件下，使 SORT、DeepSORT、ByteTrack 的 MOTA 分别达到 58.0、62.2、65.3，形成了符合理论预期的梯度分布。在参数分析层面，本研究对 DeepSORT 的 max age 和 max cosine distance 两个关键参数进行了消融实验，得到了清晰的 U 型响应曲线，可为后续研究中参数区间的选取提供直接参考。在检测器影响评估层面，将 YOLOv8 从 Nano 升级至微调后的 Medium 带来了 31.9 个 MOTA 的提升，定量验证了检测质量决定跟踪性能上限这一结论。综合来看，本研究既提供了一套可直接复用的实验流程，也对 DeepSORT 在不同检测质量条件下的实际性能边界进行了系统性的梳理。

### 6.2 不足之处

本研究仍存在若干局限。首先，数据集覆盖范围较窄，实验主要在 MOT17 训练集上开展，未纳入 DanceTrack[27]、SportsMOT[28]等更具挑战性的基准。此外，当前框架尚未集成 EMA 特征更新、AFLink 全局关联等 DeepSORT 系列的后续改进。在部署层面，INT8 量化、TensorRT 加速、模型蒸馏等面向实际部署的优化手段尚未展开。

### 6.3 未来展望

基于现有成果，后续研究可在多个方向上继续推进。最直接的方向是将 StrongSORT、BoT-SORT 等现代改进集成至当前框架，系统评估 EMA 特征更新、AFLink 全局关联及相机运动补偿等模块对传统 DeepSORT 范式的增益。另一方向是引入 TrackFormer、MOTR[48]、MeMOTR[49]、QDTrack[50]等基于 Transformer 的端到端架构，考察其在 MOT17/20 等中小规模数据集上能否切实超越经典 TBD 范式。此外，将 CLIP[51]、DINOv2[52]等通用视觉基础模型作为 Re-ID 特征源，探索其在零样本跨场景设定下替代 OSNet 等轻量专用模型的可行性，也是当前颇具关注度的开放问题。轻量化部署、深度与几何感知关联、多模态融合等方向同样具有研究价值，可根据具体应用需求选择切入。

总体而言，多目标跟踪领域在算法设计、数据驱动以及边缘端部署等层面仍有广阔的探索空间。本研究所构建的模块化实验系统具备良好的可验证性与可扩展性，期望能为后续的算法研究与工程应用提供一定的实验基础。

## 参考文献

[1] 孟琭, 杨旭. 目标跟踪算法综述[J]. 自动化学报, 2019, 45(7): 1244-1260.

[2] 李玺, 查宇飞, 张天柱, 等. 深度学习的目标跟踪算法综述[J]. 中国图象图形学报, 2019, 24(12): 2057-2080.

[3] Reid D B. An algorithm for tracking multiple targets[J]. IEEE Transactions on Automatic Control, 1979, 24(6): 843-854.

[4] 尹宏鹏, 陈波, 柴毅, 等. 基于视觉的目标检测与跟踪综述[J]. 自动化学报, 2016, 42(10): 1466-1489.

[5] 贾慧星, 章毓晋. 车辆辅助驾驶系统中基于计算机视觉的行人检测研究综述[J]. 自动化学报, 2007, 33(1): 84-90.

[6] 侯建华, 张国帅, 项俊. 基于深度学习的多目标跟踪关联模型设计[J]. 自动化学报, 2020, 46(12): 2690-2700.

[7] Bewley A, Ge Z, Ott L, et al. Simple online and realtime tracking[C]//IEEE International Conference on Image Processing. Piscataway: IEEE Press, 2016: 3464-3468.

[8] Wojke N, Bewley A, Paulus D. Simple online and realtime tracking with a deep association metric[C]//IEEE International Conference on Image Processing. Piscataway: IEEE Press, 2017: 3645-3649.

[9] Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-object tracking by associating every detection box[C]//European Conference on Computer Vision. Cham: Springer, 2022: 1-21.

[10] Bar-Shalom Y, Tse E. Tracking in a cluttered environment with probabilistic data association[J]. Automatica, 1975, 11(5): 451-460.

[11] 张文安, 林安迪, 杨旭升, 等. 融合深度学习的贝叶斯滤波综述[J]. 自动化学报, 2024, 50(8): 1502-1516.

[12] Kuhn H W. The Hungarian method for the assignment problem[J]. Naval Research Logistics Quarterly, 1955, 2(1/2): 83-97.

[13] Wang Z, Zheng L, Liu Y, et al. Towards real-time multi-object tracking[C]//European Conference on Computer Vision. Cham: Springer, 2020: 107-122.

[14] Zhang Y, Wang C, Wang X, et al. FairMOT: On the fairness of detection and re-identification in multiple object tracking[J]. International Journal of Computer Vision, 2021, 129(11): 3069-3087.

[15] Yu F, Li W, Li Q, et al. POI: Multiple object tracking with high performance detection and appearance feature[C]//European Conference on Computer Vision Workshops. Cham: Springer, 2016: 36-42.

[16] Zhou K, Yang Y, Cavallaro A, et al. Omni-scale feature learning for person re-identification[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2019: 3702-3712.

[17] Du Y, Zhao Z, Song Y, et al. StrongSORT: Make DeepSORT great again[J]. IEEE Transactions on Multimedia, 2023, 25: 8725-8737.

[18] Cao J, Pang J, Weng X, et al. Observation-centric SORT: Rethinking SORT for robust multi-object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2023: 9686-9696.

[19] Aharon N, Orfaig R, Bobrovsky B Z. BoT-SORT: Robust associations multi-pedestrian tracking[EB/OL]. (2022-06-29)[2026-04-25]. https://arxiv.org/abs/2206.14651.

[20] Sun P, Cao J, Jiang Y, et al. TransTrack: Multiple object tracking with Transformer[EB/OL]. (2020-12-30)[2026-04-25]. https://arxiv.org/abs/2012.15460.

[21] Meinhardt T, Kirillov A, Leal-Taixé L, et al. TrackFormer: Multi-object tracking with Transformers[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2022: 8844-8854.

[22] Carion N, Massa F, Synnaeve G, et al. End-to-end object detection with Transformers[C]//European Conference on Computer Vision. Cham: Springer, 2020: 213-229.

[23] Brasó G, Leal-Taixé L. Learning a neural solver for multiple object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2020: 6247-6257.

[24] Milan A, Leal-Taixé L, Reid I, et al. MOT16: A benchmark for multi-object tracking[EB/OL]. (2016-03-08)[2026-04-25]. https://arxiv.org/abs/1603.00831.

[25] Dendorfer P, Rezatofighi H, Milan A, et al. MOT20: A benchmark for multi -object tracking in crowded scenes[EB/OL]. (2020-03-19)[2026-04-25]. https://arxiv.org/abs/2003.09003.

[26] Geiger A, Lenz P, Urtasun R. Are we ready for autonomous driving? The KITTI vision benchmark suite[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2012: 3354-3361.

[27] Sun P, Cao J, Jiang Y, et al. DanceTrack: Multi-object tracking in uniform appearance and diverse motion[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2022: 20993-21002.

[28] Cui Y, Zeng C, Zhao X, et al. SportsMOT: A large multi-object tracking dataset in multiple sports scenes[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2023: 9921-9931.

[29] Bernardin K, Stiefelhagen R. Evaluating multiple object tracking performance: The CLEAR MOT metrics[J]. EURASIP Journal on Image and Video Processing, 2008, 2008: 1-10.

[30] Ristani E, Solera F, Zou R, et al. Performance measures and a data set for multi-target, multi-camera tracking[C]//European Conference on Computer Vision Workshops. Cham: Springer, 2016: 17-35.

[31] Luiten J, Osep A, Dendorfer P, et al. HOTA: A higher order metric for evaluating multi-object tracking[J]. International Journal of Computer Vision, 2021, 129(2): 548-578.

[32] Zhou X, Koltun V, Krähenbühl P. Tracking objects as points[C]//European Conference on Computer Vision. Cham: Springer, 2020: 474-490.

[33] Girshick R, Donahue J, Darrell T, et al. Rich feature hierarchies for accurate object detection and semantic segmentation[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2014: 580-587.

[34] Girshick R. Fast R-CNN[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2015: 1440-1448.

[35] Ren S, He K, Girshick R, et al. Faster R-CNN: Towards real-time object detection with region proposal networks[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017, 39(6): 1137-1149.

[36] He K, Gkioxari G, Dollár P, et al. Mask R-CNN[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2017: 2961-2969.

[37] Redmon J, Divvala S, Girshick R, et al. You only look once: Unified, real-time object detection[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2016: 779-788.

[38] Liu W, Anguelov D, Erhan D, et al. SSD: Single shot multibox detector[C]//European Conference on Computer Vision. Cham: Springer, 2016: 21-37.

[39] Lin T Y, Goyal P, Girshick R, et al. Focal loss for dense object detection[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2017: 2980-2988.

[40] Redmon J, Farhadi A. YOLO9000: Better, faster, stronger[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2017: 7263-7271.

[41] Redmon J, Farhadi A. YOLOv3: An incremental improvement[EB/OL]. (2018-04-08)[2026-04-25]. https://arxiv.org/abs/1804.02767.

[42] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4: Optimal speed and accuracy of object detection[EB/OL]. (2020-04-23)[2026-04-25]. https://arxiv.org/abs/2004.10934.

[43] Jocher G, Chaurasia A, Qiu J. YOLO by Ultralytics (Version 8.0.0)[CP/OL]. (2023)[2026-04-25]. https://github.com/ultralytics/ultralytics.

[44] 周飞燕, 金林鹏, 董军. 卷积神经网络研究综述[J]. 计算机学报, 2017, 40(6): 1229-1251.

[45] Jonker R, Volgenant A. A shortest augmenting path algorithm for dense and sparse linear assignment problems[J]. Computing, 1987, 38(4): 325-340.

[46] 罗浩, 姜伟, 范星, 等. 基于深度学习的行人重识别研究进展[J]. 自动化学报, 2019, 45(11): 2032-2049.

[47] Zhou K, Xiang T. Torchreid: A library for deep learning person re-identification in PyTorch[EB/OL]. (2019-10-24)[2026-04-25]. https://arxiv.org/abs/1910.10093.

[48] Zeng F, Dong B, Zhang Y, et al. MOTR: End-to-end multiple-object tracking with Transformer[C]//European Conference on Computer Vision. Cham: Springer, 2022: 659-675.

[49] Gao R, Wang L. MeMOTR: Long-term memory-augmented Transformer for multi-object tracking[C]//IEEE International Conference on Computer Vision. Piscataway: IEEE Press, 2023: 9901-9910.

[50] Pang J, Qiu L, Li X, et al. Quasi-dense similarity learning for multiple object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE Press, 2021: 164-173.

[51] Radford A, Kim J W, Hallacy C, et al. Learning transferable visual models from natural language supervision[C]//International Conference on Machine Learning. San Diego: JMLR, 2021: 8748-8763.

[52] Oquab M, Darcet T, Moutakanni T, et al. DINOv2: Learning robust visual features without supervision[J]. Transactions on Machine Learning Research, 2024.

[53] 赵才荣, 齐鼎, 窦曙光, 等. 智能视频监控关键技术: 行人再识别研究综述[J]. 中国科学: 信息科学, 2021, 51(12): 1979-2015.

[54] 李擎, 胡伟阳, 李江昀, 等. 基于深度学习的行人重识别方法综述[J]. 工程科学学报, 2022, 44(5): 920-932.

[55] 罗会兰, 陈鸿坤. 基于深度学习的目标检测研究综述[J]. 电子学报, 2020, 48(6): 1230-1239.

[56] 叶钰, 王正, 梁超, 等. 多源数据行人重识别研究综述[J]. 自动化学报, 2020, 46(9): 1869-1884.

[57] 邹国锋, 傅桂霞, 高明亮, 等. 行人重识别中度量学习方法研究进展[J]. 控制与决策, 2021, 36(7): 1547-1557.

[58] 姚足, 龚勋, 陈锐, 等. 面向行人重识别的局部特征研究进展、挑战与展望[J]. 自动化学报, 2021, 47(12): 2742-2760.

[59] 赵永强, 饶元, 董世鹏, 等. 深度学习目标检测方法综述[J]. 中国图象图形学报, 2020, 25(4): 629-654.


## 附录

×××××××××××××××××××××××××××


……

……

……


## 致谢

时光荏苒，四年的大学生活即将画上句号。回首这段求学历程，从最初对计算机视觉的懵懂好奇，到如今能够独立完成一套多目标跟踪实验系统的设计与实现，其间的每一步成长都离不开身边师长与同学的帮助与支持。

首先，我要向我的指导老师致以最诚挚的感谢。从选题方向的确定到实验方案的设计，从论文框架的搭建到文稿的反复修改，老师始终给予了耐心细致的指导。在我面对卡尔曼滤波参数调试困难、消融实验结果与预期不符等技术瓶颈时，老师总能一针见血地指出问题所在，引导我回溯原始文献、从源码中寻找答案。正是老师严谨求实的治学态度，让我学会了如何在工程实践中保持对细节的敬畏。

感谢实验室的各位同学。在 YOLOv8 微调训练与 Re-ID 特征提取的实验过程中，同学们慷慨地分享了 GPU 计算资源与调参经验，使我的实验进度得以顺利推进。课题组的定期讨论也让我受益匪浅，许多关于代价函数设计与匹配策略的思考都源于讨论中的思维碰撞。

感谢我的室友和朋友们。在论文写作最为紧张的阶段，是你们的陪伴与鼓励让我保持了积极的心态。深夜调试代码时的一杯热茶、答辩准备时的模拟提问，这些看似微小的帮助，于我而言却弥足珍贵。

最后，我要特别感谢我的父母和家人。感谢你们多年来的无私付出与默默支持，让我能够心无旁骛地专注于学业。你们的理解与包容是我前行路上最坚实的后盾。

本文的研究工作虽已告一段落，但多目标跟踪领域仍有广阔的探索空间。我深知自己的研究仅是一个起点，未来的道路上还需不断学习与精进。谨以此文，献给所有在这段旅程中给予我帮助的人们。
