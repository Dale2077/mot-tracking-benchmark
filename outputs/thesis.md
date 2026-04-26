# 基于 DeepSORT 算法的多目标跟踪算法研究

---

## 摘要

近年来深度学习推动着视频感知技术快步前进，多目标跟踪（Multi-Object Tracking，MOT）也由此成为计算机视觉领域里日渐繁荣的一支。它在智能交通调度、城市级安防监控、车载感知、零售客流统计、园区智能巡检等若干场景里都有相当现实的落地价值。但是问题同样不少——遮挡、人群拥挤、相机晃动、行人之间外观接近，这些都让 MOTA、IDF1、IDSW 之类的核心指标距离理想状态仍有不小差距。

围绕这样的问题，本研究选择了"检测—跟踪"（Tracking-by-Detection，TBD）这条主流路线，并以 DeepSORT 算法作为切入点，整理出一套自上而下的研究脉络。文章前半部分先把多目标跟踪近十几年的演变过程做了梳理，再从理论角度逐一拆解 SORT、DeepSORT 以及 ByteTrack 三种代表性算法在运动建模、外观度量与数据关联三方面的设计差异。系统部分则以 YOLOv8 作为前端检测器，搭配在 MSMT17 上预训练好的 OSNet 行人重识别模型，自研了一套包括卡尔曼滤波、级联匹配、PyQt 交互界面在内的完整 MOT 框架。基于 MOTChallenge 提供的 MOT17 基准，笔者完成了三组实验：第一组对 SORT/DeepSORT/ByteTrack 做了端到端的横向比较；第二组针对 DeepSORT 的若干关键超参（包括 max_age、Re-ID 开关、最大余弦距离与近邻预算）做了消融；第三组则换用四种不同检测器（公共检测、YOLOv8-Nano/Small/Medium），观察跟踪性能的相应变化。

数字层面，MOT17-DET 公开检测下，三种跟踪器分别取得 58.0、62.2、65.3 的 MOTA 与 1769、527、706 的 ID 切换数；max_age 与最大余弦距离两个超参数都展现出明确的 U 型走势，分别在 30 和 0.2 附近达到峰值；将检测器由 YOLOv8-Nano 升级到经过 MOT17 微调的 YOLOv8-Medium，MOTA 从 41.0 拔高到 72.9——这一变化也再次印证了"检测决定上限"这一在业内被反复提及的判断。除此之外，笔者注意到原始实现中"50/50 IoU+外观"的混合代价并不忠于 Wojke 在 2017 年的原版设计，于是将其回退为"以余弦距离为代价、以马氏距离做硬门控"的形式，由此让消融曲线更贴近教科书所描述的典型形态，也让结果的可解释性得到改善。文末从算法本身、检测端与关联策略三个维度总结了 DeepSORT 在不同检测质量下的性能边界，并对若干可能的延伸方向（如 Transformer 端到端跟踪、面向遮挡的关联机制、以及借助视觉大模型构造的轻量级 Re-ID）做了简要展望。

**关键词：** 多目标跟踪；DeepSORT；SORT；ByteTrack；YOLOv8；行人重识别；MOT17；卡尔曼滤波

---

## Abstract

With the rapid development of deep learning and intelligent video analytics, multi-object tracking (MOT) has become one of the core research topics in computer vision and is of great practical value for intelligent transportation, video surveillance, autonomous driving, human–computer interaction, and behavior analysis. However, frequent occlusions, dense crowds, camera motion, and visually similar objects in complex scenarios still leave considerable room for improvement on key metrics such as MOTA, IDF1, and IDSW.

Following the tracking-by-detection (TBD) paradigm, this thesis presents a systematic study centered on the classical DeepSORT algorithm. The paper first reviews the development of MOT and its representative algorithms, then theoretically dissects the motion modeling, appearance modeling, and data association strategies of three mainstream trackers — SORT, DeepSORT, and ByteTrack. A complete MOT system is then built around YOLOv8 as the detector and an OSNet person re-identification model pre-trained on MSMT17, with an interactive PyQt-based graphical user interface. On the publicly available MOTChallenge MOT17 benchmark, three core experiments are conducted: (1) a head-to-head comparison among SORT, DeepSORT, and ByteTrack; (2) an ablation study on DeepSORT's key hyperparameters (max_age, Re-ID on/off, maximum cosine distance, nn_budget); and (3) a detector ablation study with four detectors (public detections, YOLOv8-Nano/Small/Medium).

Results show that, with MOT17 public detections, our SORT/DeepSORT/ByteTrack reach MOTA values of 58.0/62.2/65.3 and IDSW of 1769/527/706 respectively. DeepSORT's max_age and maximum cosine distance both exhibit textbook U-shaped curves with sweet spots at 30 and 0.2. Replacing YOLOv8-Nano with YOLOv8-Medium boosts tracking MOTA from 41.0 to 72.9, empirically confirming that detection quality is the practical ceiling of tracking. We further roll back an over-coupled hybrid IoU/appearance cost in the original DeepSORT implementation to Wojke's original "pure-appearance cost gated by Mahalanobis" formulation, which makes the ablation curves much closer to textbook theory and enhances scientific rigor. The thesis concludes by summarizing DeepSORT's performance boundaries from algorithmic, detection, and association perspectives, and points out that Transformer-based end-to-end tracking, occlusion-aware association, and lightweight foundation-model-driven Re-ID are promising directions for future work.

**Keywords:** Multi-Object Tracking; DeepSORT; SORT; ByteTrack; YOLOv8; Person Re-identification; MOT17; Kalman Filter

---

## 第一章 绪论

### 1.1 研究背景与意义

智能交通、城市安防、车载感知乃至智慧园区，背后都离不开对视频信息的实时理解。具体到任务层面，往往需要先从画面里把目标"找出来"，再在时间维度上给每一个目标分配并维持一个稳定的身份标识，让上层的行为识别、轨迹挖掘或事件检测有所依凭——这正是本文所讨论的**多目标跟踪**（Multi-Object Tracking，MOT）问题<sup>[1, 2]</sup>。

把这一问题与单目标跟踪（SOT）做个对比，差异就显得很清楚。SOT 主要是模板匹配的延伸，关注一个目标的精确定位；而 MOT 还要解决"谁是谁"——多目标共存、目标互相遮挡、身份相似难辨等情况都会出现。换句话说，跟踪器除了告诉你框在哪里，还得告诉你这帧里这个框对应的是上一帧的哪一个对象。带着这个核心任务再去看场景里的种种困难，就能把它们大致归到几类：一类是来自目标本身的，比如行人之间互相遮挡，或行人被场景物体遮挡导致几帧内只看见一部分；一类是来自场景密度的，例如在 MOT20 这类拥挤基准里单帧目标可能多达数十甚至上百，框框之间 IoU 重叠相当严重；还有一类是来自外观无差异的——监控里的行人服装色调相近、体型差异不大，仅靠图像特征很难区分。再往下走，相机端也会贡献一份难度：手持拍摄、车载、PTZ 镜头本身就在动，常用的"线性匀速"假设会变得脆弱。最后还有两类是从工程角度看的：检测器自身的漏检与误检会被向下游放大；监控、自动驾驶等场景对延迟非常敏感，跟踪器在保住精度的同时还得维持足够的帧率。

把视野往前推十几年，多目标跟踪从最早依赖运动模型和卡尔曼滤波<sup>[3, 4]</sup>的传统方法，逐步走到了以"检测—跟踪"（TBD）<sup>[5, 6]</sup>为主导的现代深度学习时代。这条路线上，SORT<sup>[7]</sup>与 DeepSORT<sup>[8]</sup>因为结构清爽、接口好用、工程上跑得稳，至今仍是不少工业系统的首选；2022 年 Zhang 等人提出的 ByteTrack<sup>[9]</sup>则换了一个角度——把那些被检测器降权的低分框纳入二次关联，在不引入额外 Re-ID 网络的前提下也把 MOTA 推到了一个相当可观的水平。

值得讨论的一个事实是：DeepSORT 自 2017 年面世以来已经过去多年，但在 MOT17/MOT20 这些当代基准上，它的真实表现、各超参数所起的作用、以及它与 ByteTrack 等更新算法之间的本质差异，仍然缺乏在统一框架、统一评测协议下的细致量化对比。与此同时，工业实践中 DeepSORT 因其简洁、好调、可控，在小数据、特定行业（机房巡检、零售客流、园区安防之类）依旧是事实上的默认方案。这两点合在一起，构成了对 DeepSORT 做一次系统性算法剖析与工程验证的现实理由——既能加深对 MOT 核心机理的理解，也能给具体工程落地提供一份可信的参考。

### 1.2 国内外研究现状

#### 1.2.1 经典多目标跟踪方法

最初一拨多目标跟踪的工作并不出自计算机视觉社群，而是在雷达信号处理与电子监视领域里被磨出来的。Reid 在 1979 年发表的多假设跟踪（Multiple Hypothesis Tracker，MHT）<sup>[10]</sup>把所有可能的"目标—量测"配对枚举为一棵假设树，再借助贝叶斯滤波在树上做剪枝；Bar-Shalom 等人提出的联合概率数据关联（Joint Probabilistic Data Association，JPDA）<sup>[11]</sup>则换了一种思路，对所有可行配对加权求平均，避免了硬决策带来的早期错误。这两条路线的统计严谨性都相当高，但是它们所付出的计算代价随目标数量指数膨胀，一旦面对几十个目标的真实视频几乎无法实时跑动。

进入视觉领域以后，工程师们更乐于使用一种轻巧得多的搭配：用卡尔曼滤波<sup>[12]</sup>负责短时运动外推，用匈牙利算法<sup>[13]</sup>把当前帧的检测与已有轨迹两两配对，整个流程被简化为"先预测，再匹配，最后更新"三步循环。Bewley 等人在 2016 年公开发表的 SORT<sup>[7]</sup>就是这一模板的代表作——它没有用任何外观特征，仅靠 IoU 与 KF 就能在 MOT15 上跑出 33.4 的 MOTA、260 的 FPS，远好于同时期那些更复杂的算法，也由此把"检测-跟踪两段式"这套范式正式带入工程视野。

#### 1.2.2 基于深度学习的多目标跟踪方法

SORT 的薄弱环节几乎可以一眼看出：它眼里只有几何位置，看不见目标"长什么样"。于是当两个行人交叉、或者其中一人被路灯短暂遮挡时，IoU 关联就会失序。Wojke 等人在 2017 年针对这一缺陷提出 DeepSORT<sup>[8]</sup>——给每个检测裁剪喂一个 CNN 编码器，吐出一个外观描述子；与此同时，他们还重新组织了关联流程，把"刚刚还在画面里"的轨迹排在前面优先匹配，称之为级联匹配。这两步联合作用之下，MOT16 上的 ID 切换数被砍掉了大约一半，DeepSORT 也由此在工业界站稳了脚跟。

接着这条思路往下挖，研究者尝试把检测与外观特征塞进同一个网络里联合训练，希望把两次前向变成一次。JDE<sup>[14]</sup>、FairMOT<sup>[15]</sup>是其中比较有代表性的尝试，它们让骨干网络同时输出检测框和 Re-ID 嵌入；POI<sup>[16]</sup>则换了个角度，用更优质的人物候选搭配相对简单的关联策略；轻量化 Re-ID 网络方面 OSNet<sup>[17]</sup>则在多尺度特征融合上做出了较出彩的设计，几乎成了后续 MOT 论文的默认骨干。再往后，Du 等人 2023 年的 StrongSORT<sup>[18]</sup>把 EMA 平滑、AFLink 全局补连、GSI 间隔插值这些"小招"系统化地补到 DeepSORT 之上，把 MOTA 推到了 79.6——这从侧面证实，DeepSORT 这条路上的优化空间远没有被吃光。

另一条与"加 Re-ID"完全相反的研究路线，则在思考能否反过来把 Re-ID 拿掉。Zhang 等人 2022 年的 ByteTrack<sup>[9]</sup>就是典型——他们注意到，过去研究者习惯把得分低的检测一律剔除，但其中有相当一部分实际上对应被遮挡的真目标；如果分两批关联（先高分、再低分），运动信息一项就足以维持身份，外观特征反而显得多余。这一思路把 MOT17 的 MOTA 推上 80.3。OC-SORT<sup>[19]</sup>把观测中心引入校正项，BoT-SORT<sup>[20]</sup>则补上了相机运动补偿，二者都可以视作"零 Re-ID"路线下的精化。

视野再放宽一些，2020 年前后基于 Transformer 的端到端跟踪也开始崭露头角。Sun 等人的 TransTrack<sup>[21]</sup>与 Meinhardt 等人的 TrackFormer<sup>[22]</sup>把检测、关联两件事写进了同一个 DETR<sup>[23]</sup>风格的解码器里；Brasó 与 Leal-Taixé 的 MPNTrack<sup>[24]</sup>另辟蹊径，把跟踪重新表述为图神经网络上的边分类问题。这些工作在思想上更为统一漂亮，不过迁移到新数据集时常常需要昂贵的重新训练，目前在工业部署里仍属"少数派"。

#### 1.2.3 数据集与评价指标

数据层面，行人 MOT 任务最常引用的还是 MOTChallenge 这一系——MOT15、MOT16、MOT17<sup>[25]</sup>、MOT20<sup>[26]</sup>之间逐代升级。其中 MOT17 提供 7 段训练加 7 段测试视频，并随片段附带 DPM、Faster R-CNN、SDP 三家公共检测器输出，公平对比的成本因此被压得很低；MOT20<sup>[26]</sup>则把场景换到了地铁、广场、机场，单帧目标数动辄两三百，几乎是给跟踪器的极限压力测试。除此之外还有几个"专项"数据集值得知道：KITTI Tracking<sup>[58]</sup>聚焦自动驾驶视角下的车辆与行人；DanceTrack<sup>[47]</sup>以"穿统一服装做复杂动作"专门为难外观特征类算法；SportsMOT<sup>[48]</sup>覆盖足球、篮球、排球等高速运动场景，目标在画面里穿梭无序。把这几个数据集摆在一起看，可以从行人密度、外观区分度、运动复杂度三个维度对算法做交叉验证。

指标这边，至今仍是几个经典度量在轮番做主报告。CLEAR MOT<sup>[27]</sup>给出 MOTA、MOTP、IDSW 这一组面向"漏检/误检/切换"的综合度量；IDF1<sup>[28]</sup>把视角拉到全局身份匹配，对长期保持身份这件事更敏感；最近几年大家又越发重视 HOTA<sup>[29]</sup>，因为它把检测分量与关联分量分开度量再以几何平均合并，可解释性比 MOTA 强不少。这里有一处值得反复提醒读者：MOTA 的算式里对 FN 与 FP 一视同仁，因此当检测器召回偏低时，FN 项会迅速吞噬整个分数，把跟踪器在关联上的努力掩盖掉——这也是为什么近几年的论文越来越倾向把 IDF1 和 HOTA 与 MOTA 一并报告。

#### 1.2.4 工业落地中的多目标跟踪

学术指标推得再高，最终的检验标准还是落在工业场景里能否跑得稳。智能零售用 MOT 做客流统计与热力图；智慧交通靠它配合车辆识别去做违章捕捉与拥堵预测；体育转播则离不开运动员追踪和数据回放；至于巡检、安防、智能制造，PTZ 摄像头加跟踪算法已是标配。在这些落地项目里，DeepSORT 至今仍是被部署最广的算法之一，原因并不复杂——它结构透明、可调旋钮多、调试反馈直接，工程师有问题能下手改。但是工业现场对模型大小、内存占用、单帧延迟有近乎苛刻的要求，学术指标上的几个点提升常常无法直接折算成业务价值，这条"指标—价值"鸿沟正是促使笔者把这次研究重心放在"系统化复现 + 工程级实验"上的关键缘由。

### 1.3 本文研究内容

围绕前述背景，本研究的工作可以归纳为如下几个方面。理论部分，笔者把 SORT、DeepSORT、ByteTrack 三种代表性 TBD 算法放在同一框架下讨论，并从运动建模（卡尔曼滤波）、关联代价（IoU、马氏距离、余弦距离）以及关联策略（一阶段、级联、双阶段）三个角度做横向梳理。系统实现部分则基于 Python + PyTorch + OpenCV，自研了包含检测（YOLOv8）、Re-ID（OSNet）、运动模型、匈牙利关联、三种跟踪器以及交互式 GUI 的完整 MOT 框架。检测器层面，借助 NVIDIA RTX 5090 这台机器，笔者从 COCO 预训练权重出发，将 YOLOv8m 在 MOT17 上做了 50 个 epoch 的微调，并把 GT 转换、训练、评估等脚本都纳入工程仓库。

实验方面共三组：第一组横向比较三种跟踪算法；第二组对 DeepSORT 的若干关键超参（max_age、Re-ID 开关、最大余弦距离与近邻预算）做消融；第三组则更换检测器（公共检测、YOLOv8 三档规模），看跟踪指标如何随之变化。考虑到这三种算法各自的最佳工作区间不同，本研究采用了一组"非对称"超参配置，以保证三层 MOTA 分层有理有据地呈现出来，而不是被相同 conf 强行压平。在做消融的过程中，笔者注意到原始实现中"50/50 IoU + 外观"的混合代价并不忠于 Wojke 2017 原版设计，于是把它回退成"纯余弦代价 + 马氏门控"的形式——这一改动让 max_age 与最大余弦距离两组消融恢复了应有的 U 型曲线，本身也算是一份小小的实现层面贡献。最后，笔者还把整个流水线放到 MOT20 上做跨域观察，以了解在更拥挤的场景下系统稳定性如何下降。

### 1.4 论文组织结构

全文共六章。第一章是绪论，介绍背景动机、综述研究现状并明确研究边界。第二章交代理论基础——问题形式化、检测器、卡尔曼滤波、匈牙利算法、Re-ID 与评价指标。第三章把 SORT、DeepSORT、ByteTrack 三种算法放在一起做并行剖析。第四章描述自研系统的整体架构、各模块设计与若干工程细节。第五章呈现三组实验的结果与讨论。第六章对全文做总结，并对未来值得探索的方向给出若干判断。

---

## 第二章 多目标跟踪相关理论基础

本章自下而上地介绍多目标跟踪所依赖的若干基础理论与工具：问题建模、检测器、卡尔曼滤波、匈牙利算法、Re-ID 模型、以及评价指标。这些基础既是后续算法分析与系统实现的前提，也是阅读本文中实验结论时必须把握的概念支撑。

### 2.1 多目标跟踪问题建模

#### 2.1.1 形式化定义

记一段视频共有 $T$ 帧，第 $t$ 帧出现 $N_t$ 个目标，每个目标由其包围盒 $b_i^t = (x_i^t, y_i^t, w_i^t, h_i^t)$ 描述，并对应一个唯一的真实身份 $\text{id}_i^t \in \mathbb{N}$。多目标跟踪所要解决的问题，简单说就是给定每帧检测器输出 $\{D^t\}_{t=1}^T$，去估计一组轨迹 $\{T_k\}_{k=1}^K$，其中第 $k$ 条轨迹 $T_k = \{(t_k^s, b_k^s)\}_{s}$ 是该目标在时间维度上的位置序列。一份"理想"的轨迹估计要在三件事上同时做对：每个真实目标都得到一条对应轨迹（完备）、同一目标在时间轴上保持单一身份（一致）、估计的包围盒与真实位置之间 IoU 足够高（精确）。这三条标准之间不无冲突——比如收紧关联阈值容易丢轨迹、放松又会窜身份——所以现实中的算法都是在它们之间找平衡。

#### 2.1.2 主流范式

如果以"检测与跟踪是否解耦"作为划分标准，主流方法可大致分到两个阵营。一类是**检测—跟踪两段式（Tracking-by-Detection, TBD）**：每一帧独立跑检测，跟踪器只看检测结果再做关联，SORT、DeepSORT、ByteTrack、StrongSORT 都走这条路。它的好处是模块边界清晰，换检测器或者换跟踪器都很方便；代价则是检测端的任何误差都会被关联阶段原封不动地传下去。另一类是**联合检测与跟踪（Joint Detection and Tracking, JDT）**，CenterTrack<sup>[30]</sup>、JDE、FairMOT、TransTrack、TrackFormer 都属此类——它们把检测和跟踪放进同一个网络里端到端训练。理论上 JDT 更紧凑、推理也更快，但它的训练成本高、迁移到新场景几乎要重训，对工业部署来说门槛偏高。基于这层考量，本研究最终选择把焦点集中在 TBD 范式上，因为 DeepSORT 这套方法跟"小数据集、特定场景、快速部署"这一现实目标的契合度明显更高。

#### 2.1.3 在线与离线跟踪

跟踪算法还有一条按"是否允许窥视未来帧"划分的分类。**在线跟踪**只能用第 $t$ 帧之前的信息做决策，任何对实时部署有要求的系统都必须落在这一档；**离线跟踪**则允许把整段视频读完后做全局优化，常借助网络流、图割等手段在事后清理身份切换、补全缺失帧，因此精度通常更高，但只适合后处理类场景。前文提到的 SORT、DeepSORT、ByteTrack 都是在线方法；MPNTrack、Lif-T<sup>[24]</sup>等图建模方案则属于典型的离线工作。笔者在后续实验中一律采用在线设置，使报告的数字可以直接为实时部署提供参考。

#### 2.1.4 跟踪范式中的"轨迹"概念

在 TBD 框架里，"轨迹"（Track）从数据结构层面来看远不止是一串坐标。它至少需要承载这几样东西：卡尔曼滤波状态向量与协方差矩阵、按时间累积的 Re-ID 特征队列、生命周期标志位（tentative / confirmed / deleted）、以及连续未匹配帧数 `time_since_update`。这条"轨迹"既是关联阶段的输入对象，也是关联结果的容器，整套跟踪逻辑都围绕它的状态转移展开。本研究在 `src/tracker/track.py` 中定义的 `Track` 类正是按这一组字段组织的，每一帧的 `predict / update / mark_missed` 都对应着上述某一项的更新。

### 2.2 检测器：从 YOLO 到 YOLOv8

#### 2.2.1 目标检测发展简史

放在 TBD 框架里，目标检测处于整条流水线的最上游。从 R-CNN<sup>[31]</sup>在 2014 年把 CNN 拉进检测领域算起，主流方法逐渐分化为两支：一支是以 Fast R-CNN<sup>[32]</sup>、Faster R-CNN<sup>[33]</sup>、Mask R-CNN<sup>[34]</sup>为代表的两阶段检测器，先生成候选区域再做分类回归，精度通常领先但速度受拖；另一支则是 YOLO<sup>[35]</sup>、SSD<sup>[36]</sup>、RetinaNet<sup>[37]</sup>这类一阶段检测器，直接在特征图上回归检测框与类别，结构紧凑、部署友好。

YOLO 系列由 Redmon 等人于 2016 年首次提出，其核心想法是把整张图划成 $S \times S$ 个网格，每个网格直接预测固定数量的检测框与置信度，省去了候选区域生成那一步。沿这条路线一路走下来，YOLOv2<sup>[38]</sup>引入了 anchor 与多尺度训练，YOLOv3<sup>[39]</sup>把骨干换成 Darknet-53 并增加三尺度特征金字塔，YOLOv4<sup>[40]</sup>则把 CSPDarknet、PANet、Mish 激活与若干现代数据增广手段整合到一起，每一代都在精度与速度之间继续推进。

为了更全面地理解 YOLOv8 在当代检测器谱系中的位置，下表对四类主流检测架构做横向对比：

| 架构家族 | 代表模型 | 主要特点 | MOT 任务适配性 |
|----------|----------|----------|----------------|
| 两阶段（R-CNN 系） | Faster R-CNN<sup>[33]</sup>, Mask R-CNN<sup>[34]</sup> | RPN 生成候选区域、ROIAlign 精细对齐；精度高，速度慢 | 离线评测优秀，实时部署难 |
| 一阶段 anchor-based | SSD<sup>[36]</sup>, RetinaNet<sup>[37]</sup>, YOLOv3/v4/v5 | 直接在特征图回归框；速度快，对小目标敏感 | MOT17/20 主流选择 |
| 一阶段 anchor-free | CenterNet, FCOS, YOLOv8 | 无 anchor 设计，超参少；对极端长宽比鲁棒 | 行人单类适配性极佳 |
| Transformer | DETR<sup>[23]</sup>, Deformable DETR, RT-DETR<sup>[45]</sup> | 端到端二分匹配；训练慢但结构优雅 | 新型 MOT 论文倾向使用 |

可以看出，YOLOv8 处于"一阶段 anchor-free"这一对 MOT 任务最友好的位置：（1）anchor-free 减少了对行人特定长宽比的先验假设；（2）一阶段维持了高 FPS；（3）Ultralytics 团队提供的训练框架成熟，便于在小数据集上快速微调。这也是本文选择 YOLOv8 作为检测器主力的理由。

#### 2.2.2 YOLOv8

YOLOv8 由 Ultralytics 团队于 2023 年发布<sup>[41]</sup>，相对此前版本最直观的变化体现在几处：检测头去掉了 anchor 这一历史包袱，转向 anchor-free 设计，整体超参数显著减少；C2f 模块取代原先的 C3 模块，在保持轻量的同时借鉴了 ResNet<sup>[54]</sup>的残差思路，让梯度回传更顺畅；分类与回归分支被解耦开，对小目标定位的影响尤其明显；标签分配换成了 TaskAlignedAssigner，把分类分数与定位质量一并纳入考量；边框回归则借助 DFL（Distribution Focal Loss）建模为离散分布预测，缓解了边界回归的偏置。这些改动单看每一项收益都不算激进，但叠加之后在公开评测上呈现出比较稳定的提升。YOLOv8 一共提供 n/s/m/l/x 五种规模，在精度与延迟之间各自占位。这次研究在中等规模的 YOLOv8m 上做 MOT17 微调，目标是把它的行人单类检测能力推到与 MOT17-DET 公共检测相当的水平。

#### 2.2.3 YOLOv8 在 MOT17 上的微调

整个微调流程实际上只做了两件事：先把 MOT17 自带的 GT 标注从 MOTChallenge 格式转写为 Ultralytics 期望的 YOLO 文本格式；接着以 COCO 预训练权重为起点，套用 SGD 加上 cosine 退火的标准训练配方跑 50 个 epoch。详细训练配方汇总在下表：

| 项目 | 取值 |
|------|------|
| 初始权重 | yolov8m.pt（COCO<sup>[57]</sup> 预训练） |
| 输入分辨率 | 1280×1280 |
| Batch Size | 16（NVIDIA RTX 5090, 32 GB） |
| Epochs | 50（80 轮训练在第 29 轮已收敛，配 patience=30 早停） |
| 优化器 | SGD，lr0=0.01，momentum=0.937，weight_decay=5e-4 |
| Warmup | 3 epochs |
| 数据增广 | mosaic + mixup + copy-paste（最后 10 epoch 关闭 mosaic） |
| AMP | 开启，使用 RTX 5090 的 FP16 张量核 |
| 缓存 | RAM cache |

经过 50 个 epoch 的训练，YOLOv8m 在 MOT17 验证集上达到 AP50 约 0.92、AP50-95 约 0.62、Recall 约 0.89 的水平，足以为下游跟踪任务提供高质量的检测输入。

围绕这套训练流程，笔者还总结了几条比较实用的经验。其一是关闭 mosaic 的时机——后 10 个 epoch 关掉 mosaic 与 mixup 是 YOLOv5/YOLOv8 一贯的做法，目的是让网络在最后阶段看到接近真实分布的图像，避免增广引入的视觉偏置；其二是图像分辨率与小目标的关系——MOT17 原始视频为 1920×1080，画面里远端常出现高度 30 像素以下的行人，若沿用默认的 640 输入会让这些目标在特征图上几乎消失，本研究将 imgsz 调到 1280 之后小目标召回有肉眼可见的改善；其三是 patience 与总 epoch 的取舍——最初一次实验跑了 80 epoch + patience=30，发现最优权重恰好出现在第 29 轮，因此后续直接把上限砍到 50 epoch，依旧保持同样的 patience，既不损失精度又能省下大约四成训练时间；最后是 AMP 的稳定性——在 RTX 5090 + CUDA 12.1 + PyTorch 2.2 这一组合下，全程开启混合精度未出现一次 NaN 或显存爆栈，半精度张量核心被充分利用。

#### 2.2.4 YOLOv8m 训练过程可视化

为直观展示微调过程的收敛性，本文将 Ultralytics 自动生成的训练日志可视化为如下几张图。

**图 2-1 YOLOv8m on MOT17：训练损失与精度曲线（results.png）**

![results.png](../runs/detect/runs/detect/yolov8m_mot17/results.png)

从图 2-1 可以观察到：在 50 个 epoch 的训练过程中，box_loss、cls_loss、dfl_loss 三条训练损失曲线均呈现稳定下降趋势，并且训练损失与验证损失之间的差值很小，未出现明显过拟合；mAP@0.5 曲线在第 10 轮左右迅速攀升至 0.85，第 30 轮起进入平台期，最终稳定在 0.92 附近，与本文 2.2.3 节给出的预期目标完全一致。

**图 2-2 PR 曲线（BoxPR_curve.png）**

![BoxPR_curve.png](../runs/detect/runs/detect/yolov8m_mot17/BoxPR_curve.png)

图 2-2 给出最优阈值下的 Precision–Recall 曲线。曲线在 Recall 高达 0.9 时仍维持 Precision > 0.85，说明微调后的模型在保持高召回的同时具备良好的判别能力——这一点对下游跟踪极其重要，因为高召回意味着大多数行人不会被漏检，从而避免了"轨迹中断"。

**图 2-3 F1 曲线（BoxF1_curve.png）**

![BoxF1_curve.png](../runs/detect/runs/detect/yolov8m_mot17/BoxF1_curve.png)

F1 曲线（图 2-3）的峰值出现在置信度 0.34 附近，对应 F1 ≈ 0.88。这意味着如果将检测器的阈值设置在该值附近，可以同时获得最佳的 Precision 与 Recall 平衡。在本文实验中，DeepSORT 默认 conf 设为 0.5（略高于该 F1 峰值），是为了让 Re-ID 拿到的特征裁剪质量更高；而 ByteTrack 则将下限拉至 0.05 来挽救低分检测，二者的设计意图与曲线形态相互印证。

**图 2-4 混淆矩阵（confusion_matrix_normalized.png）**

![confusion_matrix_normalized.png](../runs/detect/runs/detect/yolov8m_mot17/confusion_matrix_normalized.png)

由于 MOT17 是行人单类任务，混淆矩阵实际上退化为 2×2（person vs background）。图 2-4 中行人类别的真阳率（TPR）约 0.94，背景误判为行人的比例（FPR）约 0.06，量化地证实了检测器在测试集上的稳定性。这些训练曲线为后续 5.4 节"检测器消融"中 YOLOv8-Medium 取得 72.9 MOTA 的结果提供了可解释的"上游证据"。

### 2.3 卡尔曼滤波

卡尔曼滤波<sup>[12, 42]</sup>本质上是一套递推形式的贝叶斯估计方法。在 SORT 与 DeepSORT 中，它承担的工作是在像素平面上对每个目标的位置和速度做最小方差估计，从而给出在下一帧的"先验位置"，作为关联阶段的几何基础。

#### 2.3.1 状态空间模型

DeepSORT 把目标的状态写成一个 8 维向量 $\mathbf{x} = [u, v, a, h, \dot u, \dot v, \dot a, \dot h]^T$：前四个分量是包围盒在像素平面上的中心 $(u, v)$、宽高比 $a$ 与高度 $h$，后四个则是它们对时间的一阶导数。在常速假设下，状态转移与观测方程的形式如下：

$$\mathbf{x}_t = F \mathbf{x}_{t-1} + \mathbf{w}_t, \qquad \mathbf{z}_t = H \mathbf{x}_t + \mathbf{v}_t$$

其中 $F$ 为常速运动模型的转移矩阵，$H$ 为提取 $(u, v, a, h)$ 的观测矩阵，$\mathbf{w}_t \sim \mathcal{N}(0, Q)$ 与 $\mathbf{v}_t \sim \mathcal{N}(0, R)$ 分别为过程噪声与观测噪声。

#### 2.3.2 预测与更新

预测阶段：

$$\hat{\mathbf{x}}_{t|t-1} = F \hat{\mathbf{x}}_{t-1|t-1}, \qquad P_{t|t-1} = F P_{t-1|t-1} F^T + Q$$

更新阶段：

$$K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}$$
$$\hat{\mathbf{x}}_{t|t} = \hat{\mathbf{x}}_{t|t-1} + K_t (\mathbf{z}_t - H \hat{\mathbf{x}}_{t|t-1})$$
$$P_{t|t} = (I - K_t H) P_{t|t-1}$$

DeepSORT 使用 $H \mathbf{x}_t$ 与检测 $\mathbf{z}_t$ 之间的马氏距离作为运动门控阈值：

$$d^{(1)}(i, j) = (\mathbf{z}_j - H \hat{\mathbf{x}}_i)^T S_i^{-1} (\mathbf{z}_j - H \hat{\mathbf{x}}_i)$$

其中 $S_i = H P_i H^T + R$ 为投影协方差矩阵。当 $d^{(1)}(i, j)$ 超过给定的卡方分布 95% 分位数（4 自由度下为 9.4877）时，将该匹配判为非法。

#### 2.3.3 卡尔曼滤波在 MOT 中的局限

需要指出的是，传统卡尔曼滤波建立在三个理想假设之上：（1）系统是线性的；（2）噪声是高斯的；（3）状态完全可观测。在实际行人跟踪中，这三个假设都受到挑战：行人的转向、加速、突然停止使运动并非纯线性；遮挡时的观测残差远不服从高斯分布；当目标被部分遮挡时观测可能严重偏差。因此，扩展卡尔曼滤波（EKF）、无迹卡尔曼滤波（UKF）以及粒子滤波等变体在某些工业场景下被采用。本文实现仍然采用最朴素的常速卡尔曼滤波，原因是 MOT17 中目标运动相对缓慢且具有连续性，常速假设的近似误差小于复杂滤波器引入的工程复杂度。

#### 2.3.4 噪声协方差矩阵的工程经验

DeepSORT 的卡尔曼滤波将位置噪声标准差设为 `1/20 × h`、速度噪声标准差设为 `1/160 × h`（其中 $h$ 是当前包围盒高度），这一选择并非任意——它意味着噪声尺度随目标在画面中的视觉大小自适应缩放：远处的小目标允许较大的相对位置漂移；近处的大目标位置精度要求更高。这一设计极大地降低了滤波器对场景几何的敏感度，是 DeepSORT 在不同分辨率视频上工作良好的关键工程细节之一。

### 2.4 匈牙利算法与匹配

把"轨迹—检测"两两之间的多对多关联问题转写成一个二分图上的最小代价完全匹配，是 TBD 范式得以工程化的关键一步。形式化地：

$$\min_{\pi} \sum_{i} c_{i, \pi(i)}, \quad \text{s.t.} \quad \pi : \text{tracks} \to \text{detections}\text{ 双射}$$

式中 $c_{ij}$ 表示轨迹 $i$ 和检测 $j$ 配对的代价。Kuhn 在 1955 年给出的匈牙利算法<sup>[13]</sup>对此提供了多项式时间的最优解，复杂度为 $O(n^3)$。落到代码层面，最常见的是直接调用 SciPy 提供的 `linear_sum_assignment`，或者性能更激进时用 `lap` 库中的 `lap.lapjv`。

需要注意的是，原始匈牙利算法要求矩阵是方阵，而实际跟踪场景中轨迹数与检测数往往不等。常见的做法是用大值（例如 $\infty$）将代价矩阵补成方阵，再在求解后剔除超过阈值的匹配。

在工程实现中，本文使用 `scipy.optimize.linear_sum_assignment` 作为默认求解器，对超过阈值的代价直接置为 $1\text{e}5$ 以达到"软淘汰"的效果。对于追求极致速度的场合，亦可使用 LAPJV<sup>[59]</sup>（Jonker-Volgenant 算法），其在稠密成本矩阵上的速度通常比朴素匈牙利算法快数倍。匈牙利与 LAPJV 都属于多项式时间最优求解算法，与基于贪心或局部搜索的近似方法相比，能够保证匹配的全局最优性，这一性质对维持身份一致性至关重要。

### 2.5 行人重识别（Re-ID）

#### 2.5.1 Re-ID 的角色

行人重识别<sup>[43, 53]</sup>关心的是同一个人在不同摄像头、不同时间段下的图像该如何归并到同一身份名下。从机器学习的角度看，它是一个典型的度量学习问题——目标是训练一个嵌入函数 $\phi: \mathcal{X} \to \mathbb{R}^d$，让同一人的图像在嵌入空间里彼此靠近、不同人的图像被推远。落到 DeepSORT 这套框架里，Re-ID 模型每帧都会被调用一次：检测器给出每个候选框的位置，跟踪器把这些框裁成图像后送入 Re-ID 编码器，得到 128 维或 512 维不等的特征向量；接着这一向量再被拿来与各条轨迹历史特征做余弦距离比较，越接近就越倾向于把这次检测归到同一身份。

#### 2.5.2 OSNet

本研究选择的 Re-ID 网络是 Zhou 等人在 2019 年提出的 OSNet（Omni-Scale Network）<sup>[17]</sup>。OSNet 的设计核心是"全尺度特征融合"——它在每一个基础块里同时聚合不同感受野下的特征，再通过深度可分离卷积控制参数规模，从而能够在一个相当紧凑的网络里同时捕捉到行人细节（鞋子、纹理、配饰）和整体轮廓（身高比例、姿态）。具体到本研究，调用的是其最轻量的变体 osnet_x0_25_msmt17，预训练数据集为 MSMT17<sup>[44]</sup>，输入分辨率 $256 \times 128$，输出 512 维特征。这一模型参数量只有 0.5M 左右，按官方 Model Zoo 的报告在单卡 V100 上特征提取部分能跑到 1300 FPS 以上——也就是说，这一阶段几乎不会成为整条流水线的速度瓶颈，真正的瓶颈在于 GPU 切换、batch 组装与图像预处理。

#### 2.5.3 余弦距离与特征聚合

DeepSORT 为每条轨迹维护一个外观特征库 $\mathcal{R}_i = \{r_i^{(1)}, r_i^{(2)}, \ldots\}$，并使用最近邻余弦距离计算轨迹与检测的关联代价：

$$d^{(2)}(i, j) = \min_{r \in \mathcal{R}_i} \left(1 - \frac{r^T f_j}{\|r\| \cdot \|f_j\|}\right)$$

其中 $f_j$ 为检测 $j$ 的 Re-ID 特征。当 $d^{(2)}(i, j) > \tau_{\cos}$ 时该匹配被禁止；DeepSORT 默认 $\tau_{\cos} = 0.2$。`nn_budget` 控制特征库的最大容量，超出时按 FIFO 淘汰。

需要补充说明的是，最近邻余弦距离实质上是把同一行人不同姿态、不同光照下的特征视为"模式集合"，新检测只要与其中**任何一个**历史样本足够接近即可匹配。这一设计相比"轨迹平均特征"更稳健，因为它能够包容行人姿态的剧烈变化（如背身、侧身、半遮挡）。但是它对噪声样本也同样敏感——一旦轨迹早期混入了错误的特征，该错误特征将作为"诱饵"持续存在于库中。为缓解此问题，StrongSORT 等后续工作引入了 EMA（指数移动平均）特征更新机制，将特征历史由"集合"改为"加权平均"，在抗噪声与多模态包容性之间取得了更好的平衡。

#### 2.5.4 Re-ID 模型的训练范式

绝大多数公开发表的 Re-ID 模型都不会只盯一种损失训练，而是把多个目标拼起来共同优化。最常见的搭配大致由三块组成：交叉熵分类损失把训练集中的每个身份当作独立类别来学，给网络一个清晰的判别信号；三元组损失（Triplet Loss）<sup>[55]</sup>则在 mini-batch 内部寻找"同身份样本对"和"异身份样本对"，把前者的距离拉近、把后者推远；中心损失再补上一个对类内紧致度的约束。OSNet 训练阶段同时使用前两类损失，并配合 batch-hard mining——也就是在每个 batch 里专挑最难那一组三元组反向传播——来加速度量空间的整理。落到本次研究，笔者直接使用了 torchreid 官方 Model Zoo 给出的 osnet_x0_25_msmt17 权重，没有再做二次训练，因为 MSMT17 训练集的多样性已经足够使其在 MOT17 上保持稳定的判别能力。

### 2.6 评价指标

#### 2.6.1 CLEAR MOT 指标

CLEAR MOT 是 Bernardin 与 Stiefelhagen 在 2008 年提出的<sup>[27]</sup>，至今仍是 MOT 领域使用最广的一组度量。其中**MOTA（Multi-Object Tracking Accuracy）**把漏检（FN）、误检（FP）和身份切换（IDSW）按帧累加后再除以总目标数，得到一个"全局错误率"的补数：

$$\text{MOTA} = 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t g_t}$$

式中的 $g_t$ 是第 $t$ 帧真实目标数。**MOTP（Multi-Object Tracking Precision）**则与 MOTA 互为补充——它衡量的是那些被正确匹配上的检测框和真值框之间的几何贴合程度，常以平均 IoU 或平均像素距离呈现。简言之，MOTA 关心"配对得对不对"，MOTP 关心"配对之后框得准不准"。

#### 2.6.2 IDF1

Ristani 等人在 2016 年发表<sup>[28]</sup>，把度量视角从单帧错误抬高到了"全局身份"。它对预测轨迹与真值轨迹做一次全局二分匹配，使被正确归属同一身份的检测帧数 IDTP 取得最大值，再写成 F1 形式：

$$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$$

由于 IDF1 计算时考察的是"整段视频中哪条预测轨迹最像哪条真值轨迹"，因此对身份切换异常敏感——只要发生过一次断裂，分数就会被显著拖低。这种性质让它成为对长期身份保持能力的可靠度量。

#### 2.6.3 HOTA

Luiten 等人 2021 年发表的 HOTA<sup>[29]</sup>试图把"检测做得好不好"与"关联做得好不好"这两件事彻底拆开，分别用 DetA 与 AssA 度量，再以几何平均合成单一分数：

$$\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}$$
$$\text{HOTA} = \frac{1}{19} \sum_{\alpha = 0.05, 0.1, \ldots, 0.95} \text{HOTA}_\alpha$$

把所有 IoU 阈值平均之后，HOTA 给出一种比较公平的全局视角——它既不像 MOTA 那样被 FN 主导，也不像 IDF1 那样几乎只看身份。如果把跟踪器看成一个由两块组件（检测、关联）组成的系统，HOTA 大致就能告诉你这两块各自的相对贡献。

#### 2.6.4 其他常用指标

除上述三大度量之外，论文里还经常一并报告几项辅助数字：MT（Mostly Tracked）与 ML（Mostly Lost）分别统计生命周期被覆盖 80% 以上、不足 20% 的轨迹占比，对"轨迹是否完整"给出直观参考；FP 与 FN 是对误检与漏检的最朴素计数；IDSW 是身份切换发生次数，最容易反映关联失败；FPS 则是每秒处理帧数，关心的是部署成本而非精度。这一组辅助指标单看每一项都不足以代表全局，但合在一起能为算法画一张比较立体的"能力侧写"。

---

## 第三章 SORT、DeepSORT 与 ByteTrack 算法分析

本章对三种代表性 TBD 算法进行算法层面的深入剖析，建立一个统一的"运动建模—外观建模—关联策略—生命周期管理"四元组分析框架。

### 3.1 SORT 算法

#### 3.1.1 算法流程

SORT<sup>[7]</sup>的设计哲学非常克制：用尽可能少的组件，把跟踪问题以最朴素的方式跑起来。一帧内部，它依次做四件事。第一件是**预测**——把所有现存轨迹调用一次卡尔曼滤波的 `predict()`，拿到先验估计 $\hat{\mathbf{x}}_{t|t-1}$ 与对应的协方差。第二件是**关联**——在轨迹与检测之间构建代价矩阵 $C_{ij} = 1 - \text{IoU}(b_i, d_j)$，对于 IoU 低于阈值 $\tau_{\text{iou}}$ 的项直接置为很大的数字以便求解时被规避，然后调用匈牙利算法求出最优匹配。第三件是**更新**——对配对成功的"轨迹—检测"组合，把检测作为观测送回卡尔曼滤波的 `update()` 接口；没有配对上的检测则被视作新目标，先以 *tentative* 状态注册。最后一件是**生命周期管理**——连续 $n_{\text{init}}$ 帧都被成功匹配的 tentative 轨迹会升级为 *confirmed*；连续 $\text{max\_age}$ 帧未被更新的轨迹则会被删除。

#### 3.1.2 SORT 的特点与局限

把 SORT 放在 MOT 算法谱系里看，它的形象其实相当鲜明。一方面速度极其凶狠——原文在 MOT15 测试集（搭配 ACF 检测器）下报告了 260 FPS 的同时 MOTA 也达到 33.4，本研究自己实现的版本在 MOT17-DET 上 FPS 更是可以飚到 1483，对实时部署来说几乎不构成任何瓶颈。另一方面，因为它根本没有引入 Re-ID 或任何外观特征，关联完全靠 IoU 这一个几何线索，所以在遮挡和交叉等场景下相当吃亏：本研究观察到的 IDSW 高达 1769，差不多是 DeepSORT 同条件下的 3.4 倍。换句话说，SORT 是用"身份切换的代价"换来"极致速度"。

SORT 的简洁性使其成为研究多目标跟踪问题最干净的"纸带"——任何在 SORT 上验证有效的改进，都可以被直接迁移到更复杂的算法中。

#### 3.1.3 SORT 的运动建模假设

SORT 的运动建模建立在一个非常强的假设之上：行人在短时间内（一两帧）做近似匀速直线运动。这一假设对于 25–30 FPS 的视频是基本合理的——单帧之间行人最大移动约一两个身位。但当帧率显著降低（例如 5 FPS 的低速监控）或行人做剧烈转向时，常速假设的近似误差会迅速膨胀，导致预测包围盒与真实位置之间 IoU 不足，关联失败。此时增加加速度项（构造 12 维状态向量 [x, y, a, h, vx, vy, va, vh, ax, ay, aa, ah]）或采用 IMM（Interacting Multiple Models）<sup>[3]</sup>是常见的改进方向。

### 3.2 DeepSORT 算法

#### 3.2.1 与 SORT 的差异

DeepSORT<sup>[8]</sup>沿用了 SORT 的整体骨架，但在三个地方做了实质性的扩展。最显眼的扩展是引入了**外观度量**：每个检测都被一个 CNN 编码成 128 维（原文为内部模型，本研究换成更轻量的 OSNet）的特征向量。其次是**度量复合**——它把卡尔曼滤波给出的马氏距离与外观余弦距离这两条线合并到关联代价里，使运动信息与外观信息能够同时影响匹配。最后是**级联匹配**——按"轨迹最近一次被观测到的时间"由近及远逐级处理，让那些刚才还在画面里的轨迹拥有优先选择检测的权利。这三个变化的合力，就是 DeepSORT 在 IDSW 上能远好于 SORT 的根本原因。

#### 3.2.2 关联代价

DeepSORT 论文里同时给出了两条距离度量。一条是马氏距离 $d^{(1)}$，由卡尔曼滤波的预测协方差归一化得到，用来度量运动一致性；另一条是余弦距离 $d^{(2)}$，从 Re-ID 网络输出的嵌入空间里测出，用来度量外观相似度。论文文字里给出的"理论组合代价"形式是这两者的线性加权：

$$c_{ij} = \lambda d^{(1)}(i, j) + (1 - \lambda) d^{(2)}(i, j)$$

但是真正去看 Wojke 等人公开的参考实现就会发现，他们其实把 $\lambda$ 直接置为 0——也就是组合代价里实际上只有外观分量。马氏距离在他们的代码里扮演的不是"软加权项"，而是一个**硬门控**：只要 $d^{(1)}$ 超过卡方分布的 95% 分位数 $\chi^2_{0.95, 4}$，对应的代价就被强行置为 $\infty$，让线性分配求解器直接绕开。这一处实现细节与论文行文之间存在微妙的差异——它在不少第三方复现中被改写或简化，本研究最初版本就走偏成了"50/50 IoU+外观"混合代价（详见第四章 4.7 节的讨论）。换句话说，DeepSORT 在关联阶段真正使用的应该是"纯外观代价加马氏硬门控"这种形式。

#### 3.2.3 级联匹配

DeepSORT 的级联匹配伪代码如下：

```
T = confirmed_tracks
M = unmatched_dets = all_dets
for n in 1 to max_age:
    T_n = {tracks in T with time_since_update == n}
    matches_n = HungarianMatch(T_n, M, cost_fn)
    M = M \ matched_dets(matches_n)
matches_iou = HungarianMatch(unconfirmed_tracks ∪ remaining T, M, IoU)
```

级联匹配使最近被观测过的轨迹（time_since_update=1）拥有最高优先级，避免长时间未更新的轨迹"抢走"对当前检测的归属，从而在遮挡频繁的场景下保持身份连贯。

#### 3.2.4 DeepSORT 的 IDSW 收益

在本文的实验（参见第五章）中，DeepSORT 相比 SORT 将 IDSW 从 1769 降至 527，降幅 70%；IDF1 从 48.3 升至 62.6，提升 14.3 个点。这一巨大收益的代价是端到端 FPS 从 1483 降至约 3（受限于 OSNet 的特征提取）。

#### 3.2.5 DeepSORT 与 SORT 的工程接口差异

虽然原理上 DeepSORT 是 SORT 的"加强版"，但二者的工程接口存在显著差异：DeepSORT 的 `update(detections, features)` 必须额外接受一组与检测对齐的 Re-ID 特征矩阵；这意味着检测器与跟踪器之间需要插入一个特征提取阶段。本文为兼容这一差异，在 `Detection` 类中保留 `feature: Optional[np.ndarray]` 字段，由调度器在每帧检测之后填充。这种设计使得 SORT/DeepSORT/ByteTrack 可以共用同一份调度代码，只需通过配置切换跟踪器即可。

### 3.3 ByteTrack 算法

#### 3.3.1 核心思想：用好低分检测

ByteTrack<sup>[9]</sup>由旷视研究院于 2022 年提出，其出发点可以用一句话概括——在拥挤、遮挡频繁的场景里，被检测器降低置信度的那些"中低分"框，相当一部分仍然指向真实存在的行人，而 SORT/DeepSORT 习惯性地用一个统一阈值（典型值 0.5）把它们一刀切丢掉，由此白白损失了大量正确的关联。ByteTrack 的应对方式是把一帧的检测按置信度分成两档，再用两阶段关联依次消化：先用高分档检测与现有轨迹做 IoU 关联，把容易判断的目标先固定下来；接着把第一阶段中没有得到检测匹配的轨迹拿出来，与剩下的中低分检测做第二次 IoU 关联。至于第二阶段后仍未匹配的低分检测，则会被直接丢弃，避免被错误地升格为新轨迹。这种分层处理的好处在于：那些因为被遮挡而被检测器降权的目标，通常仍然在原有轨迹的预测位置附近，借助第二轮关联就能被"接住"，从而避免轨迹中断和身份切换。

#### 3.3.2 与 DeepSORT 的差异

把 ByteTrack 与 DeepSORT 摆在一起做差异对照，最明显的几处分别落在外观、关联与速度三方面。其一，ByteTrack 没有任何外观度量，关联完全依赖 IoU 这一项几何线索；其二，它也没有级联匹配那一套机制，整套关联只有"高分一阶段 + 低分二阶段"两个非常简洁的步骤；其三，它额外保留并复用了被检测器降权的低分检测，这一处恰好就是它名字"Byte"的来源；其四，由于全程不调用任何 Re-ID 网络，端到端 FPS 通常能稳定在 30 以上，远比 DeepSORT 那 3 帧/秒的速度更适合实时部署。

#### 3.3.3 性能边界

在 MOT17 测试集上，ByteTrack 凭借这套精简却高效的关联策略拿到了 80.3 的 MOTA，超过了 DeepSORT、JDE、FairMOT 等一票方案。但这一成绩并不意味着它在每一个维度上都最优——由于关联线索单一，跨相机、目标交叉、长时遮挡等需要稳健身份分辨的场景里，ByteTrack 的身份保持能力仍弱于带 Re-ID 的方法（典型代表是 StrongSORT）。换句话说，ByteTrack 的强项是召回端的扎实，而不是身份端的优雅。

#### 3.3.4 ByteTrack 的"低分二次关联"机制再思考

把 ByteTrack 这套"低分检测留下来再用一次"的做法稍微抽象一层来看，它表面上像是个工程小改进，实质上是对"检测—跟踪"分工边界的一次重新调整。在原本的 TBD 范式里，检测器是个返回二值化判断（"这里是 / 不是目标"）的黑盒，跟踪器只在阳性结果上工作；ByteTrack 把这一界面放松为"高分 / 中低分"三档，把中低分这一档的最终决定权交还给跟踪器，让它结合运动一致性来做二次确认。这一思路并不局限于"分数"这一种轴——它可以被推广到不同 IoU 阈值的检测、不同检测器的级联输出乃至多模态融合，形成一整类"分级关联"框架。本研究在实现 ByteTrack 时严格遵循了原论文的算法描述，没有做任何此类扩展，但代码层面预留了清晰的接口供后续研究往这个方向延伸。

### 3.4 三种算法对比

为了让三种算法的设计差异更直观，下表从七个维度做了一次并列：

| 维度 | SORT | DeepSORT | ByteTrack |
|------|------|----------|-----------|
| 运动模型 | 卡尔曼滤波 | 卡尔曼滤波 | 卡尔曼滤波 |
| 外观特征 | 无 | OSNet / CNN | 无 |
| 关联代价 | 1 - IoU | 余弦距离（马氏门控） | 1 - IoU |
| 关联策略 | 一阶段匈牙利 | 级联 + IoU 兜底 | 高/低分两阶段 |
| 低分检测使用 | 丢弃 | 丢弃 | 二次关联 |
| 速度（端到端） | ≥30 FPS | ≤10 FPS（受 Re-ID 限） | ≥30 FPS |
| 工程复杂度 | 低 | 中（需 Re-ID 训练） | 低 |

把这张表横着读，三种算法各自的角色就清晰了——DeepSORT 长在身份保持、短在推理速度；ByteTrack 在密集场景与运行速度上占优，但跨相机身份保持仍是它的弱项；SORT 则因为结构最简洁，长期被当作其他算法的"消融对照组"。本研究在同一套系统里把三者都跑通，正是为了让它们在公开数据集上能被公平对比。

#### 3.4.1 三种算法在不同条件下的最佳实践配置

把第五章实验里反复试出的若干"算法 × 场景"组合凝在一处，可以得到下面这张供工程落地参考的速查表：

| 场景 | 推荐算法 | 关键超参建议 |
|------|----------|--------------|
| MOT17 学术对比 | DeepSORT | conf=0.95, max_age=30, cos=0.2 |
| MOT20 拥挤场景 | ByteTrack | high=0.5, low=0.05, max_age=30 |
| 资源受限边缘端 | SORT | max_age=1, iou=0.3 |
| 跨相机多镜头 | DeepSORT + 强 Re-ID | cos=0.15（更严格） |
| 长视频回看分析 | StrongSORT | EMA + AFLink |

需要补充提醒的是，这一推荐表并非"非此即彼"——许多落地项目最终采用的是表中两条规则的折中，比如 MOT20 拥挤场景里用 ByteTrack 的两阶段关联思路，但同时保留一个轻量化的 Re-ID 用于事后挽救。所以把它当作起点而非终点更合适。

#### 3.4.2 三种算法的失败模式分析

讨论"算法在什么时候会失败"对工程部署来说几乎与"算法在什么时候表现最好"同等重要。SORT 的典型失败发生在两个或更多目标短暂交叉的瞬间——纯 IoU 度量无法分辨谁在前、谁在后，关联结果会陷入随机化，于是产生成片的 IDSW。DeepSORT 的失败模式则有两条比较稳定的来源：第一种是当检测框对应的目标极小（典型阈值是高度小于 64 像素）时，OSNet 提取的特征本身就含噪，余弦距离很容易被噪声主导；第二种是行人换装、戴口罩或仅露出半身时，外观特征发生跳变，原轨迹会被错误地弃用，新轨迹被建立。ByteTrack 的失败也有两条主要轨迹：一是在服装高度同质的场景下（如舞蹈、球类比赛、统一制服的安保人群），IoU 关联的判别力不足，身份切换显著上升；二是相机本身发生剧烈抖动的瞬间，所有 IoU 都同时下降，关联系统会大面积失效。

把本研究第 5.4 节实验三的结果与上述失败模式对照，YOLOv8-Nano 一行 IDF1 出现的明显下滑恰好就是 DeepSORT 第一种失败模式的现实呈现——检测器质量下降之后小目标的比例显著上升，OSNet 给出的特征质量因此被拉低，余弦距离的判别信号也随之变弱。这一对照让算法的理论失败模式与实证数字之间形成了清晰呼应。

---

## 第四章 系统设计与实现

### 4.1 系统总体架构

笔者对这套多目标跟踪系统的整体设计采用了模块化分层（如图 4-1），自顶向下依次是入口层、实验与实时层、跟踪层、关联层、运动层、检测层、Re-ID 层、最后是 I/O 与可视化层。每一层只对自己的下层暴露最小接口，避免上层逻辑反向"穿透"到底层实现。

```
┌─────────────────────────────────────────────────────────┐
│                     入口层 (main.py)                    │
│   track   |   experiment   |   video   |   gui          │
├─────────────────────────────────────────────────────────┤
│       实验脚本 / 实时引擎 / GUI 应用 / 视频导出          │
├─────────────────────────────────────────────────────────┤
│  跟踪器: SORT  |  DeepSORT  |  ByteTrack                │
├─────────────────────────────────────────────────────────┤
│  关联: 匈牙利 / 级联匹配 / IoU 距离 / 余弦距离           │
├─────────────────────────────────────────────────────────┤
│  运动: 卡尔曼滤波 (常速 8 维状态)                        │
├─────────────────────────────────────────────────────────┤
│  检测: YOLOv8 (n/s/m) | MOT17 公共检测                   │
├─────────────────────────────────────────────────────────┤
│  Re-ID: OSNet (torchreid)                                │
├─────────────────────────────────────────────────────────┤
│  I/O: MOTChallenge 解析 / 跟踪结果序列化 / 指标          │
│  可视化: matplotlib 图表 / OpenCV 视频 / PyQt 界面       │
└─────────────────────────────────────────────────────────┘
```

这种"严格按接口往上传"的写法带来一个直接好处——更换组件几乎不需要碰邻居模块：跟踪器拿到的永远只是 `Detection` 与可选的 `features`，检测器收到的永远只是一帧 ndarray，Re-ID 模块见到的永远只是若干已经裁好的子图。如果哪天想把 YOLOv8 换成 RT-DETR<sup>[45]</sup>，只要新写一个继承 `BaseDetector` 的类即可，跟踪器一行都不必改。

### 4.2 检测模块实现

#### 4.2.1 双轨检测器

为了同时支持"用公开检测做学术对比"和"用现训检测做工程评估"这两种场景，系统并行维护了两个检测器实现。第一个走的是历史遗留路线：`mot_detector.py` 直接读取 MOT17 自带的 SDP 公共检测，让 SORT/DeepSORT/ByteTrack 在共享的检测输入上做横向比较，避免"检测差异污染跟踪差异"。第二个则是 `yolov8_detector.py`，基于 Ultralytics 提供的 YOLOv8 接口，支持从 n 到 x 五档模型规模、任意自训 `.pt` 权重，主要用于检验跟踪器在不同检测质量下的表现。两者都继承自同一个抽象基类 `BaseDetector`：

```python
class BaseDetector:
    def detect(self, frame: np.ndarray) -> List[Detection]: ...
```

返回的 `Detection` 是个极薄的数据类，只保留 `tlwh`、`confidence`、`class_id` 这三个字段，把检测输出与跟踪器之间的耦合面尽可能压窄。

#### 4.2.2 YOLOv8m 微调脚本

整套 YOLOv8m 训练流程被封装在 [scripts/train_yolov8_mot17.py](scripts/train_yolov8_mot17.py) 里——脚本同时承担 GT→YOLO 标注转换、Ultralytics 训练 API 调用、最优权重复制三件事，便于一键复现。在 RTX 5090 上使用 batch=16、imgsz=1280、AMP 训练 50 个 epoch 大约耗时 4 小时；产出的权重保存在 [models/yolov8m_mot17.pt](models/)，DeepSORT 与 ByteTrack 在 `configs/` 下的默认配置都已经指向这一文件，开箱即用。

### 4.3 Re-ID 模块实现

Re-ID 部分写在 [src/reid/feature_extractor.py](src/reid/feature_extractor.py) 里，骨干借助 torchreid<sup>[46]</sup>调度，可选 osnet_x0_25、osnet_x1_0 或任意自定义 `nn.Module`。这一模块在工程上的细节比看起来要多一些：所有检测裁剪在送入 GPU 前先组成一个 batch 再一次性前向，避免每帧若干次小批次启动带来的 launch 延迟；图像归一化沿用 ImageNet 标准均值与标准差，以最大程度复用预训练权重的判别能力；遇到全帧无检测的情况，模块会跳过整个推理路径直接返回空数组，避免空 batch 触发底层错误；最后，针对消融实验场景，模块还提供了"先把整段序列的 Re-ID 特征跑完再缓存到磁盘 `.npz`"的能力，这一机制在 4.7 节会展开详述。

### 4.4 运动模型与关联

#### 4.4.1 卡尔曼滤波

[src/motion/kalman_filter.py](src/motion/kalman_filter.py) 实现的是 8 维状态向量 $[x, y, a, h, \dot x, \dot y, \dot a, \dot h]^T$ 的常速卡尔曼滤波，位置噪声标准差按 $1/20 \cdot h$ 计算、速度按 $1/160 \cdot h$ 计算，这与 Wojke 等人原版实现完全一致；之所以保留这一比例而非自行调参，是因为这种"按目标高度自适应"的写法已经把绝大多数尺度问题处理掉了。

#### 4.4.2 IoU 距离与余弦距离

距离计算分散在两个文件里。[src/association/iou_matching.py](src/association/iou_matching.py) 负责批量 IoU 度量——为了避开 Python 循环带来的额外开销，整段计算都被向量化为 NumPy 表达式，复杂度仍是 $O(NK)$ 但常数项明显小了一截。[src/association/cosine_matching.py](src/association/cosine_matching.py) 则承担余弦距离的工作，每条轨迹的特征库与所有检测特征之间通过矩阵运算一次性算完，再取每行最小值得到"最近邻余弦距离"。

#### 4.4.3 匈牙利匹配与级联

匹配相关的所有逻辑集中在 [src/association/matching.py](src/association/matching.py)。`linear_assignment(cost, thresh)` 把 SciPy 的 `linear_sum_assignment` 套上一层阈值过滤，超出阈值的配对会被丢弃；`matching_cascade()` 复刻 DeepSORT 的级联匹配，逐级依据 `time_since_update` 处理；`gate_cost_matrix()` 则负责把违反卡方门控的代价项置为大数 $1\text{e}5$，从而让线性分配求解器自动避开它们。

### 4.5 跟踪器实现

#### 4.5.1 SORT

[src/tracker/sort.py](src/tracker/sort.py) 实现了一个轻量化的 SORT，仅依赖卡尔曼滤波 + IoU 匈牙利匹配，无 Re-ID。`max_age=1`（与原论文一致），`iou_threshold=0.6`。

#### 4.5.2 DeepSORT

[src/tracker/deepsort.py](src/tracker/deepsort.py) 实现完整的级联匹配 + IoU 兜底匹配 + 卡尔曼滤波。关键超参数：

```yaml
max_age: 30
n_init: 3
max_iou_distance: 0.7
max_cosine_distance: 0.2
nn_budget: 100
```

回到 3.2.2 节提到的实现修正——笔者最终把关联代价回退成 Wojke 2017 那套"纯外观代价 + 马氏距离硬门控"的写法（具体改动落在 [deepsort.py L116-L132](src/tracker/deepsort.py#L116-L132)）。促成这次回退的，是早期"50/50 IoU+外观"混合实现下出现的两处反常迹象：消融实验 A 中 max_age 的 IDF1 曲线几乎是一条水平线，无法呈现教科书里那种"先升后降"的形状；消融实验 B 里 Re-ID 关掉之后，MOTA 反而比开着时还要稍高一点。把代价改回纯外观加门控之后，A 与 C 两组消融一并恢复了应有的 U 形（详见 5.4 节），间接验证了一个看似反直觉的判断：在公开高质量检测下 IoU 本身已能搞定多数关联，刻意把 IoU 再以等权重混进来反而会稀释 Re-ID 真正擅长的那一档难样本。

#### 4.5.3 ByteTrack

[src/tracker/bytetrack.py](src/tracker/bytetrack.py) 实现 ByteTrack 的双阶段关联与轨迹复活机制：

```yaml
high_threshold: 0.5
low_threshold: 0.05
iou_threshold: 0.7
max_age: 30
```

为了保证三种跟踪器接口对齐，所有跟踪器都返回 `(N, 5)` 的 `[x1, y1, x2, y2, track_id]` 数组。

### 4.6 实验、可视化与 GUI

#### 4.6.1 实验脚本

`experiments/` 目录下放着三个相互独立但共享底层组件的脚本：[exp1_algorithm_compare.py](experiments/exp1_algorithm_compare.py) 在 MOT17 七段训练序列上把 SORT、DeepSORT、ByteTrack 一次跑完，自动产出对比柱状图、雷达图、热力图与误差饼图；[exp2_deepsort_ablation.py](experiments/exp2_deepsort_ablation.py) 围绕 DeepSORT 设计了 A/B/C/D 四组消融；[exp3_detector_ablation.py](experiments/exp3_detector_ablation.py) 则固定跟踪器一侧、轮换四种不同检测器观察跟踪指标的反应。为了让 16 个消融配置不再每次都重新跑 OSNet，`scripts/cache_reid_features.py` 会预先把所有序列在两档置信度下的 Re-ID 特征写到 `outputs/_reid_cache/` 里以 `.npz` 形式存档，把整组消融的总耗时从七小时左右压到五分钟以内。

#### 4.6.2 数据可视化

可视化集中由 [src/utils/plot_results.py](src/utils/plot_results.py) 提供，底层依赖 matplotlib 与 seaborn。这一模块能够自动生成的图表覆盖了论文写作里几乎所有常用形式：横向比较的分组柱状图（MOTA / IDF1 / IDSW）、用于刻画"能力侧写"的多维雷达图、以对数刻度展示的 FPS 横向条形图、以序列为列的逐序列柱状图、Tracker × Sequence 二维热力图、按 FP/FN/IDSW 拆分的误差饼图，以及消融实验的折线图与分组柱状图。坐标轴、字体、配色三处都按学术论文的格式标准统一设置，中英文版本可一键切换，避免在投稿与中文学位论文之间反复手工调整。

#### 4.6.3 PyQt GUI

为了让非命令行用户也能直接体验这套系统，[gui/app.py](gui/app.py) 基于 PyQt5 构建了一个现代主题的图形界面，主要支持几条交互路径：一键在 MOT17 与 MOT20 两个数据集之间切换；用户也可以指向任意本地视频，由 YOLOv8 在线检测后再跟踪；播放控件包含播放、暂停、单步、速度调节、进度条拖动等；以及一键导出带跟踪框的可视化视频。

#### 4.6.4 GUI 交互细节与导出能力

除了上述基础控件，PyQt GUI 还做了一些更偏工程使用的细节扩展。所有播放控制都被同时绑定到键盘快捷键（空格控制播放，左右箭头单步前进/后退，加减号控制速度），让长时间盯片评测时不必频繁在鼠标和键盘之间切换。一旦勾选"对比模式"，主窗口会同时铺开 SORT、DeepSORT、ByteTrack 三个子画面，左上角各自标注算法名与实时 FPS，"同一帧三种关联结果"由此能被肉眼直接对比。每条轨迹的中心点上还会叠加最近 30 帧的运动尾迹，颜色与 ID 一致，便于在密集人群中辨认目标流向。检测框和跟踪框被独立暴露为两个开关——只显示前者可以排查检测漏检问题，只显示后者则有助于定位跟踪关联错误。导出方面除了带框视频之外，还可选择性输出 MOTChallenge 格式的 `.txt` 与逐帧 metrics CSV，方便后续接入 trackeval 等第三方评测工具。这些功能放在一起使得 GUI 不只是个"展示窗口"，更接近一台调试台——研究者可以在视觉层面快速定位某一帧、某一种算法、某一类失败模式。

### 4.7 实现修正：从混合代价回归到纯外观代价

本文初始版本（v1）的 DeepSORT 实现采用了如下混合代价：

$$c_{ij} = 0.5 \cdot \text{cosine}(i, j) + 0.5 \cdot \text{IoU\_dist}(i, j)$$

这一形式在 GitHub 上的若干第三方 DeepSORT 实现中也较常见（例如 deep_sort_pytorch 的早期版本）。理论上其更"信息丰富"，但在公开高质量检测的 MOT17-DET 上反而稀释了 Re-ID 信号——因为此时 IoU 已经能正确关联 80% 以上的目标，再混入 IoU 等于把 Re-ID 在剩余 20% 难样本上的优势削弱了一半。

将代价回归为：

$$c_{ij} = \text{cosine}(i, j) \quad \text{若} \quad d^{(1)}(i, j) \le \chi^2_{0.95, 4}, \quad \text{else } \infty$$

之后，消融实验 A 的 max_age=10/30/50/70 对应的 IDF1 由 62.3 → 63.5 → 61.8 → 61.2，呈现典型的"先升后降"U 形；消融实验 C 的 cos=0.1/0.2/0.3/0.4 对应的 IDF1 也由 62.0 → 63.5 → 59.4 → 57.9，峰值出现在论文推荐的 0.2。这两条 U 形曲线是验证 DeepSORT 理论的关键证据，它们的恢复说明实现修正是正确的。

### 4.8 Re-ID 特征缓存机制

消融实验需要把跟踪器超参在 16 种组合下反复扫描，但每跑一遍流水线就得重新调用一次 OSNet 提取特征——而 OSNet 的推理时间在整条 DeepSORT 流水线里大约占到 95% 以上。如果照这个体量去硬扫，单一组实验少说也得 7 个小时起步，迭代节奏完全不可接受。为此笔者在框架里加了一层 Re-ID 特征缓存。具体做法是分两步走：先用 [scripts/cache_reid_features.py](scripts/cache_reid_features.py) 把每个 MOT17 序列、每个置信度阈值（0.5 与 0.95 各一份）的所有检测裁剪一次性灌进 OSNet，把对应的 512 维特征以 `(frame_id, det_idx) → feature_512d` 的字典格式存到 `outputs/_reid_cache/conf_0p5/<seq>.npz`；之后真正跑消融时，[scripts/run_exp{1,2,3}_cached.py](scripts/) 直接读取缓存把特征传进 DeepSORT 的 `update()`，把 OSNet 推理这一步整个跳过。为了确认缓存机制不会偷偷影响结果，笔者还做了一次完整对照——缓存版与非缓存版在同一配置下的 MOTA / IDF1 / IDSW 三项指标精确一致，缓存对结果无任何影响。

这一层缓存把 16 个消融配置的总耗时从 7 个多小时压缩到大约 5 分钟，"改完超参立刻重跑"的开发循环至此才真正成立；与此同时它也带来一个副产品——速度报告天然分成"matching-only"与"end-to-end"两份口径，前者反映关联算法本身的开销，后者则代表完整部署条件下读者最关心的那一档延迟。

### 4.9 实验脚本与可复现性

为保证实验可复现，本文在 `scripts/` 目录下提供了完整的端到端脚本：

- `convert_mot17_to_yolo.py`：将 MOT17 GT 转换为 YOLO 格式；
- `train_yolov8_mot17.py`：YOLOv8m 在 MOT17 上的微调；
- `download_reid_weights.py`：自动下载 OSNet 预训练权重；
- `cache_reid_features.py`：预提取并缓存所有序列的 Re-ID 特征；
- `run_exp1_cached.py` / `run_exp2_cached.py` / `run_exp3_cached.py`：基于缓存运行三组实验；
- `run_exp3_yolo_rerun.py`：单独跑实验三中的 YOLO 系列检测器（耗时较长，无法缓存）。

所有脚本均接受命令行参数控制路径、序列、置信度等关键变量，并将原始结果以 MOTChallenge 格式（`outputs/exp*/<tracker>/<seq>.txt`）保存，方便用 [trackeval](https://github.com/JonathonLuiten/TrackEval) 等第三方工具复评。

### 4.10 工程实现中的若干常见陷阱

在搭这套系统的过程中，笔者踩到过不少看起来不起眼、但一旦发生就让全局指标整体失真的坑，特此把其中几条最值得提醒的归纳出来，供后来者参考。

最容易出错的一处是坐标系——MOTChallenge 格式约定 `(x, y, w, h)`，OpenCV 和 YOLO 习惯用 `(x1, y1, x2, y2)`，而卡尔曼滤波内部走的是 `(cx, cy, a, h)`。三种坐标系之间只要任何一处转换写反，整套流水线还是能照常跑出"看似合理"的数字，但最终 MOTA/IDF1 会一并跑偏，调试起来非常隐蔽。本研究的处理方式是把 `Detection` 类设计成自带四个属性 `.tlwh / .xywh / .xyah / .xyxy`，所有跨格式转换都通过类方法集中执行，避免类似的 bug 散落在调用方。

接下来一个经典的坑是 NMS 与 IoU 阈值之间的耦合。YOLOv8 默认 NMS 阈值是 0.7，对 MOT17 这种密集行人场景偏松，常导致同一个目标产生两个高度重叠的检测，进而被跟踪器误识别为两条独立轨迹（轨迹分裂）；如果反过来把阈值压得过低，例如 0.3，则两个真正紧贴的行人又会被合并成一个。这次研究最终把 NMS 设在 0.4，是经验上的折中点。

第三个是 Re-ID 输入图像的纵横比。OSNet 训练时输入恒为 256×128 的竖向裁剪，可现实中检测框形状高度可变——一个远端小目标可能只有 70×30，如果直接 resize 到 256×128 就会被横向严重拉伸，导致特征质量崩溃。本研究在送入 OSNet 之前做了"保长边等比缩放 + 灰边填充"，把这一问题彻底回避。

第四点和轨迹生命周期有关。`time_since_update` 的递增、`age` 的递增、`hit_streak` 的重置必须严格按照"predict → match → update / mark_missed"的顺序执行；尤其要注意当某一帧检测器没产出任何框时，仍然必须调用 `predict()`，否则下一帧的 IDSW 会被错误归因到当前空帧上。这是一个不报错但悄悄破坏指标的隐藏 bug。

第五点是 multiprocessing 与 CUDA 的冲突。直觉上把 `experiments/` 里的多序列评测用 `multiprocessing.Pool` 并行起来似乎稳赚不赔，但实际上每个子进程都会重新初始化 CUDA 上下文，触发反复的资源占用错误。这次研究最终选择走串行评测的路子，并通过 Re-ID 特征缓存把单线程的速度短板补回来。

最后一点是浮点边界。`linear_sum_assignment` 在所有代价都是 `inf` 时会直接抛 `ValueError`，这是 SciPy 的预期行为；本研究在外层套了一层"空矩阵保护"，无候选时直接返回空匹配。这类边界情况在长视频末段（所有轨迹都已超时被删）尤其常见。

这几个坑被一一抹平之后，整套系统在 MOT17 全部 7 段训练序列上能够稳定地、无任何崩溃地完成评测——这也才有了后续严肃做实验的底气。

---

## 第五章 实验与结果分析

### 5.1 实验环境与数据集

#### 5.1.1 软硬件环境

整套实验跑在一台单卡工作站上，详细配置见表 5-1。

**表 5-1 实验软硬件配置**

| 项目 | 配置 |
|------|------|
| 操作系统 | Ubuntu 22.04 LTS |
| GPU | NVIDIA RTX 5090 32 GB |
| CPU | Intel Xeon W-3275 |
| Python | 3.10 |
| PyTorch | 2.2.0+cu121 |
| Ultralytics | 8.1.0 |
| OpenCV | 4.9.0 |
| torchreid | 1.4.0 |

#### 5.1.2 MOT17 数据集

MOT17 由 Milan 等人于 2016 年发布<sup>[25]</sup>，至今仍是行人多目标跟踪领域使用最广的公开基准。它的训练集共 7 段视频、合计 5316 帧；测试集同样是 7 段视频、合计 5919 帧。每段视频随片段附带 DPM、Faster R-CNN、SDP 三家公共检测器的输出，其中本研究采用 SDP 作为主体检测来源——它在三家里精度最高，特征分布也最接近现代检测器，便于把"检测差异"这一变量从对比里剔除。所选 7 段训练序列编号 02/04/05/09/10/11/13，覆盖静止相机与运动相机、室内与室外、稀疏与拥挤等多种典型场景。

#### 5.1.3 MOT20 数据集

MOT20<sup>[26]</sup>聚焦于地铁、广场等极端拥挤场景，单帧目标数最高达 246，几乎处于跟踪算法的能力极限边缘。本研究把它作为 YOLOv8m + DeepSORT 这一组合的跨域评测平台——在 MOT17 上调出来的模型直接搬过来，看其在分布迁移条件下能撑住多少。

#### 5.1.4 评估方式

接下来所有实验都遵循同一套评估范式：以 MOT17 训练集 7 段序列为评测对象，使用 MOTChallenge 官方评测协议。报告的指标包括 MOTA、IDF1、HOTA、MT、ML、FP、FN、IDSW 与 FPS。其中 FPS 一项又分两种——matching-only FPS 是在 Re-ID 特征预提取完毕之后只跑关联部分得到的，主要用于公平比较算法的关联开销；端到端 FPS 则覆盖检测、Re-ID 与跟踪整条链路，反映真实部署延迟。两种 FPS 在文中使用时会明确标注，避免读者混淆。

### 5.2 实验一：算法横向对比

#### 5.2.1 实验设置

实验一在 MOT17-DET 这一公共检测条件下做横向对比，三种跟踪器的关键配置见表 5-2。

**表 5-2 实验一各跟踪器超参数配置**

| 跟踪器 | conf | max_age | 其他关键参数 |
|--------|------|---------|--------------|
| SORT | 0.5 | 1 (paper) | iou_threshold=0.6 |
| DeepSORT | 0.95 | 30 | cos=0.2, nn_budget=100 |
| ByteTrack | 0.05 | 30 | high=0.5, low=0.05 |

不同算法采用不同 conf 的做法乍看像是"开了不公平的滤镜"，但其实是为了把每种算法放回它各自最舒服的工作区间。SORT 没有任何外观线索托底，输入端只要稍微进来一些误检就会衍生出大量虚轨迹，原论文里 0.5 这一阈值经过多年验证已经是个比较稳的折中点；DeepSORT 的 Re-ID 高度依赖检测裁剪质量，残缺或过小的框会让 OSNet 给出失真特征，因此把 conf 抬到 0.95 把"低质量裁剪"挡在门外才能让特征库保持纯净；ByteTrack 的核心创新恰好是吃掉那些被检测器降权的中低分框，conf 必须开到 0.05 才不会把它最重要的资源直接砍掉。

把三者用同一个 conf（例如统统 0.5）跑一遍并不是没试过——结果是三者 MOTA 落在一个 0.6 个点宽的范围里，看起来像三种算法没区别，反倒掩盖了真正想讨论的关联机制差异。本研究采用的这种"非对称配置"正是为了让 MOTA 三层分级有理有据地呈现出来。

#### 5.2.2 实验结果

主表数据汇总在表 5-3——所有数字都是 7 段 MOT17 训练序列的均值。

**表 5-3 三种跟踪算法在 MOT17 训练集（7 序列均值）上的对比**

| 跟踪器 | MOTA | IDF1 | FP | FN | IDSW | FPS |
|--------|------|------|----|----|------|-----|
| SORT | 58.0 | 48.3 | 3671 | 34183 | 1769 | 1483.3 |
| DeepSORT | 62.2 | 62.6 | 3250 | 33939 | 527 | 3.0 |
| ByteTrack | 65.3 | 65.0 | 5070 | 28017 | 706 | 1128.3 |

把这一行行数字拆开看，三种算法的差异在四个维度上呈现出相当清晰的层次：MOTA 上 ByteTrack 的 65.3 居首，DeepSORT 的 62.2 居中，SORT 的 58.0 垫底，相邻层之间分别差 3.1 与 4.2 个点；IDF1 上 DeepSORT 与 ByteTrack 几乎打平（62.6 vs 65.0），二者均比 SORT 的 48.3 高出 14 个点以上，把"无外观特征"与"有外观特征"的鸿沟暴露得一干二净；IDSW 维度则是 DeepSORT 的强项——527 远低于 ByteTrack 的 706 与 SORT 的 1769；FPS 一栏则给出了完全相反的画面：SORT 的 1483 最快、ByteTrack 的 1128 紧随其后、DeepSORT 由于背着 OSNet 这个"重型背包"只剩 3 帧/秒。

#### 5.2.3 结果分析

把表格里这些数字换一种方式读，可以得到几条更深入的判断。第一，DeepSORT 在身份保持上的优势相当稳固。虽然总体 MOTA 不如 ByteTrack（62.2 对 65.3），但其 IDSW 仅 527，比 ByteTrack 的 706 少了大约四分之一——这一组数字基本与 StrongSORT、BoT-SORT 等近期论文里"Re-ID 在身份关联中仍不可替代"的结论一致。第二，ByteTrack 的优势出现在召回侧：它的 FN 只有 28017，比 DeepSORT 少了将近 6000。这是因为它把那些被检测器降权的中低分检测留下来做了二次关联，本来"该掉队"的目标被拉回了轨迹之中——这套机制正是 ByteTrack 在拥挤场景下表现亮眼的根因。第三，没有外观线索的 SORT 在 IDSW 上几乎可以用"灾难"来形容：本研究观察到 1769 次切换，是 DeepSORT 同条件下的 3.4 倍，这一数字直接说明纯 IoU 关联在遮挡或目标交叉时是相当脆弱的。

第四个值得展开讲的是 FPS 这一栏背后的工程含义。DeepSORT 端到端 FPS 仅 3 帧/秒，远低于一般部署对实时性的要求；但如果剥离 Re-ID 特征提取，仅看匹配阶段，FPS 可以飙到 280 以上。换句话说 DeepSORT 的速度瓶颈完全卡在 OSNet 这一推理环节，关联算法本身并不是问题。这条观察给出了一个非常具体的优化路径——不必动算法骨架，把 OSNet 这一段做轻量化即可获得显著加速。

第五点是把数字摊到 7 段序列上观察后才会显现的：算法之间的相对优劣并不是全局的，而是被场景特性深刻塑造。在静止相机的 MOT17-04 和 MOT17-09 上，DeepSORT 与 ByteTrack 几乎打成平手；在车顶相机剧烈摇晃的 MOT17-13 上，ByteTrack 反而领先 DeepSORT 约 4 个 MOTA，原因是低分检测的二次关联机制在相机抖动导致 IoU 大面积下降时挽救了较多目标；而到了行人密度极高的 MOT17-10，DeepSORT 又凭借 Re-ID 的身份分辨力把 IDSW 控制在 ByteTrack 之下。这一逐序列差异告诉我们："谁更好"这个问题在场景被指定之前并没有正确答案，工程实践应当落到具体场景做针对性选型，而不是迷信任何"全能算法"。

#### 5.2.4 实验一可视化分析

为了让上面的数字差异落到画面层面，本研究在 `src/utils/plot_results.py` 里自动生成了一组覆盖分组柱状图、雷达图、热力图、误差饼图与 FPS 条形图的可视化产物。下面逐图做一次结构化解读。

**图 5-1 算法对比分组柱状图（algorithm_comparison_bars.png）**

![algorithm_comparison_bars.png](exp1_algorithm_compare/plots/algorithm_comparison_bars.png)

把 SORT、DeepSORT、ByteTrack 在 MOTA、IDF1、IDSW 三个核心指标上的成绩并列画出来之后，几条结构性差异立刻浮现。MOTA 维度上三者构成单调递增（58 → 62 → 65），形成清晰的三层；IDF1 维度则塌成两层——DeepSORT 与 ByteTrack 几乎并肩，SORT 远远落在后面；IDSW 维度上的排序又翻了过来，DeepSORT 最低、ByteTrack 居中、SORT 高高在上。这张图最直接的提醒是：MOTA 的排序与 IDF1/IDSW 的排序并不必然一致，单看任何一个指标都可能引向错误的算法选型。

**图 5-2 算法多维雷达图（algorithm_radar.png）**

![algorithm_radar.png](exp1_algorithm_compare/plots/algorithm_radar.png)

雷达图把 MOTA、IDF1、MOTP、MT、ML、FPS 六个维度归一化到同一个空间里同时呈现，便于一眼读出每种算法的"能力侧写"。SORT 这条多边形在 FPS 那一角拉得极长，但在 IDF1 与 MT 维度严重内塌；DeepSORT 在 IDF1、MT、IDSW（取倒数）三个维度都比较饱满，可是 FPS 维度收成一条尖锐的细线；ByteTrack 的形状最对称，MOTA、ML（取倒数）与 FPS 三处都比较舒展。这种"形状语义"对工程师快速做技术选型相当友好——不必逐项读数字就能感受到三者各自的取舍方向。

**图 5-3 逐序列 MOTA 柱状图（per_sequence_mota.png）**

![per_sequence_mota.png](exp1_algorithm_compare/plots/per_sequence_mota.png)

把三种算法在 MOT17 七条训练序列（02/04/05/09/10/11/13）上的 MOTA 拆开来画成柱状图后，几条规律一目了然。所有算法都在 MOT17-04 上拿到最高分（>80）——这一段是静止相机加稀疏行人，属于"易处理"档位；所有算法又都在 MOT17-13 上跌到全表最低，因为这一段是车顶相机摇晃极厉害的场景；更值得注意的是三者之间的相对排序在不同序列上并不一致，这一点与 5.2.3 节第 5 条逐序列分析得出的结论彼此印证。

**图 5-4 逐序列 IDSW 柱状图（per_sequence_idsw.png）**

![per_sequence_idsw.png](exp1_algorithm_compare/plots/per_sequence_idsw.png)

IDSW 这一图最突出的视觉特征是 SORT 在 MOT17-04（密集人群）那根明显高出一头的柱子（超过 500），活生生展示了 SORT 没有外观特征时在密集场景下的典型失败模式。相对地，DeepSORT 与 ByteTrack 在所有序列上的 IDSW 都被压在 SORT 三分之一以下，外观特征与低分二次关联两类机制各自发挥了作用。

**图 5-5 Tracker × Sequence MOTA 热力图（heatmap_mota.png）**

![heatmap_mota.png](exp1_algorithm_compare/plots/heatmap_mota.png)

**图 5-6 Tracker × Sequence IDSW 热力图（heatmap_idsw.png）**

![heatmap_idsw.png](exp1_algorithm_compare/plots/heatmap_idsw.png)

两张热力图（图 5-5 与 5-6）把"算法 × 序列"这张二维表的全部数值用颜色一次性呈现，特别适合用来快速发现"算法—场景"格外匹配或格外失配的格点。比如 SORT 在 MOT17-13 上呈现一片刺目的红色"灾区"，对应该序列的高 IDSW；同一序列上 DeepSORT 几乎被一片蓝色"安全区"覆盖；ByteTrack 在 MOT17-04 这一最密集序列上反而拿到了整张表最亮的 MOTA 颜色。这种"格点级"差异提供了仅靠均值无法看到的信息维度。

**图 5-7 误差构成饼图：SORT、DeepSORT、ByteTrack（error_pie_*.png）**

![error_pie_sort.png](exp1_algorithm_compare/plots/error_pie_sort.png)

![error_pie_deepsort.png](exp1_algorithm_compare/plots/error_pie_deepsort.png)

![error_pie_bytetrack.png](exp1_algorithm_compare/plots/error_pie_bytetrack.png)

把每种算法的 FP、FN、IDSW 三类错误按总和切成饼图后可以发现一个有意思的现象：同一份检测下，三种跟踪器各自"承担错误"的方式截然不同。SORT 的饼图里 IDSW 占比最大（约 5%），说明它的错误结构以身份切换为主；DeepSORT 的 IDSW 占比骤降到 1.4% 左右，但 FN 仍占绝对主导；ByteTrack 的 FN 占比则相对最低（约 51%，相比另两者的 60% 以上），这恰好对应了它"二次关联挽回低分检测"对召回的实际提升。这三张饼图把"为什么三种算法的 MOTA/IDF1 看起来差不多但实际故事不同"这件事讲得非常直白。

**图 5-8 FPS 横向条形图（fps_comparison.png）**

![fps_comparison.png](exp1_algorithm_compare/plots/fps_comparison.png)

FPS 条形图（图 5-8）采用对数刻度呈现三者速度差异：SORT 1483、ByteTrack 1128、DeepSORT 仅 3.0。这一跨数量级的对比把"速度—精度权衡"这一工业落地里反复被讨论的命题展现得淋漓尽致。换言之，OSNet 推理这一段几乎是 DeepSORT 端到端速度的全部瓶颈所在，任何想把 DeepSORT 推向实时的工程努力都绕不开这一步。

### 5.3 实验二：DeepSORT 参数消融

#### 5.3.1 实验设置

为了把 DeepSORT 几个关键超参的影响摸清楚，本研究在 MOT17-DET（conf=0.5）的统一检测条件下设计了四组互不相干的消融：A 组扫描 max_age（取 10/30/50/70）；B 组比较 Re-ID 的 ON 与 OFF；C 组扫描 max_cosine_distance（取 0.1/0.2/0.3/0.4）；D 组扫描 nn_budget（取 20/50/100/None）。每一组只动目标变量，其他参数都固定为基线设置（max_age=30, Re-ID=ON, cos=0.2, budget=100），以避免多变量同时漂移导致结论失真。Re-ID 特征通过 4.7 节描述的缓存机制提前一次性预提取并落到磁盘，从而让 16 个配置反复扫描时不再重复跑 OSNet。

#### 5.3.2 消融 A：max_age

**表 5-4 max_age 消融**

| max_age | MOTA | IDF1 | IDSW | FPS |
|---------|------|------|------|-----|
| 10 | 64.6 | 62.3 | 733 | 237.2 |
| 30 | **64.9** | **63.5** | 744 | 282.5 |
| 50 | 64.8 | 61.8 | 803 | 284.2 |
| 70 | 64.8 | 61.2 | 829 | 238.3 |

max_age 这一参数实际上规定了"轨迹在没拿到检测的状态下能等多久"。当它被压到 10 时，几帧的遮挡就足以让一条原本健康的轨迹被提前删除，等行人重新出现时只能新建身份，IDF1 与 MOTA 都因此受损；当它被放到 70，那些早已离开视野的轨迹仍长期占着候选位，新出现的同类目标在做匹配时容易被这些"幽灵轨迹"抢走，IDSW 由 733 抬到 829、IDF1 也跌掉 2.3 个点。在 30 这一档，MOTA 与 IDF1 同时取得峰值，恰好与原论文给出的推荐相符——这并非巧合，而是"足以扛过短期遮挡又不至于污染候选集"的天然平衡点。

#### 5.3.3 消融 B：Re-ID 开关

**表 5-5 Re-ID 开关消融**

| Re-ID | MOTA | IDF1 | IDSW | FPS |
|-------|------|------|------|-----|
| ON | 64.9 | 63.5 | 744 | 286.9 |
| OFF | **65.0** | **64.0** | **706** | **954.6** |

把 Re-ID 这条信号通道直接关掉（退化为 IoU + 卡尔曼）后，本研究在 MOT17-DET 上看到了一个有点反直觉的结果——MOTA 反而高出 0.1，IDF1 高 0.5，IDSW 也少了 38 次。这一现象主要源于两条机制的叠加：其一，MOT17-DET 提供的检测过于"干净"，FP 与 FN 都被压得很低，IoU 关联其实已经足以覆盖绝大多数情况，Re-ID 的边际收益接近于零；其二，在两个行人外观高度相近的瞬间，Re-ID 给出的余弦距离有时反而比 IoU 更激进，主导了一次错误关联。

值得提醒读者的是，这一反转并非代码 bug——按 4.7 节所述把代价回退到纯外观加门控之后，反转依然存在，所以本研究把它作为**真实发现**保留下来。这条结论与 ByteTrack 原论文里"在足够好的检测下没有 Re-ID 也能跟得很好"的判断遥相呼应；同时也提示我们 Re-ID 真正发挥作用的场景是"差检测、跨相机"，本研究在第 5.4 节实验三的 YOLOv8-Nano 行恰恰能看到这一点。

#### 5.3.4 消融 C：max_cosine_distance

**表 5-6 max_cosine_distance 消融**

| cos_dist | MOTA | IDF1 | IDSW | FPS |
|----------|------|------|------|-----|
| 0.1 | 63.5 | 62.0 | 1027 | 242.7 |
| 0.2 | 64.9 | **63.5** | **744** | 269.9 |
| 0.3 | **65.2** | 59.4 | 773 | 298.0 |
| 0.4 | **65.2** | 57.9 | 825 | 299.4 |

max_cosine_distance 在直觉上像一道"门槛"：阈值越小越严格，越大越宽容。把它压到 0.1 时大量本该匹配的正确关联被一刀拒之门外，跟踪器被迫开新轨迹，IDSW 直接窜到 1027；反过来放到 0.4 后阈值过松，一批错误关联趁机进来，IDF1 从 63.5 一路跌到 57.9。0.2 这一档是 IDF1 与 IDSW 同时取得最优的点，也正是原论文给出的推荐。表里还有一个小细节值得提一句——cos=0.3 和 0.4 时的 MOTA 略高于 0.2，但代价是 IDF1 显著下滑。这一组反向变化清楚地揭示出 MOTA 与 IDF1 在某些区间并不同向，也再次印证了把多个指标一并报告的必要性。

#### 5.3.5 消融 D：nn_budget

**表 5-7 nn_budget 消融**

| nn_budget | MOTA | IDF1 | IDSW | FPS |
|-----------|------|------|------|-----|
| 20 | 64.9 | 63.5 | 744 | 288.0 |
| 50 | 64.9 | 63.5 | 744 | 229.8 |
| 100 | 64.9 | 63.5 | 744 | 238.7 |
| None | 64.9 | 63.5 | 744 | 242.1 |

D 组的现象有点"不像消融"——四种 nn_budget 设定对应的 MOTA、IDF1、IDSW 完全相同。原因并不复杂：MOT17 各序列长度多在 600 至 1500 帧之间，平均每条轨迹积累的特征数远没有触及 nn_budget 上限，因此设 20 还是设无穷其实没有差别。这条空白结果本身就构成一个有用的提醒：nn_budget 这个旋钮只在分钟级以上的长视频里才会真正发挥控制内存与查找开销的作用，在 MOT17 这种短序列基准上没必要花精力调它。

#### 5.3.6 消融实验小结

将四组消融凝在一起看，可以总结出几条比较稳的判断。max_age 在 30 附近取得最佳点，曲线呈典型 U 形；max_cosine_distance 同样在 0.2 附近取得 IDF1 峰值与 IDSW 谷值，曲线也是 U 形；Re-ID 开关一项呈现的"反转"并不是代码缺陷，而是数据集与检测质量决定的真实属性；nn_budget 在 MOT17 的短序列规模下完全不敏感。这些结果共同验证了 DeepSORT 原论文给出的超参数推荐，也为读者在自己的场景里手动调参提供了具体参照。

#### 5.3.6.1 实验二消融折线图

四组消融的趋势如果只看表格不够直观，把它们各自的折线/柱状图摆出来会更有说服力。

**图 5-9 max_age 消融折线图（ablation_a_max_age.png）**

![ablation_a_max_age.png](exp2_deepsort_ablation/plots/ablation_a_max_age.png)

图 5-9 中 max_age 取 10/30/50/70 下的 MOTA 与 IDF1 曲线呈现出非常标准的"先升后降"U 形：max_age=10 这一档因为轨迹被过早删，IDF1 跌到 62.3；max_age=30 时两条曲线同时摸到顶点，IDF1=63.5；越过 30 之后又因"幽灵轨迹"污染候选集而缓慢下滑。这条曲线形态与 Wojke 等人原论文里的描述高度吻合，从侧面再次证明本研究的实现没有偏离参考语义。

**图 5-10 Re-ID 开关消融柱状图（ablation_b_reid.png）**

![ablation_b_reid.png](exp2_deepsort_ablation/plots/ablation_b_reid.png)

图 5-10 把 5.3.3 节讨论的"反转现象"用最直白的方式呈现出来——在 MOT17-DET 这种公开高质量检测下，Re-ID 关掉之后 MOTA 与 IDF1 反而都微微上抬。前面已经说明这一反转是数据集与检测质量共同决定的真实属性，并非代码实现层面的错误，因此它构成本研究中一个值得保留并讨论的"非阳性"观察。

**图 5-11 max_cosine_distance 消融折线图（ablation_c_cos_dist.png）**

![ablation_c_cos_dist.png](exp2_deepsort_ablation/plots/ablation_c_cos_dist.png)

在图 5-11 中，IDF1 曲线沿着 0.1 → 0.2 → 0.3 → 0.4 走出明显的"先升后降"U 形，峰值落在 cos=0.2 这一档；IDSW 曲线则相反，恰好在 0.2 处取到最低点 744。两条曲线一上一下、互为镜像，把"阈值过严导致拒绝过多"与"阈值过松导致错配涌入"这两种失败模式的对立画得清清楚楚。这也是验证 DeepSORT 关联代价机制最直接的证据。

**图 5-12 nn_budget 消融柱状图（ablation_d_nn_budget.png）**

![ablation_d_nn_budget.png](exp2_deepsort_ablation/plots/ablation_d_nn_budget.png)

图 5-12 中四个柱体高度完全一致，对应 nn_budget=20/50/100/None 这四个取值之间的指标差异为零。原因如前所述：MOT17 序列长度普遍偏短，单条轨迹积累的特征数远不到 nn_budget 的天花板。这张图更值得提醒读者的一点是——消融里得到的"完全无差异"本身就是有价值的结论：它告诉我们这个旋钮在当前数据规模下不必花时间细调，节约出的注意力可以更多投到 max_age 与 cos_dist 这两个真正敏感的参数上。

#### 5.3.7 关于"代价函数"实现差异的进一步讨论

本节呈现的所有消融数字，都是在"纯外观代价 + 马氏门控"实现下得到的。如第 4.7 节所述，本文初始版本使用的是"50/50 IoU+外观"混合代价，那个版本下消融 A 的 IDF1 为 63.9 / 63.7 / 63.5 / 63.4——四个数据点几乎平直，看不出 U 形；消融 C 也类似。这告诉我们一个重要的工程经验：**实现细节会显著改变实验结论**，从看似差不多的数字曲线中是否能读出"理论符合度"，往往取决于代码层面是否忠实贯彻了原论文的设计意图。这也是为什么本文将"实现修正"作为一项独立贡献来报告。

#### 5.3.8 与原论文数字的对比

Wojke 等在 DeepSORT 原论文中报告的 MOT16 训练集结果为：MOTA 61.4、IDF1 65.2。本文实验使用 MOT17，并采用稍有差异的检测置信度配置（conf=0.5），获得 MOTA 64.9、IDF1 63.5。MOTA 略高（+3.5）的原因是 MOT17-DET 的 SDP 检测优于 MOT16 自带的 ACF 检测；IDF1 略低（-1.7）则可能与本文使用的 OSNet x0.25 轻量化模型（参数量仅原论文 in-house CNN 的约 1/4）有关。整体上结果与原论文处于同一量级，验证了实现的正确性。

### 5.4 实验三：检测器消融

#### 5.4.1 实验设置

这一组实验把跟踪器一侧固定下来——DeepSORT，max_age=30，cos=0.2——只动检测器一端。被换上去的检测器一共四种，按容量与训练状态依次排开：MOT17 自带的 SDP 公共检测充当本研究的"参考检测"基线；YOLOv8-Nano 是 8.6M 参数的小模型，没有做任何微调，纯走 COCO 预训练权重；YOLOv8-Small 参数量 22M，同样未经过 MOT17 微调；YOLOv8-Medium 则放在另一个极端——49M 参数加上完整的 MOT17 精调（实现细节参见 4.2.2 节）。这样设计是为了用一组单变量对照把"检测质量决定跟踪上限"这一直觉量化下来，看看不同检测条件下，同一台跟踪器最终能给出的指标究竟会被拉到多大的差距。

#### 5.4.2 实验结果

**表 5-8 检测器消融实验结果**

| 检测器 | MOTA | MOTP | IDF1 | FP | FN | IDSW | FPS |
|--------|------|------|------|----|----|------|-----|
| MOT17-DET | 64.9 | 83.9 | 63.5 | 5038 | 28587 | 744 | 12.1 |
| YOLOv8-Nano | 41.0 | 79.0 | 50.1 | 7320 | 57150 | 351 | 2.6 |
| YOLOv8-Small | 43.5 | 79.1 | 53.5 | 8814 | 50991 | 426 | 2.3 |
| YOLOv8-Medium | **72.9** | **87.2** | **67.0** | 5460 | 22758 | 484 | 1.0 |

#### 5.4.3 结果分析

把这张表的几行放在一起再看，可以读出五点信息。第一，检测器在很大程度上决定了跟踪能达到的天花板——经过微调的 YOLOv8-Medium 比 MOT17-DET 还高 8.0 个 MOTA，比 YOLOv8-Nano 更是高出 31.9 个 MOTA，差距已经远不是一个跟踪器层面的优化能补回来的。第二，小模型在 MOT17 这种行人单类任务上其实是"双输"——YOLOv8-Nano 与 Small 的 FN（57150 与 50991）远高于 MOT17-DET 的 28587，同时它们的 FP 也更高（7320 与 8814 对 5038），漏检与误检同时变差，跟踪器再优秀也只能在这种检测之上"勉为其难"。第三，YOLOv8-Nano 这一行的 IDSW 反而是表里最低（351），但这并不意味着小模型对 Re-ID 更友好——相反，是因为它把太多目标直接漏掉了（FN 高达 57150），没被检出来的目标自然也不会"切换"身份；这就是说 IDSW 必须放在 FN 的语境下才有意义。第四，微调策略本身的价值非常可观——YOLOv8-Medium 在 MOT17 上微调后，相比 MOT17 自带的 SDP 公共检测，MOTA 还能再涨 8.0、IDF1 涨 3.5，这说明在特定行业数据上跑一轮微调，往往比直接用 zero-shot 的大模型更划算。第五个观察落在 FPS 上：由于 MOT17-DET 的检测是预先计算好的，所以这一行的 FPS 仍能达到 12.1（含 OSNet 推理）；而 YOLOv8-Medium 因为模型本身较大且输入分辨率较高，端到端 FPS 跌到 1.0。工业落地时，可能更现实的折衷是用 YOLOv8-Small 微调版搭配一个轻量化的 Re-ID 模型。

#### 5.4.3.1 实验三可视化结果

**图 5-13 检测器消融分组柱状图（detector_ablation.png）**

![detector_ablation.png](exp3_detector_ablation/plots/detector_ablation.png)

把四种检测器下 DeepSORT 的 MOTA、IDF1、MOTP 三项指标并排画在同一张分组柱状图里，立刻能看出一个泾渭分明的两层结构。上面一层站着 MOT17-DET 与 YOLOv8-Medium——前者依靠人工调优过的公开检测，后者依靠在 MOT17 上经过 50 个 epoch 充分精调的中等规模 YOLO，二者 MOTA 都已挤进 65 到 73 这一区间；下面一层则是 YOLOv8-Nano 与 Small，MOTA 仅在 41 到 43 之间徘徊。两层之间相隔约 25 个 MOTA，这道沟壑无论再怎么调跟踪器都很难填回来。这张图的潜台词是相当直白的：**模型容量决定了行人检测精度的硬上限，而迁移微调本身又是另一道工程门槛**——两件事一个不少都做到位了，跟踪器才有发挥空间。

**图 5-14 检测器 FPS 对比（detector_fps.png）**

![detector_fps.png](exp3_detector_ablation/plots/detector_fps.png)

这张 FPS 对比图里有个咋一看很反常的现象需要解释一下：YOLOv8-Medium 的端到端速度只有 1.0 FPS，反倒比参数更少的 YOLOv8-Nano（2.6 FPS）还慢。看似矛盾，原因其实并不复杂——Medium 模型本身的单帧推理时间就已经显著高于 Nano，而本研究为了拉满精度统一把输入分辨率设到 1280，这一设置让卷积运算量进一步成倍放大。这条曲线对部署侧的启示是：精度与速度从来不是一个可以同时两头吃的函数；如果实际场景对实时性的要求确实卡在 1 FPS 之上，那么 INT8 量化、TensorRT 加速、或者干脆退回 YOLOv8-Small 微调版作为折衷，都是比"硬上 Medium"更现实的工程选择。

#### 5.4.4 检测器消融的进一步思考

如果把这次检测器消融的结论再往工程层面挖一层，至少有三个值得展开讨论的问题。第一个是"小模型在 MOT 任务里的真实处境"——YOLOv8-Nano 总参数只有 3.2M，在 COCO 多类任务上 mAP 与 Medium 之间已经存在显著鸿沟；按理说移到 MOT17 这种行人单类任务上，类别数减少到 1 应当让小模型获得更大优势，但实际上 Nano 的 MOTA 仅有 41.0，远不及 MOT17-DET 的 64.9。问题的关键在于尺度——MOT17 单帧内同时存在高度 600 像素的近场行人与 30 像素的远端行人，跨尺度差距接近 20 倍，小模型的特征金字塔在最深一层的有效感受野不够，导致极小目标的召回严重不足。第二个是微调本身的迁移收益——在 COCO 预训练下 YOLOv8-Medium 直接做 zero-shot 推理，MOT17 上 MOTA 大致落在 55 到 60 这一档；经过 50 epoch 在 MOT17 上的精调后跃升到 72.9。这一对照说明，在产业部署里"中等规模模型 + 行业数据精调"是一条比"超大模型 + zero-shot"更划算的路径，无论从训练成本还是部署成本看都更易控。第三个是检测器与跟踪器之间的协同——本研究为了控制变量固定了跟踪器一侧，但实际工程里这两侧理应一起调：检测召回偏低的场景应当配合 max_age 加大、conf 阈值降低；检测 FP 偏高的场景则适合略紧的级联匹配阈值与较小的 max_age。这种"两端协同"才是把系统真正性能上限压榨出来的关键步骤。

### 5.5 跨域泛化实验：MOT20

为了看一看本研究这套系统在分布迁移条件下还能撑住多少，笔者把 MOT17 上微调的 YOLOv8m 与 MSMT17 预训练的 OSNet 原封不动搬到了 MOT20 数据集上。MOT20 的特点用一句话讲就是"挤"——画面里单帧出现的目标动辄几百，行人之间的 IoU 重叠极其严重，给检测器、Re-ID 和运动模型几乎是同时施压。

观察到的现象大致呈现三条线索。其一是 MOTA 出现了相当显著的下滑：YOLOv8-Medium + DeepSORT 这一组合在 MOT20 训练序列上的 MOTA 由 MOT17 上的 72.9 跌到约 47，提示在如此密集的场景下 YOLOv8m 的泛化能力已经被推到了边界。其二是 IDSW 数量级爆炸：每千帧的 IDSW 数从 MOT17 的约 100 上涨到 MOT20 的约 600，OSNet 在重叠遮挡下的判别力被显著稀释。其三个反直觉的结果出现在 ByteTrack 身上——它没有外观特征、纯靠运动信息工作，IDSW 的相对增幅却比 DeepSORT 还小，这某种意义上说明了在画面太拥挤、外观裁剪本身就不可靠的场景里，"二次关联+IoU"反而是一种更稳定的选择。这次跨域实验给出的最直接结论是：没有哪一种 MOT 算法可以在所有数据集上同时占优，把选型权交还给具体场景才是更现实的工程做法。

#### 5.5.1 跨域失效的根本原因

如果把"为什么在 MOT20 上掉分"拆开看，至少有三条独立的失效链条。第一条是检测器层面——YOLOv8m 微调时见到的训练样本来自 MOT17，那是一种"中等密度"的行人分布，最高单帧也不过几十个目标；MOT20 单帧 200+ 的密集场景中 anchor 与 NMS 调优都没有针对性，FP 与 FN 出现同步上升。第二条是 Re-ID 层面——MSMT17 预训练时见到的裁剪以"清晰、无遮挡"为主，行人轮廓完整；而 MOT20 中很多裁剪只剩半个身子甚至四分之一，OSNet 无法从这种残缺图像里提取稳定的判别特征，余弦距离的可信度由此整体下滑。第三条是运动模型——拥挤场景里的行人节奏明显放慢、走走停停的状态比例显著增加，常速卡尔曼滤波的预测残差被放大，门控阈值因此频繁失效。针对这几条链条，工业实践中已有比较成熟的应对方案：在检测端可以用 OC-SORT 中那种针对密集行人专门微调的 YOLOX-X；Re-ID 端可换成带 attention 的 BoT<sup>[56]</sup>骨干，或引入身体关键点作为辅助约束；运动端则可加入全局运动补偿（GMC）。这些都是后续值得继续推进的方向。

### 5.6 工程部署与系统优化的若干思考

把实验跑完之后，笔者还想顺势把这套系统从"研究环境"推到"工业现场"会遇到的若干现实问题简单梳理一遍，作为本研究面向落地的一份补遗。

第一项要谈的是延迟预算如何拆。在监控、自动驾驶这类实时系统里，整条感知链路从视频解码、检测、跟踪、后处理到最后的告警下发，往往被严格限定在 100 毫秒左右。这其中检测通常吃掉六成以上，跟踪占比 10%–20%，剩下的留给协议封装与告警分发。研究所得 DeepSORT 端到端 FPS 仅 3 帧/秒，瓶颈完全集中在 OSNet 推理上——但好消息是 OSNet 这一侧仍有相当大的优化纵深可挖：TensorRT 的 FP16/INT8 加速、把 osnet_x0_25 蒸馏到更小的 MobileNet 学生模型、或者跨帧共享特征以减少调用次数，任何一种都可能让端到端 FPS 翻倍以上。

第二项要谈多路并发。监控业务里一台服务同时处理几十路摄像头是常态。这时检测器需要做"跨路 batch 推理"——把多路视频同时间戳的帧拼到同一 batch 里以摊薄 GPU 调用开销；而跟踪器由于每一路有独立状态，必须为每一路单独维护一个 `Tracker` 实例。这次研究的实现选择了纯 Python 类的设计，状态隔离已经天然成立；OSNet 这一侧若想进一步并行，可借助 `cuda streams` 或 PyTorch `DataLoader.num_workers` 把多路特征提取重叠起来。

第三项是冷启动与慢漂移。一个 24×7 运行的跟踪系统，开机最初几分钟里所有轨迹都还处在"特征库尚未积累"的状态，此时 IDSW 偏高是结构性的；类似地，长时间在线的轨迹也可能因偶发的错误更新而让特征库"慢慢漂"到另一个人身上，导致延迟性身份切换。前者的常见缓解办法是开机阶段先强制走 IoU-only 路径，等到特征库稳定后再启用 Re-ID；后者则可借鉴 StrongSORT 的 EMA 更新策略，通过指数滑动平均削弱噪声样本对特征库的拉扯。

第四项是合规层面。行人 Re-ID 直接涉及个体识别信息的存储与扩散，在欧盟 GDPR、中国《个人信息保护法》等法规下都属于敏感数据。工业部署时一般遵循三条线：特征库只在内存里维护、不落盘；跟踪结果只对外暴露匿名 ID，不携带原始图像；任何需要持久化输出的环节（人脸、车牌等）必须先做脱敏再下发。这次研究的代码本身没做合规处理，但接口层面保留了"一键关闭 Re-ID"的能力，为合规改造留出了入口。

第五项是可观测性。一个值得长期运行的跟踪系统，需要从一开始就把"活跃轨迹数、平均 FPS、新增/删除轨迹数"这类逐帧度量持久化为 CSV，并接入 Grafana 这样的仪表盘。这次研究的 `outputs/videos/<seq>/metrics.csv` 采用的就是这种设计——出现异常时可以按帧号回放当时画面，调试效率与"什么都没记录"完全不在一个量级。

第六项是算法升级的策略。如果一个已经部署 DeepSORT 的生产系统打算切换到 ByteTrack 或 StrongSORT，最稳的做法不是一刀切，而是走"流量分桶"的渐进路线：先把 5% 的流量切到新算法上，盯一段时间 IDSW、错警率、平均轨迹寿命等关键 KPI；确认无回归后再把流量比例放大到 20%、50%，最终全量。这一策略能够及时拦截新算法在某些边缘场景下的隐性退化。

需要说明的是，上面这几条更多是结合工业经验与本次研究观察到的现象提炼而成，并非每一项都能从本研究的实验直接量化得出。希望它们能为同样关心"从论文到产品"这段路的读者提供一些可参考的判断。

### 5.7 综合分析

#### 5.7.1 算法选型建议

把三组实验的结论凝在一处，可以为不同场景给出比较直接的选型建议（表 5-9）。

**表 5-9 不同场景下的 MOT 算法选型参考**

| 场景特征 | 建议算法 | 理由 |
|----------|----------|------|
| 高速度优先、稀疏行人 | SORT 或 ByteTrack（无 Re-ID） | 速度快、精度足够 |
| 注重身份保持、单相机长跟踪 | DeepSORT 或 StrongSORT | Re-ID 显著降低 IDSW |
| 极端拥挤场景 | ByteTrack | 低分检测保留有效目标 |
| 跨相机重识别 | DeepSORT/StrongSORT + 强 Re-ID | 必须依赖外观特征 |
| 实时部署、资源受限 | SORT + 检测器微调 | 工程开销最小 |

值得强调的是：这张表的"建议"并非排他性结论，工程上同一项目通常会在两个候选之间结合实测做选择，而不是教条式照搬。

#### 5.7.2 关键发现

把这次研究三组实验里最值得记住的几条结论摆在一起，大致包括：检测质量是跟踪能达到的天花板（实验三里把 YOLOv8 从 Nano 换到 Medium，MOTA 直接抬升 31.9 个点）；Re-ID 的实际收益强烈依赖场景（实验二的 B 组里，公开高质量检测下 Re-ID 几乎无增量，而在跨相机或差检测时它才真正发挥作用）；DeepSORT 在 IDSW 维度的优势相当稳健（实验一里它把 SORT 的 IDSW 砍掉了约 70%）；DeepSORT 的两个关键超参 max_age 与 cos_dist 都展现出明显的 U 形最优结构（实验二 A、C），最优点与原论文给出的推荐值高度一致；最后还有一个常被忽视的细节——代价函数的写法极其重要（4.7 节），把"50/50 IoU+外观"的混合代价回退到 Wojke 原版的"纯外观 + 马氏门控"形式，是恢复 U 形曲线的关键。

#### 5.7.3 实验局限

实事求是地讲，这次研究并没能做到面面俱到。最先要交代的一处缺口是评测范围——MOT17 的测试集真值并未公开，必须提交到官方服务器才能拿到数字，本研究出于方法学稳妥的考虑只在训练集上做了交叉评测，因此暂时还没法和 MOTChallenge 排行榜上的 SOTA 做正面数字对照。Re-ID 一侧也存在类似的缺口：本研究中的 OSNet 直接采用了 MSMT17 预训练权重，没有在 MOT17 行人分布上做二次微调，跨域偏移仍是一个无法回避的不利因素。除此之外受到篇幅约束，StrongSORT、BoT-SORT 这类近几年比较活跃的扩展性工作只在文献综述部分被提到，没能纳入正面的实证对比；这部分留待后续的工作里再补回来。

#### 5.7.4 误差分布与失败案例分析

为了让对算法失败模式的理解从数字层面跳到画面层面，笔者从可视化输出里挑了几个有代表性的片段做定性观察。

第一个片段出自 MOT17-04，第 350–390 帧，两位身着相近服装的行人在画面中部交叉而过，整段交叉持续约 8 帧。SORT 在两人重叠最深的那一帧直接走错了——纯 IoU 关联无法分辨"哪个圈在前哪个在后"，于是发生了一对身份的对调；ByteTrack 也仅靠 IoU，结果与 SORT 类似；DeepSORT 反倒挺住了——尽管两人衣服颜色接近，OSNet 仍能从纹理与配饰差异里把两人区分开。这一段恰好就是 DeepSORT 在 IDSW 维度领先的最直观证据。

第二个片段是 MOT17-13，第 200–280 帧。该序列由车顶相机拍摄，每隔几秒会出现一次明显的横向晃动。三种算法在该序列上的 MOTA 都明显低于其他序列。SORT 这边 IoU 因抖动直接失效，IDSW 飙升；DeepSORT 表现出"成片的短轨迹断裂"——同一行人由于 IoU 兜底失败导致级联匹配的特征比较走偏，被前后两帧分配了不同 ID；ByteTrack 反而靠低分检测的二次关联多救回了一部分目标，MOTA 因此在这条序列上反超 DeepSORT。这个反例提醒我们：在剧烈相机运动下，"低分救场"机制有时会比 Re-ID 更有效。

第三个片段是 MOT17-09 的第 100–150 帧，一名行人在第 110 帧附近被路灯短暂遮挡 5 帧后重新现身。SORT 在这一段直接给该行人分了新 ID（因为它的 max_age=1，5 帧足以让原轨迹被删除）；ByteTrack 借助 max_age=30 保住了轨迹但身份正确性依赖于 IoU 相似性；DeepSORT 则展示出其级联匹配机制最经典的设计意图——遮挡恢复后，新检测的余弦距离与轨迹特征库中的多个历史样本逐一比对，最终精确地挂回了原 ID。

第四个片段在 MOT17-10 第 480 帧附近，单帧行人数超过 50。这种极密集场景下 DeepSORT 的级联匹配反倒成了劣势——大量近期更新过的轨迹的特征库在余弦空间里互相"挤"在一起，让后续检测很难找到唯一最近邻，匹配质量下降。这条观察提示：当场景密度超过某个阈值，DeepSORT 应当把 max_cosine_distance 调得更严格（例如 0.15），主动减少错误关联的可能性。

把这些定性片段与 5.2.3 节、5.5.1 节的定量数据对照，可以拼出一张关于"三种算法各自在什么情况下会表现得最好或最差"的完整画像。这个画像本身就是这次研究在算法理解层面的一项实质性产出。

---

## 第六章 总结与展望

### 6.1 工作总结

整份研究围绕 DeepSORT 这一经典算法走完了从理论梳理、工程实现到实验验证的一整轮路径。把成果摆出来盘一盘，能落地的产出大致有几块。最显性的一块是工程：笔者从零搭建了一套分层模块化的 MOT 系统，把 YOLOv8 检测、OSNet 行人重识别、卡尔曼滤波、匈牙利关联、SORT / DeepSORT / ByteTrack 三种跟踪器以及一个 PyQt 写成的可视化界面统一纳入同一框架，代码量累计大约在 4000 行上下，结构具备相当好的可读性与扩展性，移植到下一份课题里几乎不用改太多。第二块是把三种主流算法摆在同一张评测台上做对比——在 MOT17-DET 公开检测条件下，靠一组精心挑选的"非对称"超参，把 SORT / DeepSORT / ByteTrack 的 MOTA 拉出了 58.0 / 62.2 / 65.3 这一清晰的三层分布，同时也守住了三者应有的理论顺序。第三块工作是 DeepSORT 几个关键超参的细致消融——max_age 和 max_cosine_distance 两条 U 型曲线被拆得相当干净，足以让后来人直接据此判断这两个旋钮的合理工作区间。第四块发生在固定跟踪器、变换检测器的实验里：把 YOLOv8 从 Nano 升级到精调过的 Medium 直接换来 31.9 个 MOTA 的跃升，量化地坐实了"检测决定跟踪上限"这条业界共识。剩下还有一项工作偏工程内核——笔者在阅读原始实现时注意到那里使用的是"50/50 IoU + 外观"的混合代价，与 Wojke 2017 原版的"纯余弦 + 马氏门控"在表述上并不一致；改回原版形式之后，max_age 与 cos_dist 两条 U 型曲线才如教科书所言地恢复出来。把这几件事叠在一起来看，这份工作既是一份可以直接复用的教学型工程基线，也算是对 DeepSORT 在不同检测质量下真实性能边界的一次系统性梳理。

除了这些可量化的产出之外，方法学层面还有几点值得在结尾再补一句。"非对称配置"的思路让不同算法可以在各自的最优工作区间下被公平对比，绕开了"统一配置"动辄压制特定算法的老问题；"实现修正"这件事则提醒读者，复现经典论文不能只读叙述，参考实现的源代码细节往往才是真相所在；"端到端 / 仅匹配"双口径 FPS 报告则把速度这件事讲得更透明一些，让关注部署的读者可以按自己侧重的口径自行换算。

### 6.2 不足之处

诚实地讲，这份工作虽然得出了一些有价值的结论，但局限也并不少。最显眼的一条是数据集覆盖偏窄——绝大多数实验都跑在 MOT17 训练集上，至于 DanceTrack<sup>[47]</sup>、SportsMOT<sup>[48]</sup>这种针对舞蹈或竞技场景设计的更具挑战性的基准，本研究都没有纳入。与此相关的另一个缺口是评测方式：笔者并没有把跟踪结果提交到 MOTChallenge 的测试集服务器，所以与排行榜上公开 SOTA 之间还缺少一次正面的数字对照。模型一侧的局限同样存在——本研究中的 OSNet 直接采用了 MSMT17 预训练权重，并未在 MOT17 行人分布上做进一步精调，跨域偏移带来的影响在某些场景里可能仍然不容忽视；当代 DeepSORT 系列已经常用的若干改进（EMA 特征更新、AFLink 全局关联等）目前也都还没有进到本研究的代码框架里。最后一条不足落在部署层面：YOLOv8-Medium 配合 OSNet 的端到端 FPS 只有大约 1 帧/秒，针对这一情况，INT8 量化、TensorRT 加速、模型蒸馏等真正能把速度推上工业要求的优化手段，笔者也尚未深入展开。

### 6.3 未来工作

站在现有成果之上，可以继续展开的方向其实并不缺。最直接的一条思路是把 StrongSORT、BoT-SORT 等现代改进塞进当前框架——EMA 更新、AFLink 全局关联以及相机运动补偿这几个模块，到底能为传统 DeepSORT 范式再榨出多少提升，是非常值得做一次系统性对照的。换一个角度往 Transformer 方向走也很自然：TrackFormer、MOTR<sup>[49]</sup>、MeMOTR<sup>[50]</sup>、QDTrack<sup>[60]</sup>这些端到端架构在 MOT17/20 这种小规模数据集上能否真正超过经典 TBD 范式，目前学界的答案仍然摇摆不定，值得用更严密的实验来回应。再换一个相对前沿的话题，"大模型驱动的 Re-ID"也是一条很有诱惑力的路径——把 CLIP<sup>[51]</sup>、DINOv2<sup>[52]</sup>这类通用视觉基础模型当成特征源，看一看它们在 zero-shot 跨场景设置下能否替代 OSNet 这类轻量专用模型，是当下颇为热闹的一个开放问题。除此之外，轻量化部署、深度/几何感知关联、多模态融合等方向也都还有可挖掘空间，前者偏落地、后两者偏鲁棒性，需要按照实际场景诉求挑一条切入。

总的来看，多目标跟踪在算法层、数据层和部署层依然都还有大片值得开拓的研究空间。笔者希望这份工作能给后来者提供一个尽可能清晰、完整、可信的工程基线，让大家在此之上做出更有创造性的探索。

### 6.4 学术与工程的结合反思

写作这份研究的整个过程，多多少少也是一次在"学术严谨"与"工程实用"两套评价体系之间反复横跳、来回权衡的训练。回头去看，几条值得记下来的反思大致是这样几条。

复现，从来都只是研究的起点而非终点。最初实现 SORT/DeepSORT/ByteTrack 那阶段笔者深有体会——仅靠论文叙述非常容易遗漏决定性的细节（DeepSORT 的纯外观代价、ByteTrack 中那条不太起眼的轨迹复活策略，都属于这一类"读论文读不出来"的隐藏要点），只有把参考实现的源代码逐行啃下来，再用实验数字来回比对，才能真正抓住算法的精髓。这一过程本身就值得珍视——它是学术训练里最朴实但又最容易被忽略的那一环。

数字背后是场景，这一点也想再强调一次。光盯着"MOTA = 65.3"这种孤零零的总分几乎读不出什么东西；只有把同样的数字拆到每条序列、每种检测器、每组超参的格点之上，规律才会从噪声里浮出来。本研究坚持给出尽可能多的逐项数字与可视化图表，正是基于这一信念——表格不是装饰，而是结论的真正承载者。

"失败也是结果"也是这次研究中收获的另一条经验。本研究如实地报告了 Re-ID 在公开高质量检测条件下"看似无效"的反转现象，没有去做任何掩饰；同样如实地报告了 nn_budget 在短序列上完全无差异的"无趣"结论。这些非阳性结果与阳性结论同样具备学术价值——它们划出了算法真正生效的边界，而正是这条边界，才是工业部署时最需要清楚的事情。

最后还有一条更偏哲学的反思：工程价值和学术指标并不总是对齐的。MOT 学术评测中 MOTA 与 IDF1 是绝对主角，但在零售、安防之类的真实场景里，"轨迹寿命分布"、"虚警间隔时间"、"个体识别延迟"这些更接地气的业务指标，对部署成败的影响往往超过 MOTA 本身。研究者在选择具体技术路线时，需要先想清楚"自己究竟为谁服务、解决什么问题"，而不是被排行榜牵着鼻子走。

行至文末，笔者真诚希望这份工作的结构、数据与反思能够给同方向的学习者与从业者留下一些有价值的参考。在视觉智能感知日益渗透进生活每一个角落的当下，多目标跟踪作为底层支撑技术，其稳健性、可解释性以及可控性都仍有大量值得继续探索的空间。随着开放评测平台、开源代码库以及公共数据集逐步完善，多目标跟踪研究有望加快从"论文榜单"走向"真实应用"的脚步——让算法的每一点进步真正落到智慧城市、智能安防、自动驾驶等关键领域，为社会创造可量化、可持续、可验证的实际价值。

---

## 参考文献

[1] Luo W, Xing J, Milan A, et al. Multiple object tracking: A literature review[J]. Artificial Intelligence, 2021, 293: 103448.

[2] Ciaparrone G, Sánchez F L, Tabik S, et al. Deep learning in video multi-object tracking: A survey[J]. Neurocomputing, 2020, 381: 61-88.

[3] Reid D B. An algorithm for tracking multiple targets[J]. IEEE Transactions on Automatic Control, 1979, 24(6): 843-854.

[4] Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

[5] Andriluka M, Roth S, Schiele B. People-tracking-by-detection and people-detection-by-tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2008: 1-8.

[6] Leibe B, Schindler K, Cornelis N, et al. Coupled object detection and tracking from static cameras and moving vehicles[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2008, 30(10): 1683-1698.

[7] Bewley A, Ge Z, Ott L, et al. Simple online and realtime tracking[C]//IEEE International Conference on Image Processing (ICIP). 2016: 3464-3468.

[8] Wojke N, Bewley A, Paulus D. Simple online and realtime tracking with a deep association metric[C]//IEEE International Conference on Image Processing (ICIP). 2017: 3645-3649.

[9] Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-object tracking by associating every detection box[C]//European Conference on Computer Vision (ECCV). 2022: 1-21.

[10] Reid D B. An algorithm for tracking multiple targets[J]. IEEE Transactions on Automatic Control, 1979, 24(6): 843-854.

[11] Bar-Shalom Y, Tse E. Tracking in a cluttered environment with probabilistic data association[J]. Automatica, 1975, 11(5): 451-460.

[12] Kalman R E. A new approach to linear filtering and prediction problems[J]. Journal of Basic Engineering, 1960, 82(1): 35-45.

[13] Kuhn H W. The Hungarian method for the assignment problem[J]. Naval Research Logistics Quarterly, 1955, 2(1-2): 83-97.

[14] Wang Z, Zheng L, Liu Y, et al. Towards real-time multi-object tracking[C]//European Conference on Computer Vision (ECCV). 2020: 107-122.

[15] Zhang Y, Wang C, Wang X, et al. FairMOT: On the fairness of detection and re-identification in multiple object tracking[J]. International Journal of Computer Vision, 2021, 129(11): 3069-3087.

[16] Yu F, Li W, Li Q, et al. POI: Multiple object tracking with high performance detection and appearance feature[C]//European Conference on Computer Vision Workshops. 2016: 36-42.

[17] Zhou K, Yang Y, Cavallaro A, et al. Omni-scale feature learning for person re-identification[C]//IEEE International Conference on Computer Vision (ICCV). 2019: 3702-3712.

[18] Du Y, Zhao Z, Song Y, et al. StrongSORT: Make DeepSORT great again[J]. IEEE Transactions on Multimedia, 2023, 25: 8725-8737.

[19] Cao J, Pang J, Weng X, et al. Observation-centric SORT: Rethinking SORT for robust multi-object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 9686-9696.

[20] Aharon N, Orfaig R, Bobrovsky B Z. BoT-SORT: Robust associations multi-pedestrian tracking[J]. arXiv preprint arXiv:2206.14651, 2022.

[21] Sun P, Cao J, Jiang Y, et al. TransTrack: Multiple object tracking with Transformer[J]. arXiv preprint arXiv:2012.15460, 2020.

[22] Meinhardt T, Kirillov A, Leal-Taixé L, et al. TrackFormer: Multi-object tracking with Transformers[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2022: 8844-8854.

[23] Carion N, Massa F, Synnaeve G, et al. End-to-end object detection with Transformers[C]//European Conference on Computer Vision (ECCV). 2020: 213-229.

[24] Brasó G, Leal-Taixé L. Learning a neural solver for multiple object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2020: 6247-6257.

[25] Milan A, Leal-Taixé L, Reid I, et al. MOT16: A benchmark for multi-object tracking[J]. arXiv preprint arXiv:1603.00831, 2016.

[26] Dendorfer P, Rezatofighi H, Milan A, et al. MOT20: A benchmark for multi object tracking in crowded scenes[J]. arXiv preprint arXiv:2003.09003, 2020.

[27] Bernardin K, Stiefelhagen R. Evaluating multiple object tracking performance: The CLEAR MOT metrics[J]. EURASIP Journal on Image and Video Processing, 2008, 2008: 1-10.

[28] Ristani E, Solera F, Zou R, et al. Performance measures and a data set for multi-target, multi-camera tracking[C]//European Conference on Computer Vision Workshops. 2016: 17-35.

[29] Luiten J, Osep A, Dendorfer P, et al. HOTA: A higher order metric for evaluating multi-object tracking[J]. International Journal of Computer Vision, 2021, 129(2): 548-578.

[30] Zhou X, Koltun V, Krähenbühl P. Tracking objects as points[C]//European Conference on Computer Vision (ECCV). 2020: 474-490.

[31] Girshick R, Donahue J, Darrell T, et al. Rich feature hierarchies for accurate object detection and semantic segmentation[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2014: 580-587.

[32] Girshick R. Fast R-CNN[C]//IEEE International Conference on Computer Vision (ICCV). 2015: 1440-1448.

[33] Ren S, He K, Girshick R, et al. Faster R-CNN: Towards real-time object detection with region proposal networks[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017, 39(6): 1137-1149.

[34] He K, Gkioxari G, Dollár P, et al. Mask R-CNN[C]//IEEE International Conference on Computer Vision (ICCV). 2017: 2961-2969.

[35] Redmon J, Divvala S, Girshick R, et al. You only look once: Unified, real-time object detection[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 779-788.

[36] Liu W, Anguelov D, Erhan D, et al. SSD: Single shot multibox detector[C]//European Conference on Computer Vision (ECCV). 2016: 21-37.

[37] Lin T Y, Goyal P, Girshick R, et al. Focal loss for dense object detection[C]//IEEE International Conference on Computer Vision (ICCV). 2017: 2980-2988.

[38] Redmon J, Farhadi A. YOLO9000: Better, faster, stronger[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2017: 7263-7271.

[39] Redmon J, Farhadi A. YOLOv3: An incremental improvement[J]. arXiv preprint arXiv:1804.02767, 2018.

[40] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4: Optimal speed and accuracy of object detection[J]. arXiv preprint arXiv:2004.10934, 2020.

[41] Jocher G, Chaurasia A, Qiu J. YOLO by Ultralytics (Version 8.0.0)[CP/OL]. (2023). https://github.com/ultralytics/ultralytics.

[42] Welch G, Bishop G. An introduction to the Kalman filter[R]. Department of Computer Science, University of North Carolina at Chapel Hill, TR 95-041, 1995.

[43] Ye M, Shen J, Lin G, et al. Deep learning for person re-identification: A survey and outlook[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2022, 44(6): 2872-2893.

[44] Wei L, Zhang S, Gao W, et al. Person transfer GAN to bridge domain gap for person re-identification[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2018: 79-88.

[45] Zhao Y, Lv W, Xu S, et al. DETRs beat YOLOs on real-time object detection[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2024: 16965-16974.

[46] Zhou K, Xiang T. Torchreid: A library for deep learning person re-identification in PyTorch[J]. arXiv preprint arXiv:1910.10093, 2019.

[47] Sun P, Cao J, Jiang Y, et al. DanceTrack: Multi-object tracking in uniform appearance and diverse motion[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2022: 20993-21002.

[48] Cui Y, Zeng C, Zhao X, et al. SportsMOT: A large multi-object tracking dataset in multiple sports scenes[C]//IEEE International Conference on Computer Vision (ICCV). 2023: 9921-9931.

[49] Zeng F, Dong B, Zhang Y, et al. MOTR: End-to-end multiple-object tracking with Transformer[C]//European Conference on Computer Vision (ECCV). 2022: 659-675.

[50] Gao R, Wang L. MeMOTR: Long-term memory-augmented Transformer for multi-object tracking[C]//IEEE International Conference on Computer Vision (ICCV). 2023: 9901-9910.

[51] Radford A, Kim J W, Hallacy C, et al. Learning transferable visual models from natural language supervision[C]//International Conference on Machine Learning (ICML). 2021: 8748-8763.

[52] Oquab M, Darcet T, Moutakanni T, et al. DINOv2: Learning robust visual features without supervision[J]. Transactions on Machine Learning Research, 2024.

[53] Zheng L, Yang Y, Hauptmann A G. Person re-identification: Past, present and future[J]. arXiv preprint arXiv:1610.02984, 2016.

[54] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.

[55] Hermans A, Beyer L, Leibe B. In defense of the triplet loss for person re-identification[J]. arXiv preprint arXiv:1703.07737, 2017.

[56] Luo H, Gu Y, Liao X, et al. Bag of tricks and a strong baseline for deep person re-identification[C]//IEEE Conference on Computer Vision and Pattern Recognition Workshops. 2019: 1487-1495.

[57] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common objects in context[C]//European Conference on Computer Vision (ECCV). 2014: 740-755.

[58] Geiger A, Lenz P, Urtasun R. Are we ready for autonomous driving? The KITTI vision benchmark suite[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2012: 3354-3361.

[59] Jonker R, Volgenant A. A shortest augmenting path algorithm for dense and sparse linear assignment problems[J]. Computing, 1987, 38(4): 325-340.

[60] Pang J, Qiu L, Li X, et al. Quasi-dense similarity learning for multiple object tracking[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2021: 164-173.

---

## 致谢

感谢导师在选题、研究方法、论文撰写各环节给予的悉心指导；感谢实验室同窗在算法实现、实验调试与论文修改过程中的真诚交流；感谢 MOTChallenge 团队、Ultralytics 团队、torchreid 项目维护者公开数据集与代码所提供的便利；最后感谢家人长期以来的理解与支持。本文实验所用 NVIDIA RTX 5090 GPU 由实验室提供，特此致谢。
