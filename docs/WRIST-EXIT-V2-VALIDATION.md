# 两手接近的腕点退出：观测检查与短间隔估计

后续已完成 [真实图像观测 v3](WRIST-IMAGE-OBSERVATION-V3.md)：独立 RTMW 模型在 106 帧给出通过同帧图像变换一致性检查的腕点，参考距离 9.94 px；本页保留插值方案及其限制，二者未混用。

日期：2026-11-26。**退出轨迹有所改善，但尚未恢复可靠的腕点身份观测。** 本轮只对 106 帧（1.76667 秒）生成带明确标记的时序估计，排除该帧角度和腕高统计。肩肘及之前腕点修正保持不变，继续作为离线候选，未接入工作台。

## 先检查新图像证据

没有直接把原来“接近就退出”的阈值调宽来强行续接，而是检查了两条独立路径：

- **局部光流**：从上一修正帧的持拍腕开始，使用 25 个网格点、半径 12 px、间隔 6 px，21×21 窗口、3 层金字塔，做前向与反向 LK。106 帧只有 4/25 点的往返误差小于 2 px，全部点的中位往返误差约 24.45 px，低于 60% 支持率要求，拒绝使用。少数点可能跟到护肘或衣服，往返一致也不等于腕点身份正确。
- **专门手部检测**：按双肘双腕包围框向外扩展 0.5 倍躯干长度，逐帧用 IMAGE 模式分析全部 126 帧。106 帧只得到约 `(964.4,478.2)` 的一个手腕候选，原画提示它仍靠近非持拍手；103–106 帧没有稳定恢复持拍手，107–109 帧未检出手。没有把该结果作为新的持拍腕坐标写回。

手部检测使用 [MediaPipe Hand Landmarker 官方接口](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python)，模型为官方 float16 v1，SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`，MediaPipe 版本沿用本地 0.10.35。左右手分类分数不代表腕点定位置信度，也未用来硬选持拍手。模型下载后在本地视频上运行；姿态网络和肘/腕 v1 算法没有重跑或修改。

以上失败结果保留在 `flow-evidence.json` 和 `hand-candidates.json`，不以平滑后的视觉效果替代它们。

## 本轮采用的有限处理

新增 `backend/wrist_bridge.py`，输入是冻结的腕点关联 v1 输出，不接收视频时间窗口、帧号或标注坐标。

1. 仅在前一帧已进行双腕身份修正、当前帧因为两手接近而退出时触发。
2. 在最长 50 ms 的两端间隔内寻找下一帧手腕分离的姿态候选；邻帧间隔不得超过 25 ms。两端及中间帧需有关节可见性和躯干支持，不能跨缺失、低置信或质量异常。
3. 候选两端平均腕速不超过每秒 20 倍躯干长度，中间投影前臂不得超过 1.2 倍躯干。符合条件后，按实际时间在两端持拍腕候选之间线性估计短间隔。**两端仍是姿态候选，不是已验证身份锚点。**
4. 只改变持拍腕 XY，保留 Z、非持拍腕和所有其他关节；置信字段只取原点与两端的较小值，不提升分数。原腕数组保存在 `original_landmark`，原肩肘融合与双腕关联记录保留。
5. 估计和关联不确定性写入 `wrist_bridge`；质量管线明确排除这类帧的肘角及腕高。即使不能形成短间隔估计，也保留坐标并标记该退出帧不确定。

本片使用 105、107 帧两个候选，仅估计 106 帧。估计位置约 `(927.9,497.7)`。这是时序推算，不是检测器在该帧重新识别出的腕点，不构成三维重建或动作规范判断依据。

预览将估计腕和前臂画为橙色，标 `W~`，同时显示 `ESTIMATED wrist; metrics excluded`。正常观测与既有修正保持原颜色。

## 固定标注与结果

源视频仍为 1920×1080、60 fps、126 帧 / 2.1 秒，SHA-256 `fe5a4210da43bfbdf0f4168f9972b1c321d294f843b677cc23e5e23a0e31ccac`。

原 [27 帧 v2 标注](../annotations/forehand-60fps-v2.json) 和 [105–106 帧腕参考 v1](../annotations/forehand-60fps-wrist-exit-v1.json) 完全未改。在单独的 [退出参考 v2](../annotations/forehand-60fps-wrist-exit-v2.json) 中保留这两个腕参考，追加接回帧 107 的腕参考 `(965,475)`，主观半径 32 px。它是在原画网格上对遮挡、模糊中的腕位置作估计，非盲、未经人类专家核验；规则在查看追加参考得分后未调参。

所有距离都是到目测参考的原视频像素距离，不是独立准确率。估计帧虽然不参加测量统计，仍纳入诊断距离评估，并保留 `quality_excluded=true`，避免因过滤而隐藏偏差。

| 腕点 | 上版 | 本轮 | 类型 |
| --- | ---: | ---: | --- |
| 105 / 1.75000 秒 | 21.46 | 21.46 | 既有修正，未变 |
| 106 / 1.76667 秒 | 24.76 | 13.33 | 本轮时序估计，禁止测量 |
| 107 / 1.78333 秒 | 2.13 | 2.13 | 原候选，未变 |

原 27 帧腕点均值仍为 18.83 px；肩点 13.07 px、肘点 17.21 px，快速窗口肘点 21.64 px，均完全不变。1.71667、1.73333 秒的腕点距离仍为 23.85、34.14 px。除 106 帧持拍腕外，全部关节坐标和历史修正记录保持不变。

## 两侧边界

| 相邻帧 | 参考位移 | 上版→本轮位移 | 上版→本轮参考位移向量差 |
| --- | ---: | ---: | ---: |
| 105→106 | 40.50 | 79.01→44.97 | 40.25→8.21 |
| 106→107 | 34.48 | 11.57→44.94 | 23.00→13.57 |

进入处的大位移减小，下一步原本被压小的位移恢复，两个方向的参考向量差都下降。但线性估计天然倾向于平均运动，可能掩盖真实加速度；两端身份和位置如果错，整段估计仍会错。这些数字不能证明两手交叉时的识别问题已经解决。

106 帧原肘角 128.0°、腕高 1.175 现在均为 `null`，不会借用邻帧数值。有效测量覆盖从 126/126 变为 125/126（99.2%）；1.80 秒锚点仍为 136.1°，整段腕高范围仍为 1.64。这是对不确定观测的真实保留，不能用增加估计点提高有效覆盖率。

## 接入判定

当前可保留为明确标记的离线轨迹预览，**不能作为可靠腕点观测或自动测量接入工作台**。本轮解决了一部分退出显示跳变，同时增加了不确定帧的测量保护；没有彻底解决两手重叠时的身份识别。

后续真正提高识别，需要能在模糊或遮挡下提供持拍手图像证据的方法，以及更清晰的视频或人工核验参考。继续在这段已知片上调插值形状，不能替代独立验证。

## 复现与验证

输出目录：`data/qa/forehand-clear-60fps/wrist-exit-v2/`。

- `wrist-exit-estimated.json`：完整候选、原腕保存、估计标记及排除后的指标。
- `evaluation.json`：固定 27 帧；`exit-evaluation.json`：105–107 帧含估计帧的诊断距离。
- `audit.json`：两侧边界、改动范围、保持性、测量排除及未升级判定。
- `manifest.json`：源视频、冻结基线、标注、代码与候选哈希及参数。
- `hand-candidates.json`、`flow-evidence.json`：未采用的独立观测实验。
- `preview/annotated-before-candidate-60fps.mp4`：参考 / 上版 / 本轮，1320×348、60 fps、126 帧、2.1 秒。

```powershell
.venv\Scripts\python.exe scripts/check_wrist_exit_flow.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 data/qa/forehand-clear-60fps/wrist-association/wrist-associated.json data/qa/forehand-clear-60fps/wrist-exit-v2/flow-evidence.json
.venv\Scripts\python.exe scripts/inspect_hand_candidates.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 data/qa/forehand-clear-60fps/elbow-refinement-v2/burst-elbow-v2.json data/qa/forehand-clear-60fps/wrist-exit-v2/hand-candidates.json
.venv\Scripts\python.exe scripts/compare_wrist_exit.py data/qa/forehand-clear-60fps/wrist-association/wrist-associated.json annotations/forehand-60fps-v2.json annotations/forehand-60fps-wrist-exit-v2.json data/qa/forehand-clear-60fps/wrist-exit-v2
.venv\Scripts\python.exe scripts/export_annotation_review.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 annotations/forehand-60fps-v2.json data/qa/forehand-clear-60fps/wrist-association/wrist-associated.json data/qa/forehand-clear-60fps/wrist-exit-v2/wrist-exit-estimated.json data/qa/forehand-clear-60fps/wrist-exit-v2/preview --before-label 'Before | Wrist association v1' --candidate-label 'Candidate | Short temporal bridge' --extra-reference annotations/forehand-60fps-wrist-exit-v2.json --snapshot-frames 99 103 104 105 106 107 108 116
.venv\Scripts\python.exe -m pytest -q -o faulthandler_timeout=30
```

手部实验另需官方固定模型：`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`，放在 `models/hand_landmarker.task`，与上文哈希核对。仅是研究依赖，未加入默认分析模型。

75 项后端测试通过。新增测试覆盖其他关节及历史审计保持、左右腕、实际时间权重、缺失/低置信/长间隔/异常几何拒绝、估计帧不进入肘角或腕高、锚点不借用邻帧。已有 1 条 Starlette/httpx 弃用警告。前端未改，默认生产推理未启用估计。
