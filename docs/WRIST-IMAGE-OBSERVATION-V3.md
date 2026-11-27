# 两手接近时的真实图像腕点观测

日期：2026-11-26。**本轮在 106 帧（1.76667 秒）得到来自当前原图的新腕点观测，不使用时序插值。** 持拍腕到既有目测参考的距离由旧识别的 24.76 px 降为 9.94 px，上轮插值为 13.33 px。它仍是单个已知片段上的实验候选，不能据此认定两手交叉识别普遍解决，暂未接入工作台自动测量。

## 新观测来自哪里

使用与 MediaPipe 独立的 RTMW 全身/手部联合模型。模型及调用方式来自 [RTMLib 的 Wholebody 配置](https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/solution/wholebody.py) 和 [RTMPose 推理实现](https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/pose_estimation/rtmpose.py)。具体模型是 OpenMMLab 固定发布的 `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122`，CPU ONNX Runtime 推理，输入 288×384，COCO WholeBody 133 点。

每帧只读取该帧原图；人体框取该帧既有姿态中可见点的包围框，RTMLib 做 1.25 倍扩展。模型不读取前后帧、不读取标注，也不接受上轮插值位置。框依赖既有姿态，所以不是完全独立的人体检测流程，但腕坐标是新模型对当前图像的输出。

对完整 126 帧分别运行三次：原图、人体框每边额外扩展 5%、水平翻转后映回原图并交换左右肢体索引。翻转实验只使用正确映回的身体/手部索引，不使用未重排的面部索引。三次检查是**同一模型的扰动稳定性检查，不是三个独立模型的投票**。

- 模型 SHA-256：`bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054`。
- 官方模型压缩包 SHA-256：`a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd`。
- 隔离研究依赖：RTMLib 0.0.16、ONNX Runtime 1.32.0、tqdm 4.70.1，位于 `data/research-python/`，未替换现有工作台依赖。
- 原图 126 帧推理约 8.5 秒；扩框与翻转并发测试分别约 31.0、30.1 秒，受 CPU 竞争影响，不作为部署性能基准。

## 如何保留既有改善

实现 `backend/wrist_observation.py`，以冻结的腕点关联 v1 为基线。只有前一帧仍在执行腕点身份修正、当前帧因两手接近退出、间隔不超过 25 ms 时，才考虑新观测。没有按 106 帧或 1.7667 秒硬编码选择。

同帧三组候选必须同时满足：

- 相关身体腕点及手根的 SimCC 峰值至少 2.5。**这些数值通常大于 1，不是概率，也不等于 MediaPipe 可见性。** 该门槛未经独立数据标定。
- 左右身体腕点至少分开 0.08 倍躯干，防止两点一起落到同一只手。
- 身体腕点与同侧手部根节点相距不超过 0.06 倍躯干。
- 三种图像变换下的腕点差异不超过 0.10 倍躯干。
- 可用的既有肩肘锚点与新模型相差不超过 0.25 倍躯干，腕修正不超过 0.5 倍躯干，前臂投影不超过 1.2 倍躯干。

106 帧原非持拍肘可见性仅 0.5952，不符合已有 0.6 门槛，不能拿它验证身份；没有降低阈值或修改该肘，而是只用可用的双肩、持拍肘做身体一致性检查。该侧前臂只使用新模型肘点作宽松几何检查。双腕低置信、缺失、非有限坐标、时间不齐等仍拒绝。

通过检查后，**直接采用原图分支的两腕坐标**，不取三组坐标平均，不做线性插值，不沿用估计点。原图、扩框、翻转都留档；输入的原关节数组保存在审计中。Z 保持原值，因此这里只是二维定位实验。写回字段中的可见性取旧双腕的较小值，明确记录它不是新模型的置信度；新模型原始峰值另存。

仅 106 帧双腕被写回：左腕约 `(959.25,484.96)`，右腕约 `(940.71,489.79)`。肩、肘及其他关节在全部 126 帧保持不变，其他 125 帧腕点不变，旧肘融合和腕关联审计字段也完全保留。候选文件没有 `wrist_bridge`，时序估计帧数为 0。

## 为什么不能整体换模型

检查保留了失败帧，不只展示目标帧：

- 104 帧：原图分支持拍腕参考距离 16.78 px，但扩框和翻转分别约 94.88、94.98 px，且身体腕与手根不一致，拒绝。
- 105 帧：三个分支都把两只腕挤到同一只手附近，持拍腕参考距离约 67–68 px，明显差于既有修正的 21.46 px，拒绝。
- 106 帧：三组双腕最大位置差约 6.3 px，身体腕/手根最大差约 7.1 px，双腕最小间距约 19.2 px，通过检查。
- 103 帧虽然有一致候选，但不属于本轮“两手接近退出”触发范围，仍保留旧修正，不借此扩大替换范围。

规则在已知片段上开发，标注也已经看过，不能当作独立测试集。模型确实产生了新图像观测，不等于这些筛选阈值已经泛化。

## 同片前后对比

输入仍为原 1920×1080、60 fps、126 帧 / 2.1 秒视频，SHA-256 `fe5a4210da43bfbdf0f4168f9972b1c321d294f843b677cc23e5e23a0e31ccac`。

沿用 [27 帧 v2 标注](../annotations/forehand-60fps-v2.json) 及 [105–107 帧退出参考](../annotations/forehand-60fps-wrist-exit-v2.json)，本轮没有增加或改动标注。参考仍是非盲、未经人类专家核验的目测坐标与主观半径，不是定位真值。尤其 106 帧主观半径为 28 px，9.94 与 13.33 px 的小差异不足以证明稳定优于插值；关键区别在于新点确实来自当前图像。

| 持拍腕参考距离（px） | 关联 v1 | 时序估计 v2 | 当前图像观测 v3 |
| --- | ---: | ---: | ---: |
| 105 / 1.75000 秒 | 21.46 | 21.46 | 21.46 |
| 106 / 1.76667 秒 | 24.76 | 13.33 | 9.94 |
| 107 / 1.78333 秒 | 2.13 | 2.13 | 2.13 |
| 原 27 帧均值（不含 106） | 18.83 | 18.83 | 18.83 |

原 27 帧肩点 13.07 px、肘点 17.21 px，快速窗口肘点 21.64 px，均不变。1.71667、1.73333 秒持拍腕仍为 23.85、34.14 px。非持拍腕在 106 帧也重新定位了，原画核对更符合双手分离，但没有对应人工左腕真值，不报告左腕准确率提升。

## 边界并非全面胜过插值

| 相邻帧 / 检查 | 参考位移 | 关联 v1 | 时序估计 v2 | 图像观测 v3 |
| --- | ---: | ---: | ---: | ---: |
| 105→106 位移 | 40.50 | 79.01 | 44.97 | 59.99 |
| 105→106 到参考位移的向量差 | — | 40.25 | 8.21 | 21.24 |
| 106→107 位移 | 34.48 | 11.57 | 44.94 | 29.93 |
| 106→107 到参考位移的向量差 | — | 23.00 | 13.57 | 7.88 |

相对旧识别，两侧参考向量差都减小；相对插值，进入边界变差，接回边界变好。原 105 帧仍有定位偏差，不能为了让进入边界更平滑而把新观测混成一个未经图像支持的位置。两侧邻帧和残余偏差都已保留。

## 测量与接入判断

当前目标帧有图像观测支持，已经不再是“只用时间推算”。但模型分数未校准、身份判定未经独立片段核验，106 帧仍设置 `measurement_approved=false`。质量管线增加 `wrist_observation_unvalidated`：该帧肘角和腕高仍为空，不凭新分数提升有效测量覆盖。

覆盖率仍为 125/126（99.2%），1.80 秒锚点仍为 136.1°。现有角度统计没有受到新候选污染。**结论：得到值得继续验证的真实图像观测候选，尚不接入工作台自动测量。** 后续重点应是独立两手交叉片段、人工核验和模型分数校准，而不是继续针对这一帧调参。

## 产物与复现

QA 目录：`data/qa/forehand-clear-60fps/wrist-image-v3/`，模型和研究依赖均未纳入 Git。

- `rtmw-candidates.json`、`rtmw-padded.json`、`rtmw-flipped.json`：全部 126 帧的真实模型输出、输入框、分数及来源。
- `raw-model-diagnostics.json`：三组原始模型腕点到既有参考的距离，包含失败帧。
- `wrist-observed.json`：仅局部接纳的完整候选及每帧拒绝/接纳依据。
- `evaluation.json`、`exit-evaluation.json`：旧关联、上轮估计、新图像观测的固定标注对比。
- `audit.json`、`manifest.json`：边界、保持性、测量排除、输入/模型/代码/结果哈希。
- `preview/raw-model-*.jpg`：原图及三种图像变换的双腕/手根观测；粉色为右腕、蓝色为左腕、黄色十字为手根。
- `preview/annotated-before-candidate-60fps.mp4`：参考 / 上轮估计 / 本轮图像观测，1320×348、60 fps、126 帧、2.1 秒。估计腕仍为橙色，图像观测标 `IMAGE wrist; metrics excluded`。

```powershell
.venv\Scripts\python.exe -m pip install --no-deps --target data/research-python -r requirements-research.txt
.venv\Scripts\python.exe scripts/setup_rtmw_model.py
.venv\Scripts\python.exe scripts/inspect_rtmw_candidates.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 data/qa/forehand-clear-60fps/elbow-refinement-v2/burst-elbow-v2.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-candidates.json
.venv\Scripts\python.exe scripts/inspect_rtmw_candidates.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 data/qa/forehand-clear-60fps/elbow-refinement-v2/burst-elbow-v2.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-padded.json --variant padded
.venv\Scripts\python.exe scripts/inspect_rtmw_candidates.py data/241deff02bd24c969bc32c1b9f79c6b6/video.mp4 data/qa/forehand-clear-60fps/elbow-refinement-v2/burst-elbow-v2.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-flipped.json --variant flipped
.venv\Scripts\python.exe scripts/compare_wrist_observation.py data/qa/forehand-clear-60fps/wrist-association/wrist-associated.json data/qa/forehand-clear-60fps/wrist-exit-v2/wrist-exit-estimated.json annotations/forehand-60fps-v2.json annotations/forehand-60fps-wrist-exit-v2.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-candidates.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-padded.json data/qa/forehand-clear-60fps/wrist-image-v3/rtmw-flipped.json data/qa/forehand-clear-60fps/wrist-image-v3
.venv\Scripts\python.exe -m pytest -q -o faulthandler_timeout=30
```

87 项项目后端测试通过，含新增 12 项图像筛选/保持性/精确时间对齐/原图坐标直接采用/未经验证观测排除测试。首次默认递归曾误收集隔离依赖自带的 BERT 性能脚本；已用 `pytest.ini` 将测试发现范围固定为项目 `tests` 后完整通过，没有安装无关性能依赖。仍有 1 条已有 Starlette/httpx 弃用警告。正式前端和默认分析模型未改。
