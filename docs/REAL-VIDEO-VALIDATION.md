# 真实正手高远球视频验证

日期：2026-11-26。结论：真实素材的导入、姿态推理、骨架叠加与复盘流程可用；本样本持拍臂遮挡明显，二维测量不足以支持动作规范评价。

## 素材与实验条件

- 发布者：SIKANA English。
- 标题：How to Hit a Forehand Overhead Clear | Badminton。
- [教学原页面](https://www.sikana.tv/en/sport/badminton/how-to-hit-a-forehand-overhead-clear)；[原视频](https://www.youtube.com/watch?v=S2brZPqx288)。
- 下载画面：1280 × 720、25 fps、105.44 秒，无音轨。视频仅保存在 Git 忽略的本机 `data/qa/forehand-clear/` 下，未作为项目公开素材提交。
- 下载文件 `sikana.mp4` 的 SHA256：`acb7672d6b7f5340b02c29135197f31676e1db74f33a6ffcee9a001ceae05dcf`。
- 截取原视频 **71.60–77.20 秒**，5.60 秒 / 140 帧，右手持拍，斜后方转侧向的单人完整挥拍，没有跨镜头切换。
- 原片这一段是教学慢放，保持其原有播放时序；没有将其当作真实运动速度，不能据播放时间评价发力节奏。
- 分析窗口 0.00–5.56 秒，人工标记关键时刻 1.40 秒（原片 73.00 秒），只代表击球附近观察画面，不是精确触球真值。
- 模型：项目现有 MediaPipe Pose Landmarker Full / float16 / v1；单人 VIDEO 模式，关键点 `min(visibility, presence) >= 0.6` 才用于显示和测量。没有为本次结果更改阈值、补点或平滑。

## 两次分析的结果

相同片段、模型和标记，仅改变固定人物区域。覆盖率指肩、肘、腕同时达到阈值的帧占比，**不是关键点准确率**。

| 项目 | 全画面 | 人物框选 `[0.45, 0, 1, 1]` |
| --- | ---: | ---: |
| 解码并分析帧数 | 140 | 140 |
| 检出人体帧数 | 140 / 140 | 140 / 140 |
| 持拍侧肩达到阈值 | 140 / 140 | 140 / 140 |
| 持拍侧肘达到阈值 | 57 / 140 | 45 / 140 |
| 持拍侧腕达到阈值 | 87 / 140 | 54 / 140 |
| 肩、肘、腕同时可测 | 57 / 140（40.7%） | 45 / 140（32.1%） |
| 关键时刻模型输出的二维肘角 | 179.9° | 179.9° |
| 手腕高度范围 | 空 | 空 |
| 提交任务至完成（含轮询） | 约 10.67 秒 | 约 12.75 秒 |

全画面结果的肘角缺失区间是 **1.80–5.00 秒（81 帧）**，以及 5.52–5.56 秒（2 帧）。人物框选的肘角在 1.80–5.56 秒连续缺失。框选没有改善本例，不能将一次结果概括为框选普遍无效。

## 画面核查

检查了准备、挥拍、击球附近、随挥和回位的 16 个时间点，以及浏览器中的播放和逐帧效果。

- 躯干、髋部、腿部总体跟随画面人物，能辅助查看重心变化、起跳和落地。这是目视观察，没有人工逐点标注，不能提供位置误差或准确率。
- 随挥后持拍臂与躯干重叠，右肘及部分右腕低于阈值，骨架按现有规则不画这些关节，曲线出现长段空缺。
- 快速挥拍画面存在运动模糊，部分手臂定位与画面贴合不足。人体检出 100% 不代表手臂准确。
- 关键时刻手腕贴近画面上边缘，部分手部 / 球拍范围出画。尽管模型置信值超过阈值并给出 179.9°，也不能据此认定肘部真实伸展角度、触球点或动作规范。
- 手腕高度范围因有效覆盖不足而保留为空，符合当前缺失数据处理口径。
- 没有球 / 球拍检测、触球真值、三维角度或教练评分；不能从这一次公开教学样本推导模型泛化能力。

## 复盘与留档

- 工作台中保留两条真实记录：`SIKANA 正手高远球·真实教学慢放.mp4` 和 `SIKANA 正手高远球·人物框选对照.mp4`。
- 全画面记录 ID：`a5d5e4a5fb064c31a26f14b5bb948189`；框选记录 ID：`ec4904e513c147718043bad22cff8696`。
- 浏览器已验证：打开真实视频、骨架显示、关键时刻 1.40 秒跳转、下一帧至 1.44 秒、1× 播放 / 暂停、测试结论保存为复盘笔记；未报告控制台错误。
- `data/qa/forehand-clear/baseline/` 与 `roi/`：原始关键点结果、会话、任务、统计 JSON。
- `data/qa/forehand-clear/original-vs-pose.mp4`：原画 / 骨架并排视频，保留来源标识及慢放说明。
- `data/qa/forehand-clear/keyframes.jpg`、`baseline-overlay.jpg`、`roi-overlay.jpg`：带时间戳的核查画面。

## 复现工具

`scripts/analyse_sample.py` 通过真实上传 / 分析 API 导入具名素材并保存结果，`scripts/inspect_pose.py` 生成带时间戳的抽帧图，`scripts/export_pose_preview.py` 生成原画 / 骨架对照视频。导出工具只接受已确认的固定帧率输入，不用于改写变帧率素材时间戳。

以下命令使用本机已留存的测试素材；再次运行分析会创建新记录：

```powershell
.\.venv\Scripts\python.exe scripts/analyse_sample.py data/qa/forehand-clear/forehand-clear-rear.mp4 --name "SIKANA 正手高远球·真实教学慢放.mp4" --clip 0 5.56 1.4 --view rear --notes "来源 SIKANA https://www.youtube.com/watch?v=S2brZPqx288 原片 71.60–77.20 秒；25fps 教学慢放，非实际运动用时。" --output data/qa/forehand-clear/recheck
.\.venv\Scripts\python.exe scripts/inspect_pose.py data/qa/forehand-clear/forehand-clear-rear.mp4 data/qa/forehand-clear/recheck/keyframes.jpg --result data/qa/forehand-clear/recheck/result.json --times 0.4 1.28 1.4 2.2 --columns 2
.\.venv\Scripts\python.exe scripts/export_pose_preview.py data/qa/forehand-clear/forehand-clear-rear.mp4 data/qa/forehand-clear/recheck/result.json data/qa/forehand-clear/recheck/preview.mp4 --source-start 71.6 --source-label "SIKANA | Original teaching slow motion"
```

## 下一步优先项

1. 已加入逐帧关键点质量与边缘风险提示，并完成新侧面素材测试，见 [后续验证记录](SIDE-VIDEO-VALIDATION.md)。时间轴区间汇总可继续完善。
2. 收集固定侧面、全身及球拍范围完整入镜的 60 fps 原速高远球样本，保留遮挡与模糊的失败样本。
3. 人工标注若干准备 / 击球附近 / 随挥帧，再比较模型或跟踪策略；有证据后才引入动作规范规则。
