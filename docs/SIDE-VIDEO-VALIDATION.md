# 侧面原速高远球与逐帧质量验证

日期：2026-11-26。结论：新样本持拍臂的有效观测覆盖由旧样本的 40.7% 提升至 85.3%，长段缺失明显减少；引拍阶段仍有低置信帧。这里比较的是观测覆盖，不是关键点准确率或动作规范得分。

## 素材与口径

- 来源：Badminton Insight，[Forehand Clear Tutorial - How To Improve Your Technique, Timing and POWER In Badminton!](https://www.youtube.com/watch?v=xRv1JLg4NMM)。
- 截取发布视频 425.80–428.80 秒（7:05.80–7:08.80），1920 × 1080、25 fps、3 秒 / 75 帧。连续一次挥拍，无镜头切换，侧面略偏前，全身与球拍范围完整入镜。不是严格垂直于运动平面的机位。
- 保留发布视频的播放速度，未做慢放、补帧或时间拉伸。连续练习段目视未见定格或明显慢放；未取得拍摄原文件，因此没有拍摄端时间码验证。不能把 25 fps 的发布素材写成 60 fps 原始拍摄素材。
- 经放大画面核对为**左手持拍**。分析窗口 0.00–2.96 秒；人工关键帧 1.52 秒（原片 427.32 秒），只是击球附近观察时刻，不是精确触球标注。
- MediaPipe Pose Landmarker Full / float16 / v1，单人 VIDEO 模式，全画面；关键点 `min(visibility, presence) >= 0.6`。与旧样本使用同一模型和阈值，没有补点、调整阈值或为提高覆盖率缩短分析窗口。
- 下载源 `data/qa/forehand-clear-side/insight.mp4` SHA256：`ef35c9771639cb923542d657b911ce89e24ac811ade904a8070179553c4e4615`。素材只保存在 Git 忽略的本机数据目录，不作为项目公开分发素材。

## 结果对照

旧样本详情见 [SIKANA 真实视频验证](REAL-VIDEO-VALIDATION.md)。两个样本的运动员、分辨率、机位、持拍手与播放速度不同，因此不能把全部改善归因于侧面机位。

| 项目 | 旧 SIKANA 教学慢放 | 新 Badminton Insight 连续练习 |
| --- | ---: | ---: |
| 分析帧数 | 140 | 75 |
| 检出人体 | 140 / 140 | 75 / 75 |
| 持拍侧肩达到阈值 | 140 / 140 | 75 / 75 |
| 持拍侧肘达到阈值 | 57 / 140 | 64 / 75 |
| 持拍侧腕达到阈值 | 87 / 140 | 75 / 75 |
| 三关节同时达到阈值 | 40.7% | **85.3%** |
| 最长连续肘角缺失 | 81 帧，1.80–5.00 秒 | 11 帧，1.04–1.44 秒 |
| 提交至完成，含轮询 | 约 10.67 秒 | 约 3.05 秒 |

新样本关键帧 1.52 秒：肩 / 肘 / 腕置信值分别为 0.9991 / 0.6410 / 0.8435，模型二维肘角 149.0°，手腕高度范围 1.86 倍躯干长度。肘置信只是略高于阈值，且画面存在运动模糊与投影影响，不能将该角度当作真实三维伸展角度或标准动作目标。

第一次检查曾沿用右手默认设置；放大图像发现持拍手不符后，已对同一会话改为左手重新分析。`baseline/` 是错误持拍手的排查记录，**不用于结论**；正式结果在 `left-hand/`，当前工作台记录和最终导出也均为左手。

## 逐帧提示及画面核查

- 视频下方常驻质量条；右侧显示当前帧肩 / 肘 / 腕置信值、当前帧二维肘角和原因说明。关闭骨架不会隐藏质量条。
- 区分等待有效分析、没有对应采样帧、未检出人体、低置信和边缘风险；距画面或框选区域边缘 2% 内也会提示，即使置信值较高。
- 低置信或关节超出分析区域时，当前帧角度留空；历史分析数值不被改写。关键时刻已有测量在有风险时附上提示。
- 新样本按前端实际质量函数统计：64 帧“三关节达到阈值”，11 帧“持拍臂观测不足”，没有持拍臂边缘风险。低置信区间均在 1.04–1.44 秒的左肘，最低 0.4115。
- 检查准备、引拍、击球附近、随挥和回位抽帧，身体与腿部整体跟随连续；引拍时左肘贴近头部 / 躯干且有模糊，对应肘角空缺。未做人工逐点真值标注，不能报告位置误差。
- 浏览器确认 1× 播放，持拍手为左手；1.52 秒显示当前角度 149.0°。向前两帧至 1.44 秒，肘置信显示 0.56，质量条变为低置信，当前帧角度变为 `—`。复盘结论已保存为笔记，没有控制台错误。
- 原有 SIKANA 样本确认 1.40 秒腕近边缘、2.20 秒肘 / 腕低置信；390 × 844 下质量条可见且未覆盖播放控件。
- 12 项前端测试、TypeScript 检查及 Vite 构建通过。后端模型与测量逻辑未改动。

## 复现与留档

- 工作台记录：`Badminton Insight 正手高远球·侧面原速.mp4`。
- 会话：`9b0532607edd4b139215e1bb828dd6f2`；正式任务：`7e830df37f8a4cbeb2a4685b5ed4e845`。
- `data/qa/forehand-clear-side/left-hand/`：正式会话、任务、骨架、统计和逐帧质量 JSON。
- `data/qa/forehand-clear-side/original-vs-pose.mp4`：原画 / 骨架并排预览，75 帧，保留发布速度并标明左手。
- `data/qa/forehand-clear-side/overlay.jpg`：正式左手结果抽帧；`stroke-detail.jpg`：分析前原画抽帧。`contact-review.jpg` 是发现持拍手设置问题时的排查图，不是最终结果。

```powershell
.\.venv\Scripts\python.exe scripts/analyse_sample.py data/qa/forehand-clear-side/side-normal-speed.mp4 --name "Badminton Insight 正手高远球·侧面原速.mp4" --clip 0 2.96 1.52 --hand left --view side --notes "来源 https://www.youtube.com/watch?v=xRv1JLg4NMM 原片 425.80–428.80 秒；25fps，保留发布速度，左手持拍。" --output data/qa/forehand-clear-side/recheck
.\.venv\Scripts\python.exe scripts/export_pose_preview.py data/qa/forehand-clear-side/side-normal-speed.mp4 data/qa/forehand-clear-side/recheck/result.json data/qa/forehand-clear-side/recheck/preview.mp4 --source-start 425.8 --source-label "Badminton Insight | Source playback speed | Left-handed"
```

下一步应采集固定侧面、全身与球拍留有余量的 60 fps 实拍，并人工标注少量引拍 / 击球附近帧。现阶段适合辅助逐帧观察，尚不足以自动评价动作规范。
