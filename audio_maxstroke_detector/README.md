# audio_maxstroke_detector

从金属工件弯折机视频中自动提取“工件到达最大行程处”的视频帧。算法先用音频里的短促高频宽带冲击声建立断裂前的周期端点链，再用视频模板匹配补足断裂后弱声或无声的最大行程帧。

## 安装

本项目以 conda 作为主环境管理方式：

```bash
conda env create -f environment.yml
conda activate audio-maxstroke-detector
pip install -e .
```

运行时仍会检查 `ffmpeg` 是否在当前环境的 `PATH` 中。如果不可用，CLI 会给出明确错误提示。

## 运行

源码方式：

```bash
python -m audio_maxstroke_detector.cli detect input_video.MOV \
  --out output/test \
  --end 26 \
  --video-fallback 2 \
  --save-frames \
  --save-plots \
  --debug
```

安装后：

```bash
maxstroke-detect input_video.MOV \
  --out output/test \
  --end 26 \
  --video-fallback 2 \
  --save-frames \
  --save-plots \
  --debug
```

常用参数：

- `--start` / `--end`：只分析视频的某个时间段，单位为秒，输出时间仍对应原视频时间轴。
- `--min-period` / `--max-period`：最大行程端点之间的周期搜索范围。
- `--expected-period`：如果已知周期，优先使用该值，可提高复杂噪声场景下的稳定性。
- `--video-fallback N`：在音频链之后，用视频模板补足后续 `N` 个端点。
- `--roi "x,y,w,h"`：视频 fallback 的模板匹配区域。不传时使用画面中心区域。
- `--save-frames`：导出检测帧及 `±1` 帧，便于人工核查音画偏移。
- `--debug`：额外保存 `audio_features_debug.csv` 并输出详细进度。

## 输出

输出目录中会生成：

- `detected_max_stroke_frames.csv`：最终端点结果，字段为 `index,time_s,frame_index_0based,frame_index_1based,confidence,source,period_s,note`。
- `audio_candidates.csv`：所有音频候选峰及子特征分数，`is_selected` 表示是否进入周期链。
- `audio_endpoint_sequence.csv`：音频周期链明细。
- `detected_frames/`：检测帧和 `±1` 检查帧，仅在 `--save-frames` 时生成。
- `detected_contact_sheet.jpg`：所有检测帧的总览图。
- `impact_score_plot.png`：impact score、候选峰、音频链和视频 fallback 的诊断图。

`source` 目前包括：

- `audio_sequence`：由高频宽带冲击声和周期一致性模型选出。
- `video_template_fallback`：由断裂后的视觉模板匹配补足。

## 算法说明

音频阶段使用 `ffmpeg` 抽取 48 kHz 单声道 PCM 音频，然后计算 STFT 特征：

- RMS energy
- `hf_flux_2k`
- `hf_flux_4k`
- `hf_energy_ratio`
- `broadband_coverage`
- `spectral_flatness_high`
- `transient_sharpness`
- `sustained_penalty`

每个特征会做 robust z-score 归一化，权重集中在 `src/audio_maxstroke_detector/config.py`。候选峰只代表“可能的冲击声”，启动声、卸料声、人声、断裂声不会直接输出，必须经过 `sequence_model.py` 中的周期一致性动态规划筛选。

视频 fallback 使用音频链中的端点帧按奇偶方向建立视觉模板，在预测端点时间附近搜索 ROI，用 NCC 相似度、时间偏差和局部运动稳定性综合计算 confidence。

## ROI 建议

ROI 应尽量包含工件端点或接触区域，同时避开大面积静止机架和无关人员。格式：

```bash
--roi "x,y,w,h"
```

例如：

```bash
--roi "420,180,620,520"
```

如果 fallback 误匹配，优先调 ROI；如果音频链漏检，优先调 `--min-period`、`--max-period` 或提供 `--expected-period`。

## 调参建议

- 候选峰过少：放宽时间段、检查音频轨、适当降低 `PeakDetectionConfig.min_score` 或 `min_prominence`。
- 把杂声选进链：收紧 `--min-period/--max-period`，或设置 `--expected-period`。
- 断裂后补帧偏移：指定更稳定的 `--roi`，或调整 `VideoFallbackConfig.search_radius_sec`。
- 音画有轻微同步偏移：查看 `detected_frames/` 中的主帧和 `±1` 帧。

## 已知限制

- 如果视频没有音轨，音频阶段无法建立周期链，需要先提供包含断裂前冲击声的视频。
- 如果画面中工件端点被遮挡，视频 fallback 可能退化。
- 默认参数面向 25 fps 左右、周期约 1-3 秒的往复弯折视频；其他工况建议显式设置周期范围。
- fallback 是模板匹配而不是语义分割，对光照突变和大幅相机运动较敏感。

## 测试

```bash
pytest
```

未安装包时可在项目目录中运行：

```bash
PYTHONPATH=src pytest
```

