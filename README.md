# Haas-ja-v1.5 + Whisper-VAD 日语 ASMR 字幕生成流水线

参照 [`Cohere-Transcribe-ASMR-Pipeline`](../Cohere-Transcribe-ASMR-Pipeline) 与 [`TransWithAI/Faster-Whisper-TransWithAI-ChickenRice`](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice) 的交互与工程设计，基于 **`third-intelligence/Haas-ja-v1.5`**（629M，Apache 2.0，FastConformer + KDA + TDT）与 **`TransWithAI/Whisper-Vad-EncDec-ASMR-onnx`** 实测优化后的本地（WSL2 / Linux）/ Colab / Modal 批量日语音视频转写工具。

## 为什么选 Haas-ja-v1.5 做日语 ASMR？

- **零自回归死循环**：TDT 非自回归单调解码，彻底杜绝喘息/舔耳/亲吻声引发的 448-token 复读截断。
- **千倍实时 + 超低显存**：本机 RTX 4060（8 GB）启用 `haas_asr.fast`（Ada SM89 动态 FP8 + Triton KDA + CUDA Graph TDT）后，峰值显存仅 **~2.27 GB**，稳态速度达 **1,650×–2,700× 实时**（17 分钟音频仅需约 0.57 秒）。
- **内置 Focus Mode（ReDimNet2-B6 声纹锁人）**：在单声道或无法分轨的多人重叠混音中，仅需 0.5–60 秒目标说话人干净独白即可聚焦跟踪该角色台词（实测可将重叠混音中主对白行召回率提升 **+30.6 个百分点**）。
- **双风格 + 自定义热词 + 零审查**：支持 `verbatim`（逐字保留语气/口吃）与 `intended`（意图整文）、自定义角色名/专有词热词偏置，且全程无敏感词拒答。

## 流水线架构

```text
音视频输入 (WAV/MP3/FLAC/MP4/MKV...)
  ├─▶ 16 kHz 解码 & 50 ms 帧能量立体声相关性分析 (L/R Corr)
  │     ├─ mix 模式：左右平均混音
  │     └─ binaural 模式：若判为独立双耳语音，自动分轨跑 L / R
  ├─▶ TransWithAI Whisper-VAD (ASMR 专用 ONNX)
  │     └─ 默认 max_speech=12s / min_silence=300ms / speech_pad=80ms
  │        （既补齐精准句级时间轴，又进一步提升三人/双耳场景召回率）
  ├─▶ third-intelligence/Haas-ja-v1.5 (629M, Apache 2.0)
  │     └─ haas_asr.fast 批量 GPU 加速 (1650x-2700x 实时，峰值显存 ~2.27 GB)
  │        支持 verbatim/intended、Focus Mode 声纹锁人、自定义热词、0.80s 流式
  └─▶ 后处理与导出
        ├─ 按句末标点比例细切过长字幕段（保证 SRT/LRC 单行易读）
        ├─ 双耳居中台词去重合并 + [L] / [R] 同时说话标记
        └─ 按格式分目录导出 SRT / VTT / LRC / TXT / JSON（支持断点跳过）
```

## 快速上手（Windows 拖拽运行）

将音视频文件或整个文件夹直接**拖放到以下任意 `.bat` 脚本**上即可（本地 GPU `.bat` 会通过 `wsl_runner.py` 自动将 Windows 路径转换为 WSL2 `/mnt/...` 并调用 WSL2 CUDA 环境，支持中文/日文文件名与空格）：

| 启动脚本 | 适用场景 | 核心参数 |
|---|---|---|
| `运行(标准混音)(GPU).bat` | 一般日语音声、单人或轻度重叠 | `--channel_mode mix --output_format srt,lrc` |
| `运行(双耳分轨)(GPU).bat` | **ASMR 双耳左右独立说话、3P/多人音声（最推荐）** | `--channel_mode binaural --output_format srt,lrc` |
| `运行(意図整文)(GPU).bat` | 去除口吃/填充词的整洁书面字幕 | `--transcript_mode intended --channel_mode mix --output_format srt,lrc` |
| `运行(无VAD直出)(GPU).bat` | 不依赖 Whisper-VAD，按官方 30s 静音点直出 | `--no-vad --channel_mode mix --output_format srt` |
| `运行(Colab云端GPU).bat` | 无本地 GPU 时一键提交 Google Colab CLI | `colab_infer.py --gpu T4 --channel_mode binaural --output_format srt,lrc` |
| `运行(Modal云端GPU).bat` | Modal Serverless L4 GPU 双耳分轨批处理 | `modal_infer.py --gpu L4 --channel-mode binaural --output-format srt,lrc` |
| `运行(Modal云端GPU-混音).bat` | Modal Serverless L4 GPU 标准混音批处理 | `modal_infer.py --gpu L4 --channel-mode mix --output-format srt,lrc` |

> 双击任意 `.bat` 不拖入文件时，也会进入交互式路径提示界面。

## 环境安装（Linux / WSL2，Python 3.11+）

`haas-asr` 依赖 `nemo-toolkit[asr]>=2.7.3,<2.8` 与 `flash-linear-attention==0.5.2`（Triton CUDA 内核），在 Windows 上强烈建议在 **WSL2 Ubuntu** 中安装（本机已验证 RTX 4060 零跳过启用全部加速内核）：

```bash
# 在 WSL2 Ubuntu 中安装
uv venv --python 3.12 /home/$USER/.venvs/haas-asr
uv pip install --python /home/$USER/.venvs/haas-asr/bin/python -r requirements.txt
# 需确保系统已安装 ffmpeg（sudo apt-get install -y ffmpeg）
```

- 可通过环境变量自定义 WSL 发行版与解释器路径：`HAAS_WSL_DISTRO`（默认 `Ubuntu`）、`HAAS_WSL_PYTHON`（默认 `/home/san/.venvs/haas-asr/bin/python`）。
- **离线模型自动复用**：程序会自动检测并使用 `models/Haas-ja-v1.5.nemo`、`../haas_ja_v15_eval/models/Haas-ja-v1.5.nemo` 与 `models/vad/model.onnx`（或 `../ASR Transcription Studio/models/vad/model.onnx`）；若本地不存在则自动从 Hugging Face Hub 下载。

## 命令行常用参数

```bash
python infer.py <文件或目录...> [选项]
# 或在 Windows 命令行下经由 WSL2 桥接运行：
python wsl_runner.py <Windows文件或目录...> [选项]
```

| 参数 | 默认值 (`config.json`) | 说明 |
|---|---|---|
| `--model` | `third-intelligence/Haas-ja-v1.5` | 模型 ID 或本地 `.nemo` 路径 |
| `--transcript_mode` | `verbatim` | `verbatim`（保留口语/感叹词，推荐 ASMR）或 `intended`（去填充词整文） |
| `--channel_mode` | `mix` | `mix` / `binaural`（自动分轨合并）/ `left` / `right` |
| `--binaural_label` | `tag` | 双耳独有台词前缀：`tag`（`[L]`/`[R]`）、`dash`（`-`）或 `none` |
| `--ear_subdir` | `LR` | 双耳分轨模式下 L/R 单耳字幕存放子目录（如 `srt/LR/L/`、`srt/LR/R/`；填 `none` 扁平化） |
| `--split_ear_lr / --no-split_ear_lr` | `--split_ear_lr` | 在 `LR/` 下进一步拆分为 `L/` 与 `R/` 子目录 |
| `--vad / --no-vad` | `--vad` | 是否启用 `TransWithAI/Whisper-Vad-EncDec-ASMR-onnx` |
| `--vad_max_speech_s` | `12.0` | 单段最长秒数（12s 兼顾精准时间轴与高召回） |
| `--vad_min_silence_ms` | `300` | 切段最小静音时长 |
| `--fast / --no-fast` | `--fast` | 是否启用 `haas_asr.fast.accelerate` 极速引擎 |
| `--precision` | `auto` | `auto`（RTX 40系/L4 为动态 FP8）、`bf16`、`fp8`、`mxfp8` |
| `--budget_s` | `180.0` | 每批编码器填充秒数预算（8 GB 显存安全值；24 GB 显卡可调高到 500–1000） |
| `--speaker_audio` | `""` | **Focus Mode**：目标说话人参考独白音频（0.5–60 秒） |
| `--speaker_span` | `""` | **Focus Mode**：从当前音频直接截取参考声纹的时间段，如 `0-7.2,15.7-26.8` |
| `--speaker_channel` | `mix` | 配合 `--speaker_span` 使用的声道（`mix` / `left` / `right`） |
| `--vocab` | `""` | **自定义热词文件**（JSON `{"词": ["读音"]}` 或 TSV `词\t读音1,读音2`） |
| `--streaming / --no-streaming` | `--no-streaming` | 启用 `LiveSession` 0.80s 算法延迟流式转写 |
| `--split_sentences / --no-split_sentences` | `--split_sentences` | 按标点比例将过长字幕段细分为易读单行（`--max_sub_chars 28`） |
| `--output_format` | `srt` | 逗号分隔：`srt,vtt,lrc,txt,json` |
| `--format_subdir / --no-format_subdir` | `--format_subdir` | 按格式分目录存放（`<输出目录>/srt/`、`lrc/`、`vtt/`、`txt/`、`json/`） |
| `--output_dir` | `""` | 自定义输出目录（留空则按运行模式自动分目录） |
| `--overwrite` | `False` | 强制重新转写并覆盖已存在的输出文件 |

### Focus Mode（单声道重叠混音按角色提取）示例

```bash
# 从当前音频前段独白截取 18 秒注册声纹，在混音中聚焦转写目标角色：
python wsl_runner.py "E:\ASMR\track05.wav" --channel_mode mix --speaker_span "1.06-23.48,33.08-48.32" --speaker_channel right --output_format srt,lrc

# 或直接提供外部参考音频 + 自定义角色热词词表：
python wsl_runner.py "E:\ASMR\track01.wav" --speaker_audio "E:\ASMR\cv_a_solo.wav" --vocab "E:\ASMR\vocab.json" --output_format srt
```

## 云端 GPU 调用（三种方案）

1. **Google Colab CLI（`colab_infer.py` / `运行(Colab云端GPU).bat`）**：本地 16 kHz FLAC 预压缩 + 512 KB 稳定分片上传 + 远端后台守护轮询 + 自动 `colab stop`。
   ```bash
   python colab_infer.py "音频路径" --gpu T4 --channel_mode binaural --output_format srt,lrc
   ```
2. **独立 Colab Notebook**：直接打开 [`colab/haas_ja_v15_colab.ipynb`](colab/haas_ja_v15_colab.ipynb) 在 Colab T4 / L4 / A100 上交互运行（含双耳分轨与 Focus Mode 示例）。
3. **Modal Serverless GPU（`modal_infer.py` / `运行(Modal云端GPU).bat`）**：持久化 Volume `haas-asr-asmr-cache` 缓存模型权重，默认 L4（Ada SM89 动态 FP8，千倍实时，单轨成本极低）：
   ```bash
   python -m modal run modal_infer.py --gpu L4 --channel-mode binaural --output-format srt,lrc --input-path "音频路径"
   ```
