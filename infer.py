"""CLI entrypoint for third-intelligence/Haas-ja-v1.5 + TransWithAI Whisper-VAD ASMR Pipeline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.asr import DEFAULT_MODEL_ID, HaasASREngine
from pipeline.audio import (
    collect_media_files,
    load_media_16k,
    parse_time_spans,
    slice_enrollment_audio,
)
from pipeline.postprocess import merge_binaural_segments
from pipeline.subtitles import export_subtitles, resolve_subtitle_path
from pipeline.vad import WhisperVADSegmenter, resolve_vad_files


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {}


def build_arg_parser(defaults: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="third-intelligence/Haas-ja-v1.5 + TransWithAI Whisper-VAD 日语 ASMR 字幕流水线",
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help="输入音频/视频文件或目录（支持一次传入多个路径或拖拽到 .bat 上）",
    )
    p.add_argument("--config", default=str(PROJECT_ROOT / "config.json"), help="配置文件路径")
    p.add_argument("--model", default=defaults.get("model", DEFAULT_MODEL_ID), help="模型 ID 或本地 .nemo 路径")
    p.add_argument(
        "--transcript_mode",
        choices=["verbatim", "intended"],
        default=defaults.get("transcript_mode", "verbatim"),
        help="输出风格: verbatim(逐字保留语气/口吃，推荐 ASMR) 或 intended(意图整文，去填充词)",
    )

    p.add_argument(
        "--channel_mode",
        choices=["mix", "binaural", "left", "right"],
        default=defaults.get("channel_mode", "mix"),
        help="声道模式: mix(混音), binaural(双耳自动分轨合并), left(左声道), right(右声道)",
    )
    p.add_argument("--binaural_corr_threshold", type=float, default=defaults.get("binaural_corr_threshold", 0.85))
    p.add_argument("--binaural_label", choices=["tag", "dash", "none"], default=defaults.get("binaural_label", "tag"))
    p.add_argument(
        "--save_ear_subtitles",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("save_ear_subtitles", True),
    )
    p.add_argument(
        "--ear_subdir",
        default=defaults.get("ear_subdir", "LR"),
        help="双耳分轨模式下 L/R 单耳字幕的存放子文件夹名（默认 LR；填 none 则不建 LR 目录）",
    )
    p.add_argument(
        "--split_ear_lr",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("split_ear_lr", True),
        help="在单耳子目录下进一步拆分为 L/ 与 R/ 文件夹",
    )

    p.add_argument(
        "--vad",
        dest="vad_enabled",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("vad_enabled", True),
    )
    p.add_argument("--vad_model", default=defaults.get("vad_model", ""), help="Whisper-VAD ONNX 路径或目录")
    p.add_argument("--vad_repo", default=defaults.get("vad_repo", "TransWithAI/Whisper-Vad-EncDec-ASMR-onnx"))
    p.add_argument("--vad_threshold", type=float, default=defaults.get("vad_threshold", 0.5))
    p.add_argument("--vad_min_speech_ms", type=int, default=defaults.get("vad_min_speech_ms", 250))
    p.add_argument("--vad_min_silence_ms", type=int, default=defaults.get("vad_min_silence_ms", 300))
    p.add_argument("--vad_speech_pad_ms", type=int, default=defaults.get("vad_speech_pad_ms", 80))
    p.add_argument("--vad_max_speech_s", type=float, default=defaults.get("vad_max_speech_s", 12.0))
    p.add_argument("--vad_threads", type=int, default=defaults.get("vad_threads", 4))

    p.add_argument("--fast", action=argparse.BooleanOptionalAction, default=defaults.get("fast", True))
    p.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp8", "mxfp8", "fp32", "int8"],
        default=defaults.get("precision", "auto"),
        help="快速引擎精度（RTX 40系/L4 默认 auto=动态FP8，也可指定 bf16）",
    )
    p.add_argument("--budget_s", type=float, default=defaults.get("budget_s", 180.0))
    p.add_argument("--batch_hint", type=int, default=defaults.get("batch_hint", 64))
    p.add_argument("--batch_size", type=int, default=defaults.get("batch_size", 16))
    p.add_argument("--chunk_seconds", type=float, default=defaults.get("chunk_seconds", 30.0))

    p.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("streaming", False),
        help="启用 LiveSession 低延迟流式模式（默认 0.80s 算法延迟）",
    )
    p.add_argument("--stream_chunk", type=int, default=defaults.get("stream_chunk", 2))
    p.add_argument("--stream_right", type=int, default=defaults.get("stream_right", 8))

    # Focus Mode (ReDimNet2-B6 speaker conditioning) & Custom Vocabulary
    p.add_argument(
        "--speaker_audio",
        default=defaults.get("speaker_audio", ""),
        help="Focus Mode 目标说话人参考音频路径（0.5-60秒干净独白）",
    )
    p.add_argument(
        "--speaker_span",
        default=defaults.get("speaker_span", ""),
        help="从当前音频截取目标说话人声纹的时间段，如 0-7.2,15.7-26.8",
    )
    p.add_argument(
        "--speaker_channel",
        choices=["mix", "left", "right"],
        default=defaults.get("speaker_channel", "mix"),
        help="配合 --speaker_span 使用的截取声道",
    )
    p.add_argument(
        "--vocab",
        default=defaults.get("vocab", ""),
        help="自定义热词词表文件（JSON 或 TSV，如 角色名\\t假名读音）",
    )
    p.add_argument(
        "--vocab_guard",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("vocab_guard", True),
        help="热词偏置防误触发守护（推荐开启）",
    )

    p.add_argument(
        "--split_sentences",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("split_sentences", True),
        help="按标点比例将过长字幕段细分为易读单行",
    )
    p.add_argument("--max_sub_chars", type=int, default=defaults.get("max_sub_chars", 28))
    p.add_argument("--max_sub_duration", type=float, default=defaults.get("max_sub_duration", 7.0))
    p.add_argument(
        "--dedup_loops",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("dedup_loops", False),
        help="折叠极端重复片段（Haas TDT 默认关闭以保留真实 ASMR 拟声词）",
    )

    default_fmts = ",".join(defaults.get("output_formats", ["srt"]))
    p.add_argument("--output_format", default=default_fmts, help="输出格式，逗号分隔，如 srt,vtt,lrc,txt,json")
    p.add_argument(
        "--format_subdir",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("format_subdir", True),
        help="按字幕格式分目录存放（如 srt/、lrc/、vtt/、txt/、json/）",
    )
    p.add_argument("--output_dir", default=defaults.get("output_dir", ""), help="输出目录（留空则输出到源文件同级目录或方式子目录）")
    p.add_argument(
        "--output_subdir",
        default=defaults.get("output_subdir", "auto"),
        help="当 --output_dir 留空时的输出子文件夹名：auto(按运行方式自动分文件夹，默认)、none(直接放在源文件旁) 或自定义文件夹名",
    )
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=defaults.get("recursive", True))
    p.add_argument("--device", default=defaults.get("device", "auto"))
    p.add_argument("--dtype", default=defaults.get("dtype", "auto"))
    return p


_CHANNEL_LABELS = {
    "mix": "标准混音",
    "binaural": "双耳分轨",
    "left": "左声道",
    "right": "右声道",
}


def infer_default_output_subdir(
    backend: str = "local",
    channel_mode: str = "mix",
    vad_enabled: bool = True,
    transcript_mode: str = "verbatim",
    focus_enabled: bool = False,
    streaming: bool = False,
    gpu: str = "",
) -> str:
    """Build a descriptive per-mode subfolder name to prevent concurrent modes from overwriting each other."""
    mode_label = _CHANNEL_LABELS.get(channel_mode, channel_mode)

    if backend == "local":
        if streaming:
            return f"Haas_本地_流式_{mode_label}"
        if focus_enabled:
            name = "Haas_本地_声纹Focus"
            if channel_mode != "mix":
                name += f"_{mode_label}"
            if transcript_mode == "intended":
                name += "_意図整文"
            return name
        if transcript_mode == "intended":
            name = "Haas_本地_意図整文"
            if channel_mode != "mix":
                name += f"_{mode_label}"
            if not vad_enabled:
                name += "_无VAD"
            return name
        if not vad_enabled:
            name = "Haas_本地_无VAD直出"
            if channel_mode != "mix":
                name += f"_{mode_label}"
            return name
        return f"Haas_本地_{mode_label}"

    if backend in ("colab", "modal"):
        cloud_label = "Colab云端" if backend == "colab" else "Modal云端"
        parts = ["Haas", cloud_label]
        if gpu:
            parts.append(gpu.upper())
        if focus_enabled:
            parts.append("声纹Focus")
        if transcript_mode == "intended":
            parts.append("意図整文")
        if not vad_enabled:
            parts.append("无VAD")
        parts.append(mode_label)
        return "_".join(parts)

    return f"Haas_{backend}_{mode_label}"


def resolve_effective_subdir(output_subdir: str, **kwargs) -> str:
    """Resolve `output_subdir` ('auto', 'none'/empty, or custom name)."""
    val = (output_subdir or "").strip()
    if val.lower() in ("", "none", "flat", "."):
        return ""
    if val.lower() == "auto":
        return infer_default_output_subdir(**kwargs)
    return val


def resolve_output_base(
    media_path: Path,
    output_dir: str,
    output_subdir: str = "",
    create_dir: bool = True,
) -> Path:
    if output_dir:
        out_root = Path(output_dir)
        if create_dir:
            out_root.mkdir(parents=True, exist_ok=True)
        return out_root / media_path.stem
    if output_subdir:
        out_root = media_path.parent / output_subdir
        if create_dir:
            out_root.mkdir(parents=True, exist_ok=True)
        return out_root / media_path.stem
    return media_path.with_suffix("")


def all_outputs_exist(base_path: Path, formats: list[str], format_subdir: bool = True) -> bool:
    return all(
        resolve_subtitle_path(base_path, fmt, format_subdir=format_subdir).exists()
        for fmt in formats
    )


def run_pipeline(args: argparse.Namespace) -> int:
    raw_inputs = list(args.inputs)
    if not raw_inputs:
        print("=" * 60)
        print("Haas-ja-v1.5 + TransWithAI Whisper-VAD ASMR ASR Pipeline")
        print("请拖入音频/视频文件或文件夹到此处，然后按回车（直接回车退出）:")
        try:
            entered = input("> ").strip()
        except EOFError:
            entered = ""
        if not entered:
            return 0
        raw_inputs = [entered]

    media_files = collect_media_files(raw_inputs, recursive=args.recursive)
    if not media_files:
        print("[!] 未找到支持的音视频文件。")
        return 1

    formats = [f.strip().lower().lstrip(".") for f in args.output_format.split(",") if f.strip()]
    if not formats:
        formats = ["srt"]

    focus_enabled = bool((args.speaker_audio or "").strip() or (args.speaker_span or "").strip())
    effective_subdir = resolve_effective_subdir(
        args.output_subdir,
        backend="local",
        channel_mode=args.channel_mode,
        vad_enabled=args.vad_enabled,
        transcript_mode=args.transcript_mode,
        focus_enabled=focus_enabled,
        streaming=args.streaming,
    )
    if not args.output_dir and effective_subdir:
        print(f"[*] 输出子目录: {effective_subdir}")

    pending_files = []
    for mp in media_files:
        base_out = resolve_output_base(
            mp, args.output_dir, output_subdir=effective_subdir, create_dir=False
        )
        if not args.overwrite and all_outputs_exist(base_out, formats, format_subdir=args.format_subdir):
            print(f"[SKIP] 已存在全部目标输出，跳过: {mp.name}")
        else:
            pending_files.append(mp)

    if not pending_files:
        print("[+] 所有文件均已处理完成。")
        return 0

    vad_segmenter: WhisperVADSegmenter | None = None
    if args.vad_enabled and not args.streaming:
        onnx_path, meta_path = resolve_vad_files(
            args.vad_model, vad_repo=args.vad_repo, project_root=PROJECT_ROOT
        )
        print(f"[*] 加载 Whisper-VAD: {onnx_path}")
        vad_segmenter = WhisperVADSegmenter(
            onnx_path, metadata_path=meta_path, num_threads=args.vad_threads
        )
    elif args.streaming:
        print("[*] 已启用 0.80s 低延迟流式模式（LiveSession 内置静音分句）。")
    else:
        print(f"[*] 已禁用 VAD，将按 Haas 官方静音点切块 ({args.chunk_seconds:.0f}s) 批处理整轨。")

    asr_engine = HaasASREngine(
        model_id_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        fast=args.fast,
        precision=args.precision,
        budget_s=args.budget_s,
        batch_hint=args.batch_hint,
        project_root=PROJECT_ROOT,
    )
    fast_tag = "fast-engine" if asr_engine.fast_transcriber is not None else "nemo-standard"
    print(
        f"[*] 加载 Haas ASR 模型: {asr_engine.model_source} | device={asr_engine.device_str} | "
        f"dtype={asr_engine.torch_dtype} | engine={fast_tag} ({args.precision}) | "
        f"用时 {asr_engine.load_sec}s | 静态显存 {asr_engine.idle_vram_mb} MB"
    )

    vocabulary = asr_engine.build_vocabulary(args.vocab) if args.vocab else None
    if vocabulary is not None:
        print(f"[*] 已加载自定义热词词表: {args.vocab} (guard={args.vocab_guard})")

    fixed_voiceprint = None
    if args.speaker_audio:
        spk_path = Path(args.speaker_audio.strip().strip('"').strip("'"))
        spk_ch, spk_dur, _ = load_media_16k(spk_path)
        spk_arr = spk_ch["mix"][: int(60.0 * 16000)]
        fixed_voiceprint = asr_engine.embed_speaker(spk_arr)
        print(f"[*] Focus Mode 已注册外部参考声纹: {spk_path.name} ({min(spk_dur, 60.0):.1f}s)")

    speaker_spans = parse_time_spans(args.speaker_span) if args.speaker_span else []

    for idx, media_path in enumerate(pending_files, 1):
        print(f"\n[{idx}/{len(pending_files)}] 处理文件: {media_path}")
        t_file0 = time.perf_counter()
        channels, dur, stereo_info = load_media_16k(
            media_path, corr_threshold=args.binaural_corr_threshold
        )
        print(
            f"  音频时长: {dur:.2f}s | 立体声: {stereo_info['is_stereo']} | "
            f"L/R相关: {stereo_info['lr_corr']:.3f} | 双耳独立: {stereo_info['is_binaural']}"
        )

        voiceprint = fixed_voiceprint
        if voiceprint is None and speaker_spans:
            src_ch = args.speaker_channel if args.speaker_channel in channels else "mix"
            enr_clip = slice_enrollment_audio(channels[src_ch], speaker_spans)
            voiceprint = asr_engine.embed_speaker(enr_clip)
            print(
                f"  [*] Focus Mode 已从本文件 [{src_ch}] 提取声纹: {args.speaker_span} ({len(enr_clip) / 16000.0:.1f}s)"
            )

        mode = args.channel_mode
        if mode in ("left", "right") and mode not in channels:
            print("  [!] 音频为单声道，自动回退为 mix。")
            mode = "mix"
        elif mode == "binaural" and (not stereo_info["is_stereo"] or not stereo_info["is_binaural"]):
            print("  [*] 左右声道高度一致（非独立双耳对话），自动转为单次 mix 转写以节省耗时。")
            mode = "mix"

        def run_single_channel(ch_name: str):
            audio_arr = channels[ch_name]
            vad_segs = None
            vad_stats = None
            if vad_segmenter is not None:
                vad_segs, vad_stats = vad_segmenter.segment(
                    audio_arr,
                    threshold=args.vad_threshold,
                    min_speech_duration_ms=args.vad_min_speech_ms,
                    min_silence_duration_ms=args.vad_min_silence_ms,
                    speech_pad_ms=args.vad_speech_pad_ms,
                    max_speech_duration_s=args.vad_max_speech_s,
                )
                print(
                    f"  VAD [{ch_name}]: 检出 {vad_stats['num_segments']} 段 | "
                    f"有效语音 {vad_stats['speech_sec']}s ({vad_stats['speech_ratio_pct']}%) | "
                    f"耗时 {vad_stats['vad_elapsed_sec']}s"
                )
            res = asr_engine.transcribe_track(
                audio_arr,
                vad_segments=vad_segs,
                transcript_mode=args.transcript_mode,
                batch_size=args.batch_size,
                speaker=voiceprint,
                vocabulary=vocabulary,
                vocab_guard=args.vocab_guard,
                dedup_loops=args.dedup_loops,
                split_sentences=args.split_sentences,
                max_sub_chars=args.max_sub_chars,
                max_sub_duration=args.max_sub_duration,
                chunk_seconds=args.chunk_seconds,
                streaming=args.streaming,
                stream_chunk=args.stream_chunk,
                stream_right=args.stream_right,
            )
            print(
                f"  ASR [{ch_name}]: 耗时 {res['elapsed_sec']}s (RTFx={res['rtfx']}x) | "
                f"峰值显存 {res['peak_vram_mb']} MB | 字数 {len(res['text'])}"
            )
            return res, vad_stats

        base_out = resolve_output_base(
            media_path, args.output_dir, output_subdir=effective_subdir, create_dir=True
        )

        if mode == "binaural":
            res_l, vad_l = run_single_channel("left")
            res_r, vad_r = run_single_channel("right")
            merged_segs = merge_binaural_segments(
                res_l["segments"], res_r["segments"], label_mode=args.binaural_label
            )
            meta = {
                "model": args.model,
                "transcript_mode": args.transcript_mode,
                "focus_mode": voiceprint is not None,
                "file": media_path.name,
                "duration_sec": round(dur, 2),
                "channel_mode": "binaural",
                "stereo_info": stereo_info,
                "vad_left": vad_l,
                "vad_right": vad_r,
                "asr_left_sec": res_l["elapsed_sec"],
                "asr_right_sec": res_r["elapsed_sec"],
            }
            written = export_subtitles(
                merged_segs,
                base_out,
                formats,
                meta=meta,
                format_subdir=args.format_subdir,
            )
            if args.save_ear_subtitles:
                ear_fmts = [f for f in formats if f in ("srt", "vtt", "lrc", "txt")] or ["srt"]
                written.extend(
                    export_subtitles(
                        res_l["segments"],
                        base_out,
                        ear_fmts,
                        format_subdir=args.format_subdir,
                        ear_tag="L",
                        ear_subdir=args.ear_subdir,
                        split_ear_lr=args.split_ear_lr,
                    )
                )
                written.extend(
                    export_subtitles(
                        res_r["segments"],
                        base_out,
                        ear_fmts,
                        format_subdir=args.format_subdir,
                        ear_tag="R",
                        ear_subdir=args.ear_subdir,
                        split_ear_lr=args.split_ear_lr,
                    )
                )
        else:
            res, vad_stats = run_single_channel(mode)
            meta = {
                "model": args.model,
                "transcript_mode": args.transcript_mode,
                "focus_mode": voiceprint is not None,
                "file": media_path.name,
                "duration_sec": round(dur, 2),
                "channel_mode": mode,
                "stereo_info": stereo_info,
                "vad": vad_stats,
                "asr_elapsed_sec": res["elapsed_sec"],
                "rtfx": res["rtfx"],
                "peak_vram_mb": res["peak_vram_mb"],
            }
            written = export_subtitles(
                res["segments"],
                base_out,
                formats,
                meta=meta,
                full_text=res["text"],
                format_subdir=args.format_subdir,
            )

        total_t = round(time.perf_counter() - t_file0, 2)
        print(f"  [+] 完成（总耗时 {total_t}s），已输出 {len(written)} 个文件:")
        for wp in written:
            print(f"      - {wp}")

    return 0


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    known, _ = pre.parse_known_args()
    defaults = load_config(Path(known.config))
    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    raise SystemExit(run_pipeline(args))


if __name__ == "__main__":
    main()
