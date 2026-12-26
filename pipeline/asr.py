"""third-intelligence/Haas-ja-v1.5 inference wrapper with fast CUDA engine, Focus Mode, and custom vocabulary."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .postprocess import collapse_repetition_loops, split_long_segment_by_punctuation

DEFAULT_MODEL_ID = "third-intelligence/Haas-ja-v1.5"
SR = 16000


def resolve_haas_model_source(
    model_arg: str,
    project_root: Optional[Path] = None,
) -> tuple[str, bool]:
    """Return `(model_path_or_id, is_local_file)`, reusing local `.nemo` weights if present."""
    p = Path(model_arg)
    if p.is_file():
        return str(p), True
    if p.is_dir():
        nemo_files = sorted(p.glob("*.nemo"))
        if nemo_files:
            return str(nemo_files[0]), True

    if model_arg == DEFAULT_MODEL_ID and project_root is not None:
        candidates = [
            project_root / "models" / "Haas-ja-v1.5.nemo",
            project_root / "models" / "haas-ja-v1.5" / "Haas-ja-v1.5.nemo",
            project_root.parent / "haas_ja_v15_eval" / "models" / "Haas-ja-v1.5.nemo",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand), True

    return model_arg, False


def parse_vocabulary_file(vocab_path: str | Path) -> dict[str, list[str]]:
    """Parse a JSON (`{"written": ["reading", ...]}`) or TSV/text custom vocabulary file."""
    p = Path(vocab_path)
    if not p.is_file():
        raise FileNotFoundError(f"未找到自定义热词文件: {p}")
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    if p.suffix.lower() == ".json" or raw.startswith("{"):
        data = json.loads(raw)
        out: dict[str, list[str]] = {}
        for k, v in data.items():
            if isinstance(v, str):
                out[str(k)] = [v]
            elif isinstance(v, list):
                out[str(k)] = [str(x) for x in v if str(x).strip()]
        return out

    # Line-based format: `written<TAB>reading1,reading2` or `written: reading1,reading2`
    entries: dict[str, list[str]] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            word, rest = line.split("\t", 1)
        elif ":" in line:
            word, rest = line.split(":", 1)
        else:
            word, rest = line, line
        readings = [r.strip() for r in rest.split(",") if r.strip()]
        if word.strip() and readings:
            entries[word.strip()] = readings
    return entries


def resolve_torch_dtype_arg(dtype_arg: str):
    val = (dtype_arg or "auto").strip().lower()
    if val == "auto":
        return "auto"
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    return mapping[val]


class HaasASREngine:
    """Wrapper around `third-intelligence/Haas-ja-v1.5` (FastConformer + KDA + TDT)."""

    def __init__(
        self,
        model_id_or_path: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        dtype: str = "auto",
        fast: bool = True,
        precision: str = "auto",
        budget_s: float = 180.0,
        batch_hint: int = 64,
        project_root: Optional[Path] = None,
    ):
        import haas_asr
        import haas_asr.fast

        self._haas = haas_asr
        self.model_source, self.is_local = resolve_haas_model_source(
            model_id_or_path, project_root=project_root
        )
        self.requested_device = device
        self.requested_dtype = dtype
        self.precision = precision

        t0 = time.perf_counter()
        self.model = haas_asr.load_model(
            self.model_source,
            device=device,
            dtype=resolve_torch_dtype_arg(dtype),
        )
        self.device_obj = next(self.model.parameters()).device
        self.device_str = str(self.device_obj)
        self.torch_dtype = next(self.model.parameters()).dtype
        self.modes = list(getattr(self.model, "modes", ["verbatim"]))
        self.has_speaker_condition = bool(getattr(self.model, "has_speaker_condition", False))

        self.fast_transcriber = None
        self.fast_installed: list[str] = []
        self.fast_skipped: list[str] = []
        self.fast_error: Optional[str] = None
        if fast:
            try:
                self.fast_transcriber = haas_asr.fast.accelerate(
                    self.model,
                    budget_s=float(budget_s),
                    batch_hint=int(batch_hint),
                    precision=precision,
                )
                self.fast_installed = list(getattr(self.fast_transcriber, "installed", []))
                self.fast_skipped = list(getattr(self.fast_transcriber, "skipped", []))
            except Exception as exc:
                self.fast_error = repr(exc)
                print(f"[!] haas_asr.fast.accelerate 不可用 ({self.fast_error})，自动回退到标准 NeMo 推理路径。")

        self.load_sec = round(time.perf_counter() - t0, 2)
        self.idle_vram_mb = (
            round(torch.cuda.memory_allocated() / (1024**2), 1)
            if self.device_obj.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )

    def build_vocabulary(self, vocab_path: str | Path | None):
        if not vocab_path:
            return None
        entries = parse_vocabulary_file(vocab_path)
        if not entries:
            return None
        return self._haas.Vocabulary(entries)

    def embed_speaker(self, enrollment_16k: np.ndarray) -> torch.Tensor:
        if not self.has_speaker_condition:
            raise ValueError("当前模型不支持 Focus Mode 声纹条件化（请使用 third-intelligence/Haas-ja-v1.5）。")
        return self._haas.embed_speaker(self.model, enrollment_16k)

    def _run_clips(
        self,
        clips: list[np.ndarray],
        *,
        transcript_mode: str = "verbatim",
        speaker=None,
        vocabulary=None,
        vocab_guard: bool = True,
        batch_size: int = 16,
    ) -> list[str]:
        if not clips:
            return []
        mode_arg = transcript_mode if transcript_mode in self.modes else None
        if self.fast_transcriber is not None:
            return self.fast_transcriber(
                clips,
                mode=mode_arg,
                speaker=speaker,
                vocabulary=vocabulary,
                guard=vocab_guard,
            )
        return self._haas.transcribe(
            self.model,
            clips,
            batch_size=batch_size,
            mode=mode_arg,
            speaker=speaker,
            vocabulary=vocabulary,
            guard=vocab_guard,
        )

    def transcribe_track(
        self,
        audio_16k: np.ndarray,
        vad_segments: Optional[list[dict]] = None,
        transcript_mode: str = "verbatim",
        batch_size: int = 16,
        speaker=None,
        vocabulary=None,
        vocab_guard: bool = True,
        dedup_loops: bool = False,
        split_sentences: bool = True,
        max_sub_chars: int = 28,
        max_sub_duration: float = 7.0,
        chunk_seconds: float = 30.0,
        streaming: bool = False,
        stream_chunk: int = 2,
        stream_right: int = 8,
    ) -> dict:
        """Transcribe a full 16 kHz mono track (VAD-batched, quiet-point longform, or live streaming)."""
        is_cuda = self.device_obj.type == "cuda" and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        dur = len(audio_16k) / float(SR)
        all_segs: list[dict] = []
        raw_texts: list[str] = []

        if streaming:
            mode_arg = transcript_mode if transcript_mode in self.modes else None
            live = self._haas.LiveSession(
                self.model,
                method="stream",
                mode=mode_arg,
                speaker=speaker,
                vocabulary=vocabulary,
                guard=vocab_guard,
                chunk=int(stream_chunk),
                right=int(stream_right),
            )
            block = int(0.16 * SR)
            for offset in range(0, len(audio_16k), block):
                live.push(audio_16k[offset : offset + block])
                while live.step():
                    pass
            live.flush()
            for phrase in live.phrases:
                txt = phrase.text.strip()
                if dedup_loops:
                    txt = collapse_repetition_loops(txt)
                if not txt:
                    continue
                raw_texts.append(txt)
                if split_sentences:
                    all_segs.extend(
                        split_long_segment_by_punctuation(
                            phrase.start_seconds,
                            phrase.end_seconds,
                            txt,
                            max_chars=max_sub_chars,
                            max_duration=max_sub_duration,
                        )
                    )
                else:
                    all_segs.append(
                        {
                            "start": round(float(phrase.start_seconds), 3),
                            "end": round(float(phrase.end_seconds), 3),
                            "text": txt,
                        }
                    )
        else:
            spans: list[tuple[float, float]] = []
            clips: list[np.ndarray] = []
            if vad_segments is not None:
                for seg in vad_segments:
                    s_idx = int(round(float(seg["start"]) * SR))
                    e_idx = int(round(float(seg["end"]) * SR))
                    clip = audio_16k[s_idx:e_idx]
                    if len(clip) < 1600:
                        continue
                    spans.append((float(seg["start"]), float(seg["end"])))
                    clips.append(clip)
            else:
                bounds = self._haas.split_at_quiet_points(audio_16k, chunk_seconds=float(chunk_seconds))
                for s_idx, e_idx in bounds:
                    clip = audio_16k[s_idx:e_idx]
                    if len(clip) < 1600:
                        continue
                    spans.append((s_idx / float(SR), e_idx / float(SR)))
                    clips.append(clip)

            texts = self._run_clips(
                clips,
                transcript_mode=transcript_mode,
                speaker=speaker,
                vocabulary=vocabulary,
                vocab_guard=vocab_guard,
                batch_size=batch_size,
            )
            for (st, ed), txt in zip(spans, texts):
                cleaned = txt.strip()
                if dedup_loops:
                    cleaned = collapse_repetition_loops(cleaned)
                if not cleaned:
                    continue
                raw_texts.append(cleaned)
                if split_sentences:
                    all_segs.extend(
                        split_long_segment_by_punctuation(
                            st,
                            ed,
                            cleaned,
                            max_chars=max_sub_chars,
                            max_duration=max_sub_duration,
                        )
                    )
                else:
                    all_segs.append({"start": round(st, 3), "end": round(ed, 3), "text": cleaned})

        if is_cuda:
            torch.cuda.synchronize()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        else:
            peak_vram_mb = 0.0

        elapsed = round(time.perf_counter() - t0, 3)
        rtfx = round(dur / elapsed, 2) if elapsed > 0 else 0.0
        full_text = "".join(raw_texts).strip()
        return {
            "text": full_text,
            "segments": all_segs,
            "elapsed_sec": elapsed,
            "rtfx": rtfx,
            "peak_vram_mb": peak_vram_mb,
        }
