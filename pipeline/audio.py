"""Media discovery, decoding (soundfile + ffmpeg fallback), stereo analysis, and speaker span slicing."""
from __future__ import annotations

import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".ts", ".flv"}
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def collect_media_files(inputs: list[str], recursive: bool = True) -> list[Path]:
    """Expand file and directory paths into a deduplicated, sorted list of media files."""
    seen: set[Path] = set()
    files: list[Path] = []
    for raw in inputs:
        cleaned = raw.strip().strip('"').strip("'")
        if not cleaned:
            continue
        p = Path(cleaned)
        if not p.exists():
            print(f"[!] 路径不存在，已跳过: {p}")
            continue
        if p.is_file():
            if p.suffix.lower() in MEDIA_EXTENSIONS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(p)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            for item in sorted(it):
                if item.is_file() and item.suffix.lower() in MEDIA_EXTENSIONS:
                    rp = item.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(item)
    return files


def analyze_stereo(
    left: np.ndarray,
    right: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 50,
    corr_threshold: float = 0.85,
) -> dict:
    """Measure frame-level L/R correlation when both channels are active to detect binaural speech."""
    n = min(len(left), len(right))
    if n == 0:
        return {"is_stereo": True, "lr_corr": 1.0, "both_active_ratio": 0.0, "is_binaural": False}

    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = n // frame_len
    if n_frames == 0:
        corr = (
            float(np.corrcoef(left[:n], right[:n])[0, 1])
            if np.std(left[:n]) > 1e-6 and np.std(right[:n]) > 1e-6
            else 1.0
        )
        return {
            "is_stereo": True,
            "lr_corr": round(corr, 4),
            "both_active_ratio": 1.0,
            "is_binaural": corr < corr_threshold,
        }

    l_frames = left[: n_frames * frame_len].reshape(n_frames, frame_len)
    r_frames = right[: n_frames * frame_len].reshape(n_frames, frame_len)

    l_rms = np.sqrt(np.mean(l_frames**2, axis=1))
    r_rms = np.sqrt(np.mean(r_frames**2, axis=1))
    energy_floor = max(1e-4, 0.05 * float(max(np.percentile(l_rms, 95), np.percentile(r_rms, 95))))

    both_active = (l_rms > energy_floor) & (r_rms > energy_floor)
    both_active_ratio = float(np.mean(both_active))

    if np.any(both_active):
        la = l_frames[both_active].ravel()
        ra = r_frames[both_active].ravel()
    else:
        la = left[:n]
        ra = right[:n]

    if np.std(la) < 1e-7 or np.std(ra) < 1e-7:
        corr = 1.0 if np.allclose(la, ra, atol=1e-5) else 0.0
    else:
        corr = float(np.corrcoef(la, ra)[0, 1])
        if np.isnan(corr):
            corr = 0.0

    return {
        "is_stereo": True,
        "lr_corr": round(corr, 4),
        "both_active_ratio": round(both_active_ratio, 4),
        "is_binaural": corr < corr_threshold,
    }


def _probe_channels_ffmpeg(path: Path) -> int:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return max(1, int(proc.stdout.strip().splitlines()[0]))
    except Exception:
        return 2


def _decode_via_ffmpeg_16k(path: Path) -> tuple[np.ndarray, int]:
    ch = min(2, _probe_channels_ffmpeg(path))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        str(ch),
        "-ar",
        "16000",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"ffmpeg 解码失败 ({path.name}): {err}")
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    if ch == 2:
        arr = arr[: (len(arr) // 2) * 2].reshape(-1, 2)
    return arr, 16000


def load_media_16k(
    path: Path,
    corr_threshold: float = 0.85,
) -> tuple[dict[str, np.ndarray], float, dict]:
    """Load audio/video into 16 kHz float32 channels (`mix`, and `left`/`right` if stereo)."""
    wav: np.ndarray | None = None
    sr: int = 16000

    if path.suffix.lower() in {".wav", ".flac", ".ogg", ".opus"}:
        try:
            with open(path, "rb") as f:
                wav, sr = sf.read(f, dtype="float32")
        except Exception:
            wav = None

    if wav is None:
        wav, sr = _decode_via_ffmpeg_16k(path)

    if wav.ndim == 1 or (wav.ndim == 2 and wav.shape[1] == 1):
        mono = wav.reshape(-1).astype(np.float32)
        dur = len(mono) / sr
        if sr != 16000:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
        stereo_info = {
            "is_stereo": False,
            "lr_corr": 1.0,
            "both_active_ratio": 0.0,
            "is_binaural": False,
        }
        return {"mix": np.ascontiguousarray(mono)}, dur, stereo_info

    left = np.ascontiguousarray(wav[:, 0], dtype=np.float32)
    right = np.ascontiguousarray(wav[:, 1], dtype=np.float32)
    dur = len(left) / sr
    if sr != 16000:
        left = librosa.resample(left, orig_sr=sr, target_sr=16000).astype(np.float32)
        right = librosa.resample(right, orig_sr=sr, target_sr=16000).astype(np.float32)
    mix = np.ascontiguousarray(0.5 * (left + right), dtype=np.float32)
    stereo_info = analyze_stereo(left, right, sr=16000, corr_threshold=corr_threshold)
    return {"mix": mix, "left": left, "right": right}, dur, stereo_info


def parse_time_spans(spec: str) -> list[tuple[float, float]]:
    """Parse comma-separated time spans like '0-7.2,15.7-26.8' or '01:05-01:20' into seconds."""
    def _parse_ts(tok: str) -> float:
        parts = [p.strip() for p in tok.strip().split(":")]
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        raise ValueError(f"无法解析时间戳: {tok!r}")

    spans: list[tuple[float, float]] = []
    for item in (spec or "").split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if "-" not in cleaned:
            raise ValueError(f"时间段格式应为 start-end，收到: {cleaned!r}")
        a, b = cleaned.split("-", 1)
        st, ed = _parse_ts(a), _parse_ts(b)
        if ed <= st:
            raise ValueError(f"时间段结束必须大于开始: {cleaned!r}")
        spans.append((st, ed))
    return spans


def slice_enrollment_audio(
    audio_16k: np.ndarray,
    spans: list[tuple[float, float]],
    sr: int = 16000,
    max_seconds: float = 60.0,
) -> np.ndarray:
    """Concatenate time spans from 16 kHz audio for Focus Mode enrollment (capped at 60 s)."""
    parts: list[np.ndarray] = []
    total_len = len(audio_16k)
    for st, ed in spans:
        s_idx = max(0, min(total_len, int(round(st * sr))))
        e_idx = max(s_idx, min(total_len, int(round(ed * sr))))
        if e_idx > s_idx:
            parts.append(audio_16k[s_idx:e_idx])
    if not parts:
        raise ValueError("声纹时间段在音频范围内未截取到有效样本。")
    clip = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    max_samples = int(max_seconds * sr)
    if len(clip) > max_samples:
        clip = np.ascontiguousarray(clip[:max_samples], dtype=np.float32)
    if len(clip) < int(0.5 * sr):
        raise ValueError(f"声纹片段过短 ({len(clip) / sr:.2f}s)，Haas Focus Mode 至少需要 0.5 秒。")
    return clip


def compress_to_16k_flac(src_path: Path, dst_path: Path) -> Path:
    """Compress any audio/video to 16-bit 16 kHz FLAC (preserving stereo up to 2ch) for fast cloud upload."""
    ch = min(2, _probe_channels_ffmpeg(src_path))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        str(ch),
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        "-compression_level",
        "8",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not dst_path.exists():
        raw_err = proc.stderr
        err = (raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err))[-1000:]
        raise RuntimeError(f"ffmpeg FLAC 预压缩失败 ({src_path.name}): {err}")
    return dst_path


def prepare_cloud_upload(src_path: Path, tmp_dir: Path, stem: str = "upload") -> tuple[Path, str]:
    """Prepare the smallest lossless-or-original audio payload for cloud upload.

    - Always compresses WAV/video/high-bitrate audio to 16-bit 16 kHz FLAC.
    - If `src_path` is already an audio file and smaller than (or equal to) the 16k FLAC
      (common for 128-192 kbps MP3/M4A/Opus), uploads `src_path` directly so upload size never grows.

    Returns `(local_file_to_upload, remote_filename)`.
    """
    ext = src_path.suffix.lower()
    flac_path = tmp_dir / f"{stem}.flac"
    compress_to_16k_flac(src_path, flac_path)
    if ext in AUDIO_EXTENSIONS and src_path.stat().st_size <= flac_path.stat().st_size:
        flac_path.unlink(missing_ok=True)
        return src_path, f"{stem}{ext}"
    return flac_path, f"{stem}.flac"
