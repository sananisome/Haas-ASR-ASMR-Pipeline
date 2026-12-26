"""Windows-to-WSL2 bridge so drag-and-drop `.bat` launchers run Haas-ja-v1.5 seamlessly on CUDA + Triton."""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WSL_DISTRO = os.environ.get("HAAS_WSL_DISTRO", "Ubuntu")
DEFAULT_WSL_PYTHON = os.environ.get("HAAS_WSL_PYTHON", "/home/san/.venvs/haas-asr/bin/python")

_PATH_FLAGS = {
    "--config",
    "--model",
    "--vad_model",
    "--output_dir",
    "--speaker_audio",
    "--vocab",
}
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def win_to_wsl_path(raw: str) -> str:
    """Convert a Windows drive path like `E:\\AI\\track.wav` into `/mnt/e/AI/track.wav`."""
    cleaned = raw.strip().strip('"').strip("'")
    m = _WIN_DRIVE_RE.match(cleaned)
    if not m:
        return cleaned
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def convert_cli_args_for_wsl(argv: list[str]) -> list[str]:
    """Translate path arguments in `argv` to WSL `/mnt/...` paths while leaving flags intact."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _PATH_FLAGS and i + 1 < len(argv):
            out.append(tok)
            val = argv[i + 1]
            # Keep HF repo IDs like `third-intelligence/Haas-ja-v1.5` untouched
            if _WIN_DRIVE_RE.match(val.strip().strip('"').strip("'")):
                out.append(win_to_wsl_path(val))
            else:
                out.append(val)
            i += 2
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k in _PATH_FLAGS and _WIN_DRIVE_RE.match(v.strip().strip('"').strip("'")):
                out.append(f"{k}={win_to_wsl_path(v)}")
                i += 1
                continue
        if not tok.startswith("-") and _WIN_DRIVE_RE.match(tok.strip().strip('"').strip("'")):
            out.append(win_to_wsl_path(tok))
        else:
            out.append(tok)
        i += 1
    return out


def has_positional_inputs(argv: list[str]) -> bool:
    """Check whether CLI args already contain at least one positional input file/dir."""
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if "=" in tok or tok.startswith("--no-") or tok in (
                "--vad",
                "--fast",
                "--streaming",
                "--vocab_guard",
                "--split_sentences",
                "--dedup_loops",
                "--save_ear_subtitles",
                "--split_ear_lr",
                "--format_subdir",
                "--overwrite",
                "--recursive",
            ):
                i += 1
            else:
                i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    # If native Python already has `haas_asr` (e.g. Linux/WSL2 or native wheel), run infer.py directly
    if os.name != "nt" or importlib.util.find_spec("haas_asr") is not None:
        return subprocess.call([sys.executable, str(PROJECT_ROOT / "infer.py"), *args])

    if not has_positional_inputs(args):
        print("=" * 60)
        print("Haas-ja-v1.5 + TransWithAI Whisper-VAD [WSL2 CUDA 模式]")
        print("请拖入音频/视频文件或文件夹到此处，然后按回车（直接回车退出）:")
        try:
            entered = input("> ").strip().strip('"').strip("'")
        except EOFError:
            entered = ""
        if not entered:
            return 0
        args.append(entered)

    wsl_infer = win_to_wsl_path(str(PROJECT_ROOT / "infer.py"))
    wsl_args = convert_cli_args_for_wsl(args)
    cmd = ["wsl", "-d", DEFAULT_WSL_DISTRO, "--", DEFAULT_WSL_PYTHON, "-u", wsl_infer, *wsl_args]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
