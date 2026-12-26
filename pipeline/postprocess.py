"""Post-processing: optional loop collapse, punctuation-proportional cue splitting, and binaural L/R merge."""
from __future__ import annotations

import difflib
import re
import unicodedata

# Optional guard for pathological repetition loops (Haas TDT normally produces 0 runaway loops)
LOOP_RE = re.compile(r"(.{1,6}?)\1{5,}")
SEP_LOOP_RE = re.compile(r"((?:[^、。！？\s]{1,4}[、。！？\s]+))\1{4,}")
_COMPARE_PUNCT_RE = re.compile(r"[\s\u3000、。，．！？!?,.;:\-\"'`~〜～…・♪♡（）()\[\]「」『』【】]+")
_HARD_SPLIT_RE = re.compile(r"(?<=[。！？!?…])")
_SOFT_SPLIT_RE = re.compile(r"(?<=[、，,])")


def collapse_repetition_loops(text: str) -> str:
    """Optionally collapse extreme repetition loops while preserving natural speech."""
    if not text:
        return ""
    cleaned = SEP_LOOP_RE.sub(r"\1\1", text)
    cleaned = LOOP_RE.sub(r"\1\1", cleaned)
    return cleaned.strip()


def _norm_for_compare(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    return _COMPARE_PUNCT_RE.sub("", t).lower()


def split_long_segment_by_punctuation(
    start: float,
    end: float,
    text: str,
    max_chars: int = 28,
    max_duration: float = 7.0,
) -> list[dict]:
    """Split a long subtitle segment along sentence punctuation with proportional timing."""
    cleaned = text.strip()
    if not cleaned:
        return []

    dur = max(0.05, float(end) - float(start))
    if len(cleaned) <= max_chars and dur <= max_duration:
        return [{"start": round(start, 3), "end": round(start + dur, 3), "text": cleaned}]

    # Step 1: split on hard sentence-ending punctuation
    raw_clauses = [c.strip() for c in _HARD_SPLIT_RE.split(cleaned) if c.strip()]
    # Step 2: subdivide any still-overlong clause on commas
    clauses: list[str] = []
    for clause in raw_clauses:
        if len(clause) > max_chars + 8:
            sub = [s.strip() for s in _SOFT_SPLIT_RE.split(clause) if s.strip()]
            clauses.extend(sub)
        else:
            clauses.append(clause)

    if len(clauses) <= 1:
        return [{"start": round(start, 3), "end": round(start + dur, 3), "text": cleaned}]

    # Step 3: greedily pack adjacent short clauses up to max_chars
    packed: list[str] = []
    cur = ""
    for clause in clauses:
        if not cur:
            cur = clause
        elif len(cur) + len(clause) <= max_chars:
            cur += clause
        else:
            packed.append(cur)
            cur = clause
    if cur:
        packed.append(cur)

    # Step 4: proportionally assign timestamps by character count
    weights = [max(1, len(_norm_for_compare(p)) or len(p)) for p in packed]
    total_w = float(sum(weights))
    out: list[dict] = []
    cursor = float(start)
    for idx, (piece, w) in enumerate(zip(packed, weights)):
        if idx == len(packed) - 1:
            seg_end = float(start) + dur
        else:
            seg_end = cursor + dur * (w / total_w)
        if seg_end <= cursor:
            seg_end = cursor + 0.05
        out.append({"start": round(cursor, 3), "end": round(seg_end, 3), "text": piece})
        cursor = seg_end
    return out


def _time_iou(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    if inter <= 0.0:
        return 0.0
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def _format_ear(text: str, ear: str, label_mode: str) -> str:
    if label_mode == "tag":
        return f"[{ear}] {text}"
    if label_mode == "dash":
        return f"- {text}"
    return text


def merge_binaural_segments(
    left_segs: list[dict],
    right_segs: list[dict],
    label_mode: str = "tag",
    iou_threshold: float = 0.25,
    sim_threshold: float = 0.72,
) -> list[dict]:
    """Merge L/R segments: deduplicate shared center speech, tag simultaneous L/R speech."""
    used_right: set[int] = set()
    merged: list[dict] = []

    for ls in left_segs:
        l_norm = _norm_for_compare(ls["text"])
        best_r_idx = -1
        best_score = 0.0

        for r_idx, rs in enumerate(right_segs):
            if r_idx in used_right:
                continue
            if rs["start"] > ls["end"] + 0.4:
                break
            if rs["end"] < ls["start"] - 0.4:
                continue
            iou = _time_iou(ls, rs)
            min_dur = max(0.05, min(ls["end"] - ls["start"], rs["end"] - rs["start"]))
            overlap_ratio = max(0.0, min(ls["end"], rs["end"]) - max(ls["start"], rs["start"])) / min_dur
            if iou < iou_threshold and overlap_ratio < 0.5:
                continue

            r_norm = _norm_for_compare(rs["text"])
            if not l_norm or not r_norm:
                continue
            sim = difflib.SequenceMatcher(None, l_norm, r_norm).ratio()
            if sim >= sim_threshold and sim > best_score:
                best_score = sim
                best_r_idx = r_idx

        if best_r_idx >= 0:
            rs = right_segs[best_r_idx]
            used_right.add(best_r_idx)
            chosen_text = ls["text"] if len(ls["text"]) >= len(rs["text"]) else rs["text"]
            merged.append(
                {
                    "start": round(min(ls["start"], rs["start"]), 3),
                    "end": round(max(ls["end"], rs["end"]), 3),
                    "channel": "C",
                    "text": chosen_text,
                }
            )
        else:
            merged.append(
                {
                    "start": ls["start"],
                    "end": ls["end"],
                    "channel": "L",
                    "text": _format_ear(ls["text"], "L", label_mode),
                }
            )

    for r_idx, rs in enumerate(right_segs):
        if r_idx not in used_right:
            merged.append(
                {
                    "start": rs["start"],
                    "end": rs["end"],
                    "channel": "R",
                    "text": _format_ear(rs["text"], "R", label_mode),
                }
            )

    merged.sort(key=lambda s: (s["start"], s["end"], s.get("channel", "")))
    return merged
