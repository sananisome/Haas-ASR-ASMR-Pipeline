"""Unit tests for Haas-ASR-ASMR-Pipeline pure logic, Focus Mode helpers, WSL bridge, and export."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import infer
import wsl_runner
from pipeline.asr import parse_vocabulary_file, resolve_haas_model_source
from pipeline.audio import analyze_stereo, collect_media_files, parse_time_spans, slice_enrollment_audio
from pipeline.postprocess import (
    collapse_repetition_loops,
    merge_binaural_segments,
    split_long_segment_by_punctuation,
)
from pipeline.subtitles import export_subtitles, map_remote_output_target, resolve_subtitle_path


class PipelineUnitTests(unittest.TestCase):
    def test_collapse_repetition_loops(self):
        self.assertEqual(collapse_repetition_loops("ねえねえ、うんうんうんうんうんうんうん"), "ねえねえ、うんうん")
        self.assertEqual(collapse_repetition_loops("やだ。もう、もう、もう、もう、もう、もう、"), "やだ。もう、もう、")
        normal = "お待たせしました。準備もできましたので、カーテンを開けましょうか。"
        self.assertEqual(collapse_repetition_loops(normal), normal)

    def test_split_long_segment_by_punctuation(self):
        text = "開けてくださいませ、人間。可及的速やかに。そうだぞ、人間！あまり私たちを待たせるな！"
        segs = split_long_segment_by_punctuation(10.0, 22.0, text, max_chars=24, max_duration=6.0)
        self.assertGreaterEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0]["start"], 10.0, places=3)
        self.assertAlmostEqual(segs[-1]["end"], 22.0, places=3)
        self.assertEqual("".join(s["text"] for s in segs), text)
        for i in range(1, len(segs)):
            self.assertGreaterEqual(segs[i]["start"], segs[i - 1]["end"] - 1e-3)

    def test_analyze_stereo_mono_vs_binaural(self):
        rng = np.random.default_rng(42)
        left = rng.standard_normal(16000 * 3).astype(np.float32)
        same_right = left.copy()
        res_mono = analyze_stereo(left, same_right, sr=16000, corr_threshold=0.85)
        self.assertFalse(res_mono["is_binaural"])
        self.assertGreater(res_mono["lr_corr"], 0.99)

        indep_right = rng.standard_normal(16000 * 3).astype(np.float32)
        res_bin = analyze_stereo(left, indep_right, sr=16000, corr_threshold=0.85)
        self.assertTrue(res_bin["is_binaural"])
        self.assertLess(abs(res_bin["lr_corr"]), 0.2)

    def test_parse_time_spans_and_slice_enrollment(self):
        spans = parse_time_spans("0-7.5, 00:15.5-00:26.5")
        self.assertEqual(spans, [(0.0, 7.5), (15.5, 26.5)])
        audio = np.ones(16000 * 30, dtype=np.float32)
        enr = slice_enrollment_audio(audio, spans, sr=16000)
        self.assertEqual(len(enr), int((7.5 + 11.0) * 16000))

        # Test capping at 60s max enrollment
        long_audio = np.ones(16000 * 90, dtype=np.float32)
        capped = slice_enrollment_audio(long_audio, [(0.0, 80.0)], sr=16000, max_seconds=60.0)
        self.assertEqual(len(capped), 60 * 16000)

        with self.assertRaises(ValueError):
            slice_enrollment_audio(audio, [(0.0, 0.2)], sr=16000)

    def test_parse_vocabulary_file(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            jf = td_path / "vocab.json"
            jf.write_text(json.dumps({"Haas": ["ハース"], "リティ": "りてぃ"}, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(parse_vocabulary_file(jf), {"Haas": ["ハース"], "リティ": ["りてぃ"]})

            tf = td_path / "vocab.tsv"
            tf.write_text("# comment\n姫鞠\tひまり,ヒマリ\n寧々: ねね\n", encoding="utf-8")
            self.assertEqual(parse_vocabulary_file(tf), {"姫鞠": ["ひまり", "ヒマリ"], "寧々": ["ねね"]})

    def test_resolve_haas_model_source(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            proj = td_path / "Haas-ASR-ASMR-Pipeline"
            (proj / "models").mkdir(parents=True)
            local_nemo = proj / "models" / "Haas-ja-v1.5.nemo"
            local_nemo.write_bytes(b"nemo")

            src, is_local = resolve_haas_model_source("third-intelligence/Haas-ja-v1.5", project_root=proj)
            self.assertTrue(is_local)
            self.assertEqual(Path(src), local_nemo)

            src2, is_local2 = resolve_haas_model_source("third-intelligence/Haas-ja-v1.0", project_root=proj)
            self.assertFalse(is_local2)
            self.assertEqual(src2, "third-intelligence/Haas-ja-v1.0")

    def test_merge_binaural_segments(self):
        left = [
            {"start": 1.0, "end": 4.0, "text": "開けてくださいませ、人間。"},
            {"start": 5.0, "end": 8.0, "text": "左耳だけで囁いていますよ。"},
        ]
        right = [
            {"start": 1.05, "end": 4.1, "text": "開けてくださいませ人間"},
            {"start": 5.2, "end": 8.3, "text": "右耳から同時に話しかけているぞ。"},
        ]
        merged = merge_binaural_segments(left, right, label_mode="tag")
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["channel"], "C")
        self.assertEqual(merged[0]["text"], "開けてくださいませ、人間。")
        self.assertEqual({merged[1]["channel"], merged[2]["channel"]}, {"L", "R"})
        self.assertTrue(merged[1]["text"].startswith("[L] ") or merged[1]["text"].startswith("[R] "))

    def test_export_subtitles_and_collect(self):
        segs = [
            {"start": 0.5, "end": 2.34, "text": "テスト字幕一行目"},
            {"start": 3.0, "end": 5.5, "text": "テスト字幕二行目"},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base = td_path / "sample"
            written = export_subtitles(segs, base, ["srt", "vtt", "lrc", "txt", "json"], meta={"ok": True})
            self.assertEqual(len(written), 5)
            self.assertIn("00:00:00,500 --> 00:00:02,340", (td_path / "srt" / "sample.srt").read_text(encoding="utf-8"))
            self.assertTrue((td_path / "vtt" / "sample.vtt").read_text(encoding="utf-8").startswith("WEBVTT"))
            self.assertIn("[00:00.50]テスト字幕一行目", (td_path / "lrc" / "sample.lrc").read_text(encoding="utf-8"))
            data = json.loads((td_path / "json" / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["segments"]), 2)
            self.assertTrue(infer.all_outputs_exist(base, ["srt", "lrc"], format_subdir=True))
            self.assertFalse(infer.all_outputs_exist(base, ["srt", "lrc"], format_subdir=False))

            (td_path / "a.wav").write_bytes(b"")
            (td_path / "b.txt").write_text("hi", encoding="utf-8")
            found = collect_media_files([str(td_path)])
            self.assertEqual([f.name for f in found], ["a.wav"])

    def test_config_and_arg_override(self):
        defaults = infer.load_config(PROJECT_ROOT / "config.json")
        parser = infer.build_arg_parser(defaults)
        args = parser.parse_args(
            [
                "--no-vad",
                "--channel_mode",
                "binaural",
                "--transcript_mode",
                "intended",
                "--precision",
                "bf16",
                "--speaker_span",
                "0-10",
                "--output_format",
                "srt,vtt",
                "foo.wav",
            ]
        )
        self.assertFalse(args.vad_enabled)
        self.assertEqual(args.channel_mode, "binaural")
        self.assertEqual(args.transcript_mode, "intended")
        self.assertEqual(args.precision, "bf16")
        self.assertEqual(args.speaker_span, "0-10")
        self.assertEqual(args.output_format, "srt,vtt")
        self.assertEqual(args.output_subdir, "auto")
        self.assertTrue(args.format_subdir)
        self.assertEqual(args.ear_subdir, "LR")
        self.assertTrue(args.split_ear_lr)
        self.assertFalse(args.dedup_loops)

    def test_ear_subtitle_subfolder_and_remote_mapping(self):
        segs = [{"start": 0.5, "end": 2.0, "text": "耳元囁き"}]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base = td_path / "track.01"
            main_written = export_subtitles(segs, base, ["srt", "lrc"])
            self.assertEqual(
                main_written,
                [td_path / "srt" / "track.01.srt", td_path / "lrc" / "track.01.lrc"],
            )
            left_written = export_subtitles(segs, base, ["srt", "lrc"], ear_tag="L")
            right_written = export_subtitles(segs, base, ["srt", "lrc"], ear_tag="R")
            self.assertEqual(
                left_written,
                [
                    td_path / "srt" / "LR" / "L" / "track.01.L.srt",
                    td_path / "lrc" / "LR" / "L" / "track.01.L.lrc",
                ],
            )
            self.assertEqual(
                right_written,
                [
                    td_path / "srt" / "LR" / "R" / "track.01.R.srt",
                    td_path / "lrc" / "LR" / "R" / "track.01.R.lrc",
                ],
            )
            self.assertEqual(
                resolve_subtitle_path(base, "srt", format_subdir=True, ear_tag="L", ear_subdir="LR", split_ear_lr=False),
                td_path / "srt" / "LR" / "track.01.L.srt",
            )
            self.assertEqual(
                map_remote_output_target(base, "srt/LR/L/input.L.srt", remote_stem="input"),
                td_path / "srt" / "LR" / "L" / "track.01.L.srt",
            )

    def test_per_mode_output_subdirs(self):
        subdirs = {
            infer.infer_default_output_subdir(backend="local", channel_mode="mix", vad_enabled=True),
            infer.infer_default_output_subdir(backend="local", channel_mode="binaural", vad_enabled=True),
            infer.infer_default_output_subdir(
                backend="local", channel_mode="mix", vad_enabled=True, transcript_mode="intended"
            ),
            infer.infer_default_output_subdir(backend="local", channel_mode="mix", vad_enabled=False),
            infer.infer_default_output_subdir(backend="local", channel_mode="mix", focus_enabled=True),
            infer.infer_default_output_subdir(backend="colab", channel_mode="binaural", vad_enabled=True, gpu="T4"),
            infer.infer_default_output_subdir(backend="modal", channel_mode="binaural", vad_enabled=True, gpu="L4"),
        }
        self.assertEqual(len(subdirs), 7)
        self.assertIn("Haas_本地_双耳分轨", subdirs)
        self.assertIn("Haas_本地_声纹Focus", subdirs)
        self.assertIn("Haas_Colab云端_T4_双耳分轨", subdirs)
        self.assertIn("Haas_Modal云端_L4_双耳分轨", subdirs)

    def test_wsl_runner_path_translation(self):
        self.assertEqual(
            wsl_runner.win_to_wsl_path(r"E:\AI\ASR\ASR评测样本\03_RJ01635099_track01\audio_noSE.wav"),
            "/mnt/e/AI/ASR/ASR评测样本/03_RJ01635099_track01/audio_noSE.wav",
        )
        converted = wsl_runner.convert_cli_args_for_wsl(
            [
                "--channel_mode",
                "binaural",
                "--model",
                "third-intelligence/Haas-ja-v1.5",
                "--output_dir",
                r"D:\subs out",
                r"E:\NSFW\音声\01.wav",
            ]
        )
        self.assertEqual(
            converted,
            [
                "--channel_mode",
                "binaural",
                "--model",
                "third-intelligence/Haas-ja-v1.5",
                "--output_dir",
                "/mnt/d/subs out",
                "/mnt/e/NSFW/音声/01.wav",
            ],
        )
        self.assertFalse(wsl_runner.has_positional_inputs(["--channel_mode", "binaural", "--no-vad"]))
        self.assertTrue(wsl_runner.has_positional_inputs(["--channel_mode", "binaural", r"E:\a.wav"]))

    def test_resolve_vad_files_prefers_hf_local_cache(self):
        from unittest import mock
        from pipeline.vad import resolve_vad_files

        calls = []

        def fake_hf_dl(repo_id, filename, local_files_only=False):
            calls.append((filename, local_files_only))
            return f"/cache/hf/{filename}"

        with tempfile.TemporaryDirectory() as td, mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_dl):
            onnx_p, meta_p = resolve_vad_files("", project_root=Path(td))
        self.assertEqual(onnx_p, Path("/cache/hf/model.onnx"))
        self.assertEqual(meta_p, Path("/cache/hf/model_metadata.json"))
        self.assertEqual(calls, [("model.onnx", True), ("model_metadata.json", True)])


if __name__ == "__main__":
    unittest.main()
