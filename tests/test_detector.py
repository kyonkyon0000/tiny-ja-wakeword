"""Automated tests for tiny-ja-wakeword v2:
- Kana, English/romaji, numbers/counters, built-in kanji G2P, and multi-pronunciation expansion
- Rich 12-feature CTC aligner, calibrator (linear & tiny-MLP), and echo-safe Trigger
- Streaming ONNX determinism across chunk sizes
- v2 follow-up command recognition window
- v2 follow-up utterance end-of-speech capture
- v2 3-clip voice phrase enrollment, speaker verification, playback guard, and profile save/load
- Browser microphone demo Listener v2 endpoints
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tiny_ja_wakeword import (
    AVAILABLE_MODELS,
    Detector,
    kana_to_phones,
    normalize_to_kana,
    phone_id_variants,
    phone_ids,
    pronunciation_variants,
    text_to_phones,
)
from tiny_ja_wakeword.aligner import Aligner, Candidate, Trigger
from tiny_ja_wakeword.demo.listener import Listener
from tiny_ja_wakeword.guard import DEFAULT_GUARD_MODEL


class KanaAndFrontendV2Tests(unittest.TestCase):
    def test_common_phrases_match_expected_phonemes(self):
        cases = {
            "オーケー、グーグル": ["o", "o", "k", "e", "e", "g", "u", "u", "g", "u", "r", "u"],
            "おーけーぐーぐる": ["o", "o", "k", "e", "e", "g", "u", "u", "g", "u", "r", "u"],
            "ヘイ、シリ": ["h", "e", "i", "sh", "i", "r", "i"],
            "おはよう": ["o", "h", "a", "y", "o", "o"],
            "すみません": ["s", "u", "m", "i", "m", "a", "s", "e", "N"],
            "ちょっとまって": ["ch", "o", "cl", "t", "o", "m", "a", "cl", "t", "e"],
            "きゅうり": ["ky", "u", "u", "r", "i"],
            "しゃしん": ["sh", "a", "sh", "i", "N"],
            "びょういん": ["by", "o", "o", "i", "N"],
            "ふぁいる": ["f", "a", "i", "r", "u"],
            "てぃー": ["t", "i", "i"],
            "でぃすく": ["d", "i", "s", "u", "k", "u"],
            "ヴぁいおりん": ["v", "a", "i", "o", "r", "i", "N"],
            "サッカー": ["s", "a", "cl", "k", "a", "a"],
            "ロボット": ["r", "o", "b", "o", "cl", "t", "o"],
            "スイッチ": ["s", "u", "i", "cl", "ch", "i"],
            "をかし": ["o", "k", "a", "sh", "i"],
        }
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(kana_to_phones(phrase), expected)
                ids = phone_ids(phrase)
                self.assertEqual(len(ids), len(expected))
                self.assertTrue(np.all(ids > 1))

    def test_english_romaji_numbers_and_builtin_kanji_convert(self):
        self.assertEqual(
            text_to_phones("OKプカ"),
            ["o", "o", "k", "e", "e", "p", "u", "k", "a"],
        )
        self.assertEqual(
            text_to_phones("Hey Siri"),
            ["h", "e", "i", "sh", "i", "r", "i"],
        )
        self.assertEqual(
            normalize_to_kana("電気消して", use_openjtalk_if_available=False),
            "でんきけして",
        )
        self.assertEqual(
            normalize_to_kana("タイマー3分", use_openjtalk_if_available=False),
            "たいまーさんぷん",
        )
        self.assertEqual(
            normalize_to_kana("1分10秒", use_openjtalk_if_available=False),
            "いっぷんじゅうびょう",
        )
        self.assertEqual(
            normalize_to_kana("kohaku", use_openjtalk_if_available=False),
            "こはく",
        )

    def test_pronunciation_variants_cover_wa_long_e_and_devoicing(self):
        v_hello = pronunciation_variants("こんにちは")
        self.assertIn(["k", "o", "N", "n", "i", "ch", "i", "w", "a"], v_hello)

        v_sensei = pronunciation_variants("せんせい")
        self.assertIn(["s", "e", "N", "s", "e", "i"], v_sensei)
        self.assertIn(["s", "e", "N", "s", "e", "e"], v_sensei)

        v_desu = pronunciation_variants("おげんきですか")
        self.assertGreaterEqual(len(v_desu), 2)
        self.assertEqual(len(phone_id_variants("おげんきですか")), len(v_desu))

    def test_empty_and_unsupported_symbols_rejected(self):
        with self.assertRaises(ValueError):
            text_to_phones("   ")
        with self.assertRaises(ValueError):
            kana_to_phones("漢字はkana_to_phones単体では不可")
        with self.assertRaises(ValueError):
            normalize_to_kana("魑魅魍魎", use_openjtalk_if_available=False)


class TriggerAndAlignerTests(unittest.TestCase):
    def test_maybe_upgrades_to_sure_and_suppresses_overlapping_echo(self):
        tr = Trigger(threshold=0.5, maybe=0.3, rearm=5, settle=2)
        self.assertIsNone(tr.fire(10, 0.35, start_frame=2, end_frame=10))
        self.assertIsNone(tr.fire(11, 0.38, start_frame=2, end_frame=11))
        m = tr.fire(12, 0.40, start_frame=2, end_frame=12)
        self.assertIsNotNone(m)
        self.assertEqual(m["level"], "maybe")
        s = tr.fire(13, 0.65, start_frame=2, end_frame=13)
        self.assertIsNotNone(s)
        self.assertEqual(s["level"], "sure")
        self.assertEqual(s["call"], m["call"])
        self.assertIsNone(tr.fire(25, 0.80, start_frame=10, end_frame=25))
        s2 = tr.fire(30, 0.80, start_frame=20, end_frame=30)
        self.assertIsNotNone(s2)
        self.assertEqual(s2["call"], 2)

    def test_competitor_margin_distinguishes_minimal_pair(self):
        # Target: "オーケー、プカ" = o o k e e p u k a (9 phones) vs "オーケー、ピカ" (1-phone mismatch i vs u)
        toks = phone_ids("オーケー、プカ")
        al_match = Aligner(toks, stretch=5)
        al_mismatch = Aligner(toks, stretch=5)

        def make_frame(active_tok: int) -> np.ndarray:
            logits = np.full(44, -8.0, dtype=np.float32)
            logits[0] = -2.0
            logits[active_tok] = 3.0
            logits -= np.log(np.exp(logits).sum())
            return logits

        # Emit clean sequence with blank between repeated vowels (o <blk> o k e <blk> e p u/i k a)
        hit_seq = (29, 0, 29, 22, 12, 0, 12, 30, 39, 22, 5)
        miss_seq = (29, 0, 29, 22, 12, 0, 12, 30, 20, 22, 5)
        c_hit = None
        for t_id in hit_seq:
            c_hit = al_match.push(make_frame(t_id))
        c_miss = None
        for t_id in miss_seq:
            c_miss = al_mismatch.push(make_frame(t_id))

        self.assertIsNotNone(c_hit)
        self.assertIsNotNone(c_miss)
        assert isinstance(c_hit, Candidate) and isinstance(c_miss, Candidate)
        self.assertGreater(c_hit.min_margin, 2.0)
        self.assertLess(c_miss.min_margin, -2.0)


class DetectorV2Tests(unittest.TestCase):
    def test_both_bundled_models_load_and_stream_deterministically(self):
        rng = np.random.RandomState(42)
        audio = (rng.randn(16000 * 2) * 0.02).astype(np.float32)
        for name in ("crnn", "conv"):
            with self.subTest(model=name):
                path = AVAILABLE_MODELS[name]
                self.assertTrue(path.exists())
                self.assertLess(path.stat().st_size, 820_000)

                d1 = Detector(["OKグーグル", "Hey Siri"], threshold=0.5, model=name)
                r1 = d1.feed_detailed(audio)
                d2 = Detector(["OKグーグル", "Hey Siri"], threshold=0.5, model=name)
                p_chunks = []
                for start in range(0, len(audio), 1600):
                    r = d2.feed_detailed(audio[start : start + 1600])
                    p_chunks.extend(r["probabilities"]["OKグーグル"])
                self.assertGreater(len(p_chunks), 40)
                self.assertEqual(len(p_chunks), len(r1["probabilities"]["OKグーグル"]))
                max_diff = float(np.max(np.abs(np.array(p_chunks) - np.array(r1["probabilities"]["OKグーグル"]))))
                self.assertLess(max_diff, 1e-5)
                self.assertTrue(all(0.0 <= p <= 1.0 for p in p_chunks))

    def test_voice_enrollment_and_profile_roundtrip(self):
        sample_wav = Path(__file__).resolve().parents[1] / "mock/sample_ok_puka.wav"
        if sample_wav.exists():
            import wave

            with wave.open(str(sample_wav), "rb") as wf:
                sr = wf.getframerate()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                if wf.getnchannels() > 1:
                    raw = raw.reshape(-1, wf.getnchannels()).mean(axis=1)
            clips = [raw, raw * 0.9, raw * 1.05]
        else:
            sr = 16000
            t = np.linspace(0, 1.2, int(16000 * 1.2), dtype=np.float32)
            tone = 0.2 * np.sin(2 * np.pi * 220 * t)
            clips = [tone, tone, tone]

        det = Detector("オーケー、プカ", threshold=0.5)
        spk_arg = "オーナー" if DEFAULT_GUARD_MODEL.exists() else None
        if sample_wav.exists():
            info = det.enroll_phrase("オーケー、プカ", clips, also_enroll_speaker=spk_arg, sample_rate=sr)
            self.assertEqual(info["phrase"], "オーケー、プカ")
            self.assertGreaterEqual(len(info["variants"]), 1)
            if spk_arg:
                self.assertIn("オーナー", det.speakers)

            with tempfile.TemporaryDirectory() as td:
                prof = Path(td) / "profile.json"
                det.save_profile(prof)
                det2 = Detector("オーケー、プカ", threshold=0.5)
                loaded = det2.load_profile(prof)
                self.assertIn("オーケー、プカ", loaded["phrases"])
                if spk_arg:
                    self.assertIn("オーナー", det2.speakers)

    def test_follow_up_command_and_utterance_capture_and_guard(self):
        sample_wav = Path(__file__).resolve().parents[1] / "mock/sample_ok_puka.wav"
        if not sample_wav.exists():
            return
        import wave

        with wave.open(str(sample_wav), "rb") as wf:
            sr = wf.getframerate()
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            if wf.getnchannels() > 1:
                raw = raw.reshape(-1, wf.getnchannels()).mean(axis=1)

        # 1. Test wakeword + follow-up command + owner speaker verification + live-voice guard
        sil_short = np.zeros(int(sr * 0.3), dtype=np.float32)
        sil_end = np.zeros(int(sr * 1.0), dtype=np.float32)
        stream_cmd = np.concatenate([raw, sil_short, raw, sil_end])

        det = Detector(
            "OKプカ",
            threshold=0.5,
            sample_rate=sr,
            commands=["オーケー、プカ", "電気つけて"],
            reject_playback=DEFAULT_GUARD_MODEL.exists(),
        )
        if DEFAULT_GUARD_MODEL.exists():
            det.enroll_speaker("オーナー", [raw, raw * 0.95], sample_rate=sr)

        res = det.feed_detailed(stream_cmd, final=True)
        ww_events = [e for e in res["events"] if e.kind == "wakeword"]
        cmd_events = res["commands"]
        self.assertGreaterEqual(len(ww_events), 1)
        self.assertGreaterEqual(len(cmd_events), 1)
        if DEFAULT_GUARD_MODEL.exists():
            self.assertEqual(ww_events[0].speaker, "オーナー")
            self.assertGreater(ww_events[0].speaker_similarity, 0.7)
            self.assertGreater(ww_events[0].live_probability, 0.5)

        # 2. Test follow-up utterance end-of-speech capture (non-wakeword speech right after wakeword)
        det_utt = Detector("OKプカ", threshold=0.5, sample_rate=sr, capture_utterance=True)
        clip_1 = raw[int(4.3 * sr) : int(6.0 * sr)] if len(raw) > int(6.0 * sr) else raw
        follow_speech = clip_1[::-1].copy()
        stream_utt = np.concatenate([clip_1, sil_short, follow_speech, sil_end])
        res_utt = det_utt.feed_detailed(stream_utt, final=True)
        self.assertGreaterEqual(len(res_utt["utterances"]), 1)
        self.assertGreater(res_utt["utterances"][0].duration_seconds, 0.3)

    def test_demo_listener_v2_configure_and_feed(self):
        listener = Listener(model="crnn", phrase="OKプカ", sure=0.5, maybe=0.3)
        st = listener.state()
        self.assertEqual(st["phrase"], "OKプカ")
        self.assertGreaterEqual(st["variants_count"], 1)
        st2 = listener.configure(
            phrase="電気つけて",
            sure=0.7,
            maybe=0.4,
            model="conv",
            commands="止めて, タイマー3分",
            capture_utterance=True,
        )
        self.assertEqual(st2["model"], "conv")
        self.assertEqual(st2["commands"], ["止めて", "タイマー3分"])
        self.assertTrue(st2["capture_utterance"])
        listener.restart(48000)
        out = listener.feed(np.zeros(48000, dtype=np.float32))
        self.assertIn("scores", out)
        self.assertIn("utterances", out)
        self.assertGreater(len(out["scores"]), 10)


if __name__ == "__main__":
    unittest.main()
