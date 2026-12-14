"""High-level streaming Japanese wake-word & follow-up command detector powered by ~629 KB INT8 ONNX models.

v2 features (100% backward-compatible with v1 3-line usage):
- 40 ms low-latency streaming response + 12-feature competitor-margin tiny-MLP probability calibration
- Multi-pronunciation alignment + built-in English/romaji/number/common-kanji conversion
- Follow-up command recognition right after wake-word detection (`commands=[...]`)
- Follow-up utterance audio segmentation with noise-robust CTC end-of-speech detection (`capture_utterance=True`)
- Few-shot (e.g. 3-clip) voice & custom pronunciation enrollment (`enroll_phrase`, `enroll_speaker`)
- Detection-triggered owner speaker verification & TV/loudspeaker playback rejection (0.00% idle CPU overhead)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soxr

from .aligner import MultiPronunciationAligner, ProbabilityCalibrator, Trigger, frame_top2_nonblank
from .enroll import (
    build_enrolled_phrase_entry,
    deserialize_enrolled_phrase,
    serialize_enrolled_phrase,
    trim_active_fbank,
)
from .guard import DEFAULT_GUARD_MODEL, SpeakerGuard
from .kana import ID_TO_TOKEN, phone_id_variants, phone_ids, pronunciation_variants, text_to_phones

SAMPLE_RATE = 16000
MODELS_DIR = Path(__file__).resolve().parent / "models"
AVAILABLE_MODELS: dict[str, Path] = {
    "crnn": MODELS_DIR / "ja-ww-crnn-int8.onnx",
    "conv": MODELS_DIR / "ja-ww-conv-int8.onnx",
}


@dataclass(frozen=True)
class Detection:
    phrase: str
    probability: float  # Calibrated 0.0 - 1.0
    level: str          # "sure" or "maybe"
    call: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    frame_index: int    # Index within the current feed() output batch
    kind: str = "wakeword"                  # "wakeword" or "command"
    speaker: str | None = None              # Matched enrolled speaker name
    speaker_similarity: float | None = None # 0.0 - 1.0 cosine similarity
    speaker_verified: bool | None = None    # True/False when speaker verification is active
    live_probability: float | None = None   # 0.0 - 1.0 live human voice vs TV/speaker playback


@dataclass(frozen=True)
class Utterance:
    """Follow-up spoken audio automatically segmented after a wake-word detection until end-of-speech."""
    wakeword: str
    call: int
    audio: np.ndarray        # 16 kHz mono float32 waveform of the follow-up speech
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    speaker: str | None = None


class Detector:
    """Streaming open-vocabulary Japanese wake-word detector.

    Example (v1 3-line usage):
        >>> from tiny_ja_wakeword import Detector
        >>> det = Detector("オーケー、グーグル", threshold=0.5)
        >>> events = det.feed(pcm_16k_float32)
    """

    def __init__(
        self,
        phrases: str | Iterable[str],
        threshold: float = 0.5,
        maybe: float | None = None,
        model: str | Path = "crnn",
        sample_rate: int = SAMPLE_RATE,
        threads: int = 1,
        *,
        pronunciation_variants_enabled: bool = True,
        commands: Iterable[str] | None = None,
        command_window: float = 3.5,
        command_threshold: float | None = None,
        single_command: bool = True,
        capture_utterance: bool = False,
        end_silence_seconds: float = 0.65,
        initial_wait_seconds: float = 1.5,
        max_utterance_seconds: float = 8.0,
        verify_speaker: bool = False,
        require_verified_speaker: bool = False,
        speaker_threshold: float | None = None,
        reject_playback: bool = False,
        live_threshold: float | None = None,
        guard_model: str | Path | None = None,
    ):
        self.model_path = self._resolve_model(model)
        self.model_name = str(model) if str(model) in AVAILABLE_MODELS else self.model_path.name
        self.threads = int(threads)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])

        raw_meta = self.session.get_modelmeta().custom_metadata_map.get("wakeword_config")
        if not raw_meta:
            raise ValueError(f"ONNX モデルに wakeword_config メタデータが見つかりません: {self.model_path}")
        self.config: dict = json.loads(raw_meta)
        self.frame_seconds = float(self.config.get("frame_seconds", 0.04))
        self.chunk_fbank_frames = int(self.config.get("chunk_fbank_frames", 4))
        self.rearm_frames = int(self.config.get("rearm_frames", 25))
        self.stretch = int(self.config.get("stretch", 5))
        self.internal_gate = float(self.config.get("internal_ctc_gate", -3.0))
        self.calibrator = ProbabilityCalibrator(
            internal_gate=self.internal_gate,
            weights=self.config["weights"],
            bias=self.config["bias"],
            features=self.config["features"],
            mlp=self.config.get("mlp"),
        )

        self._in_names = [i.name for i in self.session.get_inputs()]
        self._out_names = [o.name for o in self.session.get_outputs()]
        self._state_shapes = {
            i.name: [int(d) for d in i.shape]
            for i in self.session.get_inputs()[1:]
        }

        self.threshold = float(threshold)
        self.maybe = None if maybe is None else float(maybe)
        self.sample_rate = int(sample_rate)
        self.pronunciation_variants_enabled = bool(pronunciation_variants_enabled)

        # Follow-up command recognition settings
        self.command_window = float(command_window)
        self.command_threshold = float(command_threshold) if command_threshold is not None else max(0.32, self.threshold - 0.08)
        self.single_command = bool(single_command)
        self._command_entries: list[dict] = []

        # Follow-up utterance segmentation settings
        self.capture_utterance = bool(capture_utterance)
        self.end_silence_seconds = float(end_silence_seconds)
        self.initial_wait_seconds = float(initial_wait_seconds)
        self.max_utterance_seconds = float(max_utterance_seconds)

        # Speaker verification & TV/loudspeaker playback guard settings
        self._guard_model_arg = guard_model
        self._guard: SpeakerGuard | None = None
        self.verify_speaker = bool(verify_speaker)
        self.require_verified_speaker = bool(require_verified_speaker)
        self.reject_playback = bool(reject_playback)
        self._speaker_threshold_override = None if speaker_threshold is None else float(speaker_threshold)
        self._live_threshold_override = None if live_threshold is None else float(live_threshold)
        self.speaker_threshold = float(speaker_threshold) if speaker_threshold is not None else 0.26
        self.live_threshold = float(live_threshold) if live_threshold is not None else 0.35
        if self.verify_speaker or self.require_verified_speaker or self.reject_playback:
            self._ensure_guard(strict=False)

        self._custom_enrolled_meta: dict[str, dict] = {}
        self.set_phrases(phrases)
        if commands is not None:
            self.set_commands(commands)
        self.reset(sample_rate=self.sample_rate)

    @staticmethod
    def _resolve_model(model: str | Path) -> Path:
        key = str(model)
        if key in AVAILABLE_MODELS:
            path = AVAILABLE_MODELS[key]
        else:
            path = Path(model).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"モデルファイルが見つかりません: {path}")
        return path

    def _ensure_guard(self, strict: bool = True) -> SpeakerGuard | None:
        if self._guard is not None:
            return self._guard
        path = DEFAULT_GUARD_MODEL if self._guard_model_arg is None else Path(self._guard_model_arg)
        if not path.exists():
            if strict:
                raise FileNotFoundError(f"話者・生声判定モデルが見つかりません: {path}")
            return None
        self._guard = SpeakerGuard(path, threads=self.threads)
        if self._speaker_threshold_override is None:
            self.speaker_threshold = self._guard.recommended_speaker_threshold
        if self._live_threshold_override is None:
            self.live_threshold = self._guard.recommended_live_threshold
        return self._guard

    def _make_entry(self, text: str, threshold: float, maybe: float | None, custom_variants: list[np.ndarray] | None = None, logit_offset: float = 0.0) -> dict:
        clean = text.strip()
        if custom_variants:
            var_ids = custom_variants
            labels = [ID_TO_TOKEN[int(i)] for i in var_ids[0]]
            var_phones = [[ID_TO_TOKEN[int(i)] for i in v] for v in var_ids]
        else:
            labels = text_to_phones(clean)
            if self.pronunciation_variants_enabled:
                var_phones = pronunciation_variants(clean, max_variants=4)
                var_ids = phone_id_variants(clean, max_variants=4)
            else:
                var_phones = [labels]
                var_ids = [phone_ids(clean)]
        aligner = MultiPronunciationAligner(var_ids, stretch=self.stretch, internal_gate=self.internal_gate)
        trigger = Trigger(threshold=threshold, maybe=maybe, rearm=self.rearm_frames)
        return dict(
            phrase=clean,
            labels=labels,
            variants=var_phones,
            ids=var_ids[0],
            variant_ids=var_ids,
            logit_offset=float(logit_offset),
            aligner=aligner,
            trigger=trigger,
        )

    def set_phrases(self, phrases: str | Iterable[str]) -> None:
        phrase_list = [phrases] if isinstance(phrases, str) else list(phrases)
        if not phrase_list:
            raise ValueError("ウェイクワードを 1 つ以上指定してください。")
        self._entries = []
        for p in phrase_list:
            clean = p.strip()
            custom = self._custom_enrolled_meta.get(clean)
            if custom is not None:
                self._entries.append(
                    self._make_entry(
                        clean,
                        self.threshold,
                        self.maybe,
                        custom_variants=custom["variant_ids"],
                        logit_offset=custom["logit_offset"],
                    )
                )
            else:
                self._entries.append(self._make_entry(clean, self.threshold, self.maybe))

    def set_commands(self, commands: Iterable[str] | None, *, threshold: float | None = None, window: float | None = None) -> None:
        if threshold is not None:
            self.command_threshold = float(threshold)
        if window is not None:
            self.command_window = float(window)
        self._command_entries = []
        if commands is None:
            return
        for cmd in commands:
            clean = cmd.strip()
            if clean:
                self._command_entries.append(self._make_entry(clean, self.command_threshold, None))

    def set_thresholds(self, threshold: float, maybe: float | None = None) -> None:
        self.threshold = float(threshold)
        self.maybe = None if maybe is None else float(maybe)
        for e in self._entries:
            e["aligner"].reset()
            e["trigger"] = Trigger(threshold=self.threshold, maybe=self.maybe, rearm=self.rearm_frames)

    @property
    def phrases(self) -> list[str]:
        return [e["phrase"] for e in self._entries]

    @property
    def commands(self) -> list[str]:
        return [e["phrase"] for e in self._command_entries]

    @property
    def speakers(self) -> list[str]:
        return list(self._guard.speakers.keys()) if self._guard is not None else []

    def phrase_info(self) -> list[dict]:
        return [
            dict(
                phrase=e["phrase"],
                phones=list(e["labels"]),
                variants=list(e["variants"]),
                longest_seconds=round(e["aligner"].history * self.frame_seconds, 2),
                short=len(e["labels"]) < 6,
                voice_enrolled=e["phrase"] in self._custom_enrolled_meta,
            )
            for e in self._entries
        ]

    def reset(self, sample_rate: int | None = None) -> None:
        if sample_rate is not None:
            self.sample_rate = int(sample_rate)
        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        self._fbank = knf.OnlineFbank(opts)
        self._fb_offset = 0
        self._resampler = (
            None
            if self.sample_rate == SAMPLE_RATE
            else soxr.ResampleStream(self.sample_rate, SAMPLE_RATE, 1, dtype="float32")
        )
        self._states = {name: np.zeros(shape, dtype=np.float32) for name, shape in self._state_shapes.items()}
        self._prev_symbol = 0
        self.seconds = 0.0
        self._global_frame = 0

        # Bounded FBANK history (last 800 frames = 8.0s) for zero-copy speaker/playback verification
        self._fb_ring_cap = 800
        self._fb_ring = np.zeros((self._fb_ring_cap, 80), dtype=np.float32)
        self._fb_total = 0

        # Bounded 16 kHz audio history (last 14s = 224,000 samples) for follow-up utterance slicing
        self._pcm_ring_cap = SAMPLE_RATE * 14
        self._pcm_ring = np.zeros(self._pcm_ring_cap, dtype=np.float32)
        self._pcm_total = 0

        # Command window & utterance capture runtime states
        self._cmd_deadline_frame = -1
        self._cmd_origin_frame = 0
        self._cmd_call = 0
        self._cmd_speaker: str | None = None

        self._utt_active = False
        self._utt_wakeword = ""
        self._utt_call = 0
        self._utt_speaker: str | None = None
        self._utt_start_sample = 0
        self._utt_trigger_frame = 0
        self._utt_speech_frames = 0
        self._utt_silence_frames = 0

        for e in self._entries:
            e["aligner"].reset()
            e["trigger"].reset()
        for c in self._command_entries:
            c["aligner"].reset()
            c["trigger"].reset()

    def _encode_isolated_clip(self, clip: np.ndarray, sample_rate: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Encode a standalone clip (without mutating live stream state) into (fbank[T_fb, 80], log_probs[T, 44])."""
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        arr = np.asarray(clip, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.mean(axis=-1).astype(np.float32)
        if sr != SAMPLE_RATE and len(arr):
            arr = soxr.resample(arr, sr, SAMPLE_RATE).astype(np.float32)

        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        fb = knf.OnlineFbank(opts)
        if len(arr):
            fb.accept_waveform(SAMPLE_RATE, arr)
        fb.accept_waveform(SAMPLE_RATE, np.zeros(160 * self.chunk_fbank_frames, dtype=np.float32))
        fb.input_finished()
        n_ready = fb.num_frames_ready
        if n_ready == 0:
            return np.empty((0, 80), np.float32), np.empty((0, 44), np.float32)
        all_fb = np.stack([fb.get_frame(i) for i in range(n_ready)]).astype(np.float32)

        states = {name: np.zeros(shape, dtype=np.float32) for name, shape in self._state_shapes.items()}
        step = self.chunk_fbank_frames
        out_chunks = []
        for s in range(0, n_ready - step + 1, step):
            feed = {self._in_names[0]: all_fb[s : s + step][None], **states}
            res = self.session.run(self._out_names, feed)
            out_chunks.append(res[0][0])
            for name, val in zip(self._in_names[1:], res[1:]):
                states[name] = val
        logp = np.concatenate(out_chunks, axis=0) if out_chunks else np.empty((0, 44), np.float32)
        raw_fb_len = max(1, min(len(all_fb), int(round(len(arr) / 160.0))))
        return all_fb[:raw_fb_len], logp

    def enroll_speaker(self, name: str, clips: Iterable[np.ndarray], *, sample_rate: int | None = None) -> dict:
        """Enroll a speaker's voiceprint from 1-10 short recordings (recommended: 3 clips)."""
        guard = self._ensure_guard(strict=True)
        assert guard is not None
        embs = []
        for clip in clips:
            fb, _ = self._encode_isolated_clip(clip, sample_rate=sample_rate)
            trimmed = trim_active_fbank(fb)
            if len(trimmed) >= 16:
                vec, _ = guard.analyze_fbank(trimmed)
                embs.append(vec)
        info = guard.enroll_embeddings(name, embs)
        self.verify_speaker = True
        return info

    def remove_speaker(self, name: str) -> bool:
        if self._guard is None:
            return False
        return self._guard.remove_speaker(name)

    def enroll_phrase(
        self,
        phrase: str,
        clips: Iterable[np.ndarray],
        *,
        also_enroll_speaker: str | None = None,
        sample_rate: int | None = None,
        replace_phrases: bool = False,
    ) -> dict:
        """Enroll a custom wake-word pronunciation & sensitivity from 1-5 voice recordings (e.g. 3 recordings).
        Optionally registers the speaker's voiceprint from the exact same recordings!
        """
        clean = phrase.strip()
        if not clean:
            raise ValueError("登録するウェイクワード名を入力してください。")
        clip_list = list(clips)
        if not clip_list:
            raise ValueError("録音データを 1 本以上渡してください。")

        fbs, lps = [], []
        for c in clip_list:
            fb, lp = self._encode_isolated_clip(c, sample_rate=sample_rate)
            fbs.append(fb)
            lps.append(lp)

        meta = build_enrolled_phrase_entry(clean, lps, self.calibrator, stretch=self.stretch)
        self._custom_enrolled_meta[clean] = meta

        if replace_phrases:
            self.set_phrases([clean])
        elif clean in self.phrases:
            self.set_phrases(self.phrases)
        else:
            self.set_phrases([*self.phrases, clean])

        speaker_info = None
        if also_enroll_speaker:
            guard = self._ensure_guard(strict=True)
            assert guard is not None
            embs = [guard.analyze_fbank(trim_active_fbank(fb))[0] for fb in fbs if len(fb) >= 16]
            speaker_info = guard.enroll_embeddings(also_enroll_speaker, embs)
            self.verify_speaker = True

        return dict(
            phrase=clean,
            variants=meta["variant_phones"],
            logit_offset=meta["logit_offset"],
            clip_probabilities=meta["clip_probabilities"],
            speaker=speaker_info,
        )

    def save_profile(self, path: str | Path) -> None:
        """Save enrolled voice phrases and speaker voiceprints to a JSON file."""
        payload = {
            "version": 2,
            "enrolled_phrases": {k: serialize_enrolled_phrase(v) for k, v in self._custom_enrolled_meta.items()},
            "speakers": self._guard.to_dict() if self._guard is not None else {},
        }
        Path(path).expanduser().resolve().write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load_profile(self, path: str | Path) -> dict:
        """Load enrolled voice phrases and speaker voiceprints from a JSON file."""
        raw = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
        for _, item in raw.get("enrolled_phrases", {}).items():
            ph, var_ids, offset = deserialize_enrolled_phrase(item)
            self._custom_enrolled_meta[ph] = dict(
                phrase=ph,
                variant_phones=item["variant_phones"],
                variant_ids=var_ids,
                logit_offset=offset,
            )
        if self._custom_enrolled_meta:
            merged = list(self.phrases)
            for ph in self._custom_enrolled_meta:
                if ph not in merged:
                    merged.append(ph)
            self.set_phrases(merged)

        spk_data = raw.get("speakers", {})
        if spk_data:
            guard = self._ensure_guard(strict=True)
            assert guard is not None
            guard.load_dict(spk_data)
            self.verify_speaker = True
        return dict(phrases=list(self._custom_enrolled_meta.keys()), speakers=self.speakers)

    def _push_pcm_ring(self, arr_16k: np.ndarray) -> None:
        n = len(arr_16k)
        if n == 0:
            return
        cap = self._pcm_ring_cap
        if n >= cap:
            self._pcm_ring[:] = arr_16k[-cap:]
            self._pcm_total += n
            return
        pos = self._pcm_total % cap
        end = pos + n
        if end <= cap:
            self._pcm_ring[pos:end] = arr_16k
        else:
            first = cap - pos
            self._pcm_ring[pos:] = arr_16k[:first]
            self._pcm_ring[: n - first] = arr_16k[first:]
        self._pcm_total += n

    def _slice_pcm_ring(self, start_sample: int, end_sample: int) -> np.ndarray:
        earliest = max(0, self._pcm_total - self._pcm_ring_cap)
        s = max(earliest, start_sample)
        e = min(self._pcm_total, end_sample)
        if e <= s:
            return np.empty(0, dtype=np.float32)
        cap = self._pcm_ring_cap
        n = e - s
        s_pos = s % cap
        if s_pos + n <= cap:
            return self._pcm_ring[s_pos : s_pos + n].copy()
        first = cap - s_pos
        return np.concatenate([self._pcm_ring[s_pos:], self._pcm_ring[: n - first]]).astype(np.float32)

    def _push_fb_ring(self, chunk_fb: np.ndarray) -> None:
        n = len(chunk_fb)
        cap = self._fb_ring_cap
        pos = self._fb_total % cap
        end = pos + n
        if end <= cap:
            self._fb_ring[pos:end] = chunk_fb
        else:
            first = cap - pos
            self._fb_ring[pos:] = chunk_fb[:first]
            self._fb_ring[: n - first] = chunk_fb[first:]
        self._fb_total += n

    def _slice_fb_ring(self, start_fb: int, end_fb: int) -> np.ndarray:
        earliest = max(0, self._fb_total - self._fb_ring_cap)
        s = max(earliest, start_fb)
        e = min(self._fb_total, end_fb)
        if e <= s:
            return np.zeros((32, 80), dtype=np.float32)
        cap = self._fb_ring_cap
        n = e - s
        s_pos = s % cap
        if s_pos + n <= cap:
            return self._fb_ring[s_pos : s_pos + n].copy()
        first = cap - s_pos
        return np.concatenate([self._fb_ring[s_pos:], self._fb_ring[: n - first]], axis=0)

    def _evaluate_guard(self, start_frame: int, end_frame: int) -> tuple[str | None, float | None, bool | None, float | None]:
        need_guard = self.verify_speaker or self.require_verified_speaker or self.reject_playback or (
            self._guard is not None and bool(self._guard.speakers)
        )
        if not need_guard:
            return None, None, None, None
        guard = self._ensure_guard(strict=False)
        if guard is None:
            return None, None, None, None
        fb_seg = self._slice_fb_ring(start_frame * 4 - 8, end_frame * 4 + 8)
        emb, live_p = guard.analyze_fbank(fb_seg)
        spk_name, spk_sim = guard.match(emb)
        spk_ok = (spk_sim >= self.speaker_threshold) if spk_sim is not None else None
        return spk_name, spk_sim, spk_ok, round(live_p, 4)

    def _run_model(self, samples: np.ndarray, final: bool = False) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.mean(axis=-1).astype(np.float32)
        if self._resampler is not None and len(arr):
            arr = self._resampler.resample_chunk(arr)
        self.seconds += len(arr) / SAMPLE_RATE
        if len(arr):
            self._push_pcm_ring(arr)
            self._fbank.accept_waveform(SAMPLE_RATE, arr)
        if final:
            pad = np.zeros(160 * self.chunk_fbank_frames, dtype=np.float32)
            self._fbank.accept_waveform(SAMPLE_RATE, pad)
            self._fbank.input_finished()

        out_chunks = []
        step = self.chunk_fbank_frames
        while self._fb_offset + step <= self._fbank.num_frames_ready:
            chunk = np.stack([self._fbank.get_frame(i) for i in range(self._fb_offset, self._fb_offset + step)]).astype(np.float32)
            self._push_fb_ring(chunk)
            feed = {self._in_names[0]: chunk[None], **self._states}
            res = self.session.run(self._out_names, feed)
            out_chunks.append(res[0][0])
            for name, val in zip(self._in_names[1:], res[1:]):
                self._states[name] = val
            self._fb_offset += step
            self._fbank.pop(step)
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.empty((0, 44), dtype=np.float32)

    def feed_detailed(self, samples: np.ndarray, *, final: bool = False) -> dict:
        """Process audio chunk and return probabilities, wake-word/command Detections, segmented Utterances, and heard phonemes."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.mean(axis=-1).astype(np.float32)
        # Process long offline buffers in <= 2.0s blocks so FBANK/PCM ring buffers never wrap before events are inspected
        max_block = self.sample_rate * 2
        if len(arr) > max_block:
            all_probs: dict[str, list[float]] = {e["phrase"]: [] for e in self._entries}
            all_events: list[Detection] = []
            all_cmds: list[Detection] = []
            all_utts: list[Utterance] = []
            all_heard: list[str] = []
            frame_base = 0
            last_res: dict = {}
            for pos in range(0, len(arr), max_block):
                is_last = (pos + max_block >= len(arr))
                sub = self._feed_detailed_chunk(arr[pos : pos + max_block], final=(final and is_last))
                n_frames = len(next(iter(sub["probabilities"].values()))) if sub["probabilities"] else 0
                for ph, ps in sub["probabilities"].items():
                    all_probs[ph].extend(ps)
                for ev in sub["events"]:
                    all_events.append(Detection(**{**ev.__dict__, "frame_index": ev.frame_index + frame_base}))
                for cm in sub["commands"]:
                    all_cmds.append(Detection(**{**cm.__dict__, "frame_index": cm.frame_index + frame_base}))
                all_utts.extend(sub["utterances"])
                all_heard.extend(sub["heard"])
                frame_base += n_frames
                last_res = sub
            return dict(
                probabilities=all_probs,
                events=all_events,
                commands=all_cmds,
                utterances=all_utts,
                heard=all_heard,
                command_active=last_res.get("command_active", False),
                capturing_utterance=last_res.get("capturing_utterance", False),
                seconds=round(self.seconds, 2),
            )
        return self._feed_detailed_chunk(arr, final=final)

    def _feed_detailed_chunk(self, samples: np.ndarray, *, final: bool = False) -> dict:
        log_probs = self._run_model(samples, final=final)
        heard: list[str] = []
        events: list[Detection] = []
        command_events: list[Detection] = []
        utterances: list[Utterance] = []
        probs_by_phrase: dict[str, list[float]] = {e["phrase"]: [] for e in self._entries}

        end_sil_frames = max(3, int(round(self.end_silence_seconds / self.frame_seconds)))
        init_wait_frames = max(5, int(round(self.initial_wait_seconds / self.frame_seconds)))
        max_utt_frames = max(15, int(round(self.max_utterance_seconds / self.frame_seconds)))

        if len(log_probs):
            for sym in log_probs.argmax(axis=1):
                s = int(sym)
                if s != self._prev_symbol and s > 1:
                    heard.append(ID_TO_TOKEN[s])
                self._prev_symbol = s

            for idx, post in enumerate(log_probs):
                g_frame = self._global_frame
                self._global_frame += 1
                top2_info = frame_top2_nonblank(post)
                nonblank_prob = 1.0 - math.exp(float(post[0]))

                # 1. Wake-word alignment & trigger
                woke_this_frame = False
                for e in self._entries:
                    cand = e["aligner"].push(post, top2_info=top2_info)
                    prob = self.calibrator.score(cand, logit_offset=e["logit_offset"])
                    probs_by_phrase[e["phrase"]].append(prob)
                    if cand is not None:
                        fired = e["trigger"].fire(cand.end, prob, cand.start, cand.end)
                        if fired is not None:
                            spk_name, spk_sim, spk_ok, live_p = self._evaluate_guard(
                                fired["start_frame"], fired["end_frame"]
                            )
                            if self.reject_playback and live_p is not None and live_p < self.live_threshold:
                                continue
                            if self.require_verified_speaker and spk_ok is False:
                                continue
                            det = Detection(
                                phrase=e["phrase"],
                                probability=fired["probability"],
                                level=fired["level"],
                                call=fired["call"],
                                start_seconds=round(fired["start_frame"] * self.frame_seconds, 3),
                                end_seconds=round(fired["end_frame"] * self.frame_seconds, 3),
                                duration_seconds=round((fired["end_frame"] - fired["start_frame"]) * self.frame_seconds, 3),
                                frame_index=idx,
                                kind="wakeword",
                                speaker=spk_name,
                                speaker_similarity=spk_sim,
                                speaker_verified=spk_ok,
                                live_probability=live_p,
                            )
                            events.append(det)
                            if det.level == "sure":
                                woke_this_frame = True
                                if self._command_entries:
                                    win_frames = max(10, int(round(self.command_window / self.frame_seconds)))
                                    self._cmd_deadline_frame = fired["end_frame"] + win_frames
                                    self._cmd_origin_frame = g_frame + 1
                                    self._cmd_call = det.call
                                    self._cmd_speaker = spk_name
                                    for c in self._command_entries:
                                        c["aligner"].reset()
                                        c["trigger"].reset()
                                if self.capture_utterance:
                                    # Start follow-up audio right after the wake-word end (with 40 ms pre-roll)
                                    samples_per_frame = int(round(self.frame_seconds * SAMPLE_RATE))
                                    self._utt_active = True
                                    self._utt_wakeword = det.phrase
                                    self._utt_call = det.call
                                    self._utt_speaker = spk_name
                                    self._utt_trigger_frame = fired["end_frame"]
                                    self._utt_start_sample = max(0, (fired["end_frame"] - 1) * samples_per_frame)
                                    self._utt_speech_frames = 0
                                    self._utt_silence_frames = 0

                # 2. Follow-up command window alignment (active only for `command_window` seconds after wake-word)
                if self._command_entries and not woke_this_frame and g_frame <= self._cmd_deadline_frame:
                    for c in self._command_entries:
                        c_cand = c["aligner"].push(post, top2_info=top2_info)
                        if c_cand is not None:
                            c_prob = self.calibrator.score(c_cand)
                            c_fired = c["trigger"].fire(c_cand.end, c_prob, c_cand.start, c_cand.end)
                            if c_fired is not None and c_fired["level"] == "sure":
                                abs_start = self._cmd_origin_frame + c_fired["start_frame"]
                                abs_end = self._cmd_origin_frame + c_fired["end_frame"]
                                cmd_det = Detection(
                                    phrase=c["phrase"],
                                    probability=c_fired["probability"],
                                    level="sure",
                                    call=self._cmd_call,
                                    start_seconds=round(abs_start * self.frame_seconds, 3),
                                    end_seconds=round(abs_end * self.frame_seconds, 3),
                                    duration_seconds=round((abs_end - abs_start) * self.frame_seconds, 3),
                                    frame_index=idx,
                                    kind="command",
                                    speaker=self._cmd_speaker,
                                )
                                events.append(cmd_det)
                                command_events.append(cmd_det)
                                if self.single_command:
                                    self._cmd_deadline_frame = -1
                                    break

                # 3. Follow-up utterance end-of-speech segmentation
                if self._utt_active and not woke_this_frame:
                    elapsed_frames = (g_frame + 1) - self._utt_trigger_frame
                    if nonblank_prob >= 0.20:
                        self._utt_speech_frames += 1
                        self._utt_silence_frames = 0
                    else:
                        if self._utt_speech_frames > 0:
                            self._utt_silence_frames += 1

                    timed_out_waiting = (self._utt_speech_frames < 3 and elapsed_frames >= init_wait_frames)
                    ended_after_speech = (self._utt_speech_frames >= 3 and self._utt_silence_frames >= end_sil_frames)
                    hit_max_len = elapsed_frames >= max_utt_frames

                    if timed_out_waiting:
                        self._utt_active = False
                    elif ended_after_speech or hit_max_len:
                        samples_per_frame = int(round(self.frame_seconds * SAMPLE_RATE))
                        end_sample = min(self._pcm_total, (g_frame + 1) * samples_per_frame)
                        wav_seg = self._slice_pcm_ring(self._utt_start_sample, end_sample)
                        if len(wav_seg) >= int(0.12 * SAMPLE_RATE):
                            s_sec = round(self._utt_start_sample / SAMPLE_RATE, 3)
                            e_sec = round(end_sample / SAMPLE_RATE, 3)
                            utterances.append(
                                Utterance(
                                    wakeword=self._utt_wakeword,
                                    call=self._utt_call,
                                    audio=wav_seg,
                                    start_seconds=s_sec,
                                    end_seconds=e_sec,
                                    duration_seconds=round(len(wav_seg) / SAMPLE_RATE, 3),
                                    speaker=self._utt_speaker,
                                )
                            )
                        self._utt_active = False

        # Flush pending captured utterance on stream finalization
        if final and self._utt_active and self._utt_speech_frames >= 3:
            wav_seg = self._slice_pcm_ring(self._utt_start_sample, self._pcm_total)
            if len(wav_seg) >= int(0.12 * SAMPLE_RATE):
                s_sec = round(self._utt_start_sample / SAMPLE_RATE, 3)
                e_sec = round(self._pcm_total / SAMPLE_RATE, 3)
                utterances.append(
                    Utterance(
                        wakeword=self._utt_wakeword,
                        call=self._utt_call,
                        audio=wav_seg,
                        start_seconds=s_sec,
                        end_seconds=e_sec,
                        duration_seconds=round(len(wav_seg) / SAMPLE_RATE, 3),
                        speaker=self._utt_speaker,
                    )
                )
            self._utt_active = False

        return dict(
            probabilities=probs_by_phrase,
            events=events,
            commands=command_events,
            utterances=utterances,
            heard=heard,
            command_active=self._global_frame <= self._cmd_deadline_frame,
            capturing_utterance=self._utt_active,
            seconds=round(self.seconds, 2),
        )

    def feed(self, samples: np.ndarray, *, final: bool = False) -> list[Detection]:
        """Process a chunk of audio (float32 in [-1, 1]) and return wake-word (and active follow-up command) Detections."""
        return self.feed_detailed(samples, final=final)["events"]
