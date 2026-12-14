"""Thread-safe streaming listener driving the browser microphone demo with all v2 features."""
from __future__ import annotations

import base64
import io
import struct
import threading
import wave
from pathlib import Path

import numpy as np

from ..detector import AVAILABLE_MODELS, Detector
from ..guard import DEFAULT_GUARD_MODEL

MODEL_LABELS: dict[str, str] = {
    "crnn": "crnn v2（推奨・雑音に強い連続 GRU・40ms応答）",
    "conv": "conv v2（純畳み込み＋特徴強調・マイコン同等）",
}


def available_models() -> list[dict[str, str]]:
    return [
        {"id": key, "label": MODEL_LABELS.get(key, key)}
        for key in AVAILABLE_MODELS
        if AVAILABLE_MODELS[key].exists()
    ]


def _encode_wav_base64(pcm_f32: np.ndarray, sample_rate: int = 16000) -> str:
    pcm16 = np.clip(np.round(pcm_f32 * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Listener:
    def __init__(
        self,
        model: str = "crnn",
        phrase: str = "オーケー、プカ",
        sure: float = 0.50,
        maybe: float = 0.30,
    ):
        self.lock = threading.Lock()
        self.model = model
        self.sure = float(sure)
        self.maybe = float(maybe)
        self.detector = Detector(
            phrase,
            threshold=self.sure,
            maybe=self.maybe,
            model=model,
        )

    def configure(
        self,
        phrase: str | None = None,
        model: str | None = None,
        sure: float | None = None,
        maybe: float | None = None,
        commands: list[str] | str | None = None,
        capture_utterance: bool | None = None,
        reject_playback: bool | None = None,
        require_verified_speaker: bool | None = None,
    ) -> dict:
        with self.lock:
            next_sure = self.sure if sure is None else float(sure)
            next_maybe = self.maybe if maybe is None else float(maybe)
            if not (0.05 <= next_sure <= 0.99):
                raise ValueError("確定しきい値は 5% 〜 99% の間で指定してください。")
            if not (0.05 <= next_maybe <= next_sure):
                raise ValueError("「かも」のしきい値は、確定しきい値以下にしてください。")
            next_phrase = self.detector.phrases[0] if phrase is None else phrase.strip()
            if not next_phrase:
                raise ValueError("ウェイクワードを入力してください。")

            if model is not None and model != self.model:
                if model not in AVAILABLE_MODELS and not Path(model).exists():
                    raise ValueError(f"未対応のモデルです: {model}")
                prev_cmds = self.detector.commands
                prev_cap = self.detector.capture_utterance
                prev_rej = self.detector.reject_playback
                prev_req_spk = self.detector.require_verified_speaker
                prev_guard = self.detector._guard
                self.detector = Detector(
                    next_phrase,
                    threshold=next_sure,
                    maybe=next_maybe,
                    model=model,
                    sample_rate=self.detector.sample_rate,
                    commands=prev_cmds or None,
                    capture_utterance=prev_cap,
                    reject_playback=prev_rej,
                    require_verified_speaker=prev_req_spk,
                )
                if prev_guard is not None:
                    self.detector._guard = prev_guard
                    if prev_guard.speakers:
                        self.detector.verify_speaker = True
                self.model = model
            else:
                if next_phrase != self.detector.phrases[0]:
                    self.detector.set_phrases(next_phrase)
                if next_sure != self.sure or next_maybe != self.maybe:
                    self.detector.set_thresholds(next_sure, next_maybe)

            if commands is not None:
                if isinstance(commands, str):
                    cmd_list = [c.strip() for c in commands.replace("、", ",").split(",") if c.strip()]
                else:
                    cmd_list = [str(c).strip() for c in commands if str(c).strip()]
                self.detector.set_commands(cmd_list or None)

            if capture_utterance is not None:
                self.detector.capture_utterance = bool(capture_utterance)
            if reject_playback is not None:
                if reject_playback:
                    self.detector._ensure_guard(strict=True)
                self.detector.reject_playback = bool(reject_playback)
            if require_verified_speaker is not None:
                if require_verified_speaker and not self.detector.speakers:
                    raise ValueError("先に「声で登録」から持ち主の声を登録してください。")
                self.detector.require_verified_speaker = bool(require_verified_speaker)

            self.sure, self.maybe = next_sure, next_maybe
            return self.state()

    def enroll_voice(
        self,
        clips_f32: list[np.ndarray],
        sample_rate: int,
        *,
        phrase: str | None = None,
        speaker_name: str | None = None,
    ) -> dict:
        with self.lock:
            enroll_result = {}
            if phrase and phrase.strip():
                enroll_result = self.detector.enroll_phrase(
                    phrase.strip(),
                    clips_f32,
                    also_enroll_speaker=speaker_name.strip() if speaker_name and speaker_name.strip() else None,
                    sample_rate=sample_rate,
                    replace_phrases=True,
                )
            elif speaker_name and speaker_name.strip():
                spk_info = self.detector.enroll_speaker(speaker_name.strip(), clips_f32, sample_rate=sample_rate)
                enroll_result = {"speaker": spk_info}
            else:
                raise ValueError("登録することば、または話者名を入力してください。")
            return {"enrolled": enroll_result, "state": self.state()}

    def clear_speakers(self) -> dict:
        with self.lock:
            if self.detector._guard is not None:
                self.detector._guard.clear_speakers()
            self.detector.verify_speaker = False
            self.detector.require_verified_speaker = False
            return self.state()

    def state(self) -> dict:
        info = self.detector.phrase_info()[0]
        return dict(
            phrase=info["phrase"],
            phones=info["phones"],
            variants_count=len(info.get("variants", [info["phones"]])),
            voice_enrolled=bool(info.get("voice_enrolled", False)),
            longest_seconds=info["longest_seconds"],
            short=info["short"],
            model=self.model,
            models=available_models(),
            sure=round(self.sure, 2),
            maybe=round(self.maybe, 2),
            frame_seconds=self.detector.frame_seconds,
            rearm_seconds=round(self.detector.rearm_frames * self.detector.frame_seconds, 2),
            commands=self.detector.commands,
            capture_utterance=self.detector.capture_utterance,
            reject_playback=self.detector.reject_playback,
            require_verified_speaker=self.detector.require_verified_speaker,
            speakers=self.detector.speakers,
            guard_available=DEFAULT_GUARD_MODEL.exists(),
        )

    def restart(self, rate: int) -> None:
        with self.lock:
            self.detector.reset(sample_rate=int(rate))

    def feed(self, samples) -> dict:
        with self.lock:
            res = self.detector.feed_detailed(samples)
            phrase = self.detector.phrases[0]
            probs = [round(p * 100.0, 1) for p in res["probabilities"][phrase]]
            events = [
                dict(
                    kind=e.kind,
                    phrase=e.phrase,
                    level=e.level,
                    call=e.call,
                    prob=round(e.probability * 100.0, 1),
                    at=e.frame_index,
                    length_seconds=round(e.duration_seconds, 2),
                    speaker=e.speaker,
                    speaker_sim=None if e.speaker_similarity is None else round(e.speaker_similarity * 100.0, 1),
                    speaker_verified=e.speaker_verified,
                    live_prob=None if e.live_probability is None else round(e.live_probability * 100.0, 1),
                )
                for e in res["events"]
            ]
            utts = [
                dict(
                    wakeword=u.wakeword,
                    call=u.call,
                    duration_seconds=u.duration_seconds,
                    speaker=u.speaker,
                    wav_data_url=_encode_wav_base64(u.audio),
                )
                for u in res["utterances"]
            ]
            return dict(
                scores=probs,
                events=events,
                utterances=utts,
                heard=res["heard"],
                command_active=res["command_active"],
                capturing_utterance=res["capturing_utterance"],
                seconds=res["seconds"],
            )
