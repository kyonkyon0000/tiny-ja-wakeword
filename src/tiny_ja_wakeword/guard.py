"""Detection-triggered Speaker Verification & TV/Loudspeaker Playback Guard (`ja-ww-guard-int8.onnx`).

Runs ONLY when a wake-word candidate fires, taking the ~0.8-1.5s slice of 80-dim FBANK features
already computed by the detector (0.00% idle CPU cost, < 1 ms per detection).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort

DEFAULT_GUARD_MODEL = Path(__file__).resolve().parent / "models" / "ja-ww-guard-int8.onnx"


class SpeakerGuard:
    """Extracts 128-D L2-normalized speaker embeddings and 0.0-1.0 live-human-voice probabilities."""

    def __init__(self, model_path: str | Path | None = None, threads: int = 1):
        path = DEFAULT_GUARD_MODEL if model_path is None else Path(model_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"話者・生声判定モデルが見つかりません: {path}")
        self.model_path = path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        raw_meta = self.session.get_modelmeta().custom_metadata_map.get("guard_config")
        self.config: dict = json.loads(raw_meta) if raw_meta else {}
        self.recommended_speaker_threshold = float(self.config.get("recommended_speaker_threshold", 0.42))
        self.recommended_live_threshold = float(self.config.get("recommended_live_threshold", 0.35))
        self.speakers: dict[str, np.ndarray] = {}

    def analyze_fbank(self, fbank_frames: np.ndarray) -> tuple[np.ndarray, float]:
        """Given (T_fb, 80) float32 FBANK frames (minimum ~32 frames), return (embedding[128], live_prob)."""
        fb = np.asarray(fbank_frames, dtype=np.float32)
        if fb.ndim != 2 or fb.shape[1] != 80:
            raise ValueError("FBANK 特徴は (T, 80) の 2 次元配列である必要があります。")
        if len(fb) < 32:
            pad = np.repeat(fb[-1:] if len(fb) else np.zeros((1, 80), np.float32), 32 - len(fb), axis=0)
            fb = np.concatenate([fb, pad], axis=0)
        emb, live_p = self.session.run(["embedding", "live_prob"], {"fbank": fb[None]})
        vec = np.asarray(emb[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec, float(np.clip(live_p.item(), 0.0, 1.0))

    def enroll_embeddings(self, name: str, embeddings: Iterable[np.ndarray]) -> dict:
        speaker_name = name.strip()
        if not speaker_name:
            raise ValueError("話者名を入力してください。")
        vecs = []
        for e in embeddings:
            v = np.asarray(e, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                vecs.append(v / n)
        if not vecs:
            raise ValueError("有効な音声見本がありません。")
        centroid = np.mean(np.stack(vecs, axis=0), axis=0)
        centroid = centroid / max(1e-8, float(np.linalg.norm(centroid)))
        self.speakers[speaker_name] = centroid.astype(np.float32)
        sims = [float(np.dot(centroid, v)) for v in vecs]
        return dict(
            speaker=speaker_name,
            samples=len(vecs),
            consistency=round(float(np.mean(sims)), 3),
        )

    def remove_speaker(self, name: str) -> bool:
        return self.speakers.pop(name.strip(), None) is not None

    def clear_speakers(self) -> None:
        self.speakers.clear()

    def match(self, embedding: np.ndarray) -> tuple[str | None, float | None]:
        """Match embedding against enrolled speakers. Returns (best_speaker_name, cosine_similarity_in_0_1)."""
        if not self.speakers:
            return None, None
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        if n > 1e-8:
            vec = vec / n
        best_name: str | None = None
        best_cos = -1.0
        for name, proto in self.speakers.items():
            cos = float(np.dot(vec, proto))
            if cos > best_cos:
                best_cos = cos
                best_name = name
        # Clamp negative cosines to 0.0 so similarity is cleanly 0.0 - 1.0
        return best_name, round(max(0.0, min(1.0, best_cos)), 4)

    def to_dict(self) -> dict:
        return {name: [round(float(x), 6) for x in vec] for name, vec in self.speakers.items()}

    def load_dict(self, data: dict) -> None:
        self.speakers.clear()
        for name, vals in data.items():
            v = np.asarray(vals, dtype=np.float32)
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                self.speakers[str(name)] = v / n
