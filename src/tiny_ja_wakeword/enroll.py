"""Few-shot (e.g. 3-recording) acoustic wake-word enrollment & voice profile persistence.

Learns a user's personal pronunciation variants (even for coined/foreign words or dialect intonation),
automatically calibrates a per-phrase sensitivity offset, and optionally registers the user's speaker voiceprint
from the exact same recordings.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .aligner import MultiPronunciationAligner, ProbabilityCalibrator
from .kana import ID_TO_TOKEN, TOKEN_TO_ID, phone_id_variants


def trim_active_fbank(fbank: np.ndarray, margin_frames: int = 10) -> np.ndarray:
    """Trim leading and trailing silence from (T_fb, 80) FBANK frames using frame energy."""
    if len(fbank) <= 36:
        return fbank
    energy = fbank.mean(axis=1)
    lo, hi = float(np.percentile(energy, 15)), float(np.percentile(energy, 90))
    thr = lo + 0.25 * max(0.5, hi - lo)
    active = np.flatnonzero(energy >= thr)
    if not len(active):
        return fbank
    s = max(0, int(active[0]) - margin_frames)
    e = min(len(fbank), int(active[-1]) + 1 + margin_frames)
    return fbank[s:e]


def greedy_ctc_collapse(log_probs: np.ndarray, min_token_prob: float = 0.16) -> np.ndarray:
    """Extract collapsed non-blank CTC phoneme IDs from a single isolated wake-word recording."""
    if len(log_probs) == 0:
        return np.empty(0, dtype=np.int64)
    best_ids = log_probs.argmax(axis=1)
    best_probs = np.exp(log_probs[np.arange(len(log_probs)), best_ids])
    out: list[int] = []
    prev = 0
    for tok, p in zip(best_ids, best_probs):
        t = int(tok)
        if t > 1 and p >= min_token_prob:
            if t != prev:
                out.append(t)
            prev = t
        elif t == 0:
            prev = 0
    return np.array(out, dtype=np.int64)


def build_enrolled_phrase_entry(
    phrase: str,
    clip_log_probs: Sequence[np.ndarray],
    calibrator: ProbabilityCalibrator,
    *,
    stretch: int = 5,
    use_text_variants: bool = True,
) -> dict:
    """Combine text pronunciation variants (if readable) + acoustically observed phoneme sequences from 1-5 clips,
    and compute an automatic logit calibration offset so the enrolled recordings reliably reach ~75-85% confidence.
    """
    if not clip_log_probs:
        raise ValueError("見本音声を 1 本以上渡してください。")

    variants: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()

    if use_text_variants:
        try:
            for v in phone_id_variants(phrase, max_variants=3):
                key = tuple(int(x) for x in v)
                if key not in seen:
                    seen.add(key)
                    variants.append(v)
        except ValueError:
            # Coined word / unsupported characters without reading -> pure acoustic enrollment!
            pass

    observed_counts: dict[tuple[int, ...], int] = {}
    for lp in clip_log_probs:
        seq = greedy_ctc_collapse(lp)
        if 3 <= len(seq) <= 30:
            key = tuple(int(x) for x in seq)
            observed_counts[key] = observed_counts.get(key, 0) + 1

    # Add observed acoustic phoneme patterns sorted by frequency across the user's recordings
    for key, _ in sorted(observed_counts.items(), key=lambda kv: (-kv[1], len(kv[0]))):
        if key not in seen:
            seen.add(key)
            variants.append(np.array(key, dtype=np.int64))
        if len(variants) >= 5:
            break

    if not variants:
        raise ValueError("録音から音声の音素列を聞き取れませんでした。マイクに近づいてもう一度録音してください。")

    # Score each enrollment clip to compute a gentle bounded logit_offset ([-0.8, +1.8])
    aligner = MultiPronunciationAligner(variants, stretch=stretch, internal_gate=calibrator.internal_gate)
    clip_peak_logits: list[float] = []
    clip_peak_probs: list[float] = []
    for lp in clip_log_probs:
        aligner.reset()
        best_z: float | None = None
        for frame_lp in lp:
            cand = aligner.push(frame_lp)
            z = calibrator.logit(cand)
            if z is not None and (best_z is None or z > best_z):
                best_z = z
        if best_z is not None:
            clip_peak_logits.append(best_z)
            clip_peak_probs.append(1.0 / (1.0 + math.exp(-best_z)))

    logit_offset = 0.0
    if clip_peak_logits:
        # Target median enrolled clip confidence around ~0.78 (logit ~ +1.26), gently bounded to avoid false alarms
        med_z = float(np.median(clip_peak_logits))
        target_z = 1.26
        if med_z < target_z:
            logit_offset = min(1.6, max(0.0, 0.7 * (target_z - med_z)))

    calibrated_probs = [
        round(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z + logit_offset)))), 3)
        for z in clip_peak_logits
    ]
    return dict(
        phrase=phrase,
        variant_phones=[[ID_TO_TOKEN[int(i)] for i in v] for v in variants],
        variant_ids=variants,
        logit_offset=round(float(logit_offset), 4),
        enrolled_clips=len(clip_log_probs),
        matched_clips=len(clip_peak_logits),
        clip_probabilities=calibrated_probs,
    )


def serialize_enrolled_phrase(entry_meta: dict) -> dict:
    return dict(
        phrase=entry_meta["phrase"],
        variant_phones=entry_meta["variant_phones"],
        logit_offset=entry_meta["logit_offset"],
    )


def deserialize_enrolled_phrase(data: dict) -> tuple[str, list[np.ndarray], float]:
    phrase = str(data["phrase"]).strip()
    variant_ids = [
        np.array([TOKEN_TO_ID[p] for p in seq], dtype=np.int64)
        for seq in data["variant_phones"]
        if seq
    ]
    logit_offset = float(data.get("logit_offset", 0.0))
    return phrase, variant_ids, logit_offset
