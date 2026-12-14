"""Streaming free-start CTC Viterbi + Forward aligner with per-phoneme competitor margins,
multi-pronunciation support, calibrated 0-100% tiny-MLP/linear scorer, and echo-safe trigger."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Candidate:
    start: int
    end: int
    cost: float
    tokens_len: int
    fwd_cost: float | None = None
    mean_margin: float = 0.0
    min_margin: float = 0.0
    sec_margin: float = 0.0
    min_lp: float = -3.0
    matched_ratio: float = 1.0
    nonblank_ratio: float = 0.5

    @property
    def per_phone(self) -> float:
        return self.cost / self.tokens_len

    @property
    def fwd_per_phone(self) -> float:
        return (self.cost if self.fwd_cost is None else self.fwd_cost) / self.tokens_len

    @property
    def per_frame(self) -> float:
        return self.cost / max(1, self.end - self.start)

    @property
    def dur_per_phone(self) -> float:
        return (self.end - self.start) / self.tokens_len


def frame_top2_nonblank(log_probs: np.ndarray) -> tuple[int, float, float]:
    """Return (top1_token_id, top1_logp, top2_logp) among non-blank phoneme tokens 2..43."""
    nb = log_probs[2:]
    idx2 = np.argpartition(nb, -2)[-2:]
    v0 = float(nb[idx2[0]])
    v1 = float(nb[idx2[1]])
    if v1 >= v0:
        return int(idx2[1]) + 2, v1, v0
    return int(idx2[0]) + 2, v0, v1


class Aligner:
    """Online free-start CTC Viterbi + Forward alignment with bounded duration stretch and competitor-margin traceback."""

    def __init__(self, tokens: np.ndarray, history: int = 160, stretch: int = 5, internal_gate: float = -3.0):
        self.tokens = np.asarray(tokens, dtype=np.int64)
        L = len(self.tokens)
        if not L or np.any(self.tokens <= 0):
            raise ValueError("音素列は空にできません。")
        if stretch is not None:
            history = min(history, max(2 * L, round(stretch * L)))
        self.L = L
        self.labels = np.zeros(2 * L - 1, dtype=np.int64)
        self.labels[::2] = self.tokens
        self.S = len(self.labels)
        if self.S > history:
            raise ValueError("語句が長すぎます。もう少し短めに入力してください。")
        self.history = history
        self.internal_gate = float(internal_gate)
        self.skip_mask = (self.labels[2:] != 0) & (self.labels[2:] != self.labels[:-2])
        self._states = np.arange(self.S)
        self.reset()

    def reset(self) -> None:
        self.previous = np.full(self.S, -np.inf, dtype=np.float64)
        self.fwd_previous = np.full(self.S, -np.inf, dtype=np.float64)
        self.starts = np.zeros(self.S, dtype=np.int64)
        self.parents = np.zeros((self.history, self.S), dtype=np.int8)
        self.target_lp = np.zeros((self.history, self.L), dtype=np.float32)
        self.top1_id = np.zeros(self.history, dtype=np.int16)
        self.top1_lp = np.zeros(self.history, dtype=np.float32)
        self.top2_lp = np.zeros(self.history, dtype=np.float32)
        self.blank_prob = np.zeros(self.history, dtype=np.float32)
        self.index = 0

    def push(
        self,
        log_probs: np.ndarray,
        top2_info: tuple[int, float, float] | None = None,
    ) -> Candidate | None:
        t = self.index
        self.index += 1
        slot = t % self.history

        if top2_info is None:
            t1_id, t1_lp, t2_lp = frame_top2_nonblank(log_probs)
        else:
            t1_id, t1_lp, t2_lp = top2_info
        self.top1_id[slot] = t1_id
        self.top1_lp[slot] = t1_lp
        self.top2_lp[slot] = t2_lp
        self.target_lp[slot] = log_probs[self.tokens]
        self.blank_prob[slot] = math.exp(float(log_probs[0]))

        valid = (t - self.starts) < self.history
        prev = np.where(valid, self.previous, -np.inf)
        f_prev = np.where(valid, self.fwd_previous, -np.inf)

        choices = np.full((3, self.S), -np.inf, dtype=np.float64)
        choices[0] = prev
        choices[1, 1:] = prev[:-1]
        choices[1, 0] = 0.0  # free start at every frame
        choices[2, 2:] = np.where(self.skip_mask, prev[:-2], -np.inf)

        steps = choices.argmax(axis=0)
        self.parents[slot] = steps
        self.starts = self.starts[np.maximum(0, self._states - steps)]
        if steps[0] == 1:
            self.starts[0] = t
        emit = log_probs[self.labels]
        self.previous = choices[steps, self._states] + emit

        f_choices = np.full((3, self.S), -np.inf, dtype=np.float64)
        f_choices[0] = f_prev
        f_choices[1, 1:] = f_prev[:-1]
        f_choices[1, 0] = 0.0
        f_choices[2, 2:] = np.where(self.skip_mask, f_prev[:-2], -np.inf)
        f_max = f_choices.max(axis=0)
        f_fin = np.isfinite(f_max)
        if f_fin.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = np.where(f_fin, f_choices - np.where(f_fin, f_max, 0.0), -np.inf)
                f_lse = np.where(f_fin, f_max + np.log(np.exp(diff).sum(axis=0)), -np.inf)
        else:
            f_lse = f_max
        self.fwd_previous = f_lse + emit

        vit_cost = float(self.previous[-1])
        if not np.isfinite(vit_cost):
            return None
        s_phone = vit_cost / self.L
        start = int(self.starts[-1])
        end = t + 1
        dur = end - start
        if dur <= 0 or dur > self.history:
            return None
        fwd_cost = float(self.fwd_previous[-1])
        if not np.isfinite(fwd_cost):
            fwd_cost = vit_cost

        # Skip detailed traceback when clearly below the internal gate
        if s_phone < self.internal_gate:
            return Candidate(start, end, vit_cost, self.L, fwd_cost=fwd_cost)

        best_phone_lp = np.full(self.L, -30.0, dtype=np.float64)
        best_phone_margin = np.full(self.L, -30.0, dtype=np.float64)
        state = self.S - 1
        nb_sum = 0.0
        for f_t in range(end - 1, start - 1, -1):
            sl = f_t % self.history
            nb_sum += 1.0 - float(self.blank_prob[sl])
            if (state & 1) == 0:
                k = state >> 1
                tok = self.tokens[k]
                lp_k = float(self.target_lp[sl, k])
                rival_lp = float(self.top2_lp[sl] if self.top1_id[sl] == tok else self.top1_lp[sl])
                margin_k = lp_k - rival_lp
                if lp_k > best_phone_lp[k]:
                    best_phone_lp[k] = lp_k
                if margin_k > best_phone_margin[k]:
                    best_phone_margin[k] = margin_k
            state -= int(self.parents[sl, state])
            if state < 0:
                break

        sorted_m = np.sort(best_phone_margin)
        return Candidate(
            start=start,
            end=end,
            cost=vit_cost,
            tokens_len=self.L,
            fwd_cost=fwd_cost,
            mean_margin=float(best_phone_margin.mean()),
            min_margin=float(sorted_m[0]),
            sec_margin=float(sorted_m[1] if self.L >= 2 else sorted_m[0]),
            min_lp=float(best_phone_lp.min()),
            matched_ratio=float((best_phone_margin > 0.0).mean()),
            nonblank_ratio=nb_sum / dur,
        )


class MultiPronunciationAligner:
    """Simultaneously aligns 1..N pronunciation variants of a phrase and picks the strongest candidate."""

    def __init__(self, token_variants: Sequence[np.ndarray], history: int = 160, stretch: int = 5, internal_gate: float = -3.0):
        if not token_variants:
            raise ValueError("音素列を 1 つ以上指定してください。")
        self.aligners = [
            Aligner(toks, history=history, stretch=stretch, internal_gate=internal_gate)
            for toks in token_variants
        ]
        self.history = max(a.history for a in self.aligners)

    def reset(self) -> None:
        for a in self.aligners:
            a.reset()

    def push(
        self,
        log_probs: np.ndarray,
        top2_info: tuple[int, float, float] | None = None,
    ) -> Candidate | None:
        if top2_info is None:
            top2_info = frame_top2_nonblank(log_probs)
        best: Candidate | None = None
        for a in self.aligners:
            c = a.push(log_probs, top2_info=top2_info)
            if c is not None:
                if best is None or c.fwd_per_phone > best.fwd_per_phone:
                    best = c
        return best


class ProbabilityCalibrator:
    """Converts a CTC alignment Candidate to a calibrated 0.0-1.0 probability.
    Supports both v2 tiny-MLP metadata (`mlp` present) and v1/v2 linear metadata (`weights` + `bias`).
    """

    def __init__(
        self,
        internal_gate: float,
        weights: list[float],
        bias: float,
        features: list[str],
        mlp: dict | None = None,
    ):
        self.internal_gate = float(internal_gate)
        self.weights = tuple(float(w) for w in weights)
        self.bias = float(bias)
        self.features = tuple(features)
        if mlp is not None:
            self.mlp_mean = np.asarray(mlp["mean"], dtype=np.float64)
            self.mlp_std = np.asarray(mlp["std"], dtype=np.float64)
            self.mlp_w1 = np.asarray(mlp["w1"], dtype=np.float64)
            self.mlp_b1 = np.asarray(mlp["b1"], dtype=np.float64)
            self.mlp_w2 = np.asarray(mlp["w2"], dtype=np.float64)
            self.mlp_b2 = float(mlp["b2"])
        else:
            self.mlp_mean = None

    def logit(self, cand: Candidate | None, logit_offset: float = 0.0) -> float | None:
        if cand is None or cand.per_phone < self.internal_gate:
            return None
        vals = {
            "ctc_per_phone": cand.per_phone,
            "fwd_per_phone": cand.fwd_per_phone,
            "ctc_per_frame": cand.per_frame,
            "log_len": math.log(cand.tokens_len),
            "inv_len": 1.0 / cand.tokens_len,
            "dur_per_phone": cand.dur_per_phone,
            "mean_margin": cand.mean_margin,
            "min_margin": cand.min_margin,
            "sec_margin": cand.sec_margin,
            "min_lp": cand.min_lp,
            "matched_ratio": cand.matched_ratio,
            "nonblank_ratio": cand.nonblank_ratio,
        }
        x = np.array([vals[name] for name in self.features], dtype=np.float64)
        if self.mlp_mean is not None:
            xn = (x - self.mlp_mean) / self.mlp_std
            h = self.mlp_w1 @ xn + self.mlp_b1
            h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))  # SiLU
            z = float(np.dot(self.mlp_w2, h) + self.mlp_b2) + logit_offset
        else:
            z = self.bias + float(np.dot(self.weights, x)) + logit_offset
        return max(-40.0, min(40.0, z))

    def score(self, cand: Candidate | None, logit_offset: float = 0.0) -> float:
        z = self.logit(cand, logit_offset=logit_offset)
        if z is None:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))


class Trigger:
    """Turns per-frame calibrated probabilities into clean, de-duplicated wake-word events."""

    def __init__(self, threshold: float = 0.5, maybe: float | None = None, rearm: int = 25, settle: int = 5):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("しきい値（threshold）は 0.0 より大きく 1.0 以下で指定してください。")
        if maybe is not None and not (0.0 < maybe <= threshold):
            raise ValueError("「かも」のしきい値（maybe）は 0.0 より大きく threshold 以下にしてください。")
        self.threshold = float(threshold)
        self.maybe = None if maybe is None else float(maybe)
        self.rearm = int(rearm)
        self.settle = int(settle)
        self.reset()

    def reset(self) -> None:
        self.call = 0
        self.last: int | None = None
        self.first: int | None = None
        self.best: dict | None = None
        self.sent: str | None = None
        self.consumed_until = -1

    def fire(self, frame: int, prob: float, start_frame: int, end_frame: int) -> dict | None:
        low = self.threshold if self.maybe is None else self.maybe
        overlapping = start_frame < self.consumed_until
        if not overlapping and prob >= low:
            if self.last is None or frame - self.last > self.rearm:
                self.call += 1
                self.first, self.best, self.sent = frame, None, None
            self.last = frame
            if self.sent != "sure" and (self.sent != "maybe" or prob >= self.threshold):
                info = dict(probability=prob, start_frame=start_frame, end_frame=end_frame)
                if self.best is None or prob > self.best["probability"]:
                    self.best = info
                if prob >= self.threshold:
                    self.consumed_until = end_frame
                    self.sent = "sure"
                    return dict(info, level="sure", call=self.call)
        if self.sent is None and self.best is not None and self.first is not None and frame - self.first >= self.settle:
            self.sent = "maybe"
            return dict(self.best, level="maybe", call=self.call)
        return None
