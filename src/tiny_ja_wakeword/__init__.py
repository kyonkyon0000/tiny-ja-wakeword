"""tiny-ja-wakeword v2: Ultra-lightweight (~630 KB INT8 ONNX) open-vocabulary, noise-robust Japanese wake-word
and follow-up command detector with few-shot voice enrollment, speaker verification, and TV playback rejection."""
from .detector import AVAILABLE_MODELS, Detection, Detector, Utterance
from .guard import SpeakerGuard
from .kana import kana_to_phones, normalize_to_kana, phone_id_variants, phone_ids, pronunciation_variants, text_to_phones

__version__ = "2.0.0"
__all__ = [
    "AVAILABLE_MODELS",
    "Detection",
    "Detector",
    "SpeakerGuard",
    "Utterance",
    "kana_to_phones",
    "normalize_to_kana",
    "phone_id_variants",
    "phone_ids",
    "pronunciation_variants",
    "text_to_phones",
]
