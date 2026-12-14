# tiny-ja-wakeword

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Model Size](https://img.shields.io/badge/ONNX-~600_KB-green.svg)](#同梱モデルとマイコン対応)

**約 600 KB で動作する、日本語のストリーミング・ウェイクワード検出器（v2）**

好きな呼びかけ語を文字で指定するだけで、追加学習や外部辞書なしですぐに反応します。
Raspberry Pi や PC での音声アシスタント・ロボット開発のほか、ESP32-S3 などのマイコン向け純 C++17 実装も同梱しています。

![ブラウザマイクデモの画面](docs/demo-screenshot.png)

- **軽量・低遅延**：モデル本体 **約 600 KB**（8 ビット ONNX）、40 ミリ秒ごとに判定（CPU 1 スレッド負荷 0.28%）。
- **雑音に強い**：日常の生活音（10 dB）や騒がしい室内（5 dB）でも高精度を維持。
- **辞書不要でそのまま登録**：ひらがな・カタカナ・英数字・日常漢字（例：`OKプカ`、`電気つけて`、`タイマー3分`）に対応し、長音や助詞の発音揺れも自動で待機。
- **実用機能つき（PC・Raspberry Pi）**：直後のコマンド認識、続き発話の自動切り出し、3 回録音による声登録、話者照合、テレビ・スピーカー再生音の誤反応防止。

---

## インストールとデモ

```bash
pip install .
```

インストール後、ブラウザのマイクですぐに動作を試せます（音声は端末内だけで処理されます）。

```bash
tiny-ja-wakeword-demo --open
```

> 難読漢字を含む語句をそのまま入力したい場合は `pip install ".[kanji]"` で任意辞書を追加できます。

---

## 基本の使い方

`Detector.feed()` に **モノラル・`-1.0` 〜 `1.0` の `float32` 音声配列** を渡すだけで検出できます。
標本化周波数は `sample_rate` に渡せば 16 kHz 以外（44.1 kHz や 48 kHz など）も自動で変換されます。

### WAV ファイルから検出する（追加ライブラリ不要）

```python
import wave
import numpy as np
from tiny_ja_wakeword import Detector

with wave.open("sample.wav", "rb") as wf:
    sr = wf.getframerate()
    ch = wf.getnchannels()
    pcm16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

audio = pcm16.astype(np.float32) / 32768.0
if ch > 1:
    audio = audio.reshape(-1, ch).mean(axis=1)

detector = Detector("OKプカ", threshold=0.5, sample_rate=sr)
for event in detector.feed(audio, final=True):
    print(f"検出: {event.phrase} ({event.probability:.0%}) {event.end_seconds:.2f}秒")
```

### マイクからリアルタイム検出する（`sounddevice` の例）

```python
import sounddevice as sd
from tiny_ja_wakeword import Detector

detector = Detector(["OKプカ", "ヘイ、シリ"], threshold=0.5, sample_rate=16000)

def callback(indata, frames, time_info, status):
    # indata は (frames, 1) の float32 配列（-1.0 〜 1.0）
    for event in detector.feed(indata[:, 0]):
        print(f"検出: {event.phrase} ({event.probability:.0%})")

with sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=640, callback=callback):
    input("待機中です。終了するには Enter を押してください...\n")
```

> **しきい値（`threshold`）の目安**：`0.30`（反応重視）・`0.50`（標準・既定）・`0.70`（誤反応を抑えたい場合）。

---

## v2 で実装した機能

![tiny-ja-wakeword v2 で実装した機能一覧](docs/v2-features.svg)

必要な機能だけ引数で有効にできます。使わない機能のモデルは読み込まれません。

### 1. 呼びかけ直後のコマンド認識（追加モデル不要）

呼びかけを検出した直後の数秒間だけ、登録した操作語を同じモデルで判定します。

```python
detector = Detector(
    "OKプカ",
    commands=["電気つけて", "電気消して", "止めて", "タイマー3分"],
    command_window=3.5,
)

for event in detector.feed(chunk):
    if event.kind == "wakeword":
        print("起動しました")
    elif event.kind == "command":
        print("コマンド実行:", event.phrase)
```

### 2. 続きの発話を話し終わりまで切り出す（追加モデル不要）

「OKプカ、明日の天気は？」と続けて話した音声を、無音になるまで自動で切り出して 16 kHz の音声配列として返します。後段の文字起こし（Whisper 等）へそのまま渡せます。

```python
detector = Detector("OKプカ", capture_utterance=True)

result = detector.feed_detailed(chunk)
for utt in result["utterances"]:
    print(f"続き発話を取得: {utt.duration_seconds:.2f}秒, サンプル数={len(utt.audio)}")
    # utt.audio（16 kHz float32 配列）を文字起こしへ渡す
```

### 3. 3 回録音での声・話者登録と、テレビ再生音の除外

3 回の短い録音から「その人の発音の癖」と「持ち主の声の特徴」を同時に登録できます。
話者照合とスピーカー再生音の判定は **呼びかけを検出した瞬間だけ 1 回動く** ため、普段の待ち受け負荷は増えません。

```python
detector = Detector(
    "OKプカ",
    reject_playback=True,          # テレビ・スマホ等のスピーカー再生音を弾く
    require_verified_speaker=True, # 登録した話者の声だけ許可する
)

# 3 回録音した音声配列（float32）から発音と話者をまとめて登録
detector.enroll_phrase("OKプカ", [clip1, clip2, clip3], also_enroll_speaker="オーナー")
detector.save_profile("owner.json")  # 次回は detector.load_profile("owner.json") で復元

for event in detector.feed(chunk):
    print(event.phrase, event.speaker, f"一致度={event.speaker_similarity:.0%}", f"生声={event.live_probability:.0%}")
```

---

## 精度評価（v1 → v2）

学習に使っていない話者・語句・部屋・雑音で構成した 90 分連続音声（30 語句・302 回・802 話者、2 分割交差検証の完全未知語句）での取りこぼし率です。

![v1 から v2 への取りこぼし率比較](docs/v1-vs-v2-comparison.svg)

<details>
<summary>詳細な数値比較表を開く（誤通知上限ごとの取りこぼし率・話者照合・再生音除外）</summary>

### ウェイクワード検出（取りこぼし率・低いほど高精度）

| モデル | 容量 / 応答 | 静かな室内<br>（≤0.25 / ≤0.5 / ≤1 回/時） | 日常雑音 10 dB<br>（≤0.25 / ≤0.5 / ≤1 回/時） | 騒がしい室内 5 dB<br>（≤0.25 / ≤0.5 / ≤1 回/時） |
|---|---:|---:|---:|---:|
| **v2 `crnn`（既定）** | **599 KB / 40 ms** | **6.6% / 5.3% / 5.0%** | **20.5% / 16.6% / 13.9%** | **26.5% / 25.5% / 23.2%** |
| **v2 `conv`（ONNX）** | **748 KB / 40 ms** | **8.0% / 5.3% / 4.0%** | **19.2% / 16.2% / 14.6%** | **29.5% / 27.2% / 23.8%** |
| **v2 純 C++17 `conv`（マイコン）** | **Flash 556 KB / SRAM 118 KB** | **7.0% / 4.0% / 3.3%** | **17.6% / 15.9% / 12.9%** | **30.5% / 26.2% / 20.9%** |
| 参考：v1 `crnn` | 629 KB / 160 ms | 8.9% / 7.6% / 5.0% | 30.1% / 26.5% / 20.9% | 35.4% / 35.1% / 32.8% |
| 参考：v1 `conv` | 623 KB / 160 ms | 11.9% / 8.9% / 6.6% | 36.1% / 31.1% / 24.5% | 47.4% / 44.4% / 39.1% |
| 参考：Zipformer＋BiGRU（大型比較） | 13.6 MB | 8.6% / 6.6% / 5.3% | 42.7% / 36.1% / 31.8% | 56.6% / 51.7% / 47.7% |

### 話者照合・スピーカー再生音除外（`ja-ww-guard-int8.onnx`・360.6 KB・検出時のみ 7.1 ms）

| 評価項目（未見の話者・未見の部屋と雑音） | 実測値 |
|---|---:|
| 未知話者 1 秒発話・3 回登録の誤り率（静かな室内・337 人） | **3.32%** |
| 未知話者 1 秒発話・3 回登録の誤り率（雑音＋反響環境・335 人） | **6.53%** |
| 生身の声 対 スピーカー再生音の正答率（2,400 本） | **97.46%** |
| 既定しきい値（`0.35`）での生声通過率 / 再生音除外率 | **95.75% / 99.67%** |

</details>

---

## 同梱モデルとマイコン対応

| モデル | ファイル | 容量 | 用途 |
|---|---|---:|---|
| **`crnn`**（既定） | `ja-ww-crnn-int8.onnx` | **599.0 KB** | PC・Raspberry Pi・スマートフォン向け（40 ms 応答・CPU 負荷 0.28%） |
| **`conv`** | `ja-ww-conv-int8.onnx` | **747.8 KB** | 畳み込みのみの構成。マイコン用純 C++17 実装と同等の挙動 |
| **`guard`**（選択） | `ja-ww-guard-int8.onnx` | **360.6 KB** | 話者照合・スピーカー再生音除外（検出時のみ起動・待機負荷 0%） |

ESP32-S3・STM32H7・Teensy 4 などの高速 32 ビットマイコン向けには、外部ライブラリ不要の **純 C++17 組み込み実装（Flash 556.4 KB・SRAM 117.8 KB）** と Arduino-ESP32 スケッチを同梱しています。
ビルド手順と配線方法は [cpp/README.md](cpp/README.md) をご覧ください。

---

## ライセンスと学習データ

コード・モデルともに **Apache License 2.0** で公開しています（商用利用可能）。

- 蒸留教師：[mitsu-h/icefall-ja-phoneme-kws-cv25](https://huggingface.co/mitsu-h/icefall-ja-phoneme-kws-cv25)（Apache License 2.0）
- 学習音声：Mozilla Common Voice 日本語 27.0（CC0、154.1 時間・2,880 話者）
- 環境音・室内反響：OpenSLR SLR28 RIRS_NOISES（Apache License 2.0 / パブリックドメイン）

詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) をご覧ください。
