# tiny-ja-wakeword v2 純 C++17 組み込み推論エンジン

Python・ONNX Runtime・TFLite Micro・外部辞書を一切使わず、**標準 C++17 ヘッダ 5 本だけ** で特徴強調つき `conv-se-v2` モデル（8 ビット量子化）と 12 特徴小型 MLP 採点器・複数読み展開をストリーミング実行するための組み込み実装です。

## ファイル構成

| ファイル | 役割 | メモリ規模 |
|---|---|---|
| `fbank.hpp` | 16 kHz 音声 → 80 次元 Kaldi 互換周波数特徴（25 ms 窓・10 ms 送り・512 点 FFT） | 約 10 KB |
| `conv_model.hpp` | 40 ms 刻みストリーミング 8 ビット畳み込み＋5 タップ因果的特徴強調（ヒープ確保ゼロ） | 約 65 KB |
| `weights_conv_int8.h` | `conv-se-v2` の 8 ビット重み＋12 特徴小型 MLP 校正係数（Flash `.rodata` 配置） | **Flash 556.4 KB** |
| `kana.hpp` | 外部辞書なしの UTF-8 かな・`OK`/`Hey` → 44 音素 ID 変換＆複数発音パターン展開 | 数 KB |
| `aligner.hpp` | 自由開始 CTC ビタビ＋前向き整列＋競合音素マージン 12 特徴 MLP 判定＋重複抑止 | 約 42 KB |
| `bench_cli.cpp` | PC / Linux ボード向けの単体 WAV テスト用 CLI | — |
| `examples/arduino_esp32/arduino_esp32.ino` | Arduino-ESP32（v3 系）向け汎用マイク検出スケッチ（PDM / 標準 I2S 両対応） | — |

総作業メモリ（`KaldiFbank80 + StreamingConvInt8Model + WakeWordAligner`）は **`120,652 B`（約 117.8 KB）** です（ESP32-S3 内蔵 512 KB SRAM 内に PSRAM なしで収まります）。

## v1 → v2 純 C++17 精度比較（90 分連続音声・誤通知 0.5 回/時以下）

| 環境 | v1 純 C++17 | **v2 純 C++17（Flash 556 KB / SRAM 118 KB）** |
|---|---:|---:|
| 静かな室内 `cv` | 12.3% | **4.0%**（取りこぼし約 1/3） |
| 日常雑音 `10 dB` | 35.1% | **15.9%**（取りこぼし半分以下） |
| 騒がしい室内 `5 dB` | 47.0% | **26.2%**（-20.8 ポイント改善） |

## ビルドと ESP32-S3 での高速化

```bash
# Linux / macOS / Raspberry Pi
g++ -std=c++17 -O3 -I cpp cpp/bench_cli.cpp -o bench_cli
./bench_cli sample_16k_mono.wav "OKプカ" 0.50

# Windows (MinGW / zig c++)
g++ -std=c++17 -O3 -I cpp cpp/bench_cli.cpp -lshell32 -o bench_cli.exe
```

ESP32-S3 実機でさらに高速化したい場合は、コンパイルフラグに **`-DTINY_JA_WW_ESP32S3_PIE=1`** を付けると、`dot_i8()`（内積長は常に 16 の倍数の `208` または `320`）が Xtensa LX7 の 128 ビット PIE 8 ビット積和命令（`EE.VMULAS.S8.ACCX`・40 ビット累算）で実行されます。
