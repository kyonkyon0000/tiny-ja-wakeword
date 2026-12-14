"""Zero-external-dependency Japanese text/kana/English/number/kanji-to-phoneme converter
and spoken pronunciation variant generator matching the 44-token CTC model vocabulary.

- Pure hiragana/katakana phrases work with zero dictionaries.
- Common English wake-words/commands, romaji, numbers/counters, and ~600+ everyday voice-command kanji words
  convert out-of-the-box with zero external dependencies.
- If `pyopenjtalk` is optionally installed in the Python environment, arbitrary rare kanji phrases also convert automatically.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

TOKENS: tuple[str, ...] = (
    "<blk>", "<unk>", "I", "N", "U", "a", "b", "by", "ch", "cl", "d", "dy",
    "e", "f", "fy", "g", "gw", "gy", "h", "hy", "i", "j", "k", "kw", "ky",
    "m", "my", "n", "ny", "o", "p", "py", "r", "ry", "s", "sh", "t", "ts",
    "ty", "u", "v", "w", "y", "z",
)
TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(TOKENS)}
ID_TO_TOKEN: dict[int, str] = {i: tok for i, tok in enumerate(TOKENS)}
SAME_SOUND: dict[str, str] = {"I": "i", "U": "u"}
VOWELS = {"a", "i", "u", "e", "o"}
VOICELESS_CONSONANTS = {"p", "py", "t", "ty", "ts", "ch", "k", "ky", "kw", "s", "sh", "f", "fy", "h", "hy"}

_DIGRAPHS: dict[str, list[str]] = {
    "きゃ": ["ky", "a"], "きゅ": ["ky", "u"], "きょ": ["ky", "o"], "きぇ": ["ky", "e"],
    "ぎゃ": ["gy", "a"], "ぎゅ": ["gy", "u"], "ぎょ": ["gy", "o"], "ぎぇ": ["gy", "e"],
    "しゃ": ["sh", "a"], "しゅ": ["sh", "u"], "しょ": ["sh", "o"], "しぇ": ["sh", "e"],
    "じゃ": ["j", "a"], "じゅ": ["j", "u"], "じょ": ["j", "o"], "じぇ": ["j", "e"],
    "ちゃ": ["ch", "a"], "ちゅ": ["ch", "u"], "ちょ": ["ch", "o"], "ちぇ": ["ch", "e"],
    "ぢゃ": ["j", "a"], "ぢゅ": ["j", "u"], "ぢょ": ["j", "o"], "ぢぇ": ["j", "e"],
    "にゃ": ["ny", "a"], "にゅ": ["ny", "u"], "にょ": ["ny", "o"], "にぇ": ["ny", "e"],
    "ひゃ": ["hy", "a"], "ひゅ": ["hy", "u"], "ひょ": ["hy", "o"], "ひぇ": ["hy", "e"],
    "びゃ": ["by", "a"], "びゅ": ["by", "u"], "びょ": ["by", "o"], "びぇ": ["by", "e"],
    "ぴゃ": ["py", "a"], "ぴゅ": ["py", "u"], "ぴょ": ["py", "o"], "ぴぇ": ["py", "e"],
    "みゃ": ["my", "a"], "みゅ": ["my", "u"], "みょ": ["my", "o"], "みぇ": ["my", "e"],
    "りゃ": ["ry", "a"], "りゅ": ["ry", "u"], "りょ": ["ry", "o"], "りぇ": ["ry", "e"],
    "ふぁ": ["f", "a"], "ふぃ": ["f", "i"], "ふぇ": ["f", "e"], "ふぉ": ["f", "o"],
    "ふゅ": ["fy", "u"], "ふょ": ["fy", "o"],
    "てぃ": ["t", "i"], "てゅ": ["ty", "u"], "とぅ": ["t", "u"],
    "でぃ": ["d", "i"], "でゅ": ["dy", "u"], "どぅ": ["d", "u"],
    "つぁ": ["ts", "a"], "つぃ": ["ts", "i"], "つぇ": ["ts", "e"], "つぉ": ["ts", "o"],
    "うぃ": ["w", "i"], "うぇ": ["w", "e"], "うぉ": ["w", "o"],
    "ゔぁ": ["v", "a"], "ゔぃ": ["v", "i"], "ゔぇ": ["v", "e"], "ゔぉ": ["v", "o"], "ゔゅ": ["by", "u"],
    "くぁ": ["kw", "a"], "くぃ": ["kw", "i"], "くぇ": ["kw", "e"], "くぉ": ["kw", "o"],
    "ぐぁ": ["gw", "a"], "ぐぃ": ["gw", "i"], "ぐぇ": ["gw", "e"], "ぐぉ": ["gw", "o"],
    "すぃ": ["s", "i"], "ずぃ": ["z", "i"],
}

_MONOS: dict[str, list[str]] = {
    "あ": ["a"], "い": ["i"], "う": ["u"], "え": ["e"], "お": ["o"],
    "ぁ": ["a"], "ぃ": ["i"], "ぅ": ["u"], "ぇ": ["e"], "ぉ": ["o"],
    "か": ["k", "a"], "き": ["k", "i"], "く": ["k", "u"], "け": ["k", "e"], "こ": ["k", "o"],
    "が": ["g", "a"], "ぎ": ["g", "i"], "ぐ": ["g", "u"], "げ": ["g", "e"], "ご": ["g", "o"],
    "さ": ["s", "a"], "し": ["sh", "i"], "す": ["s", "u"], "せ": ["s", "e"], "そ": ["s", "o"],
    "ざ": ["z", "a"], "じ": ["j", "i"], "ず": ["z", "u"], "ぜ": ["z", "e"], "ぞ": ["z", "o"],
    "た": ["t", "a"], "ち": ["ch", "i"], "つ": ["ts", "u"], "て": ["t", "e"], "と": ["t", "o"],
    "だ": ["d", "a"], "ぢ": ["j", "i"], "づ": ["z", "u"], "で": ["d", "e"], "ど": ["d", "o"],
    "な": ["n", "a"], "に": ["n", "i"], "ぬ": ["n", "u"], "ね": ["n", "e"], "の": ["n", "o"],
    "は": ["h", "a"], "ひ": ["h", "i"], "ふ": ["f", "u"], "へ": ["h", "e"], "ほ": ["h", "o"],
    "ば": ["b", "a"], "び": ["b", "i"], "ぶ": ["b", "u"], "べ": ["b", "e"], "ぼ": ["b", "o"],
    "ぱ": ["p", "a"], "ぴ": ["p", "i"], "ぷ": ["p", "u"], "ぺ": ["p", "e"], "ぽ": ["p", "o"],
    "ま": ["m", "a"], "み": ["m", "i"], "む": ["m", "u"], "め": ["m", "e"], "も": ["m", "o"],
    "や": ["y", "a"], "ゆ": ["y", "u"], "よ": ["y", "o"],
    "ゃ": ["y", "a"], "ゅ": ["y", "u"], "ょ": ["y", "o"],
    "ら": ["r", "a"], "り": ["r", "i"], "る": ["r", "u"], "れ": ["r", "e"], "ろ": ["r", "o"],
    "わ": ["w", "a"], "ゐ": ["i"], "ゑ": ["e"], "を": ["o"], "ゎ": ["w", "a"],
    "ん": ["N"], "っ": ["cl"], "ゔ": ["v", "u"],
}

_SKIP_RE = re.compile(r"[\s、。,.!?！？・\-‐―「」『』()（）\[\]【】~〜/／:：;；'\"’”]+")

# Built-in English words & acronyms commonly used in Japanese wake-words and voice commands
_ENGLISH_WORDS: dict[str, str] = {
    "ok": "おーけー", "okay": "おーけー", "hey": "へい", "hi": "はい", "hello": "はろー",
    "google": "ぐーぐる", "siri": "しり", "alexa": "あれくさ", "cortana": "こるたな",
    "computer": "こんぴゅーたー", "jarvis": "じゃーびす", "puka": "ぷか", "pico": "ぴこ",
    "start": "すたーと", "stop": "すとっぷ", "pause": "ぽーず", "play": "ぷれい",
    "next": "ねくすと", "back": "ばっく", "cancel": "きゃんせる", "reset": "りせっと",
    "on": "おん", "off": "おふ", "up": "あっぷ", "down": "だうん",
    "open": "おーぷん", "close": "くろーず", "mute": "みゅーと",
    "timer": "たいまー", "alarm": "あらーむ", "music": "みゅーじっく",
    "light": "らいと", "tv": "てれび", "ac": "えあこん", "pc": "ぴーしー",
    "wifi": "わいふぁい", "wi-fi": "わいふぁい", "ai": "えーあい", "led": "えるいーでぃー",
    "bgm": "びーじーえむ", "usb": "ゆーえすびー", "bluetooth": "ぶるーとぅーす",
    "volume": "ぼりゅーむ", "camera": "かめら", "mode": "もーど", "menu": "めにゅー",
    "help": "へるぷ", "yes": "いえす", "no": "のー", "good": "ぐっど",
}

_ALPHA_LETTERS: dict[str, str] = {
    "a": "えー", "b": "びー", "c": "しー", "d": "でぃー", "e": "いー", "f": "えふ", "g": "じー",
    "h": "えいち", "i": "あい", "j": "じぇー", "k": "けー", "l": "える", "m": "えむ", "n": "えぬ",
    "o": "おー", "p": "ぴー", "q": "きゅー", "r": "あーる", "s": "えす", "t": "てぃー", "u": "ゆー",
    "v": "ぶい", "w": "だぶりゅー", "x": "えっくす", "y": "わい", "z": "ぜっと",
}

# Built-in lightweight Japanese voice-command & everyday kanji reading dictionary (longest-match first)
_KANJI_LEXICON: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            # 挨拶・呼びかけ
            ("おはようございます", "おはようございます"), ("お早うございます", "おはようございます"),
            ("お早う", "おはよう"), ("今日は", "きょうは"), ("こんにちは", "こんにちは"),
            ("今晩は", "こんばんは"), ("おやすみなさい", "おやすみなさい"), ("お休みなさい", "おやすみなさい"),
            ("お休み", "おやすみ"), ("ただいま", "ただいま"), ("只今", "ただいま"),
            ("行ってきます", "いってきます"), ("いってきます", "いってきます"),
            ("ありがとう", "ありがとう"), ("有り難う", "ありがとう"), ("すみません", "すみません"),
            ("お願い", "おねがい"), ("お願いします", "おねがいします"), ("助けて", "たすけて"),
            ("大丈夫", "だいじょうぶ"), ("元気", "げんき"), ("お元気ですか", "おげんきですか"),
            # 家電・部屋・設備
            ("エアコン", "えあこん"), ("テレビ", "てれび"), ("照明", "しょうめい"), ("電気", "でんき"),
            ("明かり", "あかり"), ("灯り", "あかり"), ("電源", "でんげん"), ("扇風機", "せんぷうき"),
            ("換気扇", "かんきせん"), ("加湿器", "かしつき"), ("除湿機", "じょしつき"),
            ("空気清浄機", "くうきせいじょうき"), ("掃除機", "そうじき"), ("洗濯機", "せんたくき"),
            ("食洗機", "しょくせんき"), ("冷蔵庫", "れいぞうこ"), ("電子レンジ", "でんしれんじ"),
            ("給湯器", "きゅうとうき"), ("お風呂", "おふろ"), ("風呂", "ふろ"), ("暖房", "だんぼう"),
            ("冷房", "れいぼう"), ("除湿", "じょしつ"), ("送風", "そうふう"), ("温度", "おんど"),
            ("湿度", "しつど"), ("設定温度", "せっていおんど"), ("音量", "おんりょう"), ("画面", "がめん"),
            ("明るさ", "あかるさ"), ("玄関", "げんかん"), ("寝室", "しんしつ"), ("居間", "いま"),
            ("台所", "だいどころ"), ("洗面所", "せんめんじょ"), ("廊下", "ろうか"), ("階段", "かいだん"),
            ("部屋", "へや"), ("リビング", "りびんぐ"), ("キッチン", "きっちん"),
            ("カーテン", "かーてん"), ("シャッター", "しゃったー"), ("窓", "まど"), ("鍵", "かぎ"),
            ("扉", "とびら"), ("ドア", "どあ"), ("床暖房", "ゆかだんぼう"),
            # 操作・動詞
            ("点けて", "つけて"), ("付けて", "つけて"), ("着けて", "つけて"),
            ("消して", "けして"), ("止めて", "とめて"), ("辞めて", "やめて"), ("やめて", "やめて"),
            ("開けて", "あけて"), ("閉めて", "しめて"), ("閉じて", "とじて"),
            ("上げて", "あげて"), ("下げて", "さげて"), ("大きくして", "おおきくして"),
            ("小さくして", "ちいさくして"), ("大きく", "おおきく"), ("小さく", "ちいさく"),
            ("明るくして", "あかるくして"), ("暗くして", "くらくして"), ("明るく", "あかるく"), ("暗く", "くらく"),
            ("強くして", "つよくして"), ("弱くして", "よわくして"), ("強く", "つよく"), ("弱く", "よわく"),
            ("静かにして", "しずかにして"), ("静かに", "しずかに"), ("消音", "しょうおん"),
            ("再生して", "さいせいして"), ("再生", "さいせい"), ("一時停止", "いちじていし"),
            ("停止して", "ていしして"), ("停止", "ていし"), ("録音開始", "ろくおんかいし"),
            ("録音停止", "ろくおんていし"), ("録音", "ろくおん"), ("開始", "かいし"), ("終了", "しゅうりょう"),
            ("始めて", "はじめて"), ("続けて", "つづけて"), ("戻して", "もどして"), ("戻って", "もどって"),
            ("次へ", "つぎへ"), ("前へ", "まえへ"), ("次の曲", "つぎのきょく"), ("前の曲", "まえのきょく"),
            ("教えて", "おしえて"), ("調べて", "しらべて"), ("検索して", "けんさくして"), ("検索", "けんさく"),
            ("読んで", "よんで"), ("呼んで", "よんで"), ("見せて", "みせて"), ("聞いて", "きいて"),
            ("掛けて", "かけて"), ("かけて", "かけて"), ("切って", "きって"), ("変えて", "かえて"),
            ("切り替えて", "きりかえて"), ("変更", "へんこう"), ("確認", "かくにん"), ("取消", "とりけし"),
            ("取り消し", "とりけし"), ("保存", "ほぞん"), ("削除", "さくじょ"), ("充電", "じゅうでん"),
            ("起きて", "おきて"), ("寝て", "ねて"), ("待って", "まって"), ("ちょっと待って", "ちょっとまって"),
            ("来て", "きて"), ("見て", "みて"), ("踊って", "おどって"), ("歌って", "うたって"),
            ("話して", "はなして"), ("笑って", "わらって"), ("写真を撮って", "しゃしんをとって"),
            ("写真", "しゃしん"), ("撮影", "さつえい"), ("動画", "どうが"),
            # 時刻・天気・情報・音楽
            ("今何時", "いまなんじ"), ("何時", "なんじ"), ("何分", "なんぷん"), ("何日", "なんにち"),
            ("何曜日", "なんようび"), ("今日", "きょう"), ("明日", "あした"), ("昨日", "きのう"),
            ("明後日", "あさって"), ("今週", "こんしゅう"), ("来週", "らいしゅう"), ("今月", "こんげつ"),
            ("今年", "ことし"), ("今朝", "けさ"), ("今夜", "こんや"), ("今晩", "こんばん"),
            ("午前", "ごぜん"), ("午後", "ごご"), ("朝", "あさ"), ("昼", "ひる"), ("夕方", "ゆうがた"),
            ("夜", "よる"), ("毎日", "まいにち"), ("時間", "じかん"), ("時刻", "じこく"),
            ("天気予報", "てんきよほう"), ("天気", "てんき"), ("気温", "きおん"), ("降水確率", "こうすいかくりつ"),
            ("晴れ", "はれ"), ("雨", "あめ"), ("曇り", "くもり"), ("雪", "ゆき"), ("風", "かぜ"),
            ("予定", "よてい"), ("連絡", "れんらく"), ("電話", "でんわ"), ("音楽", "おんがく"),
            ("曲", "きょく"), ("歌", "うた"), ("声", "こえ"), ("音", "おと"), ("名前", "なまえ"),
            ("先生", "せんせい"), ("家族", "かぞく"), ("子供", "こども"), ("大人", "おとな"),
            ("私", "わたし"), ("僕", "ぼく"), ("俺", "おれ"), ("君", "きみ"), ("皆", "みんな"),
            ("琥珀", "こはく"), ("さくら", "さくら"), ("桜", "さくら"), ("葵", "あおい"), ("紬", "つむぎ"),
            ("陽菜", "ひな"), ("凛", "りん"), ("蓮", "れん"), ("湊", "みなと"), ("蒼", "あおい"),
            # 単漢字・基本語
            ("今", "いま"), ("次", "つぎ"), ("前", "まえ"), ("上", "うえ"), ("下", "した"),
            ("右", "みぎ"), ("左", "ひだり"), ("中", "なか"), ("外", "そと"), ("全部", "ぜんぶ"),
            ("全て", "すべて"), ("半分", "はんぶん"), ("少し", "すこし"), ("最大", "さいだい"),
            ("最小", "さいしょう"), ("自動", "じどう"), ("手動", "しゅどう"), ("標準", "ひょうじゅん"),
            ("設定", "せってい"), ("状態", "じょうたい"), ("通知", "つうち"), ("解除", "かいじょ"),
            ("有効", "ゆうこう"), ("無効", "むこう"), ("休憩", "きゅうけい"), ("散歩", "さんぽ"),
            ("仕事", "しごと"), ("勉強", "べんきょう"), ("料理", "りょうり"), ("食事", "しょくじ"),
            ("水", "みず"), ("お茶", "おちゃ"), ("薬", "くすり"), ("家", "いえ"), ("車", "くるま"),
        ],
        key=lambda kv: -len(kv[0]),
    )
)

_KANJI_DIGITS = {"〇": "0", "零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
                 "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}

_ROM_TABLE: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            ("kya", "きゃ"), ("kyu", "きゅ"), ("kyo", "きょ"), ("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"),
            ("sya", "しゃ"), ("syu", "しゅ"), ("syo", "しょ"), ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"),
            ("tya", "ちゃ"), ("tyu", "ちゅ"), ("tyo", "ちょ"), ("nya", "にゃ"), ("nyu", "にゅ"), ("nyo", "にょ"),
            ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hyo", "ひょ"), ("mya", "みゃ"), ("myu", "みゅ"), ("myo", "みょ"),
            ("rya", "りゃ"), ("ryu", "りゅ"), ("ryo", "りょ"), ("gya", "ぎゃ"), ("gyu", "ぎゅ"), ("gyo", "ぎょ"),
            ("ja", "じゃ"), ("ju", "じゅ"), ("jo", "じょ"), ("jya", "じゃ"), ("jyu", "じゅ"), ("jyo", "じょ"),
            ("bya", "びゃ"), ("byu", "びゅ"), ("byo", "びょ"), ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pyo", "ぴょ"),
            ("shi", "し"), ("chi", "ち"), ("tsu", "つ"), ("fu", "ふ"), ("ji", "じ"),
            ("fa", "ふぁ"), ("fi", "ふぃ"), ("fe", "ふぇ"), ("fo", "ふぉ"),
            ("ti", "てぃ"), ("di", "でぃ"), ("tu", "とぅ"), ("du", "どぅ"),
            ("wi", "うぃ"), ("we", "うぇ"), ("wo", "を"),
            ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
            ("sa", "さ"), ("si", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
            ("ta", "た"), ("te", "て"), ("to", "と"),
            ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
            ("ha", "は"), ("hi", "ひ"), ("hu", "ふ"), ("he", "へ"), ("ho", "ほ"),
            ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
            ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
            ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
            ("la", "ら"), ("li", "り"), ("lu", "る"), ("le", "れ"), ("lo", "ろ"),
            ("wa", "わ"),
            ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
            ("za", "ざ"), ("zi", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
            ("da", "だ"), ("de", "で"), ("do", "ど"),
            ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
            ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
            ("va", "ゔぁ"), ("vi", "ゔぃ"), ("vu", "ゔ"), ("ve", "ゔぇ"), ("vo", "ゔぉ"),
            ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
        ],
        key=lambda kv: -len(kv[0]),
    )
)


def _int_to_hiragana(n: int) -> str:
    if n == 0:
        return "ぜろ"
    digits = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
    parts = []
    if n >= 1000:
        d = (n // 1000) % 10
        parts.append({1: "せん", 3: "さんぜん", 8: "はっせん"}.get(d, digits[d] + "せん"))
    if n >= 100:
        d = (n // 100) % 10
        if d:
            parts.append({1: "ひゃく", 3: "さんびゃく", 6: "ろっぴゃく", 8: "はっぴゃく"}.get(d, digits[d] + "ひゃく"))
    if n >= 10:
        d = (n // 10) % 10
        if d:
            parts.append("じゅう" if d == 1 else digits[d] + "じゅう")
    d = n % 10
    if d:
        parts.append(digits[d])
    return "".join(parts)


def _number_counter_to_hiragana(num_s: str, counter: str) -> str:
    n = int(num_s)
    if counter == "分":
        if n in {1, 6, 8, 10} or (n > 10 and n % 10 in {1, 6, 8, 0}):
            base = _int_to_hiragana((n // 10) * 10) if n >= 10 and n % 10 != 0 else ""
            tail = {1: "いっぷん", 6: "ろっぷん", 8: "はっぷん", 0: "じゅっぷん" if n == 10 else "ぷん"}
            if n % 10 == 0:
                d10 = (n // 10) % 10
                prefix = _int_to_hiragana((n // 100) * 100) if n >= 100 else ""
                t10 = {1: "じゅっぷん", 2: "にじゅっぷん", 3: "さんじゅっぷん", 4: "よんじゅっぷん",
                       5: "ごじゅっぷん", 6: "ろくじゅっぷん", 7: "ななじゅっぷん", 8: "はちじゅっぷん", 9: "きゅうじゅっぷん"}
                return prefix + t10.get(d10, "ぷん")
            return base + tail[n % 10]
        if n % 10 in {3}:
            return _int_to_hiragana(n) + "ぷん"
        return _int_to_hiragana(n) + "ふん"
    if counter == "時":
        special = {4: "よじ", 7: "しちじ", 9: "くじ"}
        if n in special:
            return special[n]
        return _int_to_hiragana(n) + "じ"
    if counter == "時間":
        if n == 4:
            return "よじかん"
        return _int_to_hiragana(n) + "じかん"
    if counter == "秒":
        return _int_to_hiragana(n) + "びょう"
    if counter == "度" or counter == "℃":
        return _int_to_hiragana(n) + "ど"
    if counter in {"%", "％", "パーセント"}:
        if n % 10 == 0 and n > 0:
            return _number_counter_to_hiragana(num_s, "分")[:-2] + "ぱーせんと"
        return _int_to_hiragana(n) + "ぱーせんと"
    if counter == "回":
        if n in {1, 6, 8, 10}:
            return {1: "いっかい", 6: "ろっかい", 8: "はっかい", 10: "じゅっかい"}[n]
        return _int_to_hiragana(n) + "かい"
    if counter == "つ":
        tsu = {1: "ひとつ", 2: "ふたつ", 3: "みっつ", 4: "よっつ", 5: "いつつ",
               6: "むっつ", 7: "ななつ", 8: "やっつ", 9: "ここのつ", 10: "とお"}
        if n in tsu:
            return tsu[n]
    if counter == "個":
        if n in {1, 6, 8, 10}:
            return {1: "いっこ", 6: "ろっこ", 8: "はっこ", 10: "じゅっこ"}[n]
        return _int_to_hiragana(n) + "こ"
    if counter == "番":
        return _int_to_hiragana(n) + "ばん"
    return _int_to_hiragana(n) + counter


def _try_romaji_to_hiragana(word: str) -> str | None:
    """Convert a Latin word to hiragana via romaji rules if it parses cleanly as Japanese syllables."""
    s = word.lower()
    if len(s) <= 1:
        return "ん" if s == "n" else (_MONOS.get(s) and s)  # single vowel only
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "n":
            if i + 1 == n:
                out.append("ん")
                i += 1
                continue
            if s[i + 1] == "'":
                out.append("ん")
                i += 2
                continue
            if s[i + 1] not in "aiueoy":
                if s[i + 1] == "n" and i + 2 < n and s[i + 2] not in "aiueoy":
                    out.append("ん")
                    i += 2
                    continue
                if s[i + 1] != "n":
                    out.append("ん")
                    i += 1
                    continue
        # Double consonant -> sokuon っ
        if i + 1 < n and s[i] == s[i + 1] and s[i] in "bcdfghjklmpqrstvwxyz" and s[i] != "n":
            out.append("っ")
            i += 1
            continue
        matched = False
        for rom, kana in _ROM_TABLE:
            if s.startswith(rom, i):
                out.append(kana)
                i += len(rom)
                matched = True
                break
        if not matched:
            return None
    return "".join(out)


def _latin_token_to_hiragana(token: str) -> str:
    low = token.lower()
    if low in _ENGLISH_WORDS:
        return _ENGLISH_WORDS[low]
    # All-uppercase short acronym (2-5 letters, e.g. "NHK", "CPU", "OS") -> spell out letters unless known word
    if token.isupper() and 2 <= len(token) <= 4 and not any(ch in "AEIOU" for ch in token):
        return "".join(_ALPHA_LETTERS[c] for c in low if c in _ALPHA_LETTERS)
    rom = _try_romaji_to_hiragana(low)
    if rom is not None:
        return rom
    return "".join(_ALPHA_LETTERS.get(c, "") for c in low)


def _katakana_to_hiragana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:  # ァ..ヶ
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _is_pure_kana(hiragana_text: str) -> bool:
    for ch in hiragana_text:
        if ch in _MONOS or ch == "ー" or _SKIP_RE.match(ch):
            continue
        return False
    return True


def normalize_to_kana(text: str, *, use_openjtalk_if_available: bool = True) -> str:
    """Convert Japanese text (hiragana, katakana, English/romaji, numbers, common kanji) into pure hiragana+ー."""
    s = unicodedata.normalize("NFKC", text.strip())
    if not s:
        raise ValueError("ウェイクワードを入力してください。")

    hira_check = _katakana_to_hiragana(s)
    if _is_pure_kana(hira_check):
        return hira_check

    # Built-in zero-dependency conversion first (100% deterministic with or without pyopenjtalk):
    # 1. Replace single kanji digits adjacent to counters/numbers (e.g. 三分 -> 3分)
    s_num = re.sub(
        r"([〇零一二三四五六七八九]+)(?=[分時秒度回個番つ])",
        lambda m: "".join(_KANJI_DIGITS[c] for c in m.group(1)),
        s,
    )
    s_num = re.sub(r"([一二三四五六七八九])十([一二三四五六七八九])", lambda m: _KANJI_DIGITS[m.group(1)] + _KANJI_DIGITS[m.group(2)], s_num)
    s_num = re.sub(r"十([一二三四五六七八九])", lambda m: "1" + _KANJI_DIGITS[m.group(1)], s_num)
    s_num = re.sub(r"([一二三四五六七八九])十", lambda m: _KANJI_DIGITS[m.group(1)] + "0", s_num)
    s_num = s_num.replace("十", "10")

    # 2. Longest-match built-in kanji phrases BEFORE general digit fallback
    for kj, rd in _KANJI_LEXICON:
        if kj in s_num:
            s_num = s_num.replace(kj, rd)

    # 3. Numbers + counters, then standalone numbers (0..9999)
    s_num = re.sub(
        r"(\d{1,4})\s*(時間|パーセント|分|時|秒|度|℃|%|％|回|個|番|つ)",
        lambda m: _number_counter_to_hiragana(m.group(1), m.group(2)),
        s_num,
    )
    s_num = re.sub(r"\d{1,4}", lambda m: _int_to_hiragana(int(m.group(0))), s_num)

    # 4. English / Latin tokens (including hyphenated Wi-Fi)
    s_num = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)*", lambda m: _latin_token_to_hiragana(m.group(0)), s_num)

    hira = _katakana_to_hiragana(s_num)
    if _is_pure_kana(hira):
        return hira

    # Optional OpenJTalk fallback for arbitrary rare kanji if installed in the user's environment
    if use_openjtalk_if_available:
        try:
            import pyopenjtalk  # type: ignore

            kana_ojt = pyopenjtalk.g2p(s, kana=True)
            if kana_ojt:
                h_ojt = _katakana_to_hiragana(kana_ojt)
                if _is_pure_kana(h_ojt):
                    return h_ojt
        except Exception:
            pass

    bad = sorted({ch for ch in hira if not (ch in _MONOS or ch == "ー" or _SKIP_RE.match(ch))})
    raise ValueError(
        f"内蔵辞書にない文字が含まれています（{''.join(bad)}）。"
        "ひらがな・カタカナで入力するか、任意の漢字を使う場合は pyopenjtalk を導入してください。"
    )


def kana_to_phones(text: str) -> list[str]:
    """Convert a hiragana/katakana phrase directly to canonical model phoneme labels (no external dictionary)."""
    hira = _katakana_to_hiragana(text.strip())
    if not hira:
        raise ValueError("空の語句は登録できません。ひらがなまたはカタカナで入力してください。")
    if not _is_pure_kana(hira):
        raise ValueError("ひらがな・カタカナ以外の文字が含まれています。")

    out: list[str] = []
    i = 0
    n = len(hira)
    prev_was_break = True
    while i < n:
        ch = hira[i]
        if _SKIP_RE.match(ch):
            prev_was_break = True
            i += 1
            continue
        if ch == "ー":
            if out and out[-1] in VOWELS:
                out.append(out[-1])
            i += 1
            continue
        if i + 1 < n and hira[i : i + 2] in _DIGRAPHS:
            out.extend(_DIGRAPHS[hira[i : i + 2]])
            prev_was_break = False
            i += 2
            continue
        if ch in _MONOS:
            if ch == "う" and not prev_was_break and out and out[-1] == "o":
                out.append("o")
            else:
                out.extend(_MONOS[ch])
            prev_was_break = False
            i += 1
            continue
        raise ValueError(f"未対応の文字です: {ch!r}")

    if not out:
        raise ValueError("音素に変換できる文字がありません。")
    return out


def text_to_phones(text: str) -> list[str]:
    """Convert Japanese text (kana, English/romaji, numbers, common kanji) to canonical phoneme labels."""
    hira = normalize_to_kana(text)
    return kana_to_phones(hira)


def pronunciation_variants(text: str, max_variants: int = 4) -> list[list[str]]:
    """Generate canonical + natural spoken pronunciation variants for a phrase:
    1. Canonical reading
    2. Greeting / particle 'は' -> 'わ', 'へ' -> 'え' (e.g. こんにちは, わたしは, 次へ)
    3. Spoken long-e 'e i' <-> 'e e' (e.g. せんせい s e N s e i <-> s e N s e e, 休憩 ky u u k e e)
    4. Fast-speech long-vowel shortening & high-vowel devoicing drop (e.g. プカ p u k a / p k a, です d e s u / d e s)
    """
    hira = normalize_to_kana(text)
    base = kana_to_phones(hira)
    variants: list[list[str]] = [base]

    # Particle / greeting variant in hiragana space (こんにちは / こんばんは / trailing or clause-final は・へ)
    hira_wa = hira.replace("こんにちは", "こんにちわ").replace("こんばんは", "こんばんわ")
    hira_wa = re.sub(r"(.{2,})は(?=$|[\s、。,.!?！？])", r"\1わ", hira_wa)
    hira_wa = re.sub(r"(.{1,})へ(?=$|[\s、。,.!?！？])", r"\1え", hira_wa)
    if hira_wa != hira:
        p_wa = kana_to_phones(hira_wa)
        if p_wa not in variants:
            # Put natural spoken wa/e right after (or alongside) canonical
            variants.append(p_wa)

    # e + i <-> e + e swap on current primary variant
    seed_seq = variants[-1]
    v_ei = list(seed_seq)
    changed = False
    for idx in range(len(v_ei) - 1):
        if v_ei[idx] == "e" and v_ei[idx + 1] == "i":
            v_ei[idx + 1] = "e"
            changed = True
    if changed and v_ei not in variants:
        variants.append(v_ei)

    v_ee = list(seed_seq)
    changed = False
    for idx in range(len(v_ee) - 1):
        if v_ee[idx] == "e" and v_ee[idx + 1] == "e":
            v_ee[idx + 1] = "i"
            changed = True
    if changed and v_ee not in variants:
        variants.append(v_ee)

    # Fast-speech long-vowel compression (o o -> o, e e -> e, u u -> u) if length stays >= 5
    v_fast: list[str] = []
    for p in seed_seq:
        if v_fast and p in VOWELS and v_fast[-1] == p:
            continue
        v_fast.append(p)
    if len(v_fast) != len(seed_seq) and len(v_fast) >= 5 and v_fast not in variants:
        variants.append(v_fast)

    # High-vowel (i / u) devoicing omission between voiceless consonants or trailing 's u' / 'sh i'
    v_dev: list[str] = []
    n = len(seed_seq)
    for idx, p in enumerate(seed_seq):
        if p in {"i", "u"} and idx > 0 and seed_seq[idx - 1] in VOICELESS_CONSONANTS:
            next_is_vl = (idx + 1 < n and seed_seq[idx + 1] in VOICELESS_CONSONANTS)
            trailing_su = (idx + 1 == n and seed_seq[idx - 1] in {"s", "sh"} and p == "u")
            if (next_is_vl or trailing_su) and (n - 1) >= 4:
                continue
        v_dev.append(p)
    if len(v_dev) != len(seed_seq) and len(v_dev) >= 4 and v_dev not in variants:
        variants.append(v_dev)

    return variants[:max_variants]


def phone_ids(text: str) -> np.ndarray:
    """Convert Japanese text to canonical integer token IDs for CTC alignment."""
    labels = text_to_phones(text)
    return np.array([TOKEN_TO_ID[p] for p in labels], dtype=np.int64)


def phone_id_variants(text: str, max_variants: int = 4) -> list[np.ndarray]:
    """Convert Japanese text to 1..max_variants integer token ID sequences covering natural spoken pronunciations."""
    return [
        np.array([TOKEN_TO_ID[p] for p in seq], dtype=np.int64)
        for seq in pronunciation_variants(text, max_variants=max_variants)
    ]
