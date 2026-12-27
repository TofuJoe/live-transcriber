#!/usr/bin/env python3
"""Resident dictation daemon with phrase-level streaming.

Keeps a Whisper model warm in RAM and toggles recording on demand, so the
hotkey path never pays model-load cost. Listens on a unix socket for "toggle".

Audio streams continuously from parecord. A rolling Silero VAD pass finds
pauses; each phrase bounded by silence is transcribed and typed while you keep
talking. Committing only at pause boundaries means emitted text is never
revised -- important because we inject keystrokes into apps we don't own, where
"correcting" would mean backspacing over text we can't see.

Three threads, decoupled by queues so a slow or failing stage can never cost
audio: a reader appends capture to a byte buffer, a detector scans it for phrase
boundaries and hands each finished phrase off, and a single transcriber drains
that queue. Only the transcriber types, so phrases land in the order spoken.

With DICTATE_BACKEND=openvino the GPU model runs in a child process, so a GPU
eviction kills only that worker; the daemon drops to CPU and brings the GPU
back once memory allows. See Transcriber.

  DICTATE_MODE=phrase  (default) type each phrase as you finish it
  DICTATE_MODE=single            type everything at once when you stop
"""

import functools
import multiprocessing
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import wave

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

MODEL = os.environ.get("DICTATE_MODEL", "small.en")
MODE = os.environ.get("DICTATE_MODE", "phrase")
BACKEND = os.environ.get("DICTATE_BACKEND", "faster-whisper")
OV_MODEL_DIR = os.environ.get(
    "DICTATE_OV_MODEL",
    os.path.expanduser("~/.local/share/voice-dictation/ov-model"),
)
OV_DEVICE = os.environ.get("DICTATE_OV_DEVICE", "GPU")
# Preloaded into the GPU worker so Intel's driver can free GPU memory; without it
# every phrase leaks ~97 MB. See src/xe-unbind-fix.c for the bug and its expiry.
XE_FIX = os.path.expanduser("~/.local/share/voice-dictation/xe-unbind-fix.so")
# Opt-in: save each session's raw audio and a log of every cut, drop and typed
# phrase here, so a misheard dictation can be replayed offline.
DEBUG_DIR = os.environ.get("DICTATE_DEBUG_DIR")
SOCKET_PATH = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "dictate.sock")
YDOTOOL_SOCKET = "/run/ydotoold/socket"

SR = 16000
# Silero is level-sensitive, and on a quiet laptop mic (dictation-sample.wav
# peaks around -43 dBFS RMS even at 400% source volume) a 0.5 threshold calls
# soft words silence: phrases ended mid-word and the "silent" remainder was
# discarded, so whole clauses went missing. Boosting what the VAD sees (never
# what Whisper sees) and easing the threshold cut the audio lost on that sample
# from 7.3s to 0.7s. Both are per-mic; override if a loud mic never ends phrases.
VAD_GAIN = float(os.environ.get("DICTATE_VAD_GAIN", "8"))
VAD_THRESHOLD = float(os.environ.get("DICTATE_VAD_THRESHOLD", "0.35"))
# A chunk the VAD calls silent may still hold a soft word, so rather than drop
# it outright, its last CARRY_S rides along at the front of the next phrase.
CARRY_S = 1.5
# Least total speech a chunk needs to be transcribed. The VAD reports 30ms
# slivers at the edge of a carried-over word; Whisper turns those into a
# phantom "you". Real words, even "yes", run well past 100ms.
MIN_SPEECH_MS = 100
# Clipping watch. Another app (Zoom, Teams) can crank the mic gain, and an
# overdriven mic doesn't fail loudly -- the VAD hears clipped speech as noise,
# phrases split mid-sentence and words go missing. So warn instead: if more
# than CLIP_WARN_FRACTION of the samples in any one second sit at full scale.
CLIP_LEVEL = 32000  # of 32767
CLIP_WARN_FRACTION = 0.01
# Decoder context. Every phrase is cut at a pause and decoded alone, so without
# help Whisper has never seen the sentence it is finishing, nor the names and
# jargon already spelled out earlier. Handing it the text typed so far this
# session, as Whisper's prompt ("previous transcript"), restores both. It is
# decoder input only: what audio is cut, carried or dropped is unchanged.
#
# Off by default. Replayed through both backends (1 real recording, 9 TTS),
# it fixed casing at phrase joins and kept a spelling consistent once learned,
# for +110-170ms a phrase on CPU and no measurable cost on the iGPU. But word
# errors were a wash (CPU 45 -> 46, GPU 40 -> 43 of 179), and the new errors
# are the fluent kind: a name misheard early was written over a correctly
# heard one later ("Rajesh" -> "Rana Shihaya"). See docs/findings.md.
CONTEXT = os.environ.get("DICTATE_CONTEXT", "0") == "1"
# Prompt tail. Whisper caps the prompt at 223 tokens; English runs ~4-5 chars
# a token, so 200 chars (~45 tokens) is far inside it and still a sentence or
# two -- enough for spellings and flow, short enough that a longer prompt can't
# start steering content.
CONTEXT_CHARS = 200
# Glossary. Whisper spells a name or a piece of jargon right far more often when
# its prompt already contains it. Two sources, both off unless asked for: words
# read from the active window as each phrase starts (DICTATE_SCREEN=1), and a file
# of your own, one term per line. Unlike CONTEXT these are spelled correctly to
# begin with, so they can't spread a mishearing; the risk is a term typed that was
# never said. Screen words stay in memory: never logged, never saved.
SCREEN = os.environ.get("DICTATE_SCREEN", "0") == "1"
SCREEN_HELPER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "screen-words.py")
VOCAB_FILE = os.environ.get(
    "DICTATE_VOCAB", os.path.expanduser("~/.config/voice-dictation/vocabulary.txt"))
# Jargon runs ~2.3-2.6 chars a token, so this stays inside Whisper's 223 tokens, with
# CONTEXT_CHARS too when that is on. Past the limit, names start going missing again.
GLOSSARY_CHARS = 350 if CONTEXT else 480
# A prompted decode that shares this many consecutive words with its prompt is
# taken to be echoing it rather than transcribing. Dictation rarely repeats a
# 5-word run verbatim, and a false alarm only costs one unprompted re-decode.
ECHO_WORDS = 5
# Join fixes. Whisper decodes each phrase as if it were a whole utterance, so
# where a pause cut a sentence the seams show: "...stays near zero." followed
# by "because the GPU..." (replayed, CPU backend), or a full stop after "the".
# Text already typed is never revised, so a seam is mended going forward: the
# next phrase is recapitalised, and a full stop that can't end a sentence is
# withheld until we know what follows it. See join_phrase.
#
# Words no sentence ends on. Kept short on purpose: "to", "of", "with" and
# "in" do end spoken sentences ("I'd love to."), and a wrongly withheld stop
# costs a missing full stop -- worse than the seam it was meant to fix.
NO_END_WORDS = frozenset(
    "a an the my your our their and but or nor because if than into onto very"
    .split()
)
# Function words that, repeated across a seam ("...to the" + "the store"), are
# the decoder hearing the cut word twice. Not "that" or "had" -- "had had" and
# "that that" are real English -- nor "is" ("what it is is").
STUTTER_WORDS = frozenset("a an the and i to of in on for with my".split())
# A full stop that ends one of these is not the end of a sentence.
ABBREVIATIONS = frozenset("mr. mrs. ms. dr. st. vs. etc. e.g. i.e.".split())
# Tells a common word ("Store" -> "store") from a name ("Rajesh" stays) when a
# withheld full stop is dropped. From the `words` package; grep'd per lookup
# (~5ms, and only at a mended seam) instead of held as a ~40MB set in RAM.
WORDS_FILE = "/usr/share/dict/words"
SILENCE_MS = 500  # pause that ends a phrase
TAIL_MS = SILENCE_MS + 300  # window scanned to detect end-of-phrase
MAX_SEG_S = 25  # force a cut before Whisper's 30s window
SOFT_SEG_S = 20  # from here on, take any decent pause rather than wait for one
# Shortest pause worth cutting at once past SOFT_SEG_S. Measured intra-phrase
# gaps (the `pause-gaps` log) cluster at 32-128ms for stop consonants and
# word joins, then thin out above ~200ms, so this sits above the articulation
# noise and below anything a speaker would hear as a pause.
OPPORTUNISTIC_GAP_MS = 200
READ_BYTES = 3200  # 100ms of s16le mono @16k
# How often we check whether the phrase has ended. This is detection lag only:
# TAIL_MS decides *what* a boundary is, POLL_S decides how fast we notice one,
# so the two tune independently. At 0.4s the endpoint fired 800-1200ms after
# speech stopped (TAIL_MS + up to a full tick); 0.1s tightens that to 800-900ms
# and matches the rate audio actually arrives, so polling faster gains nothing.
# Cost is one VAD pass over TAIL_MS of audio per tick -- ~1.5ms, ~1.5% of a core.
POLL_S = 0.1

# GPU recovery. A GPU failure is almost always the xe driver banning our VM
# under memory pressure (see Transcriber), so retries are gated on headroom and
# back off: 30s, 60s, 2m, ... capped at 15m, reset after 10m of healthy GPU.
GPU_RETRY_MIN_S = 30
GPU_RETRY_MAX_S = 15 * 60
GPU_STABLE_S = 10 * 60
GPU_CHECK_S = 5
GPU_LOAD_TIMEOUT_S = 120  # first compile of the GPU kernels can be slow
GPU_MIN_AVAILABLE_MB = 2048
GPU_MAX_PSI_SOME = 5.0  # % of time some task stalled on memory, over 10s

RECORD_CMD = [
    "parecord",
    "--format=s16le",
    "--rate=16000",
    "--channels=1",
    "--raw",
    "--latency-msec=100",  # without this parecord buffers and we get nothing
]

state_lock = threading.Lock()
session = None  # active Session while recording, else None


def notify(title, body="", urgency="normal", replace_id=None, transient=False,
           expire_ms=None):
    """Post a notification, returning its id so we can dismiss it later."""
    cmd = ["notify-send", "--app-name=Dictation", "-p", f"--urgency={urgency}"]
    if replace_id:
        cmd += ["-r", str(replace_id)]
    if transient:  # don't leave a copy behind in the notification tray
        cmd += ["-e"]
    if expire_ms is not None:
        cmd += ["-t", str(expire_ms)]
    cmd += [title, body]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    out = out.strip()
    return int(out) if out.isdigit() else None


def close_notification(nid):
    """Dismiss a notification outright. Critical-urgency banners never expire
    on their own, so the listening indicator must be closed explicitly."""
    if not nid:
        return
    subprocess.run(
        [
            "gdbus", "call", "--session",
            "--dest", "org.freedesktop.Notifications",
            "--object-path", "/org/freedesktop/Notifications",
            "--method", "org.freedesktop.Notifications.CloseNotification",
            str(nid),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


@functools.lru_cache(maxsize=1)
def hotkey_label():
    """Read the actual bound shortcut so notifications can't go stale."""
    path = (
        "/org/gnome/settings-daemon/plugins/media-keys/"
        "custom-keybindings/dictation/"
    )
    try:
        out = subprocess.run(
            [
                "gsettings",
                "get",
                f"org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:{path}",
                "binding",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip().strip("'")
    except Exception:
        return "the hotkey"
    if not out:
        return "the hotkey"
    # '<Super>a' -> 'Super+A'
    parts = re.findall(r"<([^>]+)>", out)
    key = re.sub(r"<[^>]+>", "", out)
    return "+".join(parts + [key.upper()]) if key else "+".join(parts)


def type_text(text, clip=None):
    """Inject text into whatever window has focus, and mirror to clipboard:
    `text` itself, or `clip` when the clipboard should hold something else."""
    env = dict(os.environ, YDOTOOL_SOCKET=YDOTOOL_SOCKET)
    # Feed via stdin rather than argv: escaping is off for stdin, so apostrophes
    # and quotes in transcribed text are typed literally instead of interpreted.
    # key-hold defaults to 20ms, which with key-delay meant ~28ms/char -- a
    # 124-char phrase took 3.5s to type. 1/1 measured lossless at 2.2ms/char.
    subprocess.run(
        ["ydotool", "type", "--key-hold", "1", "--key-delay", "1", "--file", "-"],
        input=text.encode(),
        env=env,
        check=False,
    )
    subprocess.run(["wl-copy", "--", text if clip is None else clip],
                   check=False)


def speech_timestamps(audio, min_silence_ms=0):
    """Silero speech spans, on gain-boosted audio. See VAD_GAIN.

    The boost is capped so the window's peak never clips: a fixed 8x drove an
    already-hot mic (+20dB dmic, 400% source) into the rails, where hiss and
    speech look alike and no pause is ever found. Quiet windows still get the
    full VAD_GAIN; loud ones get ~1x.
    """
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    gain = min(VAD_GAIN, max(1.0, 0.9 / peak)) if peak > 0 else 1.0
    return get_speech_timestamps(
        audio * gain,
        VadOptions(
            threshold=VAD_THRESHOLD,
            min_speech_duration_ms=0,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=0,
        ),
    )


def has_speech(audio, min_silence_ms=0):
    """Does this audio contain any speech at all?"""
    return bool(speech_timestamps(audio, min_silence_ms))


def speech_ms(audio):
    """Total milliseconds of speech the VAD finds in this audio."""
    return sum(t["end"] - t["start"] for t in speech_timestamps(audio)) / SR * 1000


def prompt_tail(text):
    """The last ~CONTEXT_CHARS of `text`, starting on a word boundary, or None.

    A prompt that opens mid-word hands Whisper a token fragment it never saw
    in training, so drop the partial word rather than keep it.
    """
    text = text.strip()
    if len(text) > CONTEXT_CHARS:
        tail = text[-CONTEXT_CHARS:]
        space = tail.find(" ")
        text = tail[space + 1:] if space >= 0 else tail
    return text or None


def load_vocab():
    """Terms from VOCAB_FILE, one per line; # starts a comment."""
    try:
        with open(VOCAB_FILE) as f:
            lines = (line.split("#", 1)[0].strip() for line in f)
            return [line for line in lines if line]
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as exc:
        print(f"cannot read {VOCAB_FILE}: {exc}", file=sys.stderr, flush=True)
        return []


def glossary(screen, vocab):
    """Prompt sentence listing the terms, or None. The user's own terms come last,
    where they weigh most, and are the last to be cut when it runs too long."""
    own = {v.lower() for v in vocab}
    terms = [w for w in screen if w.lower() not in own] + vocab
    while terms and sum(len(t) + 2 for t in terms) > GLOSSARY_CHARS:
        terms.pop(0)
    return f"Glossary: {', '.join(terms)}." if terms else None


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def echoes_prompt(text, prompt):
    """Does `text` reproduce a run of ECHO_WORDS consecutive prompt words?

    The prompt's known failure mode: on short or unclear audio the decoder
    continues the "previous transcript" instead of listening, retyping text
    that is already on screen.

    Also caught: a phrase that opens by re-hearing the prompt's last words,
    the final one allowed as a prefix. A word split by the cut leaves its tail
    at the head of the next phrase, and with the prompt in view the decoder
    rebuilds the whole word there -- on dictation-sample.wav "...Same back."
    was followed by "Same background noise.", typing "same back" twice.
    """
    p, t = _words(prompt), _words(text)
    for k in (3, 2):
        if (len(p) >= k and len(t) >= k and t[:k - 1] == p[-k:-1]
                and t[k - 1].startswith(p[-1])):
            return True
    n = ECHO_WORDS
    seen = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    return any(tuple(t[i:i + n]) in seen for i in range(len(t) - n + 1))


def repeats_clause(text):
    """Is some run of 3+ words immediately repeated -- a repetition loop?

    Three words because legitimate doubling ("very very", "no, no") is one or
    two; a loop repeats whole clauses.
    """
    w = _words(text)
    for n in range(3, len(w) // 2 + 1):
        for i in range(len(w) - 2 * n + 1):
            if w[i:i + n] == w[i + n:i + 2 * n]:
                return True
    return False


def is_common_word(word):
    """Is `word` in the system dictionary in lower case? A missing dictionary
    answers no, which leaves the word's capital alone: the safe side."""
    try:
        return subprocess.run(
            ["grep", "-qxF", "--", word, WORDS_FILE], timeout=2
        ).returncode == 0
    except Exception:
        return False


_FIRST_WORD = re.compile(r"(\W*)([A-Za-z][A-Za-z']*)(.*)", re.S)


def join_phrase(prev, held, text):
    """Fit a newly transcribed phrase onto the text already typed.

    `prev` is everything typed this session, `held` the trailing full stop
    withheld from it (or ""). Returns the phrase to type and the full stop to
    withhold from *it*. Three mends, all forward-only:
      - a repeated function word across the seam is dropped ("the" + "the");
      - after a withheld stop the phrase is mid-sentence, so the stop is
        discarded and a capital that is only Whisper's sentence-start guess
        goes ("the" + "Store later." -> "the store later.");
      - after a real .?! a lower-case start is capitalised.
    """
    prev_words = _words(prev)
    m = _FIRST_WORD.match(text)
    if m and prev_words:
        lead, first, rest = m.groups()
        tail = rest.lstrip(" ,")
        if (first.lower() == prev_words[-1] and first.lower() in STUTTER_WORDS
                and re.search(r"[A-Za-z0-9]", tail)):
            text = lead + tail
            m = _FIRST_WORD.match(text)
    if m and prev_words:
        lead, first, rest = m.groups()
        last = prev.split()[-1].lower()
        if held:
            # "I", "I'm", "I'll" keep their capital; so do names, acronyms and
            # anything the dictionary only knows capitalised.
            if (first[0].isupper() and first[1:] == first[1:].lower()
                    and first.split("'")[0] != "I"
                    and is_common_word(first.lower())):
                text = lead + first.lower() + rest
        elif (re.search(r"[.?!]$", prev.rstrip())
              and not prev.rstrip().endswith("..")
              and last not in ABBREVIATIONS and first[0].islower()):
            text = lead + first[0].upper() + first[1:] + rest
    held = ""
    stop = re.search(r"\.+$", text)
    words = _words(text)
    if stop and words and words[-1] in NO_END_WORDS:
        held, text = stop.group(), text[:stop.start()]
    return text, held


def source_volume():
    """The default mic's volume as pactl reports it, e.g. '400%', or None."""
    try:
        out = subprocess.run(
            ["pactl", "get-source-volume", "@DEFAULT_SOURCE@"],
            capture_output=True, text=True, timeout=2,
        ).stdout
    except Exception:
        return None
    m = re.search(r"(\d+)%", out)
    return m.group(0) if m else None


def warn_clipping(fraction):
    """Tell the user the mic is overdriven. Runs on its own thread.

    Warn only; never fix it ourselves. The source volume is shared, so
    lowering it would also change it under any call (Zoom, Teams) using the
    mic right now. The user decides when to change it.
    """
    vol = source_volume()
    print(f"mic clipping: {fraction:.1%} of samples at full scale"
          f" (source volume {vol or 'unknown'})", file=sys.stderr, flush=True)
    notify(
        "🎙️ Microphone is clipping",
        f"Input volume{' ' + vol if vol else ''} is too high, so dictation "
        "will mishear and drop words. Lower it in Settings › Sound, or run: "
        "pactl set-source-volume @DEFAULT_SOURCE@ 100%",
        urgency="normal",
    )


def log_pause_gaps(audio):
    """Log intra-phrase silence gaps so TAIL_MS can be chosen from measured
    speech instead of guessed.

    Every gap logged here *survived* the current endpoint -- it is a pause we
    did not cut on. A shorter TAIL_MS of T would have split the phrase at any
    gap >= T, so this distribution is precisely the cost curve for lowering the
    threshold: pick T above the bulk of it and you keep clauses intact.

    Runs off the hot path (caller threads it) so it never adds to the latency
    it exists to reduce.
    """
    try:
        ts = speech_timestamps(audio)
        if len(ts) < 2:
            return
        gaps = [
            round((b["start"] - a["end"]) / SR * 1000)
            for a, b in zip(ts, ts[1:])
        ]
        gaps = [g for g in gaps if g > 0]
        if gaps:
            print(f"pause-gaps ms tail={TAIL_MS} {gaps}", flush=True)
    except Exception as exc:  # diagnostics must never break dictation
        print(f"pause-gap logging failed: {exc}", flush=True)


def quietest_cut(window, search_s=5):
    """Index of the middle of the widest silence in the last `search_s` of
    `window`, or None if it is wall-to-wall speech."""
    start = max(0, window.size - int(search_s * SR))
    ts = speech_timestamps(window[start:])
    if len(ts) < 2:
        return None
    a, b = max(zip(ts, ts[1:]), key=lambda p: p[1]["start"] - p[0]["end"])
    gap = b["start"] - a["end"]
    return start + a["end"] + gap // 2 if gap > 0 else None


def opportunistic_cut(audio):
    """Earliest usable pause after SOFT_SEG_S, or None if speech is unbroken.

    Between SOFT_SEG_S and MAX_SEG_S a cut is already inevitable -- the 30s
    encoder window is closing in and no TAIL_MS pause has arrived to end the
    phrase normally. So relax what counts as a boundary: accept a pause far too
    short to end a phrase but long enough to fall between words. That trades a
    slightly early cut for not slicing through the middle of one.

    Earliest qualifying gap, not the widest. The buffer is still filling, so a
    wider gap may never arrive, and holding out for one spends the very margin
    this exists to use.

    Scans SOFT_SEG_S..now, so cost grows with how long the speaker has gone
    without pausing: 1.3ms at 21s, 6.4ms at the 25s cap, i.e. at most 6.4% of a
    core at POLL_S -- and only during a monologue that has run 20s unbroken. The
    scan resets as soon as a gap is found, because we cut there.
    """
    start = int(SOFT_SEG_S * SR)
    if audio.size <= start:
        return None
    ts = speech_timestamps(audio[start:])
    min_gap = int(OPPORTUNISTIC_GAP_MS / 1000 * SR)
    for a, b in zip(ts, ts[1:]):
        gap = b["start"] - a["end"]
        if gap >= min_gap:
            return start + a["end"] + gap // 2
    return None


def split_for_transcription(audio):
    """Break an oversized buffer into <= MAX_SEG_S pieces.

    Only the stop-path flush can hand us more than MAX_SEG_S. _work_loop caps
    live phrases, but MODE=single accumulates the entire session by design, and
    a detector thread that died leaves the buffer growing with nothing draining
    it -- which is how one GPU failure turned into a 72s chunk on 2026-08-02.

    Cutting on the quietest point near each boundary rather than at a hard index
    keeps words intact across the seam; a hard cut is the fallback when the
    speech really is continuous.
    """
    max_n = int(MAX_SEG_S * SR)
    out = []
    while audio.size > max_n:
        cut = quietest_cut(audio[:max_n]) or max_n
        out.append(audio[:cut])
        audio = audio[cut:]
    if audio.size:
        out.append(audio)
    return out


def find_commit_point(audio, speech_seen):
    """Decide whether to cut. Returns (cut_index_or_None, speech_seen).

    Scans only the last TAIL_MS of the buffer, not all of it. Scanning the whole
    buffer every poll is O(n) per poll and therefore O(n^2) over a phrase -- at a
    25s buffer that was 47ms of VAD every 400ms, ~12% of a core, growing the
    longer you talk. The tail is all we actually need: if it has gone quiet, the
    phrase is over.

    `speech_seen` carries the one bit of history the tail can't tell us -- did
    any speech occur since the last cut. Without it, the silence left in the
    buffer after a commit re-triggers immediately, emitting empty chunks.

    The cut lands where a full scan would. At the first poll with a silent tail,
    len(audio) ~= speech_end + TAIL_MS, so len(audio) - tail ~= speech_end.

    Past SOFT_SEG_S the tail-only rule stops being enough. A speaker who has run
    20s without a TAIL_MS pause is going to be cut at the cap regardless, so from
    there we widen the search and take progressively worse pauses rather than
    arrive at MAX_SEG_S with nowhere good to cut. See opportunistic_cut.
    """
    tail_n = int(TAIL_MS / 1000 * SR)
    if len(audio) < tail_n + int(0.3 * SR):
        return None, speech_seen  # not enough yet to judge

    if has_speech(audio[-tail_n:]):
        if len(audio) >= MAX_SEG_S * SR:
            # Out of room. Nothing cleared OPPORTUNISTIC_GAP_MS in the last 5s,
            # so settle for the widest gap there is -- a 60ms one still beats
            # cutting blind at the cap. Only truly gapless audio falls through.
            widest = quietest_cut(audio, search_s=MAX_SEG_S - SOFT_SEG_S)
            return (widest or len(audio)), False
        if len(audio) >= SOFT_SEG_S * SR:
            cut = opportunistic_cut(audio)
            if cut:
                return cut, False
        return None, True

    if not speech_seen:
        # Nothing but silence. Trim so the buffer can't grow unbounded; _emit
        # discards it without paying for transcription.
        return (len(audio) - tail_n, False) if len(audio) > 3 * SR else (None, False)

    # Tail is quiet and we heard speech: the phrase is done. Keep 200ms of
    # trailing silence in the chunk -- Whisper transcribes better with it.
    cut = len(audio) - tail_n + int(0.2 * SR)
    return (cut if cut > 0 else None), False


class FasterWhisperBackend:
    """CPU transcription via CTranslate2. Slower, but supports beam search,
    which is worth a few real word errors per hundred in noisy audio."""

    label = "faster-whisper CPU (beam=5)"

    def __init__(self, model_name):
        from faster_whisper import WhisperModel

        # int8 on CPU: best speed/accuracy tradeoff without a discrete GPU.
        self.model = WhisperModel(
            model_name, device="cpu", compute_type="int8", cpu_threads=8
        )

    def transcribe(self, audio, prompt=None):
        # condition_on_previous_text=False + repetition_penalty guard against
        # Whisper's repetition-loop failure mode on unclear or repetitive audio.
        # initial_prompt is a different thing: our own already-typed text, fed
        # once per phrase, so a loop inside Whisper's windows still can't
        # propagate. Session._decode guards against the prompt being echoed.
        segments, _ = self.model.transcribe(
            audio,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            initial_prompt=prompt,
        )
        return " ".join(s.text.strip() for s in segments).strip()


class OpenVinoBackend:
    """iGPU transcription via OpenVINO. ~2.5x faster than the CPU backend.

    Greedy decoding only: openvino-genai 2026.2.1 cannot run beam search on
    GPU ("Not Implemented" on remote tensors at num_beams=2, logits/beam batch
    mismatch at 5). On clean speech that costs about one word error in ninety;
    in babble it is closer to three. See docs/findings.md.
    """

    label = f"openvino {OV_DEVICE} (greedy)"

    def __init__(self, model_dir, device):
        import openvino_genai as og

        if not os.path.isdir(model_dir):
            raise RuntimeError(
                f"OpenVINO model not found at {model_dir}. "
                "Run install.sh with DICTATE_BACKEND=openvino."
            )
        self.pipe = og.WhisperPipeline(model_dir, device=device)

    def transcribe(self, audio, prompt=None):
        # Omit initial_prompt rather than pass "" for no context: openvino-genai
        # 2026.3 decodes an empty prompt differently from none at all.
        kw = {"initial_prompt": prompt} if prompt else {}
        return self.pipe.generate(audio, **kw).texts[0].strip()


def memory_headroom():
    """(MemAvailable in MiB, memory PSI "some" avg10 in percent).

    MemAvailable says how much could be had without swapping; PSI says whether
    the kernel is already stalling tasks to get it. Low RAM with no stall is
    fine (cache is cheap to drop), so the GPU gate checks both.
    """
    avail = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) // 1024
                break
    try:
        with open("/proc/pressure/memory") as f:
            psi = float(f.readline().split()[1].split("=")[1])
    except (OSError, IndexError, ValueError):
        psi = 0.0  # no PSI (kernel built without it): judge on RAM alone
    return avail, psi


def _gpu_worker(conn, model_dir, device):
    """Entry point of the GPU worker process: load, then serve phrases.

    Leaves only via os._exit, never by returning or raising. A dead pipeline's
    destructor calls clFinish on the banned VM and std::terminate()s whatever
    process it runs in; skipping finalizers is how that stays harmless here.
    """
    try:
        backend = OpenVinoBackend(model_dir, device)
    except Exception as exc:
        conn.send(("err", f"load failed: {exc}"))
        os._exit(1)
    conn.send(("ready", backend.label))
    while True:
        try:
            audio, prompt = conn.recv()
        except (EOFError, OSError):  # daemon went away
            os._exit(0)
        try:
            conn.send(("ok", backend.transcribe(audio, prompt)))
        except Exception as exc:
            # One failure means the VM is banned; every later call would fail
            # too. Report and die so the daemon can start a fresh process.
            conn.send(("err", str(exc)))
            os._exit(1)


class GpuWorker:
    """Daemon-side handle on one GPU worker process.

    Any failure -- an error reply, the process dying (the destructor abort
    included), or no reply in time (a GPU hang) -- kills the worker and raises.
    A worker is never reused after a failure; the Transcriber spawns a new one.
    """

    label = OpenVinoBackend.label

    def __init__(self):
        ctx = multiprocessing.get_context("spawn")  # no fork of a threaded daemon
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=_gpu_worker,
            args=(child, OV_MODEL_DIR, OV_DEVICE),
            name="dictate-gpu",
            daemon=True,
        )
        # The loader reads LD_PRELOAD at exec, so set it just for the spawn.
        preload = os.environ.get("LD_PRELOAD")
        if os.path.exists(XE_FIX):
            os.environ["LD_PRELOAD"] = f"{XE_FIX} {preload or ''}".strip()
        else:
            print(f"{XE_FIX} missing: GPU memory may leak", flush=True)
        try:
            self.proc.start()
        finally:
            if preload is None:
                os.environ.pop("LD_PRELOAD", None)
            else:
                os.environ["LD_PRELOAD"] = preload
        child.close()
        kind, msg = self._reply(GPU_LOAD_TIMEOUT_S)
        if kind != "ready":
            self.kill()
            raise RuntimeError(msg)

    def _reply(self, timeout):
        try:
            if not self.conn.poll(timeout):
                return "err", f"no reply in {timeout:.0f}s"
            return self.conn.recv()
        except (EOFError, OSError):
            self.proc.join(timeout=1)
            return "err", f"worker died (exit {self.proc.exitcode})"

    def transcribe(self, audio, prompt=None):
        try:
            self.conn.send((audio, prompt))
        except OSError as exc:
            self.kill()
            raise RuntimeError(f"worker unreachable: {exc}") from None
        # The iGPU runs ~19x realtime, so 2x realtime plus slack is a hang.
        kind, msg = self._reply(10 + 2 * audio.size / SR)
        if kind != "ok":
            self.kill()
            raise RuntimeError(msg)
        return msg

    def kill(self):
        # SIGKILL, not SIGTERM: nothing in the worker may get to run cleanup.
        # Safe to call twice from two threads at once: recycle_gpu kills a
        # wedged worker while the blocked transcribe() is still unwinding to
        # kill it too. os.kill on a reaped pid and a double close both raise, so
        # both are swallowed; killing the process first EOFs the pipe, which is
        # what wakes the transcribe() thread stuck in _reply's poll().
        try:
            self.proc.kill()
        except Exception:
            pass
        self.proc.join(timeout=5)
        try:
            self.conn.close()
        except Exception:
            pass


class Transcriber:
    """Owns the backends and moves between GPU and CPU as the GPU comes and goes.

    The iGPU has no VRAM: OpenVINO's buffers are system RAM that the kernel must
    pin into the GPU's address space. Under memory pressure that bind fails, the
    xe driver bans the GPU VM ("VM worker error: -12"), and every later inference
    raises CL_OUT_OF_RESOURCES. The ban lasts the life of the process, and the
    dead pipeline cannot even be freed: its destructor throws out of C++ and
    aborts the process (seen 2026-09-26, when that abort took the whole daemon
    down before the fallback phrase was typed).

    So the GPU lives in a separate process (GpuWorker) that can die or be killed
    without touching the daemon. On failure the phrase is re-run on the CPU
    backend, and a supervisor thread brings the GPU back with a fresh worker --
    a new process gets a new VM -- once the backoff has passed and memory has
    room. The CPU model is loaded only while needed and dropped on recovery, so
    the RAM it holds isn't what evicts the GPU again.
    """

    def __init__(self):
        self.lock = threading.Lock()  # guards the fields below
        self.gpu_io = threading.Lock()  # one request on the worker pipe at a time
        self.cpu_load = threading.Lock()
        self.gpu = None
        self.cpu = None
        self.inflight = None  # the GpuWorker with a request running, for recycle
        self.failures = 0  # consecutive, drives the backoff
        self.retry_at = 0.0
        self.gpu_since = 0.0
        self.deferred = None  # last "not enough memory" reason, to log once
        if BACKEND == "openvino":
            if os.path.isdir(OV_MODEL_DIR):
                self._spawn_gpu()
                threading.Thread(target=self._supervise, daemon=True).start()
            else:
                print(
                    f"OpenVINO model not found at {OV_MODEL_DIR}; using CPU. "
                    "Run install.sh with DICTATE_BACKEND=openvino.",
                    flush=True,
                )
        if self.gpu is None:
            self._cpu()

    @property
    def label(self):
        gpu = self.gpu
        return gpu.label if gpu else FasterWhisperBackend.label

    def transcribe(self, audio, prompt=None):
        gpu = self.gpu
        if gpu is not None:
            try:
                with self.gpu_io:
                    # Publish the running worker so recycle_gpu can kill this
                    # exact one on a wedge, never a healthy replacement. Single
                    # reference assignment, atomic under the GIL, so no lock.
                    self.inflight = gpu
                    try:
                        return gpu.transcribe(audio, prompt)
                    finally:
                        self.inflight = None
            except Exception as exc:
                self._gpu_failed(gpu, exc)
        # Re-run on CPU rather than drop it: the phrase that killed the GPU
        # still gets typed.
        return self._cpu().transcribe(audio, prompt)

    def recycle_gpu(self, reason):
        """Kill a wedged in-flight GPU worker so it can't stall later phrases.

        GpuWorker.transcribe already times out a worker that stops replying, but
        that window is a generous 2x realtime plus 10s, and a phrase can sit the
        whole time blocked in OpenVINO's clFinish on a banned VM -- a true hang,
        worker at 0% CPU, not a slow transcribe. One worker serves every session
        (gpu_io is shared), so until that timeout fires the wedge also stalls the
        *next* dictation. Killing the process now EOFs its pipe, which unblocks
        the stuck transcribe(): it fails the phrase over to CPU (so it still gets
        typed) and its except path runs _gpu_failed, handing recovery to the
        supervisor for a fresh worker. No-op if nothing is running on the GPU --
        a typist merely slow on the CPU fallback has no worker to recycle.
        """
        gpu = self.inflight  # atomic read; the specific wedged worker, if any
        if gpu is None:
            print(f"{reason} (no GPU request in flight)", file=sys.stderr,
                  flush=True)
            return
        print(f"{reason}; killing wedged GPU worker", file=sys.stderr, flush=True)
        gpu.kill()

    def _cpu(self):
        with self.cpu_load:
            if self.cpu is None:
                self.cpu = FasterWhisperBackend(MODEL)
            return self.cpu

    def _gpu_failed(self, gpu, exc):
        with self.lock:
            if self.gpu is not gpu:
                return  # someone else already handled this worker
            self.gpu = None
            delay = self._schedule_retry()
        print(
            f"GPU worker failed ({exc}); on CPU, retrying GPU in {delay:.0f}s",
            flush=True,
        )
        notify(
            "⚠️ GPU transcription failed",
            "Using the CPU backend; the GPU comes back when memory allows.",
            urgency="normal",
        )

    def _schedule_retry(self):
        """Book the next GPU attempt. Call with self.lock held."""
        now = time.monotonic()
        if self.gpu_since and now - self.gpu_since >= GPU_STABLE_S:
            self.failures = 0  # it had recovered; this is a new episode
        self.gpu_since = 0.0
        self.failures += 1
        delay = min(GPU_RETRY_MIN_S * 2 ** (self.failures - 1), GPU_RETRY_MAX_S)
        self.retry_at = now + delay
        return delay

    def _spawn_gpu(self):
        try:
            gpu = GpuWorker()
        except Exception as exc:
            with self.lock:
                delay = self._schedule_retry()
            print(f"GPU worker failed to start ({exc}); retry in {delay:.0f}s",
                  flush=True)
            return False
        with self.lock:
            self.gpu = gpu
            self.gpu_since = time.monotonic()
        return True

    def _supervise(self):
        """Bring the GPU back after a failure, when backoff and memory allow."""
        while True:
            time.sleep(GPU_CHECK_S)
            with self.lock:
                if self.gpu is not None or time.monotonic() < self.retry_at:
                    continue
            avail, psi = memory_headroom()
            if avail < GPU_MIN_AVAILABLE_MB or psi > GPU_MAX_PSI_SOME:
                reason = f"{avail} MiB available, memory PSI {psi:.1f}%"
                if self.deferred is None:
                    print(f"GPU retry deferred: {reason}", flush=True)
                self.deferred = reason
                continue
            self.deferred = None
            print(f"retrying GPU ({avail} MiB available)", flush=True)
            if self._spawn_gpu():
                with self.cpu_load:
                    self.cpu = None  # give its RAM back to the GPU's headroom
                print(f"GPU restored: {self.gpu.label}", flush=True)
                notify("✅ GPU transcription restored", urgency="low",
                       transient=True, expire_ms=3000)


class Session:
    """One recording session: reader, phrase detector, and transcriber."""

    def __init__(self, backend, notif_id=None):
        self.backend = backend
        self.notif_id = notif_id  # the persistent "Listening…" banner
        self.buf = bytearray()
        self.buf_lock = threading.Lock()
        self.stopping = threading.Event()
        self.spoke = False  # emitted anything yet? controls leading space
        self.typed = ""  # everything typed this session: the decoder's context
        self.vocab = load_vocab()
        self.glossary = glossary([], self.vocab)
        self.screen = None
        if SCREEN:
            self._start_screen()
        self.held = ""  # full stop withheld from the last phrase, see join_phrase
        self.last_out = ""  # last phrase typed, for the clipboard
        self.carry = None  # tail of the last "silent" chunk, see _commit
        self.raw = bytearray() if DEBUG_DIR else None  # whole session, debug
        self.events = []  # debug log lines
        self.clip_window = [0, 0]  # clipped, total samples in the current second
        self.clip_warned = False  # one warning per session is enough
        # Committed phrases waiting to be transcribed. Unbounded on purpose:
        # dropping queued audio is exactly the data loss this exists to prevent.
        # Depth stays near zero in practice -- the iGPU runs ~19x realtime and
        # the CPU fallback ~5x (docs/findings.md), so the queue absorbs bursts
        # rather than accumulating. _pending() reports the depth for stop().
        self.queue = queue.Queue()
        self.proc = subprocess.Popen(RECORD_CMD, stdout=subprocess.PIPE)
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.worker = threading.Thread(target=self._work_loop, daemon=True)
        self.typist = threading.Thread(target=self._transcribe_loop, daemon=True)
        self.reader.start()
        self.worker.start()
        self.typist.start()

    def _start_screen(self):
        """Start the window reader. It sends a line of words after each read, and
        reads when the session starts, on a window switch, and when asked."""
        try:
            self.screen = subprocess.Popen(
                [SCREEN_HELPER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                bufsize=0)
        except OSError as exc:
            print(f"screen words unavailable: {exc}", file=sys.stderr, flush=True)
            return
        threading.Thread(target=self._screen_loop, daemon=True).start()

    def _screen_loop(self):
        # On its own thread: neither the mic nor the phrase detector may wait for
        # another app. A phrase that ends before the read does uses the last words.
        for line in self.screen.stdout:
            words = line.decode("utf-8", "replace").split()
            new = glossary(words, self.vocab)
            if new != self.glossary:
                self.glossary = new
                print(f"screen: {len(words)} words for the glossary", flush=True)
        self.glossary = glossary([], self.vocab)  # it's gone; so are its words

    def _refresh_screen(self):
        """Ask for a fresh read, as each phrase starts: the window may have changed."""
        if self.screen:
            try:
                self.screen.stdin.write(b"\n")
            except (OSError, ValueError):
                pass  # it died; _screen_loop has dropped its words

    def _stop_screen(self):
        if self.screen:
            try:
                self.screen.stdin.close()
                self.screen.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.screen.kill()
                self.screen.wait()

    def _read_loop(self):
        # Read to EOF, not until stopping: stop() terminates parecord, which
        # closes the pipe, and whatever was still in it is the last syllable
        # spoken before the hotkey. Quitting on the flag discarded it.
        while True:
            chunk = self.proc.stdout.read(READ_BYTES)
            if not chunk:
                break
            with self.buf_lock:
                self.buf.extend(chunk)
                if self.raw is not None:
                    self.raw.extend(chunk)
            self._watch_clipping(chunk)

    def _watch_clipping(self, chunk):
        """Count full-scale samples per second and warn once if too many.
        ~3us per 100ms chunk, so it can live on the reader thread."""
        if self.clip_warned:
            return
        x = np.frombuffer(chunk[: len(chunk) // 2 * 2], dtype=np.int16)
        w = self.clip_window
        w[0] += int(np.count_nonzero(np.abs(x.astype(np.int32)) >= CLIP_LEVEL))
        w[1] += x.size
        if w[1] < SR:
            return
        fraction = w[0] / w[1]
        w[0] = w[1] = 0
        if fraction > CLIP_WARN_FRACTION:
            self.clip_warned = True
            self._debug(f"clipping {fraction:.1%}")
            # notify-send and pactl are subprocesses; never stall capture.
            threading.Thread(
                target=warn_clipping, args=(fraction,), daemon=True
            ).start()

    def _take(self, n_samples=None):
        """Pull audio out of the buffer as float32, removing what we took."""
        with self.buf_lock:
            if n_samples is None:
                raw, self.buf = bytes(self.buf), bytearray()
            else:
                nbytes = n_samples * 2
                raw, self.buf = bytes(self.buf[:nbytes]), self.buf[nbytes:]
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def _snapshot(self):
        with self.buf_lock:
            raw = bytes(self.buf)
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def _commit(self, audio):
        """Hand a finished phrase to the transcriber. Must stay cheap: this runs
        on the detector thread, and anything slow here delays the *next* phrase
        boundary rather than the current phrase's text."""
        # Prepend the carry first, so the speech check below judges exactly
        # what Whisper would get. Checking the bare chunk let a borderline 0.6s
        # stop-flush pass, then the joined 1.6s -- 0ms of speech by the VAD --
        # was transcribed as a phantom "you".
        if self.carry is not None:
            audio = np.concatenate((self.carry, audio))
            self.carry = None
        if audio.size < 0.3 * SR:  # too short to be speech
            return
        # One VAD pass per commit (not per poll) to avoid queueing ~1.5s of
        # transcription on a chunk that turns out to be pure silence.
        if speech_ms(audio) < MIN_SPEECH_MS:
            # Not worth transcribing alone -- Whisper invents "Thanks." or
            # "you" on near-silence -- but it may end in a word too soft for
            # the VAD. Keep its tail to lead into the next phrase, which is
            # contiguous with it, so that word is heard rather than lost.
            self.carry = audio[-int(CARRY_S * SR):]
            self._debug(f"drop {audio.size / SR:.2f}s (no speech), carry kept")
            return
        self._debug(f"commit {audio.size / SR:.2f}s")
        self.queue.put(audio)

    def _pending(self):
        """Seconds of audio queued but not yet transcribed."""
        return sum(a.size for a in tuple(self.queue.queue) if a is not None) / SR

    def _debug(self, msg):
        if self.raw is not None:
            # Position in the session audio, i.e. how much had been captured.
            self.events.append(f"{len(self.raw) / 2 / SR:7.2f}s {msg}")

    def _save_debug(self):
        """Write the session's audio and event log to DEBUG_DIR."""
        if self.raw is None:
            return
        try:
            os.makedirs(DEBUG_DIR, exist_ok=True)
            base = os.path.join(DEBUG_DIR, time.strftime("%Y%m%d-%H%M%S"))
            with wave.open(base + ".wav", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(bytes(self.raw))
            with open(base + ".log", "w") as f:
                f.write("\n".join(self.events) + "\n")
        except Exception as exc:  # diagnostics must never break dictation
            print(f"debug save failed: {exc}", file=sys.stderr, flush=True)

    def _decode(self, audio):
        """Transcribe one phrase, with the glossary and the session's typed
        text as context.

        A prompted decode that echoes the prompt or loops on a clause is
        thrown away and the phrase decoded again cold. That costs one extra
        decode on the rare bad phrase, and leaves it no worse than with
        no context at all.
        """
        tail = prompt_tail(self.typed + self.held) if CONTEXT else None
        prompt = " ".join(p for p in (self.glossary, tail) if p) or None
        text = self.backend.transcribe(audio, prompt)
        if prompt and text and (echoes_prompt(text, prompt)
                                or repeats_clause(text)):
            print(f"context rejected, re-decoding cold: {text!r}", flush=True)
            self._debug(f"context rejected {text!r}")
            text = self.backend.transcribe(audio)
        return text

    def _emit(self, audio):
        text = self._decode(audio)
        self._debug(f"typed {audio.size / SR:.2f}s -> {text!r}")
        if not text:
            return
        joined, self.held = join_phrase(self.typed, self.held, text)
        if joined != text or self.held:
            self._debug(f"join {text!r} -> {joined!r} held {self.held!r}")
        text = (" " if self.spoke else "") + joined
        type_text(text)
        self.typed += text
        self.last_out = text
        self.spoke = True
        # After typing: diagnostics must not sit between speech and keystrokes.
        threading.Thread(
            target=log_pause_gaps, args=(audio,), daemon=True
        ).start()

    def _release_held(self):
        """Type the full stop withheld from the session's last phrase: nothing
        follows it now, so it was the end after all. The clipboard keeps the
        whole last phrase rather than a lone "."."""
        if not self.held:
            return
        held, self.held = self.held, ""
        try:
            type_text(held, clip=self.last_out + held)
            self.typed += held
        except Exception as exc:
            print(f"typing held {held!r} failed: {exc}", file=sys.stderr,
                  flush=True)

    def _transcribe_loop(self):
        """Drain the phrase queue, one at a time. Single consumer, so phrases
        are typed in the order they were spoken."""
        while True:
            audio = self.queue.get()
            try:
                if audio is None:  # stop() has flushed everything
                    self._release_held()
                    return
                self._emit(audio)
            except Exception as exc:
                # A phrase we cannot transcribe is lost, but the session is not:
                # keep draining so the rest of what was said still gets typed.
                print(
                    f"transcription failed, dropped {audio.size / SR:.1f}s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                self.queue.task_done()

    def _work_loop(self):
        if MODE == "single":
            self.stopping.wait()
            return
        speech_seen = False
        while not self.stopping.wait(POLL_S):
            # Detection must outlive its own failures. When this thread died on
            # a backend exception, nothing drained self.buf and capture ran on
            # regardless -- the mic stayed live, the banner stayed up, and not a
            # word was typed until the daemon was restarted.
            try:
                audio = self._snapshot()
                if audio.size < SR:
                    continue
                was_speaking = speech_seen
                cut, speech_seen = find_commit_point(audio, speech_seen)
                if speech_seen and not was_speaking:
                    self._refresh_screen()
                if cut and cut > 0:
                    self._commit(self._take(cut))
            except Exception as exc:
                print(f"phrase detection failed: {exc}", file=sys.stderr, flush=True)

    def stop(self):
        """Terminate capture and flush whatever speech is left."""
        self.stopping.set()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.reader.join(timeout=2)
        self.worker.join(timeout=2)
        # The whole remaining buffer, not one phrase: in MODE=single that is the
        # entire session, and if the detector died it is everything since. Split
        # it so no piece exceeds what Whisper's 30s window can hold.
        for chunk in split_for_transcription(self._take()):
            self._commit(chunk)
        self.queue.put(None)  # sentinel: drain, then exit
        backlog = self._pending()
        if backlog:
            notify("⏳ Transcribing…", replace_id=self.notif_id, urgency="critical")
        # Wait for the backlog at a pessimistic 1x realtime, well under the ~5x
        # the slower (CPU) backend actually manages. A bounded join means a
        # wedged backend can't hold the toggle hostage forever; the typist is a
        # daemon thread and keeps draining if we give up early.
        self.typist.join(timeout=backlog + 30)
        self._stop_screen()
        if self.typist.is_alive():
            # Wedged in a backend call, not merely slow: the join already gave
            # the backlog its full realtime budget plus 30s. Kill the in-flight
            # GPU worker so the stuck phrase fails over to CPU and finishes, and
            # so the next session doesn't inherit the wedge. The typist is a
            # daemon thread and keeps draining after we return.
            self.backend.recycle_gpu(
                f"still transcribing {self._pending():.1f}s after stop"
            )
        self._save_debug()
        return self.spoke


def handle_toggle(backend):
    global session
    with state_lock:
        if session is None:
            hk = hotkey_label()
            hint = (
                f"Speak — text appears as you pause. {hk} to stop."
                if MODE == "phrase"
                else f"Press {hk} again to transcribe."
            )
            # critical so GNOME keeps it on screen for the whole session --
            # otherwise there's no way to tell whether the mic is live.
            nid = notify("🎤 Listening…", hint, urgency="critical")
            session = Session(backend, nid)
        else:
            s, session = session, None
            spoke = s.stop()
            close_notification(s.notif_id)
            title, body = (
                ("⏹️ Stopped", "Dictation ended.")
                if spoke
                else ("🔇 Nothing heard", "No speech detected.")
            )
            final = notify(
                title, body, urgency="low", transient=True, expire_ms=2000
            )
            # Belt and braces: GNOME doesn't always honour expire-time, so
            # close it ourselves too.
            threading.Timer(2.5, close_notification, args=(final,)).start()


def main():
    print(f"Loading backend={BACKEND} model={MODEL} mode={MODE}…", flush=True)
    backend = Transcriber()
    print(f"Ready: {backend.label}", flush=True)

    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCKET_PATH)
    server.listen(4)
    print(f"Listening on {SOCKET_PATH}", flush=True)

    while True:
        conn, _ = server.accept()
        with conn:
            cmd = conn.recv(64).decode().strip()
            if cmd == "toggle":
                try:
                    handle_toggle(backend)
                except Exception as exc:  # keep the daemon alive across failures
                    print(f"error: {exc}", file=sys.stderr, flush=True)
                    notify("⚠️ Dictation error", str(exc), urgency="critical")


if __name__ == "__main__":
    main()
