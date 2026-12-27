#!/usr/bin/python3 -I
"""Find the distinctive words visible in the active window.

Run by dictate-server.py for the length of a session (DICTATE_SCREEN=1), so Whisper
can be told how the names and jargon on screen are spelled. Reads the window when it
starts, when the focus moves to another window, and for every line on stdin (a phrase
has started). Each read prints one line of words, least useful first: the end of a
Whisper prompt carries the most weight. Ends when stdin closes.

A terminal hands over its exact text through the accessibility bus. Every other app
would need accessibility switched on, so there it is OCR on a picture of the window
from the GNOME extension in src/gnome-extension.

A separate process on the system Python because that is where PyGObject lives, and
because a hung app can block a call: the daemon just carries on without the words.

The window's text and picture never leave this process and are never saved. Only the
words picked are printed; password fields show as dots, and anything that could be a
credential is skipped.

To try it: `screen-words.py - < text` or `screen-words.py window.png`.
"""

import collections
import concurrent.futures
import ctypes
import ctypes.util
import hashlib
import os
import re
import sys
import threading
import time

os.environ["OMP_THREAD_LIMIT"] = "1"  # one thread per strip beats many on one

WORDS_FILE = "/usr/share/dict/words"
MAX_WORDS = 60
MAX_CHARS = 480  # the daemon's GLOSSARY_CHARS, which trims further if it must
DEADLINE_S = 0.8  # looking for a terminal in the active window
TAIL_CHARS = 6000  # a terminal's newest text is what gets discussed

OCR_THREADS = 6
STRIP_PX = 360  # the window is read in strips this tall, side by side in threads
OVERLAP_PX = 40  # taller than a line, so one cut by a strip is whole in the next
OCR_BUDGET_S = 3  # strips not started by then are skipped, topmost first
MIN_CONF = 80  # of 100. A misread name is worse than none: it teaches the misreading
# Letters OCR mixes up. Words that differ only by these are taken to be one word.
LOOKALIKE = str.maketrans("Qq0IijlJL1yYuU5zZ", "ooolllllllvvvvsss")
SETTLE_S = 0.3  # a window that just got the focus may still be drawing

SHELL = ("org.gnome.Shell", "/local/dictation/Window", "local.dictation.Window")

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*")
# A line that mentions a credential is dropped whole: the value beside the label
# is the part that must not be picked up.
SECRET_LINE = re.compile(
    r"passw|passphrase|secret|token|api[-_ ]?key|private key|bearer|credential"
    r"|authoriz|recovery code|\botp\b|\bpin\b", re.I)


def plausible(word):
    """Could someone say this word? Rejects hashes, keys, ids and base64."""
    letters = sum(c.isalpha() for c in word)
    if not 3 <= len(word) <= 20 or letters < 3 or len(word) - letters > 2:
        return False
    if not re.search(r"[aeiouy]", word, re.I) and len(word) > 6:
        return False
    # OpenVINO and PyGObject change case a few times; random strings do constantly.
    flips = sum(a.isupper() != b.isupper() for a, b in zip(word, word[1:]))
    return flips <= 4


def candidates(text):
    """Every word worth considering, in reading order."""
    after_secret = False
    for line in text.splitlines():
        secret, skip = SECRET_LINE.search(line), after_secret
        # The value may sit under its label rather than beside it.
        after_secret = bool(secret)
        if secret or skip:
            continue
        for chunk in line.split():
            # Paths, URLs, addresses and assignments aren't dictated as words.
            if re.search(r"[/\\@=_$%{}<>|~]|\w[.:]\w", chunk):
                continue
            m = TOKEN.search(chunk)
            if m and re.fullmatch(r"\W*" + re.escape(m[0]) + r"\W*", chunk):
                word = re.sub(r"'s$", "", m[0])
                if plausible(word):
                    yield word


def common_words(wanted):
    """Which of `wanted` (lower case) are ordinary English."""
    found = set()
    try:
        with open(WORDS_FILE) as f:
            for line in f:
                w = line.rstrip("\n")
                if w in wanted:
                    found.add(w)
    except OSError:
        pass
    return found


def stems(w):
    """w and what it might be an inflection of; dictionaries skip many of those."""
    yield w
    for suffix, repl in (("s", ""), ("es", ""), ("ed", ""), ("ed", "e"),
                         ("ing", ""), ("ing", "e"), ("ies", "y"), ("er", ""),
                         ("ly", "")):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            yield w[:-len(suffix)] + repl


def pick(text):
    """The distinctive words of `text`, best last, within the prompt budget."""
    seen = list(candidates(text))
    acronyms = {w for line in text.splitlines() if re.search(r"[a-z]{2}", line)
                for w in candidates(line) if w.isupper() and len(w) >= 4}
    # OCR runs "I will" together; the rest of the word tells.
    parts = {p for w in seen for v in (w, w[1:]) for p in v.lower().split("-")}
    common = common_words({s for p in parts for s in stems(p)})

    def ordinary(word):
        # GNOME is not a gnome: capitals mark a name the dictionary hides. In a
        # line of nothing but capitals they mark a heading, so they don't count.
        if word in acronyms:
            return False
        if re.match(r"I[a-z]{2}", word) and word[1:].lower() in common:
            return True
        return all(any(s in common for s in stems(p))
                   for p in word.lower().split("-"))

    count, last, spelling = collections.Counter(), {}, {}
    for i, word in enumerate(seen):
        if ordinary(word):
            continue
        k = word.lower()
        count[k] += 1
        last[k] = i
        spelling.setdefault(k, collections.Counter())[word] += 1
    # Repetition says it is a topic, recency that it is the current one.
    span = max(len(seen), 1)
    ranked = sorted(count, reverse=True,
                    key=lambda k: min(count[k], 5) + 3 * last[k] / span)
    out, size = [], 0
    for k in ranked[:MAX_WORDS]:
        word = spelling[k].most_common(1)[0][0]
        if size + len(word) + 2 > MAX_CHARS:
            break
        out.append(word)
        size += len(word) + 2
    return out[::-1]


def terminal_text(pid):
    """Exact text of the terminal in the active window, or None if it isn't one.
    `pid` is the focused app's, 0 if unknown."""
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi

    Atspi.init()
    Atspi.set_timeout(200, 400)
    end = time.monotonic() + DEADLINE_S
    desktop = Atspi.get_desktop(0)
    todo = collections.deque()
    for i in range(desktop.get_child_count()):
        try:
            app = desktop.get_child_at_index(i)
            if pid and app.get_process_id() != pid:
                continue
            windows = [app.get_child_at_index(k)
                       for k in range(app.get_child_count())]
            active = [w for w in windows
                      if w.get_state_set().contains(Atspi.StateType.ACTIVE)]
            # The shell says this app has the focus, so its only window does.
            todo.extend(active or (windows if pid and len(windows) == 1 else []))
        except Exception:  # an app that went away or won't answer
            continue
    texts = []
    while todo and time.monotonic() < end:
        node = todo.popleft()
        try:
            if node.get_role() == Atspi.Role.TERMINAL:
                if node.get_state_set().contains(Atspi.StateType.SHOWING):
                    n = Atspi.Text.get_character_count(node)
                    texts.append(
                        Atspi.Text.get_text(node, max(0, n - TAIL_CHARS), n))
                continue
            for k in range(min(node.get_child_count(), 200)):
                child = node.get_child_at_index(k)
                if child:
                    todo.append(child)
        except Exception:
            continue
    return "\n".join(texts) if texts else None


class Ocr:
    """Tesseract through its C library, remembering strips that haven't changed."""

    def __init__(self):
        ptr, num, txt = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        self.tess = ctypes.CDLL(ctypes.util.find_library("tesseract"))
        self.lept = ctypes.CDLL(ctypes.util.find_library("leptonica"))
        ref = ctypes.POINTER(ptr)
        for lib, name, res, *args in (
                (self.tess, "TessBaseAPICreate", ptr),
                (self.tess, "TessBaseAPIInit3", num, ptr, txt, txt),
                (self.tess, "TessBaseAPISetImage2", None, ptr, ptr),
                (self.tess, "TessBaseAPISetSourceResolution", None, ptr, num),
                (self.tess, "TessBaseAPIGetTsvText", ptr, ptr, num),
                (self.tess, "TessBaseAPIClear", None, ptr),
                (self.tess, "TessDeleteText", None, ptr),
                (self.lept, "pixReadMem", ptr, txt, ctypes.c_size_t),
                (self.lept, "pixConvertTo8", ptr, ptr, num),
                (self.lept, "pixClipRectangle", ptr, ptr, ptr, ptr),
                (self.lept, "pixGetWidth", num, ptr),
                (self.lept, "pixGetHeight", num, ptr),
                (self.lept, "pixGetWpl", num, ptr),
                (self.lept, "pixGetData", ptr, ptr),
                (self.lept, "pixDestroy", None, ref),
                (self.lept, "boxCreate", ptr, num, num, num, num),
                (self.lept, "boxDestroy", None, ref)):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        self.free = []  # idle Tesseract instances; list pop and append are atomic
        self.cache = {}  # strip pixels' hash -> lines, for the last picture only
        self.pool = concurrent.futures.ThreadPoolExecutor(OCR_THREADS)

    def _strip(self, pix, y, end):
        """(hash, lines) of the strip at y, or None when out of time."""
        lept, tess = self.lept, self.tess
        box = ctypes.c_void_p(lept.boxCreate(
            0, y, lept.pixGetWidth(pix), STRIP_PX + OVERLAP_PX))
        strip = ctypes.c_void_p(lept.pixClipRectangle(pix, box, None))
        try:
            data = ctypes.string_at(
                lept.pixGetData(strip),
                4 * lept.pixGetWpl(strip) * lept.pixGetHeight(strip))
            key = hashlib.blake2b(data).digest()
            if key in self.cache:
                return key, self.cache[key]
            if time.monotonic() > end:
                return None
            api = self.free.pop() if self.free else None
            if api is None:
                api = tess.TessBaseAPICreate()
                if tess.TessBaseAPIInit3(api, None, b"eng"):
                    raise OSError("no English data for Tesseract")
            tess.TessBaseAPISetImage2(api, strip)
            tess.TessBaseAPISetSourceResolution(api, 96)
            tsv = tess.TessBaseAPIGetTsvText(api, 0)
            found = lines(ctypes.string_at(tsv).decode("utf-8", "replace"))
            tess.TessDeleteText(tsv)
            tess.TessBaseAPIClear(api)
            self.free.append(api)
            return key, found
        finally:
            lept.pixDestroy(ctypes.byref(strip))
            lept.boxDestroy(ctypes.byref(box))

    def read(self, png):
        """Text in a PNG, top to bottom."""
        lept = self.lept
        colour = ctypes.c_void_p(lept.pixReadMem(png, len(png)))
        if not colour:
            return ""
        pix = ctypes.c_void_p(lept.pixConvertTo8(colour, 0))
        lept.pixDestroy(ctypes.byref(colour))
        try:
            end = time.monotonic() + OCR_BUDGET_S
            # Bottom up: that is where a chat or a log has its newest text.
            tops = range(0, max(1, lept.pixGetHeight(pix) - OVERLAP_PX), STRIP_PX)
            done = [d for d in self.pool.map(
                lambda y: self._strip(pix, y, end), reversed(tops)) if d]
        finally:
            lept.pixDestroy(ctypes.byref(pix))
        self.cache = dict(done)
        return settle([line for _, found in reversed(done) for line in found])


def lines(tsv):
    """Tesseract's TSV as a list of lines, each a list of (confidence, word)."""
    out = {}
    for row in tsv.splitlines():
        col = row.split("\t")
        if len(col) == 12 and col[0] == "5":
            out.setdefault(tuple(col[1:5]), []).append((float(col[10]), col[11]))
    return list(out.values())


def settle(found):
    """Lines of text from lines of (confidence, word). Each word takes the spelling
    best supported in the whole window, and is left out if even that is unsure."""
    def fold(word):
        return word.replace("rn", "m").translate(LOOKALIKE).lower()

    votes, best = collections.defaultdict(collections.Counter), collections.Counter()
    for line in found:
        for conf, word in line:
            k = fold(word)
            votes[k][word] += conf
            best[k] = max(best[k], conf)
    text = []
    for line in found:
        whole = " ".join(w for _, w in line)
        # Judged on every word, sure or not; candidates() then drops the line.
        text.append(whole if SECRET_LINE.search(whole) else " ".join(
            votes[fold(w)].most_common(1)[0][0]
            for _, w in line if best[fold(w)] >= MIN_CONF))
    return "\n".join(text)


def serve():
    from gi.repository import Gio, GLib

    bus = Gio.bus_get_sync(Gio.BusType.SESSION)
    wake = threading.Event()
    wake.set()
    ocr = None
    complained = set()

    def shell(method, reply):
        return bus.call_sync(*SHELL, method, None, GLib.VariantType(reply),
                             Gio.DBusCallFlags.NONE, 2000, None)

    def read():
        nonlocal ocr
        try:
            pid = shell("Focused", "(us)").unpack()[0]
        except GLib.Error:
            pid = 0  # no extension: terminals still work
        try:
            text = terminal_text(pid)
        except Exception:  # no accessibility bus
            text = None
        if text is None:
            png = shell("Capture", "(ay)").get_child_value(0).get_data_as_bytes()
            if not png.get_size():  # nothing focused, or not drawn yet
                return []
            ocr = ocr or Ocr()
            text = ocr.read(png.get_data())
        return pick(text)

    def work():
        while True:
            wake.wait()
            wake.clear()
            words = []
            try:
                words = read()
            except Exception as exc:
                # Once per kind, and never the words: this goes to the journal.
                kind = getattr(exc, "message", None) or type(exc).__name__
                if kind not in complained:
                    complained.add(kind)
                    print(f"cannot read the window: {kind}", file=sys.stderr, flush=True)
            print(" ".join(words), flush=True)

    def listen():
        for _line in sys.stdin:
            wake.set()
        os._exit(0)  # a read may be stuck in another app; nothing needs saving

    def focused(*_args):
        GLib.timeout_add(int(SETTLE_S * 1000), lambda: wake.set())

    bus.signal_subscribe(SHELL[0], SHELL[2], "FocusChanged", SHELL[1], None,
                         Gio.DBusSignalFlags.NONE, focused)
    os.nice(10)
    for target in (work, listen):
        threading.Thread(target=target, daemon=True).start()
    GLib.MainLoop().run()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        serve()
    elif sys.argv[1] == "-":
        print("\n".join(pick(sys.stdin.read())))
    else:
        with open(sys.argv[1], "rb") as f:
            print("\n".join(pick(Ocr().read(f.read()))))
