#!/usr/bin/python3 -I
"""Print the distinctive words visible in the active window, one per line.

Run by dictate-server.py as each phrase starts (DICTATE_SCREEN=1), so Whisper can
be told how the names and jargon on screen are spelled. Least useful word first:
the end of a Whisper prompt carries the most weight.

A separate process on the system Python because that is where PyGObject lives,
and because an accessibility call into a hung app can block: the daemon just
kills this and dictates without it.

The window's text never leaves this process. Only the words picked are printed,
password fields are skipped, and so is anything that could be a credential.
"""

import collections
import re
import sys
import time

WORDS_FILE = "/usr/share/dict/words"
MAX_WORDS = 25
MAX_CHARS = 200
DEADLINE_S = 0.8  # whole tree walk; big web pages are cut short, not waited for
TAIL_CHARS = 6000  # per widget: a terminal's newest text is what gets discussed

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
    for line in text.splitlines():
        if SECRET_LINE.search(line):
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
    parts = {p for w in seen for p in w.lower().split("-")}
    common = common_words({s for p in parts for s in stems(p)})

    def ordinary(word):
        # GNOME is not a gnome: capitals mark a name the dictionary hides. In a
        # line of nothing but capitals they mark a heading, so they don't count.
        if word in acronyms:
            return False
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


def window_text():
    """Text showing in the active window, via the accessibility bus."""
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi

    Atspi.init()
    Atspi.set_timeout(200, 400)
    end = time.monotonic() + DEADLINE_S
    desktop = Atspi.get_desktop(0)
    window = None
    for i in range(desktop.get_child_count()):
        try:
            app = desktop.get_child_at_index(i)
            for k in range(app.get_child_count()):
                w = app.get_child_at_index(k)
                if w.get_state_set().contains(Atspi.StateType.ACTIVE):
                    window = w
        except Exception:  # an app that went away or won't answer
            continue
        if window or time.monotonic() > end:
            break
    if window is None:
        return ""

    texts, todo = [], collections.deque([window])
    while todo and time.monotonic() < end:
        node = todo.popleft()
        try:
            if node is not window and not node.get_state_set().contains(
                    Atspi.StateType.SHOWING):
                continue
            if node.get_role() == Atspi.Role.PASSWORD_TEXT:
                continue
            if node.get_text_iface():
                n = Atspi.Text.get_character_count(node)
                if n > 0:
                    texts.append(
                        Atspi.Text.get_text(node, max(0, n - TAIL_CHARS), n))
            for k in range(min(node.get_child_count(), 200)):
                child = node.get_child_at_index(k)
                if child:
                    todo.append(child)
        except Exception:
            continue
    # Longest last: the document or terminal outranks its toolbar.
    return "\n".join(sorted(texts, key=len))


if __name__ == "__main__":
    print("\n".join(pick(sys.stdin.read() if "-" in sys.argv[1:]
                         else window_text())))
