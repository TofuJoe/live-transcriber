# live-transcriber

iPhone-style push-to-dictate voice input for Fedora / GNOME Wayland, running
Whisper entirely on your own machine, on the CPU or an Intel iGPU.

Press a hotkey, speak, and text appears in whatever window has focus — typed as
you pause, not batched up until you stop. No cloud, no account, and no network
once the model is downloaded.

It can also [read the window you are dictating into](#names-and-jargon), so the
names and jargon on screen come out spelled right.

Built and tuned on Fedora 44, GNOME Wayland, i5-1240P (no discrete GPU).

## How it works

```
Super+A ──> dictate-toggle ──unix socket──> dictation daemon (resident)
                                                  │
                                    parecord ─────┤ streams 16kHz mono PCM
                                                  │
                                    Silero VAD ───┤ finds pauses (500ms)
                                                  │
        active window ──> glossary ─┐             │
        (optional)                  └─> Whisper ──┤ transcribes each phrase
                                                  │
                                    ydotool ──────┴─> types into focused window
                                    wl-copy ────────> mirrors to clipboard
```

The daemon is **resident** — it keeps the Whisper model warm in RAM so the
hotkey never pays model-load cost (~8s cold, ~1s warm). The hotkey client is a
thin script that pokes a unix socket.

Text is committed **only at pause boundaries**. That is a deliberate design
choice: true streaming ASR constantly revises earlier words, and since we inject
keystrokes into apps we don't control, "correcting" would mean backspacing over
text we can't see. If the cursor moved, that destroys the wrong content. A
phrase bounded by silence on both sides is stable, so emitted text is never
revised.

Each phrase is decoded on its own, so where a pause falls mid-sentence Whisper
treats the seam as a sentence boundary. Seams are mended going forward only: a
phrase after a real `.?!` gets its capital, a word repeated across the seam
("the" + "the") is dropped, and a full stop after a word no sentence ends on
("…to the.") is held back until the next phrase shows whether it belongs.
It is typed when you stop if nothing follows.

## Install

```sh
./install.sh
```

Idempotent — re-run it after pulling or editing anything in `src/`. Optional
overrides:

```sh
DICTATE_BACKEND=openvino ./install.sh      # also set up the Intel iGPU
DICTATE_MODEL=base.en DICTATE_HOTKEY='<Super><Alt>d' ./install.sh
```

Needs `sudo` for two things: installing missing packages, and the ydotool
daemon, which requires `/dev/uinput` to create a virtual input device.

It also adds a small GNOME extension, used only for
[reading the window](#names-and-jargon). GNOME loads it at your next login;
everything else works right away.

`./uninstall.sh` removes the daemon, models, hotkey and extension. It leaves
your vocabulary file and any systemd overrides in place.

## Usage

| Action | Key |
|---|---|
| Start / stop dictation | `Super+A` |

A chime and a persistent notification confirm the mic is live. In `phrase` mode
text appears each time you pause; pressing the hotkey again ends the session and
flushes whatever is left.

Punctuation and capitalization are automatic — Whisper predicts them from
prosody and language modelling. You **cannot** dictate them explicitly: saying
"period" types the word *period*. There is no spoken-command vocabulary.

## Names and jargon

Whisper misspells names it has never seen. Showing it the spelling first fixes
most of them, and there are two ways to do that. They work together.

**Your own list.** Put terms in `~/.config/voice-dictation/vocabulary.txt`, one
per line; `#` starts a comment. It is read at the start of every session, so
there is nothing to restart.

**The window you are working in.** Off by default. To turn it on, run
`systemctl --user edit dictation`, add the lines below, then
`systemctl --user restart dictation`:

```ini
[Service]
Environment=DICTATE_SCREEN=1
```

While you dictate, a helper reads the focused window, picks out up to 60 unusual
words, and hands them to Whisper as a glossary. It reads again as each phrase
starts and whenever you switch windows. Terminals give their exact text; every
other app is read by OCR on a picture of the window, so only what is visible
counts.

In a synthetic-voice test full of jargon, a glossary cut word errors from 54 to
29 of 230 and added about 30ms per phrase. That is a best case, because every
term spoken was in the glossary. The list is as long as Whisper's prompt allows;
when a window has more, repeated and recent words win. See
[docs/findings.md](docs/findings.md).

**Privacy.** The reading happens on your machine, and only while a session is
running.

- The picture and text stay in memory. They are never saved or logged; the log
  records only how many words were picked.
- Lines that mention a password, token, key or similar are skipped, along with
  the line after, and so are words that look like keys or IDs. This is a
  filter, not a guarantee.
- The extension answers only processes in `dictation.service`. That stops other
  apps from using it casually, not a malicious program already running as you.
- `DICTATE_DEBUG_DIR`, if you set it, does save your audio and what was typed.

## Configuration

Runtime settings live in the systemd unit:

```sh
systemctl --user edit dictation      # override any variable below
systemctl --user restart dictation
```

| Variable | Default | Notes |
|---|---|---|
| `DICTATE_BACKEND` | `faster-whisper` | `openvino` runs on the Intel iGPU |
| `DICTATE_OV_DEVICE` | `GPU` | `CPU` or `HETERO:GPU,CPU` also work |
| `DICTATE_MODEL` | `small.en` | For `faster-whisper`. `base.en` is ~2.6x faster, less accurate |
| `DICTATE_OV_MODEL` | `~/.local/share/voice-dictation/ov-model` | Model folder for `openvino`; `install.sh` puts `small.en` there |
| `DICTATE_MODE` | `phrase` | `single` types everything at once on stop |
| `DICTATE_VAD_GAIN` | `8` | Most the pause detector boosts a quiet mic; capped so it never clips |
| `DICTATE_VAD_THRESHOLD` | `0.35` | Raise it if phrases never end; lower it if soft words go missing |
| `DICTATE_CONTEXT` | `0` | `1` decodes each phrase with the session's last ~200 typed characters as context: better casing at phrase joins, but an early misheard name can spread |
| `DICTATE_SCREEN` | `0` | `1` takes spelling hints from the active window; see [Names and jargon](#names-and-jargon) |
| `DICTATE_VOCAB` | `~/.config/voice-dictation/vocabulary.txt` | Your own terms, one per line, always given to Whisper as spelling hints |
| `DICTATE_DEBUG_DIR` | unset | Saves each session's audio and a cut/drop/typed log here, for replaying a misheard dictation |

If the microphone clips, which another app such as Zoom or Teams can cause by raising the input volume, the daemon posts a warning once per session. It never changes the volume itself.

### Choosing a backend

| Backend | 5s phrase | Decoding | Use when |
|---|---|---|---|
| `faster-whisper` | ~1450ms | beam=5 | Accuracy matters — noisy rooms, technical terms |
| `openvino` | ~660ms | greedy | Speed matters — quiet room, everyday dictation |

**openvino is ~2.2x faster but greedy-only** — `openvino-genai` could not run
beam search on the GPU when tested (2026.2.1). In a quiet room that costs roughly one word error in
ninety; in babble it is closer to three in ninety. See
[docs/findings.md](docs/findings.md).

Once you have installed with `DICTATE_BACKEND=openvino`, switch at any time with
`dictate-backend`. Both models stay on disk, so it is just a daemon restart —
about 1s to CPU, 2s to GPU:

```sh
dictate-backend status           # which one is live
dictate-backend openvino         # switch to the iGPU
dictate-backend faster-whisper   # switch back to CPU
```

It writes a systemd drop-in at
`~/.config/systemd/user/dictation.service.d/backend.conf` rather than editing
the unit, so your choice survives re-running `install.sh`. It waits for the
daemon to actually report ready and prints the backend that loaded — so a
failed switch is visible rather than silent.

The daemon logs `Ready: <backend>` on startup, and **falls back to
`faster-whisper` automatically** if OpenVINO or its model is unavailable, so a
broken GPU stack degrades rather than breaking dictation. The GPU model runs in
its own process, so if it dies mid-session the phrase is redone on the CPU, and
the GPU comes back once there is enough free memory.

On Gen12 Intel graphics (such as Iris Xe) using the `xe` driver, Intel's OpenCL
driver leaks ~97 MB of GPU memory per phrase. `install.sh` builds a small
workaround for the dictation worker; the bug and the upstream fix are described
in [docs/upstream](docs/upstream/xe-unbind-pat-index.md).

`faster-whisper` is always installed regardless of backend — it supplies the
Silero VAD used for endpointing.

Tunables in `src/dictate-server.py`:

| Constant | Default | Notes |
|---|---|---|
| `SILENCE_MS` | `500` | Endpointing: pause that commits a phrase |
| `MAX_SEG_S` | `25` | Force a cut before Whisper's 30s window |

`--key-hold`/`--key-delay` on the ydotool call control typing speed. **Do not
raise these without reading [docs/findings.md](docs/findings.md)** — the
defaults were the single largest source of perceived latency.

## Troubleshooting

**Nothing types.** Check the daemon and the ydotool socket:

```sh
systemctl --user status dictation
ls -l /run/ydotoold/socket          # should be owned by you
journalctl --user -u dictation -e
```

**Names on screen are still misspelled.** With `DICTATE_SCREEN=1`, check that the
extension is active and the window is being read:

```sh
gnome-extensions info dictation-window@local     # State: ACTIVE
journalctl --user -u dictation | grep -E 'screen|window'
```

`screen: N words for the glossary` means it is working. If the extension isn't
found, log out and back in. OCR misses small or low-contrast text, so add
important terms to `vocabulary.txt`.

**Dropped characters or wrong capitalization in one specific app.** Raise
`--key-hold` from `1` to `5` in `type_text()`. Electron and XWayland apps
process synthetic input more slowly than native GTK.

**A "Listening" notification is stuck on screen.** It's `urgency=critical` so
it never self-expires; if the daemon was killed mid-session nothing closed it.
Dismiss it by hand.

**A phrase comes out as the same clause repeated several times.** Whisper's
repetition-loop failure mode, usually triggered by noise passing the VAD. It is
contained to that one phrase. See findings.

## Layout

```
src/dictate-server.py          resident daemon
src/screen-words.py            picks unusual words from the active window (DICTATE_SCREEN)
src/gnome-extension/           gives screen-words.py a picture of the focused window
src/xe-unbind-fix.c            GPU memory leak workaround, preloaded into the worker
bin/dictate-toggle             hotkey client
bin/dictate-backend            switch CPU <-> iGPU backend
systemd/dictation.service      user service (templated)
systemd/ydotool-override.conf  system drop-in (templated)
install.sh                     deploys all of the above
uninstall.sh                   removes it again
docs/findings.md               measurements behind every tuning decision
docs/upstream/                 driver bug report and patch for the xe team
```

## License

[MIT](LICENSE).

Note on dependencies: `ydotool` is AGPL-3.0, but it is invoked as a separate
process rather than linked, so its terms don't extend to this project. The
Python stack this actually imports — `faster-whisper`, `ctranslate2`,
`onnxruntime` — is MIT, and the Whisper models themselves are MIT.

## Requirements

Fedora with GNOME on Wayland. Reading non-terminal windows needs GNOME 50, the
version the extension is written for.

`install.sh` installs whatever is missing:

- **Dictation:** `ydotool`, `pipewire-utils`, `libnotify`, `libcanberra-gtk3`,
  `wl-clipboard`, `glib2`, `python3`, `words`
- **Window reading:** `python3-gobject`, `at-spi2-core`, `tesseract-libs`,
  `tesseract-langpack-eng`, `leptonica`
- **iGPU backend:** `intel-compute-runtime`, `intel-level-zero`,
  `oneapi-level-zero`, `gcc`
