# btui — the interactive training TUI

`python/btui.py` is a standalone interactive training TUI over the `beantensor` bindings: a stdlib-curses front-end (imported lazily, so the module loads in terminal-less environments) plus a curses-free run core. Launch it with `python3 python/btui.py` (`--data-dir` overrides the MNIST directory). v1 trains in Float32 only, on CPU always and on GPU when the build has a backend — availability is probed once at startup with a tiny tensor move.

## Panels

- **Header**: run state, `[edits pending]` once the spec or config diverges from the live run, `[.bt seed loaded]` after a `W` or `L` load.
- **Model**: the layer stack, each layer's constructor params editable in place. A `data input:` line shows the detected per-sample shape (`784` for mnist_flat, `(1, 28, 28)` for mnist_nchw, the feature count for CSV, `unknown` when detection fails); editing the first layer's input param pre-fills that value into the edit form.
- **Params**: data source (`mnist_flat`, `mnist_nchw`, `csv`), data dir, CSV path, CSV null and normalize policies (mapped onto `CsvOptions`), train/test row caps, optimizer (`adam`, `sgd`), lr/beta1/beta2/eps, epochs, batch, seed, and device.
- **Training**: batch count and rate, last/mean loss over a bounded window with a vertical bar graph, and the per-epoch train/test line.
- **Pool**: the CPU worker grid with status tags and counters (see
  [dashboard.md](dashboard.md)).

Below them sit a two-line log strip and a footer showing the help line or the active edit form.

## Keys

- Arrows move the selection (LEFT/RIGHT walk a layer's params), TAB switches Model/Params focus, ENTER edits the selected field.
- `a` adds a layer (one prompt per param; an empty commit keeps the default), `d` deletes the selected layer, `j`/`k` move it down/up one slot.
- `r` starts or restarts the run, `p` pauses/resumes at a batch boundary, `s` requests a stop, `q` quits.
- `w` saves the last finished net to a `.bt` checkpoint. The form asks for a path, then `strip for sharing? (y/n)` — `y` writes a recipient-safe copy with weights only, no gradients, moments, or config metadata — then the checkpoint level. The file also carries the current config as key=value metadata.
- `W` loads a `.bt` checkpoint as seed weights only.
- `L` imports a checkpoint's architecture: the model stack is replaced with the file's layers, and when the file carries config metadata the settings that parse are restored. Unknown layer types are rejected with a log error; unknown config keys are ignored.
- Footer forms accept text with BACKSPACE editing; an empty commit keeps the current value, ESC cancels.

## Run semantics

Edits made while a run is live are flagged pending and take effect when `r` restarts: the live run stops and the new run rebuilds from the current spec and config. A restart reuses weights from the last finished net — every parameter matching by name and shape is copied over, everything else reinitializes. BatchNorm running statistics are module state, not named parameters, and do not carry. The copy is host-mediated, so it works across devices.

`r` refuses shape-incompatible runs before any engine call: the first layer's input rank is checked against the data source, and a mismatch logs the shape contract instead of the engine's raw rank error. Flatten accepts any input rank.

Resume after an `L` import: while the spec is clean, the loaded module trains directly — a Full checkpoint's Adam moments and step counters survive, so it's a true resume. Any spec edit marks it dirty and the next run rebuilds and re-seeds. Resume also requires the checkpoint to already live on the target device: Adam moments do not move with `Tensor.to`, so a CPU checkpoint resumed onto GPU is rebuilt and re-seeded instead.

Stop and pause both land at batch boundaries, and the loaders keep the ragged final batch (`drop_last=false`). Data-source behavior — CSV loading rules, GPU upload, and the `vram` readout — is covered in the usage guide, [`../btui.md`](../btui.md).

## Headless mode

`python3 python/btui.py --headless <keys-file>` replays a scripted session — one event per line (named keys, `TYPE:<text>` for literal strings, `SET:<slug>=<value>` for config fields routed through the same validators, `#` comments) — and prints the final screen text to stdout. The exit code is nonzero when the run failed or a force quit left the training thread live, so headless CI never reports success after a failed run. The screen backend is dependency-injected: `BufferScreen` is a plain string grid implementing the curses subset, so the UI and its tests run without a terminal.
