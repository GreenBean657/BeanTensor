# btui: the interactive training UI

btui is a terminal program that lets you build and train a neural network interactively — no code required. You edit the layer stack and hyperparameters on screen, press a key to start training, and watch the loss change live. When you like the result you save it to a `.bt` checkpoint file.

## Getting it running

btui is Python on top of the C++ engine, so it needs the bindings built first (see the Python bindings section of the [README](../README.md)):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "pybind11>=3.0" numpy
cmake -B build -S . -DBUILD_PYTHON_BINDINGS=ON -DPython3_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build --target beantensor --parallel
```

Then launch it from the repo root:

```bash
python3 python/btui.py
```

If you want to train on the built-in MNIST sources, fetch the dataset first:

```bash
./fetch_mnist.sh
```

Pass `--data-dir <path>` if those files live somewhere else. If you're training on your own CSV instead, you don't need this step — the CSV source takes a path to your file.

## Your first run

1. Use the arrow keys to move around the Model panel. ENTER edits the selected layer's parameter, `a` adds a layer, `d` deletes one, `j`/`k` reorder.
2. Press TAB to reach the Params panel. Set your data source, optimizer, learning rate, epochs, and batch size the same way — ENTER to edit, ENTER again to commit. ESC cancels an edit, and committing an empty value keeps the current one.
3. Press `r` to start training.
4. `p` pauses and `s` stops cleanly — both take effect at the next batch boundary, they do not kill anything mid-step.
5. Edit things and press `r` again. The new run reuses every weight whose name and shape still matches, so tweaking a learning rate or adding a layer does not start from scratch.

## Reading the screen

- **Header**: the run state, plus `[edits pending]` when you've changed something the live run hasn't picked up yet, and `[.bt seed loaded]` after you load a checkpoint.
- **Model**: the layer stack. A `data input:` line shows the per-sample shape btui detected from your data source, and editing the first layer's input parameter pre-fills that value for you.
- **Training**: batch count and speed, the last and mean loss over the recent window, and a bar graph of the loss *change* per batch — columns above the centerline mean the loss rose, below it mean it fell. After each epoch a line prints train loss, test accuracy, and test loss.
- **Pool**: one cell per CPU worker thread. Bright cells are workers that finished tasks in the last interval (with the count); dim cells are idle. On GPU runs this panel mostly idles because the GPU does the work — watch the batches-per-second rate and the `vram` readout in the Training panel instead.

## Data sources

The Params panel offers three:

- **mnist_flat** / **mnist_nchw**: the built-in MNIST sets, flattened rows or 28×28 images. These need the IDX files from `./fetch_mnist.sh`.
- **csv**: your own data. Point the CSV path field at your file; the last column is the label by default, and the null and normalize policies let you decide how empty cells and scaling are handled. One thing to know: a CSV has no held-out half, so training and evaluation both run on the same rows.

## Using a GPU

If btui was built with a CUDA or HIP backend, set the `device` field in the Params panel to `gpu`. Data uploads to the GPU automatically and training runs there. On a CPU-only build the field stays locked to `cpu (no gpu in this build)`.

## Saving and loading

- `w` saves the last finished network to a `.bt` file. It asks for a path, whether to strip the config for sharing, and how much state to keep (weights only, weights + gradients, or the full optimizer state so training can resume exactly where it stopped).
- `W` loads a `.bt` file as starting weights for your next run.
- `L` loads a `.bt` file's *architecture* — the layer stack itself — plus any config saved with it. If the checkpoint contains full optimizer state, and you change nothing, pressing `r` resumes that training run instead of starting fresh.

## More

The maintainer behavior spec in [`docs/dev/btui.md`](dev/btui.md) covers the remaining details not included or needed for general users.
