# Training dashboard internals

`BeanTensor::Helpers::Dashboard` (`Helpers/Dashboard/Dashboard.h`) draws a fixed-geometry frame on stderr while training runs: a header strip, a Training box (batch count and rate, latest/mean loss over a bounded ring with a sparkline, epoch line), a Pool box (the worker grid with OWN/STEAL/HELP/WAIT colors, counters, and stuck-flagging, reusing `PoolMonitor::render_pool_body`), and a footer. The training thread feeds it; it only observes engine state, never participates in it. btui reuses the same worker-status tags for its Pool panel (see [btui.md](btui.md)), though its graphs use vertical eighth-block bars instead of the dashboard's horizontal ramp.

Activation is TTY-gated: the dashboard is active only when fd 2 is a TTY and the run allows it. Otherwise it is fully inert — no render thread, `report_batch`/`report_epoch` are no-ops, the sink is untouched — so CI and piped output are byte-identical to running without it.

The feed API is `report_batch(loss)` and `report_epoch(epoch, epochs, train_mean_loss, test_accuracy, test_mean_loss)`; the Python binding exposes the same surface as `bt.Dashboard`. The per-batch loss read syncs that batch, so dashboard mode is a watching mode, not a benchmarking mode, and the demos only pay it while the dashboard is live. `--no-dashboard` restores the exact old pipeline.

While active, one render thread (never a pool worker) redraws at `refresh_hz` (default 2 Hz), reading the pool only through `PoolMonitor`'s snapshot API and never calling `sync()`. Each tick rewrites the whole frame in place. `stop()` is idempotent, joins the thread, and leaves the last frame on screen; the deferred epoch history and final summary print below it. In dashboard mode the demos hold their epoch lines and failure diagnostics until after `stop()` so they print in order.

A terminal narrower than 76 cells, or shorter than the frame plus 2, gets one "terminal too small" notice and the dashboard goes render-inert for the run — no partial frames — while reports keep recording.
