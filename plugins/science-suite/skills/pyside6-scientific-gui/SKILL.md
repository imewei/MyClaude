---
name: pyside6-scientific-gui
disable-model-invocation: true
description: Build PySide6 + PyQtGraph desktop apps around JAX numerics. Qt is the view layer only, computation runs off the GUI thread with signals, float64 arrays reach the plot unnarrowed, the theme follows the system light/dark palette, and Matplotlib produces publication figures. Use when writing or fixing a scientific desktop GUI, a frozen UI during fitting or simulation, or live plotting of JAX results.
---

# PySide6 Scientific GUI

## Expert Agent

- **`python-pro`**: application structure, threading, typing, packaging.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/python-pro.md`
- **`jax-pro`** (secondary): the numerics behind the view.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`

## Rules

| Concern | Rule |
|---------|------|
| Layering | Numerics module imports JAX/NumPy, never Qt. View module calls it, never computes. |
| Threading | No compile, solve or file load on the GUI thread. Workers never touch widgets; they emit signals. |
| Results | Convert to NumPy in the worker (`np.asarray` blocks until JAX finishes), send with `Signal(object)`. |
| Precision | Enable x64 first. Pass float64 to `setData`; keep `useOpenGL` off, since that path uploads float32. |
| Downsampling | `autoDownsample` and `clipToView` are off by default; turning them on is an explicit, disclosed choice. |
| Reading back | `getData()` returns display data (log mode applied); `getOriginalDataset()` returns what you passed. |
| Theme | Take colors from the widget palette and reapply them on `PaletteChange`. |
| Publication | Matplotlib `Figure` objects, no `pyplot` state, independent of the app theme. |

## Example

One file for brevity; split at the section comments into `numerics.py`, `figures.py` and `app.py`. `python app.py` opens the window; with `QT_QPA_PLATFORM=offscreen` it runs the headless self-check.

```python
import logging
import os
import sys
import tempfile
import threading
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)  # before any array is created

import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pyqtgraph as pg
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui, QtWidgets

log = logging.getLogger(__name__)


# ---- numerics.py: no Qt ----
def decay(params, t):
    amplitude, log_tau, offset = params
    return amplitude * jnp.exp(-t / jnp.exp(log_tau)) + offset


def fit_decay(t: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    if t.dtype != np.float64 or y.dtype != np.float64:
        raise TypeError(f"need float64, got {t.dtype} and {y.dtype}")
    if not (np.isfinite(t).all() and np.isfinite(y).all()):
        raise ValueError("non-finite input")
    sol = optx.least_squares(
        lambda p, data: decay(p, data[0]) - data[1],
        optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10),
        jnp.array([1.0, 0.0, 0.0]),
        args=(jnp.asarray(t), jnp.asarray(y)),
    )  # raises if the solver does not converge
    log.info("fit converged in %s steps", sol.stats["num_steps"])
    return {"params": np.asarray(sol.value), "fit": np.asarray(decay(sol.value, t))}


# ---- figures.py: no Qt ----
def export_figure(path, t, y, fit):
    fig = Figure(figsize=(3.4, 2.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(t, y, ".", ms=2, label="data")
    ax.plot(t, fit, lw=1, label="fit")
    ax.set(xlabel="t (s)", ylabel="signal")
    ax.legend()
    fig.savefig(path, dpi=600)


# ---- app.py: view only ----
class FitSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class FitJob(QtCore.QRunnable):
    def __init__(self, fit, t, y, signals):
        super().__init__()
        self.fit, self.t, self.y, self.signals = fit, t, y, signals

    def run(self):
        try:
            result = self.fit(self.t, self.y)
        except Exception as exc:  # thread boundary: report, do not lose it
            log.exception("fit failed")
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.done.emit(result)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, t, y, fit=fit_decay):
        super().__init__()
        self.t, self.y, self.fit, self.result = t, y, fit, None
        self.pool = QtCore.QThreadPool(self)
        self.signals = FitSignals(self)  # owned by the window, outlives every job
        self.signals.done.connect(self.on_done)
        self.signals.failed.connect(self.on_failed)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "t", units="s")
        self.plot.setLabel("left", "signal")
        self.data = self.plot.plot(t, y, pen=None, symbol="o", symbolSize=4)
        self.curve = self.plot.plot()
        self.button = QtWidgets.QPushButton("&Fit")
        self.button.clicked.connect(self.start_fit)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        layout.addWidget(self.plot)
        layout.addWidget(self.button)
        self.setCentralWidget(central)
        self.apply_theme()

    def start_fit(self):
        self.button.setEnabled(False)  # one job at a time
        self.statusBar().showMessage("Fitting...")
        self.pool.start(FitJob(self.fit, self.t, self.y, self.signals))

    def on_done(self, result):
        self.result = result
        self.curve.setData(self.t, result["fit"])
        self.statusBar().showMessage(f"tau = {np.exp(result['params'][1]):.6g} s")
        self.button.setEnabled(True)

    def on_failed(self, message):
        self.curve.setData([], [])  # never leave a stale fit on screen
        self.result = None
        self.statusBar().showMessage(message)
        self.button.setEnabled(True)

    def apply_theme(self):
        palette = self.palette()
        base = palette.color(QtGui.QPalette.ColorRole.Base)
        text = palette.color(QtGui.QPalette.ColorRole.Text)
        self.plot.setBackground(base)
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.setPen(text)
            axis.setTextPen(text)
        self.data.setSymbolBrush(text)
        self.data.setSymbolPen(None)
        self.curve.setPen(pg.mkPen("#ffb000" if base.lightness() < 128 else "#0050a0", width=2))

    def changeEvent(self, event):
        if event.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "curve"):
            self.apply_theme()
        super().changeEvent(event)

    def closeEvent(self, event):
        self.pool.waitForDone()
        super().closeEvent(event)


# ---- headless self-check ----
def smoke(app, t, y):
    threads = {}
    loop = QtCore.QEventLoop()

    def spy_fit(*args):
        threads["worker"] = threading.get_ident()
        return fit_decay(*args)

    class Probe(MainWindow):
        def on_done(self, result):
            threads["slot"] = threading.get_ident()
            super().on_done(result)
            loop.quit()

        def on_failed(self, message):
            super().on_failed(message)
            loop.quit()

    def run_fit(window):
        QtCore.QTimer.singleShot(60_000, loop.quit)  # timeout: assertions below then fail
        window.button.click()
        loop.exec()

    window = Probe(t, y, fit=spy_fit)
    window.show()
    run_fit(window)
    gui = threading.get_ident()
    assert threads["slot"] == gui and threads["worker"] != gui, threads

    plotted = window.curve.getOriginalDataset()[1]
    assert plotted.dtype == np.float64
    assert np.array_equal(plotted, window.result["fit"])
    assert np.allclose(np.exp(window.result["params"][1]), 1.5, rtol=0.02)

    dark = QtGui.QPalette()
    dark.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#101010"))
    dark.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#eeeeee"))
    app.setPalette(dark)
    app.processEvents()
    assert window.plot.backgroundBrush().color().name() == "#101010"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fit.pdf"
        export_figure(path, t, y, window.result["fit"])
        assert path.stat().st_size > 0

    window.y = np.where(t > 5.0, np.nan, y)  # the failure path must reach the GUI
    run_fit(window)
    assert window.result is None and window.button.isEnabled()
    assert "non-finite" in window.statusBar().currentMessage()
    window.close()
    print("smoke ok")


def main():
    logging.basicConfig(level=logging.INFO)
    app = QtWidgets.QApplication(sys.argv)
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 10.0, 500)
    y = 2.0 * np.exp(-t / 1.5) + 0.5 + 0.02 * rng.standard_normal(t.size)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        smoke(app, t, y)
        return
    window = MainWindow(t, y)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
```

## Extending

- **Continuous controls (sliders):** jobs can finish out of order. Number each request, emit the number with the result, and drop all but the newest.
- **Cancellation and progress:** a running JAX call cannot be interrupted. Run long solves as a loop of jitted chunks and check a flag between chunks.
- **Shared data:** hand workers arrays the GUI will not mutate (copy, or set `flags.writeable = False`).
- **Input checks:** for loaded files see [input validation](../jax-core-programming/references/input-validation.md).

## Checklist

- [ ] Numerics import no Qt and run without a `QApplication`
- [ ] No widget access from a worker; errors reach the GUI
- [ ] Plotted arrays are float64 and complete
- [ ] Both light and dark palettes are readable
- [ ] Headless self-check passes with `QT_QPA_PLATFORM=offscreen`
