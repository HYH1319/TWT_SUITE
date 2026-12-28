# -*- coding: utf-8 -*-
"""Nuitka entry for the single multi-frequency RVEA optimizer GUI (v1.0.1)."""
import os
import sys
import time
import traceback
import multiprocessing as mp

if "--smoke-test" in sys.argv:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_HERE = os.path.dirname(os.path.abspath(__file__))
if "__compiled__" in globals():
    # onefile: Numba's JIT source files are in a disposable temp directory.
    os.environ["TWT_NUMBA_CACHE"] = "0"
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numba_stdlib_deps as _numba_stdlib_deps  # noqa: F401
# The @njit physics module is shipped as source data; make Nuitka see the
# third-party modules that source module imports at runtime.
import numba.core.config as _numba_config  # noqa: F401
from scipy.integrate import solve_ivp as _nuitka_solve_ivp  # noqa: F401
from scipy.special import (  # noqa: F401
    iv as _nuitka_iv,
    kv as _nuitka_kv,
    jv as _nuitka_jv,
)
import PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VU_GUI as gui
import PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VU_CORE as core


def _runtime_dirs():
    """Return (app_dir, resource_dir, onefile)."""
    c = globals().get("__compiled__")
    onefile = bool(c is not None and getattr(c, "onefile", False))
    if c is not None or getattr(sys, "frozen", False):
        app_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    else:
        app_dir = _HERE
    resource_dir = os.path.dirname(os.path.abspath(__file__)) if onefile else app_dir
    return app_dir, resource_dir, onefile


def _configure_gui(app_dir, resource_dir=None):
    external = os.path.join(
        app_dir, "configUDF", "OPT", "twt_RVEA_config_MUTIL.json")
    bundled = os.path.join(
        resource_dir or app_dir, "configUDF", "OPT",
        "twt_RVEA_config_MUTIL.json")
    gui.CONFIG_FILE = external if os.path.exists(external) else bundled


def _smoke_test():
    """Offscreen GUI startup + config + a one-generation RVEA worker JIT check."""
    from PyQt5.QtWidgets import QApplication
    import numpy as np

    app_dir, resource_dir, _onefile = _runtime_dirs()
    log_path = os.path.join(app_dir, "rvea_exe_smoke_test.log")
    lines = []

    def log(msg):
        lines.append(str(msg))

    code = 1
    try:
        _configure_gui(app_dir, resource_dir)
        log("app_dir=%s" % app_dir)
        log("numba_disable_jit=%s" % _numba_config.DISABLE_JIT)
        log("config_file=%s exists=%s"
            % (gui.CONFIG_FILE, os.path.exists(gui.CONFIG_FILE)))
        app = QApplication(sys.argv[:1])
        app.setStyle("Fusion")
        win = gui.MainWindow()
        log("window_title=%s" % win.windowTitle())
        log("unimodal=%s fill_population=%s" % (
            win.edit_rc_basic.get("单峰周期约束 [推荐开启]:"),
            win.edit_rc_basic.get("补满空参考向量槽位 [推荐开启]:")))
        freqs = win.edit_freq.get_freqs()
        log("freqs=%s" % [
            (fp.freq, fp.loss_perunit) for fp in (freqs or [])])
        collected = win._collect_all()
        if collected is None:
            raise RuntimeError("GUI parameter collection failed")
        fixed, freqs, cfg, bounds, init_p = collected

        # One tiny generation with two workers exercises the packaged Numba JIT
        # in the actual multiprocessing worker processes.
        cfg.n_partitions = 2
        cfg.max_iter = 1
        cfg.workers = 2
        coeffs = core.Coeffs(vpc=fixed.vpc_coeff, kc=fixed.kc_coeff)
        optimizer = core.RVEAOptimizer(fixed, freqs, coeffs, bounds, cfg)
        t0 = time.time()
        result = optimizer.run(initial_p=init_p)
        if result is None:
            raise RuntimeError("RVEA returned None")
        best = float(np.max(np.sum(result.pareto_F, axis=1))) if len(result.pareto_F) else float("nan")
        log("rvae_smoke elapsed=%.1fs pareto=%d best_total=%.3f"
            % (time.time() - t0, result.n_solutions, best))
        log("SMOKE_OK")
        code = 0
    except Exception:
        log("SMOKE_FAILED")
        log(traceback.format_exc())
    finally:
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass
    return code


def main():
    if "--smoke-test" in sys.argv:
        sys.exit(_smoke_test())
    from PyQt5.QtWidgets import QApplication
    app_dir, resource_dir, _onefile = _runtime_dirs()
    _configure_gui(app_dir, resource_dir)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = gui.MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    mp.freeze_support()
    main()
