# -*- coding: utf-8 -*-
"""Nuitka build entry for the accelerated TWT guided optimizer (v1.2.1)."""
import os
import sys
import time
import shutil
import traceback
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
# In a Nuitka onefile build this is the temporary extracted resource directory.
if "__compiled__" in globals():
    # The Numba-using module is shipped as source data and JITs at runtime;
    # avoid Numba disk-cache races in the temporary onefile directory.
    os.environ["TWT_NUMBA_CACHE"] = "0"
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Numba/llvmlite are shipped as source data (see build command); import all
# stdlib modules they need first, so Nuitka freezes those support modules.
import numba_stdlib_deps as _numba_stdlib_deps

# Force Nuitka to follow/include the Numba runtime. The Numba-decorated physics
# module itself is shipped as source data (see build command) so it can JIT at runtime.
import numba.core.config as _numba_config

# The excluded source module imports these at runtime; without a static import
# here Nuitka cannot see them (scipy.integrate was missing in the first build).
from scipy.integrate import solve_ivp as _nuitka_solve_ivp
from scipy.special import (
    iv as _nuitka_iv,
    kv as _nuitka_kv,
    jv as _nuitka_jv,
)

import GUIDED_OPT_CORE as core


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


def _self_test():
    """Run a short step-1 design (uses multiprocessing) and write a log next to the exe."""
    from GUIDED_OPT_CORE import DispersionTable, GuideParams, GuidedEngine, SweepEngine
    exe_dir, resource_dir, _ = _runtime_dirs()
    log_path = os.path.join(exe_dir, "exe_self_test.log")
    lines = []

    def log(msg):
        lines.append(str(msg))

    sw = None
    t0 = time.time()
    code = 1
    try:
        cfg = DispersionTable.find_latest_main_config(resource_dir)
        log("exe_dir=%s" % exe_dir)
        log("resource_dir=%s" % resource_dir)
        log("config=%s" % cfg)
        if not cfg:
            raise RuntimeError("config/TWT_Config_*.json not found in distributed resources")
        table, fixed, prec = DispersionTable.from_main_config(cfg)
        log("table=%d points %.3f~%.3f GHz precision=%s"
            % (len(table.rows), table.f_min, table.f_max, prec))
        params = GuideParams(
            I=0.34, V_init=37550.0, p_init=[1.62, 1.62, 1.62],
            N_init=[18, 1, 36], w=0.26, t=0.26, Fn_K=1.45,
            loss_attu=40.0, section_seg_idx=[1],
            vpc_coeff=0.8, kc_coeff=1.0, precision=prec,
            A=93.0, C=99.0, Gneed=30.0, lin_margin=30.0,
            Pin_lin=1e-4, Pin_op=1.0,
            n_partitions=3, max_iter=1, workers=2, seed=2024,
            final_step=1.0, unimodal=True, normal_chunk_len=6,
            interaction_lock_idx=[0, 4],
            bounds_lo=0.8, bounds_hi=1.15,
        ).normalize()
        eng = GuidedEngine(table, params, log_cb=log)
        sw = SweepEngine(params.workers)
        sw.start()
        eng.step1_design(sw)
        st = eng.state
        log("step1 N0=%s N0_total=%s Ve0=%.3f gmax=%.3f target=%.3f"
            % (st.N0_vector, st.N0_total, st.Ve0, st.lin_gmax, st.target_lin))
        log("warnings=%s" % (st.warnings,))
        log("step1 elapsed %.1fs" % (time.time() - t0))
        # Compile-time smoke check for the interaction-lock feature + step③.
        eng.step2_check_band(sw)
        eng.step3_discretize(sw)
        log("N9=%s fixed9=%s interaction_lock_idx=%s locked9=%s"
            % (st.N9, st.fixed9, st.interaction_lock_idx, st.locked9))
        if (st.interaction_lock_idx != [0, 4]
                or st.locked9 != sorted(set(st.fixed9) | {0, 4})):
            raise RuntimeError("interaction lock smoke check failed")
        log("step3 split_pass=%s elapsed %.1fs"
            % (st.split_pass, time.time() - t0))
        log("SELFTEST_OK")
        code = 0
    except Exception:
        log("SELFTEST_FAILED")
        log(traceback.format_exc())
    finally:
        if sw is not None:
            try:
                sw.close()
            except Exception:
                pass
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass
    return code


def main():
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    from GUIDED_OPT_UI import run
    import GUIDED_OPT_UI as ui
    if "__compiled__" in globals():
        app_dir, resource_dir, onefile = _runtime_dirs()
        ui.HERE = resource_dir
        ui.set_runtime_dirs(app_dir, resource_dir)
        results_dir = os.path.join(app_dir, "GUIDED_Results")
        try:
            os.makedirs(results_dir, exist_ok=True)
            probe = os.path.join(results_dir, ".write_test")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
        except Exception:
            base = os.environ.get("LOCALAPPDATA") or app_dir
            results_dir = os.path.join(base, "TWT_GUIDED_OPT", "GUIDED_Results")
            os.makedirs(results_dir, exist_ok=True)
        ui.RESULTS_DIR = results_dir
        ui.UI_CONFIG_PATH = os.path.join(results_dir, "guided_ui_config.json")
        if not os.path.exists(ui.UI_CONFIG_PATH):
            seed = os.path.join(resource_dir, "GUIDED_Results", "guided_ui_config.json")
            if os.path.exists(seed):
                shutil.copyfile(seed, ui.UI_CONFIG_PATH)
    run()


if __name__ == "__main__":
    mp.freeze_support()
    main()
