# -*- coding: utf-8 -*-
"""Numba/onefile runtime dependencies for the Sheet-Beam TWT GUI entries.

The ``@njit`` solver is shipped as source data so it can be JIT-compiled at
runtime.  This module is imported by each GUI before that solver is loaded and
makes the runtime/stdlib imports visible to Nuitka as well.
"""

import os
import shutil
import sys

if "__compiled__" in globals():
    # Onefile extracts the solver into a disposable directory; concurrent
    # workers must not share Numba's disk cache there.
    os.environ["TWT_NUMBA_CACHE"] = "0"


def prepare_onefile(entry_dir):
    """Extract bundled config folders beside the exe and use that directory.

    The GUI tools use relative ``config`` / ``configUDF`` paths.  Keeping
    those folders beside the executable preserves their normal editable
    workflow while the executable itself remains a one-file release.
    """
    app_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    for name in ("config", "configUDF"):
        src = os.path.join(entry_dir, name)
        dst = os.path.join(app_dir, name)
        if os.path.isdir(src) and not os.path.exists(dst):
            try:
                shutil.copytree(src, dst)
            except Exception:
                pass
    try:
        os.chdir(app_dir)
    except Exception:
        pass

# Static imports: Nuitka must see these although the Numba solver itself is
# excluded from compilation and shipped as source data.
import numba_stdlib_deps as _numba_stdlib_deps  # noqa: F401
import numba.core.config as _numba_config  # noqa: F401
from scipy.integrate import solve_ivp as _nuitka_solve_ivp  # noqa: F401
from scipy.special import (  # noqa: F401
    iv as _nuitka_iv,
    kv as _nuitka_kv,
    jv as _nuitka_jv,
)
