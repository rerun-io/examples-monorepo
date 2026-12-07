"""The somafit-pkg check: import somafit as the conda package installs it (site-packages, not this tree) and fit once on
the CPU, as an outside repo would. Run from the workspace root: ``python packages/somafit/tests/check_installed.py``."""

import numpy as np
from assets import mano_model, soma_assets

import somafit

if __name__ == "__main__":
    assert "site-packages" in somafit.__file__, f"somafit imported from {somafit.__file__}, not from the installed package"
    fitter = somafit.HandFitter(
        "right", mano_model=mano_model("right"), soma_assets=soma_assets(download=True), fix_left_shapedirs=False, device="cpu"
    )
    frames: int = 4
    rotations = np.ascontiguousarray(np.broadcast_to(np.eye(3, dtype=np.float32), (frames, 16, 3, 3)))
    fitted = fitter.fit(np.zeros(10, dtype=np.float32), rotations, np.zeros((frames, 3), dtype=np.float32))
    assert fitted.vertices.shape == (frames, 134, 3) and np.isfinite(fitted.fit_error_mm).all(), fitted.fit_error_mm
    print(f"somafit {somafit.__file__}: CPU fit of {frames} flat right hands, fit_error_mm {np.round(fitted.fit_error_mm, 3).tolist()}")
