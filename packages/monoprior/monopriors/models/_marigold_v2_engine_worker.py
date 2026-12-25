"""Process entry point of one step of the engine build (:mod:`monopriors.models.marigold_v2_engine`)."""

import sys
from pathlib import Path
from typing import cast

from monopriors.models.marigold_v2_engine import BuildStep, run_build_step

if __name__ == "__main__":
    run_build_step(cast(BuildStep, sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
