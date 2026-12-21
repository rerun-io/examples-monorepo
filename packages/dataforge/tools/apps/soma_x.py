import os
import sys

import tyro

from dataforge.apis.soma_x import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
    # Every layer and timing record is in place when main returns; tearing down torch, CUDA and py-soma-x took ~1 s more.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
