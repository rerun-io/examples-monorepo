"""Thin CLI shim for writing a K1DEP001 depth stream (k1_stereo_qnn replay --depth-out) to an .rrd."""

import tyro

from k1_stereo.apis.depth_to_rrd import DepthToRrdConfig, main

if __name__ == "__main__":
    main(tyro.cli(DepthToRrdConfig))
