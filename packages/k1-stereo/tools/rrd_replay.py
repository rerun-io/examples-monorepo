"""Thin CLI shim for streaming stereo luma pairs from an .rrd to k1_stereo_qnn replay --x5 -."""

import tyro

from k1_stereo.apis.rrd_replay import RrdReplayConfig, main

if __name__ == "__main__":
    main(tyro.cli(RrdReplayConfig))
