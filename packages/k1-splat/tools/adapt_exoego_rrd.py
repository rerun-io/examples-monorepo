"""Thin CLI shim over `k1_splat.apis.adapt_exoego_rrd`."""

import tyro

from k1_splat.apis.adapt_exoego_rrd import AdaptExoegoConfig, main

if __name__ == "__main__":
    main(tyro.cli(AdaptExoegoConfig))
