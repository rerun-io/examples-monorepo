"""Thin CLI shim over `k1_splat.apis.live_blueprint`."""

import tyro

from k1_splat.apis.live_blueprint import LiveBlueprintConfig, main

if __name__ == "__main__":
    main(tyro.cli(LiveBlueprintConfig))
