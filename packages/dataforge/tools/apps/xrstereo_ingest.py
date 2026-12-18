"""Thin CLI shim for streaming shard-by-shard XRStereo ingest."""

import tyro

from dataforge.apis.xrstereo_ingest import XRStereoIngestConfig, main

if __name__ == "__main__":
    main(tyro.cli(XRStereoIngestConfig))
