"""CLI entry point for downloading pinned ViewNeXt model weights."""

import tyro

from viewnext_rerun.apis.download import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config, description="Download pinned ViewNeXt model weights into $VIEWNEXT_MODELS."))
