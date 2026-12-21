"""CLI entry point for rendering a ViewNeXt studio template into Rerun."""

import tyro

from viewnext_rerun.apis.run import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config, description="Render a ViewNeXt studio template and log it to Rerun."))
