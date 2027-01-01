"""CLI entry point for rendering saved requests without the studio service."""

import tyro

from viewnext_rerun.apis.oneshot import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config, description="Render saved requests that share one prompt, without the studio service."))
