"""CLI entry point for launching the Gradio + Rerun ViewNeXt web application."""

import tyro

from viewnext_rerun.apis.app import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config, description="Launch the interactive ViewNeXt Gradio + Rerun web app."))
