"""Fit the bodies of a saved request: ``fit_clip.py --help``."""

import tyro

from mamma.apis.fit_clip import FitClipConfig, main

if __name__ == "__main__":
    main(tyro.cli(FitClipConfig))
