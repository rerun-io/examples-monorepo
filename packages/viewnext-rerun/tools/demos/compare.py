"""CLI entry point for scoring ViewNeXt outputs against reference renders."""

import tyro

from viewnext_rerun.apis.compare import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config, description="Compare ViewNeXt renders against reference outputs (PSNR/SSIM/LPIPS)."))
