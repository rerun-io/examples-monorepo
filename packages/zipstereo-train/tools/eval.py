"""Thin CLI shim for ZipDepthStereo / LAS2-S K1 evaluation."""

import tyro

from zipstereo_train.apis.eval import EvalConfig, main

if __name__ == "__main__":
    main(tyro.cli(EvalConfig))
