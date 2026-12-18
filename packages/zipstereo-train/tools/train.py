"""Thin CLI shim for ZipDepthStereo training."""

import tyro

from zipstereo_train.apis.train import TrainConfig, main

if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
