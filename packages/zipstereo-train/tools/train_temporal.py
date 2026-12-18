"""Thin Tyro CLI shim for Stage (c) ZipDepthStereoTemporal training."""

import tyro

from zipstereo_train.apis.train_temporal import TrainTemporalConfig, main

if __name__ == "__main__":
    main(tyro.cli(TrainTemporalConfig))
