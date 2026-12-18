"""Thin CLI shim for K1 ONNX + QNN HTP v73 export."""

import tyro

from zipstereo_train.apis.export_k1 import ExportK1Config, main

if __name__ == "__main__":
    main(tyro.cli(ExportK1Config))
