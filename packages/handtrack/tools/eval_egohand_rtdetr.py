"""CLI shim: score EgoHand RT-DETR detectors on the RT-DETR hold-out (handtrack.apis.eval_egohand_rtdetr)."""
import tyro

from handtrack.apis.eval_egohand_rtdetr import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
