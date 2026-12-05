"""CLI shim: fine-tune the EgoHand RT-DETR hand detector (handtrack.apis.train_egohand_rtdetr)."""
import tyro

from handtrack.apis.train_egohand_rtdetr import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
