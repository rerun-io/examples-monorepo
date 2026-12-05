"""CLI shim: export a fine-tuned EgoHand RT-DETR checkpoint to posekit's hand_detector.onnx (handtrack.apis.export_egohand_rtdetr)."""
import tyro

from handtrack.apis.export_egohand_rtdetr import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
