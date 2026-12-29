import argparse
import os
import signal
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers.models.sam3 import Sam3Model, Sam3Processor

# Use the sibling locked Python environment's HDF5 bindings.
sys.path.extend([str(Path(__file__).resolve().parents[1]), str(Path(sys.prefix).parent / "simtwin-dev/lib/python3.12/site-packages")])
from simtwin.part_masks import VIEWS, run


class Sam:
    model_id = "facebook/sam3"

    def __init__(self, device):
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.check()
        self.processor = Sam3Processor.from_pretrained(self.model_id, local_files_only=True)
        self.model = Sam3Model.from_pretrained(self.model_id, local_files_only=True, dtype=self.dtype).eval().to(device)
        self.tokens = [
            self.processor(text=p, return_tensors="pt").to(device)
            for p in ("face and skin and hands", "hair", "shirt or top", "pants or trousers", "shoes or sneakers", "eyeglasses")
        ]

    def check(self):
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            if max(total - free, torch.cuda.max_memory_reserved()) > 22000 * 2**20:
                raise SystemExit("VRAM limit exceeded")

    @torch.inference_mode()
    def __call__(self, rgb, *_args):
        self.check()
        pixels = self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device, self.dtype)
        vision = self.model.get_vision_features(pixel_values=pixels)
        parts = {}
        for i, tokens in enumerate(self.tokens, 1):
            result = self.model(vision_embeds=vision, input_ids=tokens.input_ids, attention_mask=tokens.attention_mask)
            masks = self.processor.post_process_instance_segmentation(result, threshold=0.25, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0][
                "masks"
            ]
            if len(masks):
                parts[i] = masks.bool().any(0).cpu().numpy()
            self.check()
        print(parts.keys(), flush=True)
        return parts


def timeout(*_args):
    raise SystemExit("SAM deadline exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-seconds", type=int, default=840)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    parser.add_argument("--episodes", nargs="+", choices=["main", "transfer"], default=["main", "transfer"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.max_seconds)
    torch.set_num_threads(3)
    run(args.out, Sam(args.device), args.episodes, args.views, args.max_frames)
