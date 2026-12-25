import tyro

from monopriors.apis.marigold_v2_inference import MarigoldV2Config, marigold_v2_from_img

if __name__ == "__main__":
    marigold_v2_from_img(tyro.cli(MarigoldV2Config))
