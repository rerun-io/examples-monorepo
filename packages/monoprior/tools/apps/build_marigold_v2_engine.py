import tyro

from monopriors.apis.build_marigold_v2_engine import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
