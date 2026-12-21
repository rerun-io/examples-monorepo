import tyro

from handtrack.apis.hand_stats_layer import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
