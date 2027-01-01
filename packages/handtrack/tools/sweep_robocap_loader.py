import tyro

from handtrack.apis.sweep_robocap_loader import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
