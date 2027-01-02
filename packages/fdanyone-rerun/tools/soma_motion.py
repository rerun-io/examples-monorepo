import tyro

from fdanyone_rerun.apis.soma_motion import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
