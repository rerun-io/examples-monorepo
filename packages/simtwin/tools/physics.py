import tyro

from simtwin.apis.physics import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
