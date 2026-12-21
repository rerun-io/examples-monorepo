import tyro

from dataforge.apis.gsi_release import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
