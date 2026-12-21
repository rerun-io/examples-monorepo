import tyro

from dataforge.apis.tier import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
