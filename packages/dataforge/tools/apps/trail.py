import tyro

from dataforge.apis.trail import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
