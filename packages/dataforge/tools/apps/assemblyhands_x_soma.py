import tyro

from dataforge.apis.assemblyhands_x_soma import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
