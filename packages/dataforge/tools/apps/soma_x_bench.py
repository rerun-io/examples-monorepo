import tyro

from dataforge.apis.soma_x_bench import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
