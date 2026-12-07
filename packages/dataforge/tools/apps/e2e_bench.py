import tyro

from dataforge.apis.e2e_bench import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
