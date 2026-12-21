import tyro

from dataforge.apis.check_paths import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
