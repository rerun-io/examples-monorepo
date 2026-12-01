import tyro

from handtrack.apis.prune_expansions import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
