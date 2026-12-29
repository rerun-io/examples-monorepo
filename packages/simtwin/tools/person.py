import tyro

from simtwin.apis.person import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
