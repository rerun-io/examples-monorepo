import tyro

from simtwin.apis.build_garments import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
