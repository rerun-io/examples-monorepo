import tyro

from simtwin.apis.room_evidence import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
