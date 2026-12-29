import tyro

from simtwin.apis.build_person_page import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
