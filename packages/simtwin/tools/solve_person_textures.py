import tyro

from simtwin.apis.solve_person_textures import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
