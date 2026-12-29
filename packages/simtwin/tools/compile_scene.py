import tyro

from simtwin.apis.compile_scene import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
