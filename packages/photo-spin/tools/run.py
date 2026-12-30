import tyro

from photo_spin.apis.run import RunConfig, main

if __name__ == "__main__":
    main(tyro.cli(RunConfig))
