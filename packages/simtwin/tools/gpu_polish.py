import tyro

from simtwin.apis.gpu_polish import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
