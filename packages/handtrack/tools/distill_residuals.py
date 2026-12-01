import tyro

from handtrack.apis.distill_residuals import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
