import tyro

from dataforge.apis.form_hoi_check import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
