import tyro

from dataforge.apis.form_hoi_floor import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
