import tyro

from dataforge.apis.robocap_phone_blueprint import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
