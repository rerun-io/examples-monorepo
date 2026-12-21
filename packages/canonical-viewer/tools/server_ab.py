import tyro

from canonical_viewer.apis.server_ab import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
