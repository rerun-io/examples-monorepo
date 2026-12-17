"""CLI shim for local segment preparation."""

import tyro

from gauss_surf.apis.prep_segment import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
