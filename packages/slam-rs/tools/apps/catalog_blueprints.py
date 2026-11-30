"""Publish the dataset's named SLAM blueprints."""

import tyro

from slam_rs.apis.catalog_blueprints import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
