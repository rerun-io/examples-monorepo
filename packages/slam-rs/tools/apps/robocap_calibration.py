"""CLI shim: write or check each RoboCap cap's live calibration from the catalog."""

from slam_rs.apis import run
from slam_rs.apis.robocap_calibration import Config, main

if __name__ == "__main__":
    run(Config, main)
