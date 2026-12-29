import tyro

from posekit.multiview_people.app import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
