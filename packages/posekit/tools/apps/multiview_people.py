import tyro

from posekit.apis.multiview_people import MultiviewPeopleConfig, main

if __name__ == "__main__":
    main(tyro.cli(MultiviewPeopleConfig))
