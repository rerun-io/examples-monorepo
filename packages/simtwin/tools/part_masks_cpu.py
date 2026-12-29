import tyro

from simtwin.apis.part_masks_cpu import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
