import tyro

from handtrack.apis.eval_robocap_rtdetr import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
