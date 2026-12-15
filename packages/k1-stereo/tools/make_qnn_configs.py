import tyro

from k1_stereo.apis.make_qnn_configs import MakeQnnConfigsConfig, main

if __name__ == "__main__":
    main(tyro.cli(MakeQnnConfigsConfig))
