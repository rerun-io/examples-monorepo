import tyro

from k1_stereo.apis.eval_depth import EvalDepthConfig, main

if __name__ == "__main__":
    main(tyro.cli(EvalDepthConfig))
