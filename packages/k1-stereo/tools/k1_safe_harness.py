import tyro

from k1_stereo.apis.k1_safe_harness import SafeHarnessConfig, main

if __name__ == "__main__":
    main(tyro.cli(SafeHarnessConfig))
