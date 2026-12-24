import tyro

from monopriors.apis.memor_streaming import MemorStreamingConfig, main

if __name__ == "__main__":
    main(tyro.cli(MemorStreamingConfig))
