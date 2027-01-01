import tyro

from studiorecon.apis.benchmark import BenchmarkConfig, main

if __name__ == "__main__":
    main(tyro.cli(BenchmarkConfig))
