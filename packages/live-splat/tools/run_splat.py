import tyro

from live_splat.apis.run_splat import RunSplatConfig, main

if __name__ == "__main__":
    main(tyro.cli(RunSplatConfig))
