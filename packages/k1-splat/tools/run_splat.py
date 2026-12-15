import tyro

from k1_splat.apis.run_splat import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
