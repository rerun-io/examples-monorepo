import tyro

from k1_splat.apis.adapt_tartanair import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
