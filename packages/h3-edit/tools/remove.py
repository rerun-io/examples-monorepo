import tyro

from h3_edit.apis.remove import RunConfig, main

if __name__ == "__main__":
    main(tyro.cli(RunConfig))
