import tyro

from h3_edit.apis.outpaint import RunConfig, main

if __name__ == "__main__":
    main(tyro.cli(RunConfig))
