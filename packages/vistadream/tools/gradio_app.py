import tyro

from vistadream.gradio_ui.app import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
