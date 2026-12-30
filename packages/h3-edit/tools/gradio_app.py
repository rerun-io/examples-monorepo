import tyro

from h3_edit.gradio_ui.app import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
