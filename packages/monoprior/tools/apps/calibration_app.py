from monopriors.gradio_ui._multiview_runtime import launch
from monopriors.gradio_ui.multiview_calibration_ui import main

demo = main()

if __name__ == "__main__":
    launch(demo)
