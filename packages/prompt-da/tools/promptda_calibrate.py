import tyro

from rerun_prompt_da.apis.promptda_calibrate import PromptDACalibrateConfig, main

if __name__ == "__main__":
    main(tyro.cli(PromptDACalibrateConfig))
