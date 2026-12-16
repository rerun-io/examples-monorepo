import tyro

from live_splat.apis.live_blueprint import LiveBlueprintConfig, main

if __name__ == "__main__":
    main(tyro.cli(LiveBlueprintConfig))
