import tyro

from live_splat.apis.moge2_worker import WorkerConfig, main

if __name__ == "__main__":
    main(tyro.cli(WorkerConfig))
