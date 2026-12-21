import os
import sys

from dataforge import forkserver

if __name__ == "__main__":
    # The convert workers' forkserver starts first and imports the converter while this process imports the command; it
    # imports this file as its main module, so the command's own imports stay below.
    forkserver.start(["dataforge.apis.ingest_worker"])  # dataforge.apis.ingest.PRELOAD
    from dataforge.apis.ingest import cli, main

    main(cli(sys.argv[1:]))
    # Every layer, registration and timing record is in place when main returns; tearing down the pools costs time for nothing.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
