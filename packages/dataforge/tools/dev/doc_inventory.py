"""Pin a dataset's raw file types, or print the overview counts (dataforge.apis.doc_inventory)."""

import tyro

from dataforge.apis.doc_inventory import Counts, Pin, main

if __name__ == "__main__":
    main(tyro.cli(Pin | Counts))
