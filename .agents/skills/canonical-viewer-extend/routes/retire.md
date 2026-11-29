# Retire a format

Re-registration does not transcode a recording: write new layers and leave every registered `.rrd` untouched.

1. Inventory: the format's descriptors in real recordings and catalog layers, the blueprints and pages that name it,
   and the producers outside the monorepo that still write it.
2. Write replacement layers with the current producer and read them back in `rerun-canonical`.
3. Record a disposition for each legacy file that stays.
4. Remove the code: the reverse of [crate.md](crate.md) (or of the visualizer alone), goldens included. Precedent:
   PR #855 removed the standalone viewers and kept their formats.

Done: every recording that holds the format is converted or has a recorded disposition, and no blueprint, page or
producer still names it.
