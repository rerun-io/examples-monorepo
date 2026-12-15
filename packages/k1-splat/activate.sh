#!/bin/sh
# Link the patched Brush source at the Cargo path shared by prod and dev.
k1_splat_brush_link="$PIXI_PROJECT_ROOT/packages/k1-splat/target/brush-src"
if [ ! -e "$k1_splat_brush_link" ]; then
    mkdir -p "$PIXI_PROJECT_ROOT/packages/k1-splat/target"
    ln -sfn "$CONDA_PREFIX/share/brush-src" "$k1_splat_brush_link"
fi
unset k1_splat_brush_link
