#!/bin/sh
live_splat_brush_link="$PIXI_PROJECT_ROOT/packages/live-splat/target/brush-src"
if [ ! -e "$live_splat_brush_link" ]; then
    mkdir -p "$PIXI_PROJECT_ROOT/packages/live-splat/target"
    ln -sfn "$CONDA_PREFIX/share/brush-src" "$live_splat_brush_link"
fi
unset live_splat_brush_link
