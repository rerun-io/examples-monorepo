"""Type stubs for the Mojo extension `_sam2_mojo` (built by the sam2-mojo-build task; see mojo/_sam2_mojo.mojo).

Takes a lietorch-mojo runtime, a scalars tuple (the raw CUDA stream) and a tuple of `(address, *shape)` tensor specs.
"""

def connected_components(runtime: object, scalars: tuple[int, ...], tensors: tuple[tuple[int, ...], ...]) -> None: ...
