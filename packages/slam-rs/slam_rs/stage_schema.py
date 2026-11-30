"""Recording paths and shared styling for the stage diagnostics."""

MAP = "/world/runs/slam_rs"
"""The final run and the back end's map, beside the dataset's own ``/world/runs/gt`` (the catalog layer's ``slam_rs``)."""
VIO = "/world/runs/slam_rs_vio"
"""The raw causal VIO run (the catalog layer's ``slam_rs_vio``)."""
MAP_FRAME = f"{MAP}/framing"
STATS = "/stats/slam"
EVENTS = f"{STATS}/events"
CAUSAL_COLOR = (101, 171, 255)
CORRECTED_COLOR = (255, 187, 89)
FINAL_COLOR = (101, 227, 149)
AXIS_COLORS = ((246, 99, 99), (106, 221, 126), (101, 171, 255))
TEXTURED_FRUSTUM_DEPTH_M = 0.10
