# Scene Data Contract — `form_hoi_office`

Authored object programs live here as **scene data** (not library code under `simtwin/`), following SimNet++ (Sec. 3.1) and `BRIEF.md`.

## Object Program Interface (`objects/<design_id>.py`)

Each file runs inside Blender 5.2.2 LTS (`--background --factory-startup`) on CPU and exports:

```python
def build(params: dict[str, object]) -> dict[str, object]:
    """Create mesh objects in the active Blender scene in local Z-up frame (bottom at z=0).

    Returns a dictionary:
      - "visual_objects": list[bpy.types.Object]  # all visible meshes (with Principled BSDF materials)
      - "collider_parts": list[dict]              # [{"name": str, "part_name": str, "objects": list[bpy.types.Object]}]
      - "joints": list[dict]                      # optional JointSpec dicts (name, kind, parent_part, child_part,
                                                  #   axis, anchor_m, range_min, range_max, initial_value, damping, frictionloss)
      - "material": dict                          # PhysicalMaterial dict (substance, density_kg_m3, friction_sliding, reason)
      - "mass_kg": float                          # positive mass in kg
      - "surface_origin": str                     # "observed" | "inferred" | "mixed"
    """
```

## Rules for Object Authors (Blender 5.2.2 LTS)

1. Build in **local Z-up metres**, with the object resting on `z = 0` (so placing it at `pose_pos_m = (x, y, z_support)` puts it squarely on the floor or tabletop without penetration).
2. Use `mat = bpy.data.materials.new(name)` (in Blender 5.2 `mat.use_nodes = True` emits a deprecation warning but still works; check `if not mat.use_nodes: mat.use_nodes = True` or access `mat.node_tree` directly). Set `Principled BSDF` inputs: `"Base Color"` (RGBA), `"Roughness"`, `"Metallic"`, optional `"Alpha"` / `"Emission Color"` / `"Emission Strength"`.
3. Every object in `"collider_parts"` should be a clean solid part (the compiler takes the convex hull of each collider part's merged mesh so every MuJoCo collider is guaranteed watertight with positive volume and valid inertia). Keep collider parts decomposed (e.g. tabletop + 4 legs, NOT one giant bounding box over a table!) so chairs/PCs fit underneath tables without interpenetration!
4. Instance placement specs live in `specs_*.json` (merged by `scene_compile.py`):
   ```json
   {
     "instances": [
       {
         "object_id": "office_chair_01",
         "design_id": "office_chair",
         "category": "office_chair",
         "pose_pos_m": [2.07, 3.55, 0.0],
         "yaw_rad": 2.31,
         "movable": true,
         "params": {}
       }
     ]
   }
   ```
   `pose_pos_m` is in canonical Z-up `room` frame (`floor z = 0`, `wall_yaw_rad = 0.755 rad`).
