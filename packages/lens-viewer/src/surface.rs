//! The lens's image surface: where a camera's image lies in 3D.
//!
//! Through a lens each pixel looks along its own ray. The surface is the image's pixels that the lens can unproject,
//! as a triangle mesh of unit rays (camera frame: x right, y down, z forward) with each vertex's image position. The
//! 3D image scales it to the pinhole's image-plane distance and textures it with the frame; the lens frustum draws
//! its border ([`Surface::rims`]).
//!
//! It covers the hull of the texel centres, `[0.5, W - 0.5] x [0.5, H - 0.5]` in Rerun image coordinates, so
//! bilinear sampling inside it never reaches past the image's edge texels (the stock mesh sampler repeats).
//!
//! A quadtree over that rectangle: a cell whose corners, edge midpoints and centre all unproject is drawn once the
//! image position its triangles show lies within [`TOLERANCE_PX`] of where the lens puts that point (checked at each
//! triangle's centroid and edge midpoints), and halved otherwise; a cell the lens's domain cuts is halved down to
//! [`RIM_CELL_PX`], where each cut edge is bisected to the last pixel that unprojects and the part inside is drawn.
//! A cell is a fan around its centre through its corners and the corners of finer neighbours on its edges, so no
//! edge has a vertex on one side only (no cracks).

use std::collections::{HashMap, HashSet};

use glam::{DVec2, DVec3, UVec3, Vec3};

use crate::contract::Lens;

/// Largest distance, in image pixels, between where a drawn surface point shows the image and where the lens puts
/// that point.
pub const TOLERANCE_PX: f64 = 0.1;

/// Cells along the image's longer side before refinement: fine enough that a domain feature (an image circle inside the
/// sensor, a corner) spans several cells.
const BASE_CELLS: f64 = 64.0;
/// The finest cell, in image pixels: where the lens's domain cuts a cell, it is drawn to within this of its edge, and
/// refinement for [`TOLERANCE_PX`] stops here.
pub const RIM_CELL_PX: f64 = 1.0;
/// Halvings of a cut edge when its last valid pixel is searched: 2^-40 of at most a pixel.
const EDGE_BISECTIONS: u32 = 40;
/// The largest image side the surface is built for. A logged resolution is data: one past this (or not finite) is
/// reported instead of meshed, so a corrupt `Pinhole:resolution` cannot exhaust memory or overflow the lattice.
pub const MAX_IMAGE_SIDE: f64 = 16_384.0;

/// Why an image size has no surface.
pub(crate) fn check_size(size: [f64; 2]) -> Result<(), String> {
    if size
        .iter()
        .all(|s| s.is_finite() && *s >= 1.0 && *s <= MAX_IMAGE_SIDE)
    {
        Ok(())
    } else {
        Err(format!(
            "image size {size:?} is outside 1..={MAX_IMAGE_SIDE} pixels a side; no lens surface is drawn"
        ))
    }
}

/// A lens's image surface (see the module docs).
#[derive(Debug)]
pub struct Surface {
    /// Unit ray of each vertex, camera frame (x right, y down, z forward).
    pub rays: Vec<Vec3>,
    /// Rerun image position of each vertex (pixel `(i, j)` covers `[i, i + 1] x [j, j + 1]`).
    pub pixels: Vec<DVec2>,
    /// Triangles, indices into [`Self::rays`], all wound the same way.
    pub triangles: Vec<UVec3>,
    /// The surface's border: closed loops of vertex indices, in winding order.
    pub rims: Vec<Vec<u32>>,
    /// Whether the surface is drawn flat, on the plane `z = distance` as stock draws a pinhole's frustum and image,
    /// instead of on the sphere of radius `distance`. Set when the whole field stays under [`PLANAR_LIMIT_DEG`] off
    /// the axis; only a wider lens needs the sphere (a plane cannot hold rays at or past 90 degrees).
    pub planar: bool,
    /// Bounding box of the surface at unit distance ([`Self::point`]), camera frame.
    pub bbox: re_math::BoundingBox,
}

/// The widest field, in degrees off the optical axis, that is still drawn on a flat plane.
pub const PLANAR_LIMIT_DEG: f64 = 75.0;

impl Surface {
    fn empty() -> Self {
        Self {
            rays: Vec::new(),
            pixels: Vec::new(),
            triangles: Vec::new(),
            rims: Vec::new(),
            planar: false,
            bbox: re_math::BoundingBox::nothing(),
        }
    }

    /// Vertex `v` at unit distance: on the plane `z = 1` for a planar surface, else on the unit sphere.
    pub fn point(&self, v: u32) -> Vec3 {
        let ray = self.rays[v as usize];
        if self.planar { ray / ray.z } else { ray }
    }
}

/// A lattice point: `origin + (x, y) * unit` in pixels. Cell corners, edge midpoints and centres are all lattice points.
type Key = (i64, i64);

struct Builder<'a> {
    lens: &'a Lens,
    origin: DVec2,
    unit: DVec2,
    /// Halvings of a base cell down to the finest cell.
    levels: u32,
    rays: HashMap<Key, Option<DVec3>>,
    /// The optical axis's image position: the lens's domain always holds it, so a cell holding it is refined even when
    /// none of its samples unprojects (an image circle smaller than a cell).
    axis: Option<DVec2>,
}

impl Builder<'_> {
    fn pixel(&self, (x, y): Key) -> DVec2 {
        self.origin + DVec2::new(x as f64, y as f64) * self.unit
    }

    fn ray_at(&self, pixel: DVec2) -> Option<DVec3> {
        self.lens
            .unproject(pixel.to_array())
            .map(|r| DVec3::from(r).normalize())
            .filter(|r| r.is_finite())
    }

    fn ray(&mut self, key: Key) -> Option<DVec3> {
        if let Some(ray) = self.rays.get(&key) {
            return *ray;
        }
        let ray = self.ray_at(self.pixel(key));
        self.rays.insert(key, ray);
        ray
    }

    /// Lattice size of a cell at `level` (corners `size` apart; its centre and edge midpoints are lattice points).
    fn size(&self, level: u32) -> i64 {
        2 << (self.levels - level)
    }

    /// Largest distance between the image position a cell's fan shows and the lens's pixel of the same 3D point.
    fn fan_error(&mut self, corners: [Key; 4], centre: Key) -> f64 {
        let (Some(m), rays) = (self.ray(centre), corners.map(|key| self.ray(key))) else {
            return f64::INFINITY;
        };
        let pixels = corners.map(|key| self.pixel(key));
        let pm = self.pixel(centre);
        let mut worst: f64 = 0.0;
        for k in 0..4 {
            let (Some(a), Some(b)) = (rays[k], rays[(k + 1) % 4]) else {
                return f64::INFINITY;
            };
            let (pa, pb) = (pixels[k], pixels[(k + 1) % 4]);
            for (w, wa, wb) in [
                (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.0),
            ] {
                let point = m * w + a * wa + b * wb;
                let shown = pm * w + pa * wa + pb * wb;
                worst = worst.max(
                    self.lens
                        .project(point.to_array())
                        .map_or(f64::INFINITY, |p| DVec2::from(p).distance(shown)),
                );
            }
        }
        worst
    }

    /// Collect the leaves under the cell at `(x, y)` (its top-left corner), `level` halvings below a base cell.
    fn refine(&mut self, level: u32, (x, y): Key, leaves: &mut Vec<Leaf>) {
        let size = self.size(level);
        let half = size / 2;
        let corners = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)];
        let centre = (x + half, y + half);
        let samples = [
            corners[0],
            corners[1],
            corners[2],
            corners[3],
            centre,
            (x + half, y),
            (x + size, y + half),
            (x + half, y + size),
            (x, y + half),
        ];
        let valid = samples.map(|key| self.ray(key).is_some());
        let finest = level == self.levels;
        let (lo, hi) = (self.pixel(corners[0]), self.pixel(corners[2]));
        let holds_axis = self
            .axis
            .is_some_and(|a| a.x >= lo.x && a.y >= lo.y && a.x <= hi.x && a.y <= hi.y);
        if valid.iter().all(|&v| v) {
            if finest || self.fan_error(corners, centre) <= TOLERANCE_PX {
                leaves.push(Leaf {
                    corners,
                    centre,
                    cut: false,
                    holds_axis,
                });
                return;
            }
        } else if !valid.iter().any(|&v| v) && !holds_axis {
            return;
        } else if finest {
            leaves.push(Leaf {
                corners,
                centre,
                cut: true,
                holds_axis,
            });
            return;
        }
        for (dx, dy) in [(0, 0), (half, 0), (half, half), (0, half)] {
            self.refine(level + 1, (x + dx, y + dy), leaves);
        }
    }

    /// The last point from `inside` towards `outside` (lattice points, `inside` unprojects) that unprojects.
    fn edge_cut(&self, inside: Key, outside: Key) -> (DVec2, DVec3) {
        self.cut_between(self.pixel(inside), self.pixel(outside))
    }

    /// The last point from pixel `a` (which unprojects) towards pixel `b` that unprojects.
    fn cut_between(&self, a: DVec2, b: DVec2) -> (DVec2, DVec3) {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..EDGE_BISECTIONS {
            let mid = f64::midpoint(low, high);
            if self.ray_at(a.lerp(b, mid)).is_some() {
                low = mid;
            } else {
                high = mid;
            }
        }
        let pixel = a.lerp(b, low);
        let ray = self.ray_at(pixel).unwrap_or_else(|| {
            // `low = 0` only if nothing past `inside` unprojects: `inside` itself does.
            self.ray_at(a).unwrap_or(DVec3::Z)
        });
        (pixel, ray)
    }
}

struct Leaf {
    /// Top-left, top-right, bottom-right, bottom-left; edge midpoints sit between them (`ring`).
    corners: [Key; 4],
    centre: Key,
    /// The lens's domain cuts it (it is a finest cell).
    cut: bool,
    /// The optical axis's image position lies in it.
    holds_axis: bool,
}

/// A vertex: a lattice point, the cut of a lattice edge (inside end, outside end), the optical axis's image position,
/// or the cut from it toward a lattice point (an island smaller than a cell around the axis).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Vertex {
    Lattice(Key),
    Cut(Key, Key),
    Axis,
    AxisCut(Key),
}

/// The image surface of `lens` over an image of `size` pixels.
pub fn build(lens: &Lens, size: [f64; 2]) -> Surface {
    re_tracing::profile_function!();
    let mut surface = Surface::empty();
    if check_size(size).is_err() {
        return surface;
    }
    // The hull of the texel centres; an image one texel across uses its pixel footprint on that axis instead.
    let (origin, span) = {
        let axis = |s: f64| if s >= 2.0 { (0.5, s - 1.0) } else { (0.0, s) };
        let ((ox, sx), (oy, sy)) = (axis(size[0]), axis(size[1]));
        (DVec2::new(ox, oy), DVec2::new(sx, sy))
    };
    let cell_px = span.max_element() / BASE_CELLS;
    let cells = [
        (span.x / cell_px).round().max(1.0),
        (span.y / cell_px).round().max(1.0),
    ];
    let cell = DVec2::new(span.x / cells[0], span.y / cells[1]);
    let levels = (cell.max_element() / RIM_CELL_PX).log2().ceil().max(0.0) as u32;
    let mut builder = Builder {
        lens,
        origin,
        unit: cell / f64::from(2_u32 << levels),
        levels,
        rays: HashMap::new(),
        axis: lens.project([0.0, 0.0, 1.0]).map(DVec2::from),
    };
    let mut leaves = Vec::new();
    let base = builder.size(0);
    for j in 0..cells[1] as i64 {
        for i in 0..cells[0] as i64 {
            builder.refine(0, (i * base, j * base), &mut leaves);
        }
    }

    // Vertices that other leaves' edges must pass through: every drawn lattice corner.
    let corners: HashSet<Key> = leaves
        .iter()
        .flat_map(|leaf| {
            let samples = boundary_samples(leaf.corners);
            if leaf.cut {
                samples.to_vec()
            } else {
                leaf.corners.to_vec()
            }
        })
        .filter(|&key| builder.ray(key).is_some())
        .collect();
    let mut index: HashMap<Vertex, u32> = HashMap::new();
    let mut vertex = |surface: &mut Surface, builder: &mut Builder<'_>, v: Vertex| -> u32 {
        *index.entry(v).or_insert_with(|| {
            let (pixel, ray) = match v {
                Vertex::Lattice(key) => (builder.pixel(key), builder.ray(key).unwrap_or(DVec3::Z)),
                Vertex::Cut(inside, outside) => builder.edge_cut(inside, outside),
                Vertex::Axis => {
                    let axis = builder.axis.unwrap_or(DVec2::ZERO);
                    (axis, builder.ray_at(axis).unwrap_or(DVec3::Z))
                }
                Vertex::AxisCut(outside) => {
                    let axis = builder.axis.unwrap_or(DVec2::ZERO);
                    builder.cut_between(axis, builder.pixel(outside))
                }
            };
            surface.pixels.push(pixel);
            surface.rays.push(ray.as_vec3());
            (surface.pixels.len() - 1) as u32
        })
    };
    for leaf in &leaves {
        let mut ring: Vec<u32> = Vec::new();
        if leaf.cut {
            // The cell's eight boundary samples in order; each change of validity between neighbours is cut exactly.
            let samples = boundary_samples(leaf.corners);
            for k in 0..8 {
                let (a, b) = (samples[k], samples[(k + 1) % 8]);
                let (va, vb) = (builder.ray(a).is_some(), builder.ray(b).is_some());
                if va {
                    ring.push(vertex(&mut surface, &mut builder, Vertex::Lattice(a)));
                }
                match (va, vb) {
                    (true, false) => {
                        ring.push(vertex(&mut surface, &mut builder, Vertex::Cut(a, b)));
                    }
                    (false, true) => {
                        ring.push(vertex(&mut surface, &mut builder, Vertex::Cut(b, a)));
                    }
                    _ => {}
                }
            }
            let axis_island = ring.is_empty()
                && builder.ray(leaf.centre).is_none()
                && leaf.holds_axis
                && builder.axis.is_some_and(|a| builder.ray_at(a).is_some());
            if axis_island {
                // An island smaller than this cell, around the optical axis: a fan from the axis to its edge.
                for corner in leaf.corners {
                    ring.push(vertex(&mut surface, &mut builder, Vertex::AxisCut(corner)));
                }
                let axis = vertex(&mut surface, &mut builder, Vertex::Axis);
                for k in 0..ring.len() {
                    surface
                        .triangles
                        .push(UVec3::new(axis, ring[k], ring[(k + 1) % ring.len()]));
                }
            } else if builder.ray(leaf.centre).is_some() {
                // Around the centre: covers an island whose boundary samples all fail too.
                if ring.is_empty() {
                    for corner in leaf.corners {
                        ring.push(vertex(
                            &mut surface,
                            &mut builder,
                            Vertex::Cut(leaf.centre, corner),
                        ));
                    }
                }
                let centre = vertex(&mut surface, &mut builder, Vertex::Lattice(leaf.centre));
                for k in 0..ring.len() {
                    surface
                        .triangles
                        .push(UVec3::new(centre, ring[k], ring[(k + 1) % ring.len()]));
                }
            } else {
                for k in 1..ring.len().saturating_sub(1) {
                    surface
                        .triangles
                        .push(UVec3::new(ring[0], ring[k], ring[k + 1]));
                }
            }
        } else {
            for k in 0..4 {
                let (a, b) = (leaf.corners[k], leaf.corners[(k + 1) % 4]);
                ring.push(vertex(&mut surface, &mut builder, Vertex::Lattice(a)));
                let mut between = Vec::new();
                edge_vertices(a, b, &corners, &mut between);
                for key in between {
                    ring.push(vertex(&mut surface, &mut builder, Vertex::Lattice(key)));
                }
            }
            let centre = vertex(&mut surface, &mut builder, Vertex::Lattice(leaf.centre));
            for k in 0..ring.len() {
                surface
                    .triangles
                    .push(UVec3::new(centre, ring[k], ring[(k + 1) % ring.len()]));
            }
        }
    }
    surface.rims = rims(&surface.triangles);
    let min_z = PLANAR_LIMIT_DEG.to_radians().cos() as f32;
    surface.planar = !surface.rays.is_empty() && surface.rays.iter().all(|r| r.z > min_z);
    surface.bbox =
        re_math::BoundingBox::from_points((0..surface.rays.len() as u32).map(|v| surface.point(v)));
    surface
}

/// A cell's eight boundary samples in order: corner, edge midpoint, corner, ...
fn boundary_samples(corners: [Key; 4]) -> [Key; 8] {
    let mid = |a: Key, b: Key| (a.0.midpoint(b.0), a.1.midpoint(b.1));
    [
        corners[0],
        mid(corners[0], corners[1]),
        corners[1],
        mid(corners[1], corners[2]),
        corners[2],
        mid(corners[2], corners[3]),
        corners[3],
        mid(corners[3], corners[0]),
    ]
}

/// The lattice corners strictly between `a` and `b` on their edge, in order from `a`: a finer neighbour's corners
/// appear at successive midpoints.
fn edge_vertices(a: Key, b: Key, corners: &HashSet<Key>, out: &mut Vec<Key>) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    if (dx % 2 != 0) || (dy % 2 != 0) || (dx.abs() + dy.abs() < 2) {
        return;
    }
    let mid = (a.0 + dx / 2, a.1 + dy / 2);
    if corners.contains(&mid) {
        edge_vertices(a, mid, corners, out);
        out.push(mid);
        edge_vertices(mid, b, corners, out);
    }
}

/// The border of a consistently wound mesh: edges used by one triangle, chained into closed loops.
fn rims(triangles: &[UVec3]) -> Vec<Vec<u32>> {
    let mut count: HashMap<(u32, u32), u32> = HashMap::new();
    for t in triangles {
        for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
            *count.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut next: HashMap<u32, u32> = HashMap::new();
    for t in triangles {
        for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
            if count[&(a.min(b), a.max(b))] == 1 {
                next.insert(a, b);
            }
        }
    }
    let mut starts: Vec<u32> = next.keys().copied().collect();
    starts.sort_unstable();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut loops = Vec::new();
    for start in starts {
        if seen.contains(&start) {
            continue;
        }
        let mut chain = vec![start];
        seen.insert(start);
        let mut at = start;
        while let Some(&n) = next.get(&at) {
            if n == start || !seen.insert(n) {
                break;
            }
            chain.push(n);
            at = n;
        }
        if chain.len() > 2 {
            loops.push(chain);
        }
    }
    loops
}

/// Built surfaces by lens and image size: a surface is built once per calibration, not every frame (it takes
/// milliseconds for a 4K fisheye). Entries unused for `EVICT_AFTER_FRAMES` frames are dropped, and the least recently
/// used go first once all of them exceed `budget` bytes (a calibration that changes over time makes many).
pub(crate) struct SurfaceCache {
    surfaces: HashMap<(u64, [u64; 2]), (std::sync::Arc<Surface>, u64)>,
    frame: u64,
    budget: u64,
    builds: u64,
}

const EVICT_AFTER_FRAMES: u64 = 600;

impl Default for SurfaceCache {
    fn default() -> Self {
        Self {
            surfaces: HashMap::new(),
            frame: 0,
            budget: 512 << 20,
            builds: 0,
        }
    }
}

fn surface_bytes(surface: &Surface) -> u64 {
    (surface.rays.len() * (size_of::<Vec3>() + size_of::<DVec2>())
        + surface.triangles.len() * size_of::<UVec3>()
        + surface.rims.iter().map(Vec::len).sum::<usize>() * size_of::<u32>()) as u64
}

impl SurfaceCache {
    pub(crate) fn get(&mut self, lens: &Lens, size: [f64; 2]) -> std::sync::Arc<Surface> {
        let frame = self.frame;
        let key = (lens.key(), size.map(f64::to_bits));
        if let Some((surface, used)) = self.surfaces.get_mut(&key) {
            *used = frame;
            return surface.clone();
        }
        let surface = std::sync::Arc::new(build(lens, size));
        self.builds += 1;
        self.surfaces.insert(key, (surface.clone(), frame));
        while self.heap_bytes() > self.budget && self.surfaces.len() > 1 {
            let oldest = self
                .surfaces
                .iter()
                .filter(|(k, _)| **k != key)
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| *k);
            match oldest {
                Some(oldest) => self.surfaces.remove(&oldest),
                None => break,
            };
        }
        surface
    }

    fn heap_bytes(&self) -> u64 {
        self.surfaces
            .values()
            .map(|(surface, _)| surface_bytes(surface))
            .sum()
    }
}

impl re_viewer::external::re_viewer_context::Cache for SurfaceCache {
    fn name(&self) -> &'static str {
        "LensSurfaceCache"
    }

    fn begin_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        self.surfaces
            .retain(|_, (_, used)| frame - *used <= EVICT_AFTER_FRAMES);
    }

    fn purge_memory(&mut self) {
        self.surfaces.clear();
    }
}

impl re_byte_size::MemUsageTreeCapture for SurfaceCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(self.heap_bytes())
    }
}

#[cfg(test)]
#[path = "surface_tests.rs"]
mod tests;
