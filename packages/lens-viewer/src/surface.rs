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
mod tests {
    use glam::{DVec2, DVec3};

    use super::{RIM_CELL_PX, Surface, TOLERANCE_PX, build};

    /// Largest radial depth error of the drawn surface, as a fraction of the image-plane distance: between its vertices a
    /// triangle lies inside the sphere of rays (0.5 mm at 1 m). Only a viewer away from the camera's centre sees it; the
    /// refinement for `TOLERANCE_PX` keeps it under this on the real lenses.
    const DEPTH_TOLERANCE: f64 = 5e-4;

    use crate::contract::{Lens, camera_model};

    /// What a camera's image looks like on its surface, texel by texel (centre `(i + 0.5, j + 0.5)` in Rerun
    /// coordinates).
    struct Coverage {
        /// Texels the lens unprojects that no triangle covers.
        valid_missed: usize,
        /// Of those, the ones more than 0.01 px from the lens's rim (a polygon cannot hold the sliver between a rim
        /// chord and its arc, about 1e-3 px deep on the real lenses).
        missed_inside: usize,
        /// Texels the lens does not unproject that a triangle covers.
        invalid_covered: usize,
        valid: usize,
        /// Largest distance between a covered texel's centre and the lens's pixel of the 3D point the mesh draws there.
        worst_px: f64,
        /// Largest radial depth error of a drawn texel: how far inside the sphere of the image-plane distance it lies,
        /// as a fraction of that distance (what a viewer off the camera's centre sees).
        worst_depth: f64,
    }

    /// Rasterize every triangle over the texel grid (texture space) and compare with the lens texel by texel.
    fn coverage(lens: &Lens, surface: &Surface, size: [f64; 2]) -> Coverage {
        let [w, h] = size.map(|s| s as usize);
        let mut drawn: Vec<Option<DVec3>> = vec![None; w * h];
        for t in &surface.triangles {
            let [a, b, c] = [t.x, t.y, t.z].map(|i| i as usize);
            let (pa, pb, pc) = (surface.pixels[a], surface.pixels[b], surface.pixels[c]);
            let area = (pb - pa).perp_dot(pc - pa);
            if area.abs() < 1e-18 {
                continue;
            }
            let lo = pa.min(pb).min(pc).floor().max(DVec2::ZERO);
            let hi = pa.max(pb).max(pc).ceil();
            for j in lo.y as usize..(hi.y as usize).min(h) {
                for i in lo.x as usize..(hi.x as usize).min(w) {
                    let p = DVec2::new(i as f64 + 0.5, j as f64 + 0.5);
                    let (wa, wb) = (
                        (pb - p).perp_dot(pc - p) / area,
                        (pc - p).perp_dot(pa - p) / area,
                    );
                    let wc = 1.0 - wa - wb;
                    let eps = -1e-9;
                    if wa >= eps && wb >= eps && wc >= eps {
                        let ray = surface.rays[a].as_dvec3() * wa
                            + surface.rays[b].as_dvec3() * wb
                            + surface.rays[c].as_dvec3() * wc;
                        drawn[j * w + i] = Some(ray);
                    }
                }
            }
        }
        let mut result = Coverage {
            valid_missed: 0,
            missed_inside: 0,
            invalid_covered: 0,
            valid: 0,
            worst_px: 0.0,
            worst_depth: 0.0,
        };
        for j in 0..h {
            for i in 0..w {
                let p = [i as f64 + 0.5, j as f64 + 0.5];
                let valid = lens.unproject(p).is_some();
                result.valid += usize::from(valid);
                match (valid, drawn[j * w + i]) {
                    (true, None) => {
                        result.valid_missed += 1;
                        let near_rim = [[0.01, 0.0], [-0.01, 0.0], [0.0, 0.01], [0.0, -0.01]]
                            .iter()
                            .any(|[dx, dy]| lens.unproject([p[0] + dx, p[1] + dy]).is_none());
                        result.missed_inside += usize::from(!near_rim);
                    }
                    (false, Some(_)) => result.invalid_covered += 1,
                    (true, Some(ray)) => {
                        let shown = lens
                            .project(ray.to_array())
                            .map_or(f64::INFINITY, |q| DVec2::from(q).distance(DVec2::from(p)));
                        result.worst_px = result.worst_px.max(shown);
                        result.worst_depth = result.worst_depth.max(1.0 - ray.length());
                    }
                    (false, None) => {}
                }
            }
        }
        result
    }

    /// A calibration on its image box-filtered `halvings` times (focal `f s`, principal point `(c + 0.5) s - 0.5`), so
    /// the full-resolution lenses fit the debug-build test lane.
    fn halved(k: [f64; 4], halvings: i32) -> [f64; 4] {
        let s = 0.5_f64.powi(halvings);
        [
            k[0] * s,
            k[1] * s,
            (k[2] + 0.5) * s - 0.5,
            (k[3] + 0.5) * s - 0.5,
        ]
    }

    fn check(name: &str, lens: &Lens, size: [f64; 2]) -> Coverage {
        let surface = build(lens, size);
        let c = coverage(lens, &surface, size);
        // Texel centres on the hull's border lie on it: only the hull's interior and border may count as valid.
        assert_eq!(
            c.invalid_covered, 0,
            "{name}: {} texels drawn outside the lens",
            c.invalid_covered
        );
        assert_eq!(
            c.missed_inside, 0,
            "{name}: {} of {} valid texels missing",
            c.missed_inside, c.valid
        );

        assert!(
            c.worst_px <= TOLERANCE_PX,
            "{name}: {} px between shown and true pixel",
            c.worst_px
        );
        c
    }

    /// Name, `fx fy cx cy`, model, coefficients, image size.
    type Case = (
        &'static str,
        [f64; 4],
        &'static str,
        &'static [f64],
        [f64; 2],
    );

    #[test]
    fn every_real_lens_covers_each_valid_texel_and_shows_it_within_tolerance() {
        let cases: [Case; 4] = [
            (
                "GenRobot double sphere, half size",
                halved(
                    [
                        508.3254130426,
                        509.8772917662,
                        831.3277462404,
                        668.4778376156,
                    ],
                    1,
                ),
                "double_sphere",
                &[0.0004869995154, 0.5648301899],
                [800.0, 650.0],
            ),
            (
                "UmeTrack Fisheye62",
                [
                    237.3129425049,
                    237.5085449219,
                    316.810760498,
                    239.6474456787,
                ],
                "kannala_brandt",
                &[
                    -0.02072750032,
                    0.1058211327,
                    -0.09265342355,
                    0.0331768766,
                    -0.006634352729,
                    0.0006159384502,
                    -0.0007341865567,
                    -0.0005631177919,
                ],
                [636.0, 480.0],
            ),
            (
                "EuRoC Brown-Conrady",
                [458.6539916992, 457.2959899902, 367.2149963379, 248.375],
                "brown_conrady",
                &[
                    -0.2834081054,
                    0.07395906746,
                    0.0001935900073,
                    1.761871135e-05,
                ],
                [752.0, 480.0],
            ),
            (
                "Insta360 X5 Mei, quarter size",
                halved(
                    [
                        1027.9614257812,
                        1028.0457763672,
                        1920.7650146484,
                        1930.7626953125,
                    ],
                    2,
                ),
                "mei_v6_unified",
                &[
                    3083.884277 / 4.0,
                    3084.137451 / 4.0,
                    2.0,
                    1.745329261,
                    0.2425984293,
                    1.331837773,
                    0.03402104974,
                    -4.604480743,
                    0.0,
                    -0.0007877600146,
                    -0.001092090039,
                    0.01341256965,
                    0.003418140113,
                    -0.005050660111,
                    0.0007031700225,
                    -0.008312949911,
                    -0.002884649904,
                ],
                [960.0, 960.0],
            ),
        ];
        for (name, k, model, coefficients, size) in cases {
            let lens = Lens::new(k, model, coefficients).unwrap();
            let c = check(name, &lens, size);
            assert!(c.valid > 1000, "{name}: {} valid texels", c.valid);
            assert!(
                c.worst_depth < DEPTH_TOLERANCE,
                "{name}: depth {}",
                c.worst_depth
            );
        }
    }

    #[test]
    fn an_image_circle_inside_the_sensor_is_covered_to_its_rim_and_has_one_round_border() {
        // Equidistant with a tiny tangential term (Fisheye62, which stops at 90 degrees), f = 100 on 400 x 400: the
        // 90-degree circle (r = 157 px) lies inside the sensor.
        let lens = Lens::new(
            [100.0, 100.0, 199.5, 199.5],
            "kannala_brandt",
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-9, 0.0],
        )
        .unwrap();
        check("circle inside the sensor", &lens, [400.0, 400.0]);
        let surface = build(&lens, [400.0, 400.0]);
        assert_eq!(surface.rims.len(), 1, "{} rims", surface.rims.len());
        let radius = 100.0 * std::f64::consts::FRAC_PI_2;
        for &v in &surface.rims[0] {
            let r = surface.pixels[v as usize].distance(DVec2::splat(200.0));
            assert!(
                (r - radius).abs() < RIM_CELL_PX,
                "rim vertex at r = {r}, circle {radius}"
            );
        }
    }

    #[test]
    fn a_lens_wider_than_180_degrees_is_covered_past_90_degrees() {
        // TartanAir's fisheye: KB4 with zeros, a 195-degree circle on 1000 x 1000 (the corners see 138 degrees).
        let f = 1000.0 / 195_f64.to_radians();
        let lens = Lens::new([f, f, 499.5, 499.5], "kannala_brandt", &[0.0; 8]).unwrap();
        check("TartanAir 195-degree fisheye", &lens, [1000.0, 1000.0]);
    }

    #[test]
    fn an_image_circle_smaller_than_a_cell_is_still_drawn() {
        // Equidistant with f = 1 px: the 180-degree circle is 3.1 px across, inside one 16 px base cell of a 1024 px
        // image, and no cell corner, edge midpoint or centre (8 px apart) lies in it.
        let lens = Lens::new([1.0, 1.0, 20.0, 20.0], "kannala_brandt", &[0.0; 4]).unwrap();
        let surface = build(&lens, [1024.0, 1024.0]);
        assert!(!surface.triangles.is_empty());
        check("circle of 3.1 px", &lens, [1024.0, 1024.0]);
    }

    #[test]
    fn an_image_circle_smaller_than_a_pixel_still_holds_its_centre_texel() {
        // f = 0.05 px: the 180-degree circle is 0.16 px across, around the centre of texel (1000, 1000) of a 4096 px
        // image; no lattice sample, not even a finest cell's centre, lies in it (Codex's probe).
        let lens = Lens::new([0.05, 0.05, 1000.0, 1000.0], "kannala_brandt", &[0.0; 4]).unwrap();
        let surface = build(&lens, [4096.0, 4096.0]);
        let texel = DVec2::new(1000.5, 1000.5);
        assert!(lens.unproject(texel.to_array()).is_some());
        let holds = surface.triangles.iter().any(|t| {
            let [a, b, c] = [t.x, t.y, t.z].map(|i| surface.pixels[i as usize]);
            let area = (b - a).perp_dot(c - a);
            let (wa, wb) = (
                (b - texel).perp_dot(c - texel) / area,
                (c - texel).perp_dot(a - texel) / area,
            );
            wa >= -1e-12 && wb >= -1e-12 && 1.0 - wa - wb >= -1e-12
        });
        assert!(
            holds,
            "{} triangles, none over the texel",
            surface.triangles.len()
        );
    }

    #[test]
    fn an_image_one_pixel_across_has_a_surface() {
        let lens = Lens::new([100.0, 100.0, 0.0, 24.5], "brown_conrady", &[0.0; 4]).unwrap();
        assert!(!build(&lens, [1.0, 50.0]).triangles.is_empty());
    }

    #[test]
    fn a_surface_is_built_once_per_calibration_and_the_cache_keeps_to_its_budget() {
        let mut cache = super::SurfaceCache::default();
        let lens = |f: f64| Lens::new([f, f, 99.5, 99.5], "kannala_brandt", &[0.0; 4]).unwrap();
        for _ in 0..3 {
            cache.get(&lens(50.0), [200.0, 200.0]);
        }
        assert_eq!(cache.builds, 1);
        cache.get(&lens(50.0), [100.0, 200.0]);
        assert_eq!(cache.builds, 2, "another image size is another surface");
        // A calibration changing every frame: the cache stays within its budget.
        cache.budget = 4 * super::surface_bytes(&build(&lens(50.0), [200.0, 200.0]));
        for i in 0..20 {
            cache.get(&lens(50.0 + f64::from(i)), [200.0, 200.0]);
        }
        assert!(
            cache.heap_bytes() <= cache.budget,
            "{} > {}",
            cache.heap_bytes(),
            cache.budget
        );
        assert!(cache.surfaces.len() <= 5, "{}", cache.surfaces.len());
    }

    #[test]
    fn a_corrupt_resolution_is_refused_not_meshed() {
        let lens = Lens::new([100.0, 100.0, 50.0, 50.0], "brown_conrady", &[0.0; 4]).unwrap();
        for size in [
            [2f64.powi(40), 2f64.powi(40)],
            [f64::NAN, 10.0],
            [0.0, 10.0],
            [-5.0, 10.0],
        ] {
            assert!(super::check_size(size).is_err(), "{size:?}");
            assert!(build(&lens, size).triangles.is_empty(), "{size:?}");
        }
        assert!(super::check_size([3840.0, 3840.0]).is_ok());
    }

    #[test]
    fn a_lens_whose_corners_do_not_unproject_has_one_border_along_the_cut() {
        // The real X5 (quarter size): its 200-degree circle cuts all four corners off the square image.
        let lens = Lens::new(
            halved(
                [
                    1027.9614257812,
                    1028.0457763672,
                    1920.7650146484,
                    1930.7626953125,
                ],
                2,
            ),
            "mei_v6",
            &[
                2.0,
                1.745329261,
                0.2425984293,
                1.331837773,
                0.03402104974,
                -4.604480743,
                0.0,
                -0.0007877600146,
                -0.001092090039,
                0.01341256965,
                0.003418140113,
                -0.005050660111,
                0.0007031700225,
                -0.008312949911,
                -0.002884649904,
            ],
        )
        .unwrap();
        let surface = build(&lens, [960.0, 960.0]);
        assert_eq!(surface.rims.len(), 1);
        // Every rim vertex is on the hull's border or at the lens's last pixel: one step out of it does not unproject.
        for &v in &surface.rims[0] {
            let p = surface.pixels[v as usize];
            let on_hull = p.x <= 0.5 + 1e-9
                || p.y <= 0.5 + 1e-9
                || p.x >= 959.5 - 1e-9
                || p.y >= 959.5 - 1e-9;
            let out = p + (p - DVec2::splat(480.0)).normalize() * 1e-3;
            assert!(
                on_hull || lens.unproject(out.to_array()).is_none(),
                "rim vertex {p} inside the domain"
            );
        }
    }

    #[test]
    fn each_texel_is_drawn_on_the_ray_its_calibration_gives_its_centre() {
        // A one-texel target in a 7 x 5 image: texel (5, 1) of the writer's image sits at its calibration coordinate
        // (5, 1), the pixel-centre convention of every writer. The mesh must show it on that pixel's ray.
        let (k, model, coefficients) = ([4.0, 4.0, 3.0, 2.0], "double_sphere", [0.1, 0.6]);
        let lens = Lens::new(k, model, &coefficients).unwrap();
        let surface = build(&lens, [7.0, 5.0]);
        let calibration = camera_model(k, model, &coefficients).unwrap();
        // The texel's centre in texture space is ((5 + 0.5) / 7, (1 + 0.5) / 5): find the triangle that holds it.
        let target = DVec2::new(5.5, 1.5);
        let ray = surface
            .triangles
            .iter()
            .find_map(|t| {
                let [a, b, c] = [t.x, t.y, t.z].map(|i| i as usize);
                let (pa, pb, pc) = (surface.pixels[a], surface.pixels[b], surface.pixels[c]);
                let area = (pb - pa).perp_dot(pc - pa);
                let (wa, wb) = (
                    (pb - target).perp_dot(pc - target) / area,
                    (pc - target).perp_dot(pa - target) / area,
                );
                let wc = 1.0 - wa - wb;
                (wa >= -1e-12 && wb >= -1e-12 && wc >= -1e-12).then(|| {
                    surface.rays[a].as_dvec3() * wa
                        + surface.rays[b].as_dvec3() * wb
                        + surface.rays[c].as_dvec3() * wc
                })
            })
            .unwrap();
        let [u, v] = calibration.project(ray.to_array()).unwrap();
        assert!(
            (u - 5.0).abs() <= TOLERANCE_PX && (v - 1.0).abs() <= TOLERANCE_PX,
            "texel (5, 1) shown at ({u}, {v})"
        );
    }

    /// The mesh 9c53c4309 drew, for the before/after report: a 128-cell grid over `[0, W] x [0, H]`, each vertex at
    /// its pixel's ray in the calibration's own convention (no half-pixel shift), a cell drawn only if all four corners
    /// unproject.
    fn grid_before_review(
        k: [f64; 4],
        model: &str,
        coefficients: &[f64],
        size: [f64; 2],
    ) -> Surface {
        let calibration = camera_model(k, model, coefficients).unwrap();
        let [w, h] = size;
        let [nx, ny] = [w, h].map(|side| ((128.0 * side / w.max(h)).round() as u32).max(1));
        let mut surface = Surface::empty();
        let mut valid = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                let p = DVec2::new(
                    f64::from(i) / f64::from(nx) * w,
                    f64::from(j) / f64::from(ny) * h,
                );
                let ray = calibration
                    .unproject(p.to_array())
                    .ok()
                    .map(|r| DVec3::from(r).normalize());
                surface.pixels.push(p);
                surface.rays.push(ray.unwrap_or(DVec3::Z).as_vec3());
                valid.push(ray.is_some());
            }
        }
        let index = |i: u32, j: u32| j * (nx + 1) + i;
        for j in 0..ny {
            for i in 0..nx {
                let [a, b, c, d] = [
                    index(i, j),
                    index(i + 1, j),
                    index(i, j + 1),
                    index(i + 1, j + 1),
                ];
                if [a, b, c, d].iter().all(|&v| valid[v as usize]) {
                    surface.triangles.push(glam::UVec3::new(a, b, c));
                    surface.triangles.push(glam::UVec3::new(c, b, d));
                }
            }
        }
        surface
    }

    /// Before/after numbers for the validation page, at full resolution:
    /// `cargo test --release -p lens-viewer --lib full_size_report -- --ignored --nocapture`.
    #[test]
    #[ignore = "full resolution: run with --release (minutes in a debug build)"]
    fn full_size_report() {
        let cases: [Case; 4] = [
            (
                "GenRobot double sphere",
                [
                    508.3254130426,
                    509.8772917662,
                    831.3277462404,
                    668.4778376156,
                ],
                "double_sphere",
                &[0.0004869995154, 0.5648301899],
                [1600.0, 1300.0],
            ),
            (
                "UmeTrack Fisheye62",
                [
                    237.3129425049,
                    237.5085449219,
                    316.810760498,
                    239.6474456787,
                ],
                "kannala_brandt",
                &[
                    -0.02072750032,
                    0.1058211327,
                    -0.09265342355,
                    0.0331768766,
                    -0.006634352729,
                    0.0006159384502,
                    -0.0007341865567,
                    -0.0005631177919,
                ],
                [636.0, 480.0],
            ),
            (
                "EuRoC Brown-Conrady",
                [458.6539916992, 457.2959899902, 367.2149963379, 248.375],
                "brown_conrady",
                &[
                    -0.2834081054,
                    0.07395906746,
                    0.0001935900073,
                    1.761871135e-05,
                ],
                [752.0, 480.0],
            ),
            (
                "Insta360 X5 Mei",
                [
                    1027.9614257812,
                    1028.0457763672,
                    1920.7650146484,
                    1930.7626953125,
                ],
                "mei_v6_unified",
                &[
                    3083.884277,
                    3084.137451,
                    2.0,
                    1.745329261,
                    0.2425984293,
                    1.331837773,
                    0.03402104974,
                    -4.604480743,
                    0.0,
                    -0.0007877600146,
                    -0.001092090039,
                    0.01341256965,
                    0.003418140113,
                    -0.005050660111,
                    0.0007031700225,
                    -0.008312949911,
                    -0.002884649904,
                ],
                [3840.0, 3840.0],
            ),
        ];
        println!(
            "| Lens | valid texels | before: missed / drawn outside / worst px | after: missed / drawn outside / worst px / depth | after: triangles, build ms |"
        );
        for (name, k, model, coefficients, size) in cases {
            let lens = Lens::new(k, model, coefficients).unwrap();
            let before = coverage(
                &lens,
                &grid_before_review(k, model, coefficients, size),
                size,
            );
            let start = std::time::Instant::now();
            let surface = build(&lens, size);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let after = coverage(&lens, &surface, size);
            println!(
                "| {name} | {} | {} / {} / {:.3} | {} / {} / {:.3} / {:.1e} | {}, {ms:.0} |",
                after.valid,
                before.valid_missed,
                before.invalid_covered,
                before.worst_px,
                after.valid_missed,
                after.invalid_covered,
                after.worst_px,
                after.worst_depth,
                surface.triangles.len()
            );
            assert_eq!(after.invalid_covered, 0, "{name}");
            assert_eq!(
                after.missed_inside, 0,
                "{name}: {} missed",
                after.missed_inside
            );
            assert!(
                after.worst_px <= TOLERANCE_PX + 1e-3,
                "{name}: {} px",
                after.worst_px
            );
            assert!(
                after.worst_depth < DEPTH_TOLERANCE,
                "{name}: depth {}",
                after.worst_depth
            );
        }
    }
}
