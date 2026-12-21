#import <./raster_common.wgsl>
#import <./splat_coverage.wgsl>

@group(0) @binding(11) var<storage, read> transforms: array<f32>;
// 168 rows with masks fit the same workgroup memory budget as ordinary splats.
const BATCH = 168u;
struct Primitive { splat: Splat, plane: array<f32,4>, }

fn load_primitive(id: u32) -> Primitive {
    let i = id * 10u;
    let center = vec3f(transforms[i], transforms[i+1u], transforms[i+2u]);
    let q = normalize(vec4f(transforms[i+4u], transforms[i+5u], transforms[i+6u], transforms[i+3u]));
    let s = vec3f(transforms[i+7u], transforms[i+8u], transforms[i+9u]);
    var axis = select(vec3f(0,1,0), vec3f(1,0,0), s.x <= s.y);
    if s.z < min(s.x, s.y) { axis = vec3f(0,0,1); }
    let t = 2.0 * cross(q.xyz, axis);
    let world = axis + q.w*t + cross(q.xyz, t);
    let n = normalize((frame.view_from_obj * vec4f(world, 0.0)).xyz);
    let d = dot(n, (frame.view_from_obj * vec4f(center, 1.0)).xyz);
    let away = select(n, -n, d < 0.0);
    return Primitive(projected[id], array<f32,4>(away.x, away.y, away.z, abs(d)));
}

fn stage(t: u32, p: Primitive, tile: vec2u) { stage_splat(t, p.splat, tile); }

fn sample(p: Primitive, pix: vec2u, surface: bool) -> Sample {
    let s = sample_splat(p.splat, pix);
    return Sample(s.alpha, s.color, p.plane[3], vec3f(p.plane[0], p.plane[1], p.plane[2]));
}

@compute @workgroup_size(WG) fn raster_planes(@builtin(workgroup_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32) {
    let r = raster(gid.xy, lid, true);
    if !r.inside { return; }
    let k = frame.pinhole_params;
    let ray = vec3f((vec2f(r.pix) + 0.5 - k.zw) / k.xy, 1.0);
    let denom = dot(r.normal, ray);
    let z = r.depth / denom;
    // The shared raster returns expectations. Validity thresholds apply to the sums.
    let ok = r.rgba.a >= 0.01 && abs(denom)*r.rgba.a >= 1e-4 &&
        length(r.normal)*r.rgba.a >= 1e-4 && finite(z) && z >= 0.01 && z <= 1e4;
    let mm = u32(round(min(select(0.0, z, ok)*1000.0, 65535.0)));
    let normal = select(vec3f(0), normalize(r.normal), ok);
    let n = vec3u(round((clamp(normal, vec3f(-1), vec3f(1))+1.0)*127.5));
    let rgb = vec3u(round(clamp(r.rgba.rgb, vec3f(0), vec3f(1))*255.0));
    let i = (r.pix.x + r.pix.y * frame.image.width)*2u;
    out_packed[i] = mm | (n.x << 16u) | (n.y << 24u);
    out_packed[i+1u] = n.z | (rgb.x << 8u) | (rgb.y << 16u) | (rgb.z << 24u);
}
