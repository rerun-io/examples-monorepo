//! Fused CubeCL forward and backward kernels for differentiable Gaussian tangent-plane features.

use burn::{
    backend::{
        Autodiff, AutodiffBackend, Backend, Dispatch, TensorMetadata,
        autodiff::{
            checkpoint::{
                base::Checkpointer,
                strategy::{CheckpointStrategy, NoCheckpointing},
            },
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        fusion::custom::TensorSpec,
        ops::FloatTensorOps,
        tensor::FloatTensor,
        wgpu::{CubeBackend, CubeTensor},
    },
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::{DType, Shape, Tensor},
};
use glam::Mat4;

fn contiguous(t: CubeTensor) -> CubeTensor {
    if t.is_contiguous() { t } else { t.copy() }
}

#[derive(Clone, Copy, Debug)]
struct CameraPoseUniform {
    cx: f32,
    cy: f32,
    cz: f32,
    // Row-major world_to_camera rotation R (cam_from_world = world_t_cam^T).
    r00: f32,
    r01: f32,
    r02: f32,
    r10: f32,
    r11: f32,
    r12: f32,
    r20: f32,
    r21: f32,
    r22: f32,
}

impl CameraPoseUniform {
    fn from_world_t_cam(world_t_cam: Mat4) -> Self {
        let (_, rot, center) = world_t_cam.to_scale_rotation_translation();
        // Columns of R_w2c are rows of R_c2w (world_from_cam).
        let r_c2w = glam::Mat3::from_quat(rot);
        let r_w2c = r_c2w.transpose();
        Self {
            cx: center.x,
            cy: center.y,
            cz: center.z,
            r00: r_w2c.x_axis.x,
            r01: r_w2c.y_axis.x,
            r02: r_w2c.z_axis.x,
            r10: r_w2c.x_axis.y,
            r11: r_w2c.y_axis.y,
            r12: r_w2c.z_axis.y,
            r20: r_w2c.x_axis.z,
            r21: r_w2c.y_axis.z,
            r22: r_w2c.z_axis.z,
        }
    }
}

fn fwd_metadata(transforms: &TensorSpec, _: &CameraPoseUniform) -> TensorSpec {
    let n = transforms.shape[0];
    TensorSpec::new(Shape::from([n, 4]), transforms.dtype)
}

fn bwd_metadata(transforms: &TensorSpec, _: &TensorSpec, _: &CameraPoseUniform) -> TensorSpec {
    transforms.clone()
}

#[burn::backend::backend_extension(Cube, Autodiff, Fusion)]
trait PlaneFeaturesOps: Backend {
    #[fusion(meta = fwd_metadata)]
    fn plane_features_forward(
        transforms: FloatTensor<Self>,
        pose: CameraPoseUniform,
    ) -> FloatTensor<Self>;

    #[fusion(meta = bwd_metadata)]
    fn plane_features_backward(
        transforms: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        pose: CameraPoseUniform,
    ) -> FloatTensor<Self>;
}

impl PlaneFeaturesOps for CubeBackend {
    fn plane_features_forward(transforms: CubeTensor, pose: CameraPoseUniform) -> CubeTensor {
        let transforms = contiguous(transforms);
        let n = transforms.shape()[0];
        let client = transforms.client.clone();
        let out =
            CubeBackend::float_empty(Shape::from([n, 4]), &transforms.device, DType::F32.into());
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, n, dim);
        kernels::plane_features_fwd::launch(
            &client,
            count,
            dim,
            transforms.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n as u32,
            pose.cx,
            pose.cy,
            pose.cz,
            pose.r00,
            pose.r01,
            pose.r02,
            pose.r10,
            pose.r11,
            pose.r12,
            pose.r20,
            pose.r21,
            pose.r22,
        );
        out
    }

    fn plane_features_backward(
        transforms: CubeTensor,
        grad_out: CubeTensor,
        pose: CameraPoseUniform,
    ) -> CubeTensor {
        let transforms = contiguous(transforms);
        let grad_out = contiguous(grad_out);
        let n = transforms.shape()[0];
        let client = transforms.client.clone();
        let grad_t =
            CubeBackend::float_empty(Shape::from([n, 10]), &transforms.device, DType::F32.into());
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, n, dim);
        kernels::plane_features_bwd::launch(
            &client,
            count,
            dim,
            transforms.into_tensor_arg(),
            grad_out.into_tensor_arg(),
            grad_t.clone().into_tensor_arg(),
            n as u32,
            pose.cx,
            pose.cy,
            pose.cz,
            pose.r00,
            pose.r01,
            pose.r02,
            pose.r10,
            pose.r11,
            pose.r12,
            pose.r20,
            pose.r21,
            pose.r22,
        );
        grad_t
    }
}

#[derive(Debug, Clone)]
struct PlaneFeaturesState<B: Backend> {
    transforms: FloatTensor<B>,
    pose: CameraPoseUniform,
}

#[derive(Debug)]
struct PlaneFeaturesBackward;

impl<B: Backend + PlaneFeaturesOps> Backward<B, 1> for PlaneFeaturesBackward {
    type State = PlaneFeaturesState<B>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let [node] = ops.parents;
        let grad_out = grads.consume::<B>(&ops.node);
        if let Some(node) = node {
            let st = ops.state;
            let grad_t =
                <B as PlaneFeaturesOps>::plane_features_backward(st.transforms, grad_out, st.pose);
            grads.register::<B>(node.id, grad_t);
        }
    }
}

impl<B: Backend + PlaneFeaturesOps, C: CheckpointStrategy> PlaneFeaturesOps for Autodiff<B, C> {
    fn plane_features_forward(
        transforms: FloatTensor<Self>,
        pose: CameraPoseUniform,
    ) -> FloatTensor<Self> {
        let prep = PlaneFeaturesBackward
            .prepare::<NoCheckpointing>([transforms.node()])
            .compute_bound()
            .stateful();
        match prep {
            OpsKind::Tracked(prep) => {
                let inner_t = transforms.primitive().clone();
                let out = <B as PlaneFeaturesOps>::plane_features_forward(inner_t.clone(), pose);
                prep.finish(
                    PlaneFeaturesState {
                        transforms: inner_t,
                        pose,
                    },
                    out,
                )
            }
            OpsKind::UnTracked(prep) => {
                let out = <B as PlaneFeaturesOps>::plane_features_forward(
                    transforms.primitive().clone(),
                    pose,
                );
                prep.finish(out)
            }
        }
    }

    fn plane_features_backward(
        transforms: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        pose: CameraPoseUniform,
    ) -> FloatTensor<Self> {
        let out = <B as PlaneFeaturesOps>::plane_features_backward(
            transforms.primitive().clone(),
            grad_out.primitive().clone(),
            pose,
        );
        Self::from_inner(out)
    }
}

/// Fused forward + backward computation of camera-space tangent-plane features
/// `[nx_c, ny_c, nz_c, offset]` from packed Gaussian transforms `[N, 10]`.
pub fn fused_gaussian_plane_features(transforms: Tensor<2>, world_t_cam: Mat4) -> Tensor<2> {
    let pose = CameraPoseUniform::from_world_t_cam(world_t_cam);
    let out =
        <Dispatch as PlaneFeaturesOps>::plane_features_forward(transforms.into_dispatch(), pose);
    Tensor::from_dispatch(out)
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn plane_features_fwd(
        transforms: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n: u32,
        cx: f32,
        cy: f32,
        cz: f32,
        r00: f32,
        r01: f32,
        r02: f32,
        r10: f32,
        r11: f32,
        r12: f32,
        r20: f32,
        r21: f32,
        r22: f32,
    ) {
        let row = ABSOLUTE_POS;
        if row >= n as usize {
            terminate!();
        }
        let base = row * 10usize;
        let px = transforms[base];
        let py = transforms[base + 1usize];
        let pz = transforms[base + 2usize];
        let qw = transforms[base + 3usize];
        let qx = transforms[base + 4usize];
        let qy = transforms[base + 5usize];
        let qz = transforms[base + 6usize];
        let sx = transforms[base + 7usize];
        let sy = transforms[base + 8usize];
        let sz = transforms[base + 9usize];

        let q2 = qw * qw + qx * qx + qy * qy + qz * qz;
        let inv_q = 1.0f32 / f32::sqrt(f32::max(q2, 1e-24f32));
        let uw = qw * inv_q;
        let ux = qx * inv_q;
        let uy = qy * inv_q;
        let uz = qz * inv_q;

        // Minimum-scale axis column of R(u), matching argmin tie-break (x <= y && x <= z -> 0, else y <= z -> 1, else 2).
        let mut nwx = 2.0f32 * (ux * uz + uw * uy);
        let mut nwy = 2.0f32 * (uy * uz - uw * ux);
        let mut nwz = 1.0f32 - 2.0f32 * (ux * ux + uy * uy);
        if sx <= sy && sx <= sz {
            nwx = 1.0f32 - 2.0f32 * (uy * uy + uz * uz);
            nwy = 2.0f32 * (ux * uy + uw * uz);
            nwz = 2.0f32 * (ux * uz - uw * uy);
        } else if sy <= sz {
            nwx = 2.0f32 * (ux * uy - uw * uz);
            nwy = 1.0f32 - 2.0f32 * (ux * ux + uz * uz);
            nwz = 2.0f32 * (uy * uz + uw * ux);
        }

        let rx = px - cx;
        let ry = py - cy;
        let rz = pz - cz;
        let signed = nwx * rx + nwy * ry + nwz * rz;
        let sign = if signed < 0.0f32 { -1.0f32 } else { 1.0f32 };
        let swx = nwx * sign;
        let swy = nwy * sign;
        let swz = nwz * sign;

        let ncx = r00 * swx + r01 * swy + r02 * swz;
        let ncy = r10 * swx + r11 * swy + r12 * swz;
        let ncz = r20 * swx + r21 * swy + r22 * swz;

        let obase = row * 4usize;
        out[obase] = ncx;
        out[obase + 1usize] = ncy;
        out[obase + 2usize] = ncz;
        out[obase + 3usize] = signed * sign;
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn plane_features_bwd(
        transforms: &Tensor<f32>,
        grad_out: &Tensor<f32>,
        grad_t: &mut Tensor<f32>,
        n: u32,
        cx: f32,
        cy: f32,
        cz: f32,
        r00: f32,
        r01: f32,
        r02: f32,
        r10: f32,
        r11: f32,
        r12: f32,
        r20: f32,
        r21: f32,
        r22: f32,
    ) {
        let row = ABSOLUTE_POS;
        if row >= n as usize {
            terminate!();
        }
        let obase = row * 4usize;
        let gncx = grad_out[obase];
        let gncy = grad_out[obase + 1usize];
        let gncz = grad_out[obase + 2usize];
        let goff = grad_out[obase + 3usize];

        let base = row * 10usize;
        if gncx == 0.0f32 && gncy == 0.0f32 && gncz == 0.0f32 && goff == 0.0f32 {
            #[unroll]
            for k in 0..10usize {
                grad_t[base + k] = 0.0f32;
            }
            terminate!();
        }

        let px = transforms[base];
        let py = transforms[base + 1usize];
        let pz = transforms[base + 2usize];
        let qw = transforms[base + 3usize];
        let qx = transforms[base + 4usize];
        let qy = transforms[base + 5usize];
        let qz = transforms[base + 6usize];
        let sx = transforms[base + 7usize];
        let sy = transforms[base + 8usize];
        let sz = transforms[base + 9usize];

        let q2 = qw * qw + qx * qx + qy * qy + qz * qz;
        let inv_q = 1.0f32 / f32::sqrt(f32::max(q2, 1e-24f32));
        let uw = qw * inv_q;
        let ux = qx * inv_q;
        let uy = qy * inv_q;
        let uz = qz * inv_q;

        let mut axis = 2u32;
        let mut nwx = 2.0f32 * (ux * uz + uw * uy);
        let mut nwy = 2.0f32 * (uy * uz - uw * ux);
        let mut nwz = 1.0f32 - 2.0f32 * (ux * ux + uy * uy);
        if sx <= sy && sx <= sz {
            axis = 0u32;
            nwx = 1.0f32 - 2.0f32 * (uy * uy + uz * uz);
            nwy = 2.0f32 * (ux * uy + uw * uz);
            nwz = 2.0f32 * (ux * uz - uw * uy);
        } else if sy <= sz {
            axis = 1u32;
            nwx = 2.0f32 * (ux * uy - uw * uz);
            nwy = 1.0f32 - 2.0f32 * (ux * ux + uz * uz);
            nwz = 2.0f32 * (uy * uz + uw * ux);
        }

        let rx = px - cx;
        let ry = py - cy;
        let rz = pz - cz;
        let signed = nwx * rx + nwy * ry + nwz * rz;
        let sign = if signed < 0.0f32 { -1.0f32 } else { 1.0f32 };
        let swx = nwx * sign;
        let swy = nwy * sign;
        let swz = nwz * sign;

        // d(offset)/d(p) = sw
        grad_t[base] = goff * swx;
        grad_t[base + 1usize] = goff * swy;
        grad_t[base + 2usize] = goff * swz;

        // dL/d(sw) = R_w2c^T * gn_c + goff * ray
        let gswx = r00 * gncx + r10 * gncy + r20 * gncz + goff * rx;
        let gswy = r01 * gncx + r11 * gncy + r21 * gncz + goff * ry;
        let gswz = r02 * gncx + r12 * gncy + r22 * gncz + goff * rz;

        let gx = gswx * sign;
        let gy = gswy * sign;
        let gz = gswz * sign;

        let mut duw = 2.0f32 * (gx * uy - gy * ux);
        let mut dux = 2.0f32 * (gx * uz - gy * uw - 2.0f32 * gz * ux);
        let mut duy = 2.0f32 * (gx * uw + gy * uz - 2.0f32 * gz * uy);
        let mut duz = 2.0f32 * (gx * ux + gy * uy);
        if axis == 0u32 {
            duw = 2.0f32 * (gy * uz - gz * uy);
            dux = 2.0f32 * (gy * uy + gz * uz);
            duy = 2.0f32 * (-2.0f32 * gx * uy + gy * ux - gz * uw);
            duz = 2.0f32 * (-2.0f32 * gx * uz + gy * uw + gz * ux);
        } else if axis == 1u32 {
            duw = 2.0f32 * (-gx * uz + gz * ux);
            dux = 2.0f32 * (gx * uy - 2.0f32 * gy * ux + gz * uw);
            duy = 2.0f32 * (gx * ux + gz * uz);
            duz = 2.0f32 * (-gx * uw - 2.0f32 * gy * uz + gz * uy);
        }

        let dot = duw * uw + dux * ux + duy * uy + duz * uz;
        grad_t[base + 3usize] = (duw - dot * uw) * inv_q;
        grad_t[base + 4usize] = (dux - dot * ux) * inv_q;
        grad_t[base + 5usize] = (duy - dot * uy) * inv_q;
        grad_t[base + 6usize] = (duz - dot * uz) * inv_q;
        grad_t[base + 7usize] = 0.0f32;
        grad_t[base + 8usize] = 0.0f32;
        grad_t[base + 9usize] = 0.0f32;
    }
}
