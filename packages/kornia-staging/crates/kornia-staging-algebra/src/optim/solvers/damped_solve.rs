//! One scaled dense damped normal-equation solve.
use crate::Scalar;
use nalgebra::{DMatrix, DVector};
use std::cell::RefCell;

#[derive(Default)]
struct DampedSolveScratch {
    lower: Vec<f64>,
    scales: Vec<f64>,
    rhs: Vec<f64>,
}

thread_local! {
    static DAMPED_SCRATCH: RefCell<DampedSolveScratch> = RefCell::new(DampedSolveScratch::default());
}

/// A damped solve refused its inputs or could not produce a finite increment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DampedSolveError {
    /// The normal matrix is empty or its dimensions disagree with the vectors.
    #[error("damped solve needs a nonempty square matrix and matching vectors")]
    ShapeMismatch,
    /// The solved increment is nonfinite or the factorization is singular.
    #[error("damped solve did not produce a finite increment")]
    NonFinite,
}

/// Solve a diagonally scaled symmetric positive definite system `L L^T x = rhs` in place.
/// `a` stores the column-major lower triangle (`row >= col`, stride `n`). Returns `false` if not SPD.
#[inline]
fn cholesky_solve_in_place(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let col_j = j * n;
        let mut diag = a[col_j + j];
        for k in 0..j {
            let l_jk = a[k * n + j];
            diag -= l_jk * l_jk;
        }
        if !diag.is_finite() || diag <= 1e-10 {
            return false;
        }
        let l_jj = diag.sqrt();
        a[col_j + j] = l_jj;
        let inv_l_jj = 1.0 / l_jj;
        // Left-looking column-major AXPY keeps inner loop unit-stride for NEON/AVX2 vectorization.
        for k in 0..j {
            let l_jk = a[k * n + j];
            let col_k = k * n;
            for i in (j + 1)..n {
                a[col_j + i] -= a[col_k + i] * l_jk;
            }
        }
        for i in (j + 1)..n {
            a[col_j + i] *= inv_l_jj;
        }
    }
    // Forward substitution: L y = rhs
    for j in 0..n {
        let col_j = j * n;
        let yj = rhs[j] / a[col_j + j];
        rhs[j] = yj;
        for i in (j + 1)..n {
            rhs[i] -= a[col_j + i] * yj;
        }
    }
    // Back substitution: L^T x = y
    for j in (0..n).rev() {
        let col_j = j * n;
        let mut sum = rhs[j];
        for i in (j + 1)..n {
            sum -= a[col_j + i] * rhs[i];
        }
        rhs[j] = sum / a[col_j + j];
    }
    true
}

/// Scale, factor, and solve `(H + diag(max(lambda * diag(H), min_lambda))) x = b` via
/// lower-triangular Cholesky into `increment`; returns `false` when LU fallback is needed.
#[allow(clippy::too_many_arguments)]
fn scaled_cholesky<S: Scalar>(
    h_slice: &[S],
    b_slice: &[S],
    lambda: S,
    min_lambda: S,
    size: usize,
    lower: &mut [f64],
    scales: &mut [f64],
    rhs: &mut [f64],
    increment: &mut DVector<S>,
) -> bool {
    for i in 0..size {
        let h_ii = h_slice[i * size + i];
        let diagonal = h_ii * lambda;
        let damped = if diagonal < min_lambda {
            min_lambda
        } else {
            diagonal
        };
        let diag_val = h_ii.to_f64() + damped.to_f64();
        let scale = diag_val.abs().sqrt();
        scales[i] = if scale > 0.0 { scale } else { 1.0 };
        lower[i * size + i] = diag_val / (scales[i] * scales[i]);
        rhs[i] = b_slice[i].to_f64() / scales[i];
    }
    for col in 0..size {
        let inv_sc = 1.0 / scales[col];
        let col_off = col * size;
        for row in (col + 1)..size {
            let sym =
                0.5 * (h_slice[col_off + row].to_f64() + h_slice[row * size + col].to_f64());
            lower[col_off + row] = sym * inv_sc / scales[row];
        }
    }
    if cholesky_solve_in_place(lower, rhs, size) {
        let mut ok = true;
        for i in 0..size {
            let v = S::from_literal(rhs[i] / scales[i]);
            increment[i] = v;
            ok &= v.is_finite();
        }
        return ok;
    }
    false
}

/// Attempt `(H + diag(max(lambda * diag(H), min_lambda))) x = b` in f64.
///
/// Uses symmetric diagonally scaled Cholesky LLT first, falling back to full-pivot LU for
/// rounded indefinite or near-singular normal matrices. The caller owns retries.
///
/// # Errors
/// Returns [`DampedSolveError::ShapeMismatch`] before writing the output when dimensions disagree.
/// A numerical failure returns [`DampedSolveError::NonFinite`]; its output must not be applied.
///
/// ```
/// use kornia_staging_algebra::optim::solvers::solve_scaled_damped;
/// use nalgebra::{DMatrix, DVector};
/// let mut step = DVector::zeros(1);
/// assert!(solve_scaled_damped(&DMatrix::identity(1, 1), &DVector::repeat(1, 1.0_f64), 1.0, 0.0, &mut step).is_ok());
/// assert_eq!(step[0], 0.5);
/// ```
pub fn solve_scaled_damped<S: Scalar>(
    h: &DMatrix<S>,
    b: &DVector<S>,
    lambda: S,
    min_lambda: S,
    increment: &mut DVector<S>,
) -> Result<(), DampedSolveError> {
    let size = b.len();
    if size == 0 || h.shape() != (size, size) || increment.len() != size {
        return Err(DampedSolveError::ShapeMismatch);
    }

    let h_slice = h.as_slice();
    let b_slice = b.as_slice();

    if size == 1 {
        let h_00 = h_slice[0];
        let diagonal = h_00 * lambda;
        let damped = if diagonal < min_lambda {
            min_lambda
        } else {
            diagonal
        };
        let v = S::from_literal(b_slice[0].to_f64() / (h_00.to_f64() + damped.to_f64()));
        if v.is_finite() {
            increment[0] = v;
            return Ok(());
        }
        return Err(DampedSolveError::NonFinite);
    }

    // Stack path for frame-update systems (15x15); larger keyframe systems reuse per-thread buffers.
    let solved = if size <= 16 {
        let mut lower = [0.0f64; 256];
        let mut scales = [1.0f64; 16];
        let mut rhs = [0.0f64; 16];
        scaled_cholesky(
            h_slice,
            b_slice,
            lambda,
            min_lambda,
            size,
            &mut lower[..size * size],
            &mut scales[..size],
            &mut rhs[..size],
            increment,
        )
    } else {
        DAMPED_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let nn = size * size;
            if sc.lower.len() < nn {
                sc.lower.resize(nn, 0.0);
            }
            if sc.scales.len() < size {
                sc.scales.resize(size, 1.0);
            }
            if sc.rhs.len() < size {
                sc.rhs.resize(size, 0.0);
            }
            let DampedSolveScratch {
                lower,
                scales,
                rhs,
            } = &mut *sc;
            scaled_cholesky(
                h_slice,
                b_slice,
                lambda,
                min_lambda,
                size,
                &mut lower[..nn],
                &mut scales[..size],
                &mut rhs[..size],
                increment,
            )
        })
    };
    if solved {
        return Ok(());
    }

    // Fallback to FullPivLU for rounded indefinite or rank-deficient systems.
    let mut working = h.map(|value| value.to_f64());
    for i in 0..size {
        let diagonal = h[(i, i)] * lambda;
        // A comparison rather than f32/f64::max retains a NaN on the left.
        let damped = if diagonal < min_lambda {
            min_lambda
        } else {
            diagonal
        };
        working[(i, i)] += damped.to_f64();
    }
    let scales = DVector::from_iterator(
        size,
        (0..size).map(|i| {
            let scale = working[(i, i)].abs().sqrt();
            if scale > 0.0 {
                scale
            } else {
                1.0
            }
        }),
    );
    for col in 0..size {
        for row in 0..size {
            working[(row, col)] /= scales[row] * scales[col];
        }
    }
    let factor = nalgebra::linalg::FullPivLU::new(working);
    let mut solution = b.map(|value| value.to_f64());
    solution.component_div_assign(&scales);
    if factor.solve_mut(&mut solution) {
        for i in 0..size {
            increment[i] = S::from_literal(solution[i] / scales[i]);
        }
    } else {
        increment.fill(S::from_literal(f64::NAN));
    }
    if increment.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(DampedSolveError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mismatched_shapes_preserve_the_output() {
        for (rows, cols, rhs, output) in [(0, 0, 0, 0), (2, 3, 2, 2), (2, 2, 3, 3), (2, 2, 2, 3)] {
            let mut step = DVector::repeat(output, 42.0_f64);
            let before = step.clone();
            assert_eq!(
                solve_scaled_damped(
                    &DMatrix::identity(rows, cols),
                    &DVector::zeros(rhs),
                    1.0,
                    0.0,
                    &mut step
                ),
                Err(DampedSolveError::ShapeMismatch)
            );
            assert_eq!(step, before);
        }
    }

    #[test]
    fn singular_solve_returns_a_typed_failure() {
        let mut step = DVector::zeros(1);
        assert_eq!(
            solve_scaled_damped(
                &DMatrix::zeros(1, 1),
                &DVector::repeat(1, 1.0_f64),
                0.0,
                0.0,
                &mut step
            ),
            Err(DampedSolveError::NonFinite)
        );
    }

    #[test]
    fn a_rounded_indefinite_system_still_has_a_finite_solve() {
        // Rounding can leave a tiny negative eigenvalue in a normal matrix.
        // Positive damping below one ulp does not guarantee a positive factor.
        let off = 1.0f32 + f32::EPSILON;
        let h = DMatrix::from_row_slice(2, 2, &[1.0, off, off, 1.0]);
        let b = DVector::from_element(2, 1.0f32);
        let lambda = 1e-9;
        let min_lambda = 1e-9;
        let mut inc = DVector::zeros(b.len());
        let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
        assert!(valid.is_ok());
        assert!((h * inc - b).norm() < 1e-6);
    }

    #[test]
    fn damping_below_f32_precision_still_regularizes_a_singular_system() {
        let h = DMatrix::from_element(2, 2, 1.0f32);
        let b = DVector::from_vec(vec![1.0f32, -1.0]);
        let lambda = 1e-9;
        let min_lambda = 1e-9;
        let mut inc = DVector::zeros(b.len());
        let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
        assert!(valid.is_ok());
        // Check in f64: rounding the damped matrix back to f32 removes its rank.
        let mut damped = h.map(f64::from);
        damped[(0, 0)] += f64::from(lambda);
        damped[(1, 1)] += f64::from(lambda);
        assert!((damped * inc.map(f64::from) - b.map(f64::from)).norm() < 1e-6);
    }

    proptest::proptest! {
        #[test]
        fn damped_system_has_a_small_residual(
            values in proptest::collection::vec(-1.0f64..1.0, 36),
            rhs in proptest::collection::vec(-1.0f64..1.0, 6),
            exponent in -10i32..0,
        ) {
            let g = DMatrix::from_row_slice(6, 6, &values);
            let h = g.transpose() * g * 10.0f64.powi(exponent);
            let b = DVector::from_vec(rhs);
            let lambda = 1e-3;
            let min_lambda = 1e-8;
            let mut inc = DVector::zeros(b.len());
            let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
            proptest::prop_assert!(valid.is_ok());
            let mut damped = h.clone();
            for i in 0..6 {
                damped[(i, i)] += (h[(i, i)] * lambda).max(min_lambda);
            }
            // The caller negates inc to solve H x = -b.
            proptest::prop_assert!((damped * -inc + &b).norm() < 1e-8 * (1.0 + b.norm()));
        }
    }
}
