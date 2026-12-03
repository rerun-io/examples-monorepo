//! Real camera calibrations, as logged, for the crate's tests: the unit tests (`src/lib.rs`) and `tests/gpu_parity.rs`
//! include this file with `#[path]`, so it is not part of the extension.

/// A logged camera: `Pinhole` `fx fy cx cy`, `DistortionModel`, `DistortionCoefficients`, `Pinhole:resolution`.
#[derive(Clone, Copy)]
pub struct Calibration {
    pub name: &'static str,
    pub k: [f64; 4],
    pub model: &'static str,
    pub coefficients: &'static [f64],
    pub size: [f64; 2],
}

impl Calibration {
    /// The `fx fy cx cy` of the image box-filtered `halvings` times (focal `f s`, principal point `(c + 0.5) s - 0.5`),
    /// so full-resolution lenses fit a debug-build test.
    pub fn halved_k(&self, halvings: i32) -> [f64; 4] {
        let s = 0.5_f64.powi(halvings);
        let k = self.k;
        [
            k[0] * s,
            k[1] * s,
            (k[2] + 0.5) * s - 0.5,
            (k[3] + 0.5) * s - 0.5,
        ]
    }
}

/// `GenRobot` (`das_ego`) double sphere, alpha > 0.5: about a 200-degree field.
pub const GENROBOT: Calibration = Calibration {
    name: "GenRobot double sphere",
    k: [
        508.3254130426,
        509.8772917662,
        831.3277462404,
        668.4778376156,
    ],
    model: "double_sphere",
    coefficients: &[0.0004869995154, 0.5648301899],
    size: [1600.0, 1300.0],
};

/// `UmeTrack` Fisheye62 (front hemisphere, tangential terms).
pub const UMETRACK: Calibration = Calibration {
    name: "UmeTrack Fisheye62",
    k: [
        237.3129425049,
        237.5085449219,
        316.810760498,
        239.6474456787,
    ],
    model: "kannala_brandt",
    coefficients: &[
        -0.02072750032,
        0.1058211327,
        -0.09265342355,
        0.0331768766,
        -0.006634352729,
        0.0006159384502,
        -0.0007341865567,
        -0.0005631177919,
    ],
    size: [636.0, 480.0],
};

/// `EuRoC` cam0, Brown-Conrady radtan4 (radial fold at about 69 degrees).
pub const EUROC: Calibration = Calibration {
    name: "EuRoC Brown-Conrady",
    k: [458.6539916992, 457.2959899902, 367.2149963379, 248.375],
    model: "brown_conrady",
    coefficients: &[
        -0.2834081054,
        0.07395906746,
        0.0001935900073,
        1.761871135e-05,
    ],
    size: [752.0, 480.0],
};

/// The Mei terms of the Insta360 X5 factory lens: `xi`, half field, then V6's 13 distortion terms.
const X5_MEI: [f64; 15] = [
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
];

/// Insta360 X5 factory lens, Mei V6 unified (`gamma`, not the Pinhole, is the focal): a 200-degree circle that cuts
/// the corners off the square image.
pub const INSTA360_X5: Calibration = Calibration {
    name: "Insta360 X5 Mei V6",
    k: [
        1027.9614257812,
        1028.0457763672,
        1920.7650146484,
        1930.7626953125,
    ],
    model: "mei_v6_unified",
    coefficients: &{
        let mut c = [0.0; 17];
        c[0] = 3083.884277;
        c[1] = 3084.137451;
        let mut i = 0;
        while i < X5_MEI.len() {
            c[i + 2] = X5_MEI[i];
            i += 1;
        }
        c
    },
    size: [3840.0, 3840.0],
};

/// The same X5 lens as non-unified Mei V6 (the Pinhole's focal is Mei's `gamma`).
pub const INSTA360_X5_NON_UNIFIED: Calibration = Calibration {
    name: "Insta360 X5 Mei V6, non-unified",
    model: "mei_v6",
    coefficients: &X5_MEI,
    ..INSTA360_X5
};

/// The four logged cameras of the writer-parity cases, one per model family.
pub const REAL: [Calibration; 4] = [GENROBOT, UMETRACK, EUROC, INSTA360_X5];
