fn main() {
    println!("cargo:rerun-if-changed=src/vt_decode.m");
    let has_catalog = std::env::var_os("CARGO_FEATURE_CATALOG").is_some();
    let target_vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    if has_catalog && target_vendor == "apple" {
        #[cfg(target_vendor = "apple")]
        {
            cc::Build::new()
                .file("src/vt_decode.m")
                .flag("-fobjc-arc")
                .flag("-ObjC")
                .compile("slam_ios_vt_decode");
            println!("cargo:rustc-link-lib=framework=VideoToolbox");
            println!("cargo:rustc-link-lib=framework=CoreMedia");
            println!("cargo:rustc-link-lib=framework=CoreVideo");
            println!("cargo:rustc-link-lib=framework=CoreFoundation");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
    }
}
