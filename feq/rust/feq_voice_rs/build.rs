use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let feq_dir = manifest_dir.parent().unwrap().parent().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    for f in ["feq_voice.h", "feq_voice.c", "qmxy_kernels.c", "qmxy_ops.c"] {
        println!("cargo:rerun-if-changed={}", feq_dir.join(f).display());
    }

    let cc = env::var("CC").unwrap_or_else(|_| {
        if Command::new("gcc").arg("--version").output().is_ok() {
            "gcc".to_string()
        } else {
            "clang".to_string()
        }
    });

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let mut simd: Vec<&str> = Vec::new();
    if target_arch == "x86_64" {
        simd.extend(["-mavx2", "-mfma", "-mf16c"]);
    } else if target_arch == "aarch64" {
        simd.push("-march=armv8-a+fp+simd");
    }

    let mut objs = Vec::new();
    for src in ["feq_voice.c", "qmxy_kernels.c", "qmxy_ops.c"] {
        let obj = out_dir.join(src.replace(".c", ".o"));
        let status = Command::new(&cc)
            .args(["-O3", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-DFEQ_VOICE_NO_MAIN"])
            .args(&simd)
            .arg(format!("-I{}", feq_dir.display()))
            .arg("-c")
            .arg(feq_dir.join(src))
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke C compiler (gcc/clang)");
        assert!(status.success(), "C compilation failed for {src}");
        objs.push(obj);
    }

    let lib_path = out_dir.join("libfeq_voice.a");
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .args(&objs)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed for libfeq_voice.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=feq_voice");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "windows" {
        println!("cargo:rustc-link-lib=psapi");
    } else {
        println!("cargo:rustc-link-lib=pthread");
    }
    println!("cargo:rustc-link-lib=m");
}
