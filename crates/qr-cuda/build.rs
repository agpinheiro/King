use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

const NVCC: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe";
const VSWHERE: &str = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";

/// Directory holding cl.exe (Hostx64\x64): via vswhere, else newest under the known 2022 editions.
fn find_ccbin() -> Option<PathBuf> {
    let latest = |msvc: PathBuf| {
        let mut vers: Vec<_> = fs::read_dir(msvc).ok()?.flatten().map(|e| e.path()).collect();
        vers.sort();
        vers.pop().map(|v| v.join(r"bin\Hostx64\x64")).filter(|p| p.join("cl.exe").exists())
    };
    if let Ok(o) = Command::new(VSWHERE)
        .args(["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
        .output()
    {
        let root = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if !root.is_empty() {
            if let Some(p) = latest(Path::new(&root).join(r"VC\Tools\MSVC")) { return Some(p); }
        }
    }
    ["Community", "Professional", "Enterprise", "BuildTools"].iter().find_map(|ed| {
        latest(PathBuf::from(format!(r"C:\Program Files\Microsoft Visual Studio\2022\{ed}\VC\Tools\MSVC")))
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=QR_NVCC");
    println!("cargo:rerun-if-changed=kernels");
    let nvcc = env::var("QR_NVCC").unwrap_or_else(|_| NVCC.to_string());
    if !Path::new(&nvcc).exists() {
        panic!("nvcc not found at `{nvcc}`; install CUDA 13.2 or set QR_NVCC to nvcc.exe");
    }
    let ccbin = find_ccbin().unwrap_or_else(|| {
        panic!("cl.exe not found (tried vswhere and VS 2022 default paths); install the MSVC x64 build tools")
    });
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    for entry in fs::read_dir("kernels").unwrap() {
        let src = entry.unwrap().path();
        if src.extension().is_none_or(|e| e != "cu") { continue; }
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out.join(src.file_stem().unwrap()).with_extension("cubin");
        let st = Command::new(&nvcc)
            .args(["-cubin", "-arch=sm_86", "-O3", "-std=c++17", "-lineinfo", "-Xcompiler", "/Zc:preprocessor", "-ccbin"])
            .arg(&ccbin).arg("-o").arg(&dst).arg(&src)
            .status().unwrap_or_else(|e| panic!("failed to run {nvcc}: {e}"));
        if !st.success() { panic!("nvcc failed on {}", src.display()); }
    }
}
