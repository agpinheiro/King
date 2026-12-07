use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

const NVCC: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe";
const NVCC_LINUX: &str = "/usr/local/cuda/bin/nvcc";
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

/// s6.cu sem contracao implicita em FMA: a conta de uma coluna do King Engine com T colunas tem de sair bit a bit igual a
/// do passo de 1 token, e a contracao do nvcc muda de uma instancia do template para outra (docs/mtp-plan.md, fase 0b).
/// Os FMA dos lacos quentes estao escritos a mao (`__fmaf_rn`), iguais em toda instancia.
fn fmad(src: &Path) -> &'static [&'static str] {
    let on = std::env::var("QR_S6_FMAD").is_ok_and(|v| v == "1");
    if !on && src.file_name().is_some_and(|f| f == "s6.cu") { &["-fmad=false"] } else { &[] }
}

fn main() {
    println!("cargo:rerun-if-env-changed=QR_NVCC");
    println!("cargo:rerun-if-env-changed=QR_S6_FMAD");
    println!("cargo:rerun-if-env-changed=QR_CUDA_ARCHS");
    // arquiteturas no fatbin: 86 = RTX 3090, 120 = RTX 5090 (o driver escolhe o SASS da placa ao carregar).
    // A ultima tambem vai como PTX, para placas mais novas. QR_CUDA_ARCHS=86 compila so a 3090 (metade do tempo).
    let archs = env::var("QR_CUDA_ARCHS").unwrap_or_else(|_| "86,120".to_string());
    let archs: Vec<&str> = archs.split(',').map(str::trim).filter(|a| !a.is_empty()).collect();
    assert!(!archs.is_empty() && archs.iter().all(|a| a.chars().all(|c| c.is_ascii_digit())), "QR_CUDA_ARCHS: lista como 86,120");
    let mut gencode: Vec<String> = archs.iter().map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}")).collect();
    let last = archs[archs.len() - 1];
    gencode.push(format!("-gencode=arch=compute_{last},code=compute_{last}"));
    let tag = archs.join("_");
    println!("cargo:rerun-if-changed=kernels");
    let windows = env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let nvcc = env::var("QR_NVCC").unwrap_or_else(|_| (if windows { NVCC } else { NVCC_LINUX }).to_string());
    if !Path::new(&nvcc).exists() {
        panic!("nvcc not found at `{nvcc}`; install CUDA 13.2 or set QR_NVCC to the nvcc binary");
    }
    // host: MSVC no Windows, com o preprocessador conforme que os headers do CCCL exigem; no Linux o gcc padrao do nvcc
    let host: Vec<OsString> = if windows {
        let ccbin = find_ccbin().unwrap_or_else(|| {
            panic!("cl.exe not found (tried vswhere and VS 2022 default paths); install the MSVC x64 build tools")
        });
        vec!["-Xcompiler".into(), "/Zc:preprocessor".into(), "-Ikernels".into(), "-ccbin".into(), ccbin.into()]
    } else {
        // libcuda.so para o linker: o stub do toolkit; em tempo de execucao entra o libcuda.so.1 do driver
        println!("cargo:rustc-link-search=native={}", Path::new(&nvcc).parent().unwrap().join("../lib64/stubs").display());
        vec!["-Ikernels".into()]
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // um .cu por arquivo -> fatbin + constante em cubins.rs; .cuh em kernels/ sao headers compartilhados
    let mut srcs: Vec<PathBuf> = fs::read_dir("kernels").unwrap().map(|e| e.unwrap().path()).collect();
    srcs.sort();
    let mut consts = String::new();
    for src in srcs {
        if src.extension().is_some_and(|e| e == "cuh") { println!("cargo:rerun-if-changed={}", src.display()); }
        if src.extension().is_none_or(|e| e != "cu") { continue; }
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out.join(format!("{}.sm{tag}.fatbin", src.file_stem().unwrap().to_str().unwrap()));
        // fatbin em dia (mais novo que o .cu e que todos os .cuh): nao recompila (cada nvcc leva ~15 s)
        let newest = |dir: &Path| fs::read_dir(dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "cuh")).filter_map(|e| e.metadata().ok()?.modified().ok()).max();
        let fresh = fs::metadata(&dst).and_then(|m| m.modified()).ok().is_some_and(|d| {
            fs::metadata(&src).and_then(|m| m.modified()).is_ok_and(|s| s <= d) && newest(Path::new("kernels")).is_none_or(|h| h <= d)
        });
        if !fresh {
        let st = Command::new(&nvcc)
            .arg("-fatbin").args(&gencode)
            .args(["-O3", "-std=c++17", "-lineinfo"]).args(fmad(&src)).args(&host).arg("-o").arg(&dst).arg(&src)
            .status().unwrap_or_else(|e| panic!("failed to run {nvcc}: {e}"));
        if !st.success() { panic!("nvcc failed on {}", src.display()); }
        }
        let stem = src.file_stem().unwrap().to_str().unwrap();
        consts += &format!("pub static {}: &[u8] = include_bytes!(r\"{}\");
", stem.to_uppercase(), dst.display());
    }
    fs::write(out.join("cubins.rs"), consts).unwrap();
}
