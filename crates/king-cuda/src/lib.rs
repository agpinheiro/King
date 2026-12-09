//! Thin host layer over the CUDA driver API (`nvcuda.dll` / `libcuda.so`) plus the nvcc-built kernels.
//!
//! Hand-written FFI instead of `cudarc`: we need ~25 driver calls, `raw-dylib` removes the need
//! for any CUDA import lib or crate download, and there is no CUDA-13 compatibility risk.
//! On Linux it links `libcuda.so` (build.rs points the linker at the toolkit's `lib64/stubs`).
//! Kernels (`kernels/*.cu`) are built by build.rs into fatbins (sm_86 + sm_120 by default, `QR_CUDA_ARCHS`)
//! and embedded; the driver picks the SASS for the GPU at load time.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::{fmt, ptr};

type Res = c_int;
type Ptr = *mut c_void;

#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
unsafe extern "system" {
    fn cuInit(flags: c_uint) -> Res;
    fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> Res;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> Res;
    fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> Res;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Ptr, dev: c_int) -> Res;
    fn cuCtxSetCurrent(ctx: Ptr) -> Res;
    fn cuModuleLoadData(m: *mut Ptr, image: *const c_void) -> Res;
    fn cuModuleUnload(m: Ptr) -> Res;
    fn cuModuleGetFunction(f: *mut Ptr, m: Ptr, name: *const c_char) -> Res;
    fn cuModuleGetGlobal_v2(dptr: *mut u64, bytes: *mut usize, m: Ptr, name: *const c_char) -> Res;
    fn cuFuncSetAttribute(f: Ptr, attr: c_int, value: c_int) -> Res;
    fn cuLaunchKernel(f: Ptr, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                      smem: c_uint, s: Ptr, params: *mut *mut c_void, extra: *mut *mut c_void) -> Res;
    fn cuLaunchCooperativeKernel(f: Ptr, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                                 smem: c_uint, s: Ptr, params: *mut *mut c_void) -> Res;
    fn cuMemAlloc_v2(p: *mut u64, bytes: usize) -> Res;
    fn cuMemFree_v2(p: u64) -> Res;
    fn cuMemsetD8Async(p: u64, v: u8, n: usize, s: Ptr) -> Res;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, n: usize, s: Ptr) -> Res;
    fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, n: usize, s: Ptr) -> Res;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: u64, n: usize, s: Ptr) -> Res;
    fn cuMemHostAlloc(p: *mut Ptr, bytes: usize, flags: c_uint) -> Res;
    fn cuMemHostGetDevicePointer_v2(d: *mut u64, h: Ptr, flags: c_uint) -> Res;
    fn cuMemFreeHost(p: Ptr) -> Res;
    fn cuStreamCreate(s: *mut Ptr, flags: c_uint) -> Res;
    fn cuStreamDestroy_v2(s: Ptr) -> Res;
    fn cuStreamSynchronize(s: Ptr) -> Res;
    fn cuStreamQuery(s: Ptr) -> Res;
    fn cuEventCreate(e: *mut Ptr, flags: c_uint) -> Res;
    fn cuEventDestroy_v2(e: Ptr) -> Res;
    fn cuEventRecord(e: Ptr, s: Ptr) -> Res;
    fn cuStreamWaitEvent(s: Ptr, e: Ptr, flags: c_uint) -> Res;
    fn cuEventSynchronize(e: Ptr) -> Res;
    fn cuEventElapsedTime(ms: *mut f32, a: Ptr, b: Ptr) -> Res;
    fn cuGetErrorString(e: Res, s: *mut *const c_char) -> Res;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> Res;
    fn cuStreamBeginCapture_v2(s: Ptr, mode: c_int) -> Res;
    fn cuStreamEndCapture(s: Ptr, g: *mut Ptr) -> Res;
    fn cuGraphInstantiateWithFlags(e: *mut Ptr, g: Ptr, flags: u64) -> Res;
    fn cuGraphLaunch(e: Ptr, s: Ptr) -> Res;
    fn cuGraphExecDestroy(e: Ptr) -> Res;
    fn cuGraphDestroy(g: Ptr) -> Res;
}

pub const ATTR_SM_COUNT: i32 = 16;
/// CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
const FUNC_ATTR_MAX_DYN_SMEM: c_int = 8;
pub const ATTR_MEM_CLOCK_KHZ: i32 = 36;
pub const ATTR_BUS_WIDTH: i32 = 37;
/// Allocate pinned memory that the GPU can address directly (cuMemHostAlloc flag).
pub const HOSTALLOC_DEVICEMAP: u32 = 2;

/// CUDA driver error code + its message.
#[derive(Debug, Clone)]
pub struct Error {
    pub code: i32,
    pub msg: String,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA error {}: {}", self.code, self.msg)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn ck(r: Res) -> Result<()> {
    if r == 0 { return Ok(()); }
    let mut s: *const c_char = ptr::null();
    let msg = unsafe {
        if cuGetErrorString(r, &mut s) == 0 && !s.is_null() { CStr::from_ptr(s).to_string_lossy().into_owned() }
        else { "unknown error".into() }
    };
    Err(Error { code: r, msg })
}

/// Device 0 with its primary context made current on the calling thread.
pub struct Device { dev: c_int, ctx: Ptr }
impl Device {
    pub fn new() -> Result<Self> {
        let (mut dev, mut ctx) = (0, ptr::null_mut());
        unsafe {
            ck(cuInit(0))?;
            ck(cuDeviceGet(&mut dev, 0))?;
            ck(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
            ck(cuCtxSetCurrent(ctx))?;
        }
        Ok(Self { dev, ctx })
    }
    pub fn name(&self) -> Result<String> {
        let mut b = [0 as c_char; 128];
        unsafe { ck(cuDeviceGetName(b.as_mut_ptr(), 128, self.dev))?; Ok(CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned()) }
    }
    pub fn attr(&self, attr: i32) -> Result<i32> {
        let mut v = 0;
        unsafe { ck(cuDeviceGetAttribute(&mut v, attr, self.dev))?; }
        Ok(v)
    }
    /// (free, total) device memory in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0, 0);
        unsafe { ck(cuMemGetInfo_v2(&mut f, &mut t))?; }
        Ok((f, t))
    }
}
impl Device {
    /// Torna o contexto corrente na thread chamadora.
    pub fn make_current(&self) -> Result<()> { unsafe { ck(cuCtxSetCurrent(self.ctx)) } }
}
// Sem Drop: o contexto primario vive ate o fim do processo. Soltar a referencia destroi o contexto
// quando a ultima morre, e Stream/Module/DevBuf que ainda existirem dao access violation.

/// A loaded cubin. Functions stay valid while the module lives.
pub struct Module(Ptr);
impl Module {
    pub fn load(cubin: &[u8]) -> Result<Self> {
        let mut m = ptr::null_mut();
        unsafe { ck(cuModuleLoadData(&mut m, cubin.as_ptr().cast()))?; }
        Ok(Self(m))
    }
    pub fn function(&self, name: &str) -> Result<Function> {
        let c = std::ffi::CString::new(name).unwrap();
        let mut f = ptr::null_mut();
        unsafe { ck(cuModuleGetFunction(&mut f, self.0, c.as_ptr()))?; }
        Ok(Function(f))
    }
    /// Endereco de dispositivo e tamanho de uma variavel `__device__` do modulo.
    pub fn global(&self, name: &str) -> Result<(u64, usize)> {
        let c = std::ffi::CString::new(name).unwrap();
        let (mut p, mut n) = (0u64, 0usize);
        unsafe { ck(cuModuleGetGlobal_v2(&mut p, &mut n, self.0, c.as_ptr()))?; }
        Ok((p, n))
    }
}
impl Drop for Module { fn drop(&mut self) { unsafe { cuModuleUnload(self.0); } } }

#[derive(Clone, Copy)]
pub struct Function(Ptr);
impl Function {
    /// Allow up to `bytes` of dynamic shared memory per block (needed above 48 KiB).
    pub fn set_max_dynamic_smem(&self, bytes: u32) -> Result<()> {
        unsafe { ck(cuFuncSetAttribute(self.0, FUNC_ATTR_MAX_DYN_SMEM, bytes as c_int)) }
    }
}

#[derive(Clone, Copy)]
pub struct Launch { pub grid: (u32, u32, u32), pub block: (u32, u32, u32), pub smem: u32 }

pub struct Stream(Ptr);
impl Stream {
    pub fn new() -> Result<Self> {
        let mut s = ptr::null_mut();
        unsafe { ck(cuStreamCreate(&mut s, 1))?; } // CU_STREAM_NON_BLOCKING
        Ok(Self(s))
    }
    pub fn sync(&self) -> Result<()> { unsafe { ck(cuStreamSynchronize(self.0)) } }
    /// `true` se tudo o que foi enfileirado ja terminou. Tambem empurra para a GPU o que o driver ainda segura no lote do
    /// WDDM: depois de um lancamento, faz o kernel comecar ja, e nao so no proximo `sync`.
    pub fn query(&self) -> Result<bool> {
        match unsafe { cuStreamQuery(self.0) } { 600 => Ok(false), r => ck(r).map(|_| true) } // 600 = CUDA_ERROR_NOT_READY
    }

    /// Launch `f`. `args[i]` points to the value of kernel parameter i (e.g. `&mut dptr as *mut _ as *mut c_void`).
    /// # Safety
    /// `args` must match the kernel signature exactly and stay valid during the call.
    pub unsafe fn launch(&self, f: Function, cfg: Launch, args: &mut [*mut c_void]) -> Result<()> {
        let (g, b) = (cfg.grid, cfg.block);
        unsafe { ck(cuLaunchKernel(f.0, g.0, g.1, g.2, b.0, b.1, b.2, cfg.smem, self.0, args.as_mut_ptr(), ptr::null_mut())) }
    }
    /// Same, but all blocks are guaranteed co-resident (grid.sync() allowed).
    /// # Safety
    /// As [`Stream::launch`].
    pub unsafe fn launch_cooperative(&self, f: Function, cfg: Launch, args: &mut [*mut c_void]) -> Result<()> {
        let (g, b) = (cfg.grid, cfg.block);
        unsafe { ck(cuLaunchCooperativeKernel(f.0, g.0, g.1, g.2, b.0, b.1, b.2, cfg.smem, self.0, args.as_mut_ptr())) }
    }
    /// Trabalho enfileirado depois daqui so comeca depois do ultimo `record(e)` (em captura: vira uma aresta do graph).
    pub fn wait(&self, e: &Event) -> Result<()> { unsafe { ck(cuStreamWaitEvent(self.0, e.0, 0)) } }
    pub fn record(&self, e: &Event) -> Result<()> { unsafe { ck(cuEventRecord(e.0, self.0)) } }
    pub fn copy_htod<T: Copy>(&self, dst: &DevBuf, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        assert!(n <= dst.bytes, "copy_htod overflows buffer");
        unsafe { ck(cuMemcpyHtoDAsync_v2(dst.ptr, src.as_ptr().cast(), n, self.0)) }
    }
    /// `dst` must stay alive and unmoved until the stream is synchronized (pinned memory for real overlap).
    pub fn copy_dtoh<T: Copy>(&self, dst: &mut [T], src: &DevBuf) -> Result<()> {
        let n = std::mem::size_of_val(dst);
        assert!(n <= src.bytes, "copy_dtoh overflows buffer");
        unsafe { ck(cuMemcpyDtoHAsync_v2(dst.as_mut_ptr().cast(), src.ptr, n, self.0)) }
    }
    /// Dispositivo (ponteiro cru) -> host em `dst` (sem checagem de tamanho: o chamador garante).
    pub fn copy_dtoh_raw<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        unsafe { ck(cuMemcpyDtoHAsync_v2(dst.as_mut_ptr().cast(), src, std::mem::size_of_val(dst), self.0)) }
    }
    /// Copia `bytes` entre ponteiros de dispositivo (dentro do stream; vira um no em captura).
    pub fn copy_dtod_raw(&self, dst: u64, src: u64, bytes: usize) -> Result<()> { unsafe { ck(cuMemcpyDtoDAsync_v2(dst, src, bytes, self.0)) } }
    /// Host -> dispositivo em `dst` (ponteiro cru, sem checagem de tamanho: o chamador garante).
    pub fn copy_htod_raw<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        unsafe { ck(cuMemcpyHtoDAsync_v2(dst, src.as_ptr().cast(), std::mem::size_of_val(src), self.0)) }
    }
    pub fn memset(&self, dst: &DevBuf, v: u8) -> Result<()> { unsafe { ck(cuMemsetD8Async(dst.ptr, v, dst.bytes, self.0)) } }

    /// Starts recording everything enqueued on this stream into a graph instead of running it
    /// (CU_STREAM_CAPTURE_MODE_THREAD_LOCAL). Host memory used by copies must be pinned and keep its address.
    pub fn begin_capture(&self) -> Result<()> { unsafe { ck(cuStreamBeginCapture_v2(self.0, 1)) } }
    /// Ends the capture and instantiates the graph. Call it also after a failed capture to leave the stream usable.
    pub fn end_capture(&self) -> Result<Graph> {
        let (mut g, mut e) = (ptr::null_mut(), ptr::null_mut());
        unsafe {
            ck(cuStreamEndCapture(self.0, &mut g))?;
            let r = ck(cuGraphInstantiateWithFlags(&mut e, g, 0));
            cuGraphDestroy(g);
            r?;
        }
        Ok(Graph(e))
    }
}

/// An instantiated CUDA graph (one launch replays the whole captured sequence).
pub struct Graph(Ptr);
impl Graph {
    pub fn launch(&self, s: &Stream) -> Result<()> { unsafe { ck(cuGraphLaunch(self.0, s.0)) } }
}
impl Drop for Graph { fn drop(&mut self) { unsafe { cuGraphExecDestroy(self.0); } } }
impl Drop for Stream { fn drop(&mut self) { unsafe { cuStreamDestroy_v2(self.0); } } }

pub struct Event(Ptr);
impl Event {
    pub fn new() -> Result<Self> {
        let mut e = ptr::null_mut();
        unsafe { ck(cuEventCreate(&mut e, 0))?; }
        Ok(Self(e))
    }
    pub fn sync(&self) -> Result<()> { unsafe { ck(cuEventSynchronize(self.0)) } }
    /// Milliseconds from `start` to `self`; both must be recorded and `self` complete.
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        let mut ms = 0.0;
        unsafe { ck(cuEventElapsedTime(&mut ms, start.0, self.0))?; }
        Ok(ms)
    }
}
impl Drop for Event { fn drop(&mut self) { unsafe { cuEventDestroy_v2(self.0); } } }

/// Device allocation. `ptr` (CUdeviceptr) is what kernels take; pass `&mut buf.ptr` as an arg.
pub struct DevBuf { pub ptr: u64, pub bytes: usize }
/// Bytes pedidos em `DevBuf`s vivos (o que o processo alocou, sem o arredondamento do driver): a conta da VRAM na carga.
static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Bytes pedidos em `DevBuf`s vivos.
pub fn live_bytes() -> usize { LIVE.load(std::sync::atomic::Ordering::Relaxed) }

/// Regiao de uma arena: um `cuMemAlloc` dividido entre varios `DevBuf` (`live` deles vivos), do escopo `scope`. `own` falso:
/// memoria emprestada (`Arena::lend`), que nao volta ao driver.
struct Region { base: u64, cap: usize, used: usize, live: usize, scope: usize, own: bool }
/// Regioes vivas e o escopo aberto (0 = nenhum: `DevBuf::new` vai direto ao driver).
static ARENA: std::sync::Mutex<(Vec<Region>, usize, usize)> = std::sync::Mutex::new((Vec::new(), 0, 0));
/// Regiao minima de uma arena.
const REGION: usize = 32 << 20;

/// Arena aberta ate o drop: os `DevBuf::new` desse meio tempo sub-alocam regioes de >= 32 MiB em vez de um `cuMemAlloc`
/// cada. O driver arredonda toda alocacao grande a 2 MiB: nos ~700 tensores do modelo isso eram ~1 GiB de VRAM. Cada
/// regiao e liberada quando o ultimo `DevBuf` dela cai; so as do escopo atual recebem alocacoes novas (as de um escopo
/// anterior nao reaproveitam buracos). Para o que vive junto (pesos, caches, um workspace), nao para temporarios soltos.
pub struct Arena { prev: usize, id: usize }
impl Arena {
    pub fn open() -> Self {
        let mut a = ARENA.lock().unwrap();
        let id = a.2 + 1;
        a.2 = id;
        let prev = std::mem::replace(&mut a.1, id);
        Self { prev, id }
    }
    /// Empresta `[base, base + cap)` (memoria de outro dono, que o chamador garante sem uso ate o ultimo `DevBuf` dela cair)
    /// como regiao deste escopo: os `DevBuf::new` a usam antes de pedir regioes novas ao driver, e ela nunca e liberada.
    pub fn lend(&self, base: u64, cap: usize) {
        ARENA.lock().unwrap().0.push(Region { base, cap, used: 0, live: 0, scope: self.id, own: false });
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        let mut a = ARENA.lock().unwrap();
        a.1 = self.prev;
        // emprestimo que ninguem usou: sai ja (os usados saem com o ultimo `DevBuf`)
        let id = self.id;
        a.0.retain(|r| r.own || r.scope != id || r.live > 0);
    }
}

/// A regiao (de `regs`: (cap, used)) em que um pedido de `b` bytes sobra menos espaco.
fn fit(regs: impl Iterator<Item = (usize, usize)>, b: usize) -> Option<usize> {
    regs.enumerate().filter(|&(_, (cap, used))| cap - used >= b).min_by_key(|&(_, (cap, used))| cap - used).map(|(i, _)| i)
}
/// Bytes que uma arena nova pede ao driver para os pedidos `sizes` (na ordem), com `lent` bytes emprestados (`Arena::lend`)
/// antes deles: a mesma conta de `DevBuf::new`, sem alocar.
pub fn arena_need(sizes: &[usize], lent: usize) -> usize {
    let mut regs: Vec<(usize, usize)> = if lent > 0 { vec![(lent, 0)] } else { vec![] };
    let mut need = 0;
    for &n in sizes {
        let b = n.max(1).next_multiple_of(256);
        let i = fit(regs.iter().copied(), b).unwrap_or_else(|| {
            let cap = b.max(REGION).next_multiple_of(2 << 20);
            need += cap;
            regs.push((cap, 0));
            regs.len() - 1
        });
        regs[i].1 += b;
    }
    need
}

/// Bytes das regioes de arena vivas e quanto delas ja foi dado a `DevBuf`s (a diferenca e a sobra das regioes).
pub fn arena_bytes() -> (usize, usize) {
    let a = ARENA.lock().unwrap();
    (a.0.iter().filter(|r| r.own).map(|r| r.cap).sum(), a.0.iter().filter(|r| r.own).map(|r| r.used).sum())
}

impl DevBuf {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut p = 0;
        {
            let mut a = ARENA.lock().unwrap();
            let scope = a.1;
            if scope != 0 {
                let b = bytes.max(1).next_multiple_of(256);
                // a regiao do escopo em que o pedido sobra menos espaco
                let ix: Vec<usize> = (0..a.0.len()).filter(|&i| a.0[i].scope == scope).collect();
                let i = match fit(ix.iter().map(|&i| (a.0[i].cap, a.0[i].used)), b) {
                    Some(j) => ix[j],
                    None => {
                        let cap = b.max(REGION).next_multiple_of(2 << 20);
                        let mut base = 0;
                        unsafe { ck(cuMemAlloc_v2(&mut base, cap))?; }
                        a.0.push(Region { base, cap, used: 0, live: 0, scope, own: true });
                        a.0.len() - 1
                    }
                };
                let r = &mut a.0[i];
                p = r.base + r.used as u64;
                r.used += b;
                r.live += 1;
            }
        }
        if p == 0 { unsafe { ck(cuMemAlloc_v2(&mut p, bytes))?; } }
        LIVE.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(Self { ptr: p, bytes })
    }
}
impl Drop for DevBuf {
    fn drop(&mut self) {
        // `ManuallyDrop` de vistas (`DevBuf { ptr, bytes }` montado a mao) nunca chega aqui; so o que `new` contou
        LIVE.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        let mut a = ARENA.lock().unwrap();
        // um emprestimo fica dentro da regiao do dono (`Arena::lend` de um `DevBuf` de arena): ele vem primeiro
        let has = |r: &Region| self.ptr >= r.base && self.ptr < r.base + r.cap as u64;
        match a.0.iter().position(|r| !r.own && has(r)).or_else(|| a.0.iter().position(has)) {
            Some(i) => {
                a.0[i].live -= 1;
                if a.0[i].live == 0 { let r = a.0.swap_remove(i); if r.own { unsafe { cuMemFree_v2(r.base); } } }
            }
            None => unsafe { cuMemFree_v2(self.ptr); },
        }
    }
}

/// Pinned host memory mapped into the device address space (zero-copy for kernels).
pub struct PinnedBuf { host: Ptr, pub dev_ptr: u64, pub bytes: usize }
impl PinnedBuf {
    pub fn new(bytes: usize) -> Result<Self> {
        let (mut h, mut d) = (ptr::null_mut(), 0);
        unsafe {
            ck(cuMemHostAlloc(&mut h, bytes, HOSTALLOC_DEVICEMAP))?;
            if let Err(e) = ck(cuMemHostGetDevicePointer_v2(&mut d, h, 0)) { cuMemFreeHost(h); return Err(e); }
        }
        Ok(Self { host: h, dev_ptr: d, bytes })
    }
    pub fn as_ptr(&self) -> *mut u8 { self.host.cast() }
    pub fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.as_ptr(), self.bytes) } }
    pub fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.as_ptr(), self.bytes) } }
}
impl Drop for PinnedBuf { fn drop(&mut self) { unsafe { cuMemFreeHost(self.host); } } }

/// Embedded cubins, one per `kernels/*.cu`: `kernels/foo.cu` -> `cubin::FOO` (gerado pelo build.rs).
pub mod cubin {
    include!(concat!(env!("OUT_DIR"), "/cubins.rs"));
}

/// Erase a kernel argument for [`Stream::launch`].
#[macro_export]
macro_rules! arg { ($v:expr) => { &mut $v as *mut _ as *mut ::std::ffi::c_void }; }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_add_round_trip() {
        let _dev = Device::new().unwrap();
        let m = Module::load(cubin::VEC_ADD).unwrap();
        let f = m.function("vec_add").unwrap();
        let n = 1000u32;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| 2.0 * i as f32).collect();
        let (da, db, mut dc) = (DevBuf::new(4000).unwrap(), DevBuf::new(4000).unwrap(), DevBuf::new(4000).unwrap());
        let s = Stream::new().unwrap();
        s.copy_htod(&da, &a).unwrap();
        s.copy_htod(&db, &b).unwrap();
        let (mut pa, mut pb, mut n_) = (da.ptr, db.ptr, n);
        unsafe {
            s.launch(f, Launch { grid: (4, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(pa), arg!(pb), arg!(dc.ptr), arg!(n_)]).unwrap();
        }
        let mut c = vec![0f32; n as usize];
        s.copy_dtoh(&mut c, &dc).unwrap();
        s.sync().unwrap();
        assert!(c.iter().enumerate().all(|(i, &v)| v == 3.0 * i as f32));
        let _ = (&mut pa, &mut pb, &mut n_, &mut dc);
    }

    /// Dois `DevBuf` numa arena dividem a mesma regiao sem se sobrepor; fora dela, `DevBuf::new` volta ao driver.
    #[test]
    fn arena_packs_without_overlap() {
        let _dev = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let (a, b) = {
            let _ar = Arena::open();
            (DevBuf::new(1000).unwrap(), DevBuf::new(3 << 20).unwrap())
        };
        assert!(b.ptr >= a.ptr + 1024 && b.ptr - a.ptr < (REGION as u64), "a {:x} b {:x}", a.ptr, b.ptr);
        let c = DevBuf::new(4).unwrap();
        assert!(c.ptr < a.ptr || c.ptr >= a.ptr + REGION as u64, "fora da arena caiu dentro da regiao");
        let (va, vb) = (vec![7u8; 1000], vec![9u8; 3 << 20]);
        s.copy_htod(&a, &va).unwrap();
        s.copy_htod(&b, &vb).unwrap();
        let (mut ra, mut rb) = (vec![0u8; 1000], vec![0u8; 3 << 20]);
        s.copy_dtoh(&mut ra, &a).unwrap();
        s.copy_dtoh(&mut rb, &b).unwrap();
        s.sync().unwrap();
        assert!(ra == va && rb == vb);
    }

    /// `Arena::lend`: o que cabe no emprestimo cai dentro dele (o resto em regioes novas, como `arena_need` conta), e o
    /// emprestimo sai da arena sem ser liberado quando o ultimo `DevBuf` dele cai.
    #[test]
    fn arena_lends_without_freeing() {
        let _dev = Device::new().unwrap();
        let s = Stream::new().unwrap();
        const M: usize = 1 << 20;
        // o dono numa arena (como as copias do King Engine): o emprestimo fica dentro de uma regiao viva
        let own = { let _ar = Arena::open(); DevBuf::new(4 * M).unwrap() };
        let inside = |b: &DevBuf| b.ptr >= own.ptr && b.ptr + b.bytes as u64 <= own.ptr + own.bytes as u64;
        assert_eq!(arena_need(&[3 * M, 40 * M, M], 4 * M), 40 * M);
        assert_eq!(arena_need(&[M], 0), REGION);
        {
            let ar = Arena::open();
            ar.lend(own.ptr, own.bytes);
            let v = [DevBuf::new(3 * M).unwrap(), DevBuf::new(40 * M).unwrap(), DevBuf::new(M).unwrap()];
            drop(ar);
            assert!(inside(&v[0]) && !inside(&v[1]) && inside(&v[2]));
        }
        // emprestimo devolvido: uma arena nova nao o usa, e a memoria segue valida
        { let _ar = Arena::open(); assert!(!inside(&DevBuf::new(M).unwrap())); }
        { let ar = Arena::open(); ar.lend(own.ptr, own.bytes); }   // sem uso: sai no drop da arena
        { let _ar = Arena::open(); assert!(!inside(&DevBuf::new(M).unwrap())); }
        assert_eq!(ARENA.lock().unwrap().0.iter().filter(|r| r.base == own.ptr).map(|r| (r.own, r.live)).collect::<Vec<_>>(), [(true, 1)]);
        let v = vec![5u8; 4 * M];
        s.copy_htod(&own, &v).unwrap();
        let mut r = vec![0u8; 4 * M];
        s.copy_dtoh(&mut r, &own).unwrap();
        s.sync().unwrap();
        assert!(r == v);
    }

    /// Captura `c = a + b` com copia DtoH para memoria pinned; muda a entrada e relanca: o graph le o dado novo.
    #[test]
    fn graph_replays_with_new_data() {
        let _dev = Device::new().unwrap();
        let m = Module::load(cubin::VEC_ADD).unwrap();
        let f = m.function("vec_add").unwrap();
        let n = 256u32;
        let (da, db, dc) = (DevBuf::new(1024).unwrap(), DevBuf::new(1024).unwrap(), DevBuf::new(1024).unwrap());
        let s = Stream::new().unwrap();
        let host = PinnedBuf::new(1024).unwrap();
        let (hin, hout) = unsafe { (std::slice::from_raw_parts_mut(host.as_ptr().cast::<f32>(), 128), std::slice::from_raw_parts_mut(host.as_ptr().cast::<f32>().add(128), 128)) };
        s.begin_capture().unwrap();
        s.copy_htod(&da, &hin[..]).unwrap();
        s.copy_htod(&db, &hin[..]).unwrap();
        let (mut pa, mut pb, mut pc, mut n_) = (da.ptr, db.ptr, dc.ptr, 128u32);
        unsafe { s.launch(f, Launch { grid: (1, 1, 1), block: (n, 1, 1), smem: 0 }, &mut [arg!(pa), arg!(pb), arg!(pc), arg!(n_)]).unwrap(); }
        s.copy_dtoh(hout, &dc).unwrap();
        let g = s.end_capture().unwrap();
        for k in 1..4 {
            hin.iter_mut().enumerate().for_each(|(i, v)| *v = (i * k) as f32);
            g.launch(&s).unwrap();
            s.sync().unwrap();
            assert!(hout.iter().enumerate().all(|(i, &v)| v == 2.0 * (i * k) as f32), "replay {k}");
        }
        let _ = (&mut pa, &mut pb, &mut pc, &mut n_);
    }

    #[test]
    fn bad_kernel_name_is_err() {
        let _dev = Device::new().unwrap();
        let m = Module::load(cubin::VEC_ADD).unwrap();
        assert!(m.function("nope").is_err());
    }

    #[test]
    fn pinned_mapped_visible_to_kernel() {
        let _dev = Device::new().unwrap();
        let mut p = PinnedBuf::new(4096).unwrap();
        p.as_mut_slice()[0] = 7;
        assert_eq!(p.as_slice()[0], 7);
        assert_ne!(p.dev_ptr, 0);
    }
}
