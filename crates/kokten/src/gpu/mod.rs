//! GPU ile toplu çözümleme (NVIDIA CUDA sürücü API'si).
//!
//! * Derleme sırasında CUDA araç takımı **gerekmez**: sürücü kütüphanesi
//!   (`nvcuda.dll` / `libcuda.so.1`) çalışma anında `libloading` ile açılır.
//! * Çekirdek (`kernel.cu`) önceden derlenmiş bir fatbin olarak gömülüdür:
//!   sm_75, sm_80, sm_86, sm_89, sm_90 makine kodu + compute_75 PTX.
//!   `KOKTEN_CUDA_MODULE` ortam değişkeniyle başka bir fatbin/ptx/cubin verilebilir.
//! * Çekirdek, CPU'daki [`crate::search::best`] ile **aynı** tabloları, aynı
//!   deneme sırasını ve aynı eşitlik kuralını kullanır; sonuçlar birebir aynıdır.
//!
//! Her GPU iş parçacığı bir benzersiz sözcüğü çözer. Tipik kullanım: büyük bir
//! derlemin benzersiz sözcüklerini GPU'da çözüp kodlayıcı önbelleğini doldurmak
//! ([`crate::Tokenizer::encode_batch_gpu`]).

use crate::search::{Raw, Step, MAX_DEPTH};
use crate::tables::Tables;
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Mutex;

type CuResult = i32;
type CuDevice = i32;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevPtr = u64;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

/// Gömülü çekirdek modülü.
pub const KERNEL_FATBIN: &[u8] = include_bytes!("kernel.fatbin");
/// Çekirdeğin kaynak kodu (bilgi ve yeniden derleme için).
pub const KERNEL_SOURCE: &str = include_str!("kernel.cu");

#[derive(Debug, Clone)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU hatası: {}", self.0)
    }
}
impl std::error::Error for GpuError {}

struct Api {
    _lib: Library,
    init: unsafe extern "C" fn(u32) -> CuResult,
    device_get_count: unsafe extern "C" fn(*mut i32) -> CuResult,
    device_get: unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult,
    device_get_name: unsafe extern "C" fn(*mut c_char, i32, CuDevice) -> CuResult,
    device_get_attribute: unsafe extern "C" fn(*mut i32, i32, CuDevice) -> CuResult,
    primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut CuDevPtr, usize) -> CuResult,
    mem_free: unsafe extern "C" fn(CuDevPtr) -> CuResult,
    memcpy_htod: unsafe extern "C" fn(CuDevPtr, *const c_void, usize) -> CuResult,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevPtr, usize) -> CuResult,
    launch_kernel: unsafe extern "C" fn(
        CuFunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

impl Api {
    fn load() -> Result<Api, GpuError> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        let mut last = String::new();
        for name in names {
            match unsafe { Library::new(*name) } {
                Ok(lib) => return Self::from_lib(lib),
                Err(e) => last = e.to_string(),
            }
        }
        Err(GpuError(format!("CUDA sürücüsü bulunamadı ({last})")))
    }

    fn from_lib(lib: Library) -> Result<Api, GpuError> {
        macro_rules! sym {
            ($name:literal) => {
                unsafe {
                    *lib.get($name.as_bytes())
                        .map_err(|e| GpuError(format!("{} sembolü yok: {e}", $name)))?
                }
            };
        }
        Ok(Api {
            init: sym!("cuInit"),
            device_get_count: sym!("cuDeviceGetCount"),
            device_get: sym!("cuDeviceGet"),
            device_get_name: sym!("cuDeviceGetName"),
            device_get_attribute: sym!("cuDeviceGetAttribute"),
            primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
            primary_ctx_release: sym!("cuDevicePrimaryCtxRelease_v2"),
            ctx_set_current: sym!("cuCtxSetCurrent"),
            ctx_synchronize: sym!("cuCtxSynchronize"),
            module_load_data: sym!("cuModuleLoadData"),
            module_unload: sym!("cuModuleUnload"),
            module_get_function: sym!("cuModuleGetFunction"),
            mem_alloc: sym!("cuMemAlloc_v2"),
            mem_free: sym!("cuMemFree_v2"),
            memcpy_htod: sym!("cuMemcpyHtoD_v2"),
            memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
            launch_kernel: sym!("cuLaunchKernel"),
            get_error_string: sym!("cuGetErrorString"),
            _lib: lib,
        })
    }

    fn check(&self, r: CuResult, what: &str) -> Result<(), GpuError> {
        if r == 0 {
            return Ok(());
        }
        let mut p: *const c_char = std::ptr::null();
        unsafe { (self.get_error_string)(r, &mut p) };
        let msg = if p.is_null() { format!("kod {r}") } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
        Err(GpuError(format!("{what}: {msg}")))
    }
}

/// Çekirdeğe değerle geçirilen tablo işaretçileri (`kernel.cu` → `struct Tables`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceTables {
    t_mask: u64,
    t_first: u64,
    t_value: u64,
    vr_start: u64,
    vr_len: u64,
    v_state: u64,
    v_key: u64,
    v_vclass: u64,
    v_mask: u64,
    v_req: u64,
    v_forbid: u64,
    v_cost: u64,
    v_flags: u64,
    v_posc: u64,
    st_off: u64,
    st_final: u64,
    tr_morph: u64,
    tr_to: u64,
    tr_cost: u64,
    tr_flags: u64,
    m_base: u64,
    m_shift: u64,
    m_mask: u64,
    m_groups: u64,
    slot_start: u64,
    slot_count: u64,
    a_off: u64,
    a_len: u64,
    a_first: u64,
    a_key: u64,
    a_vclass: u64,
    a_mask: u64,
    a_req: u64,
    a_forbid: u64,
    a_pen: u64,
    a_chars: u64,
}

struct Inner {
    api: Api,
    dev: CuDevice,
    ctx: CuContext,
    module: CuModule,
    func: CuFunction,
    dt: DeviceTables,
    allocs: Vec<CuDevPtr>,
}

/// GPU çözümleyicisi.
pub struct Gpu {
    inner: Mutex<Inner>,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub multiprocessors: i32,
    pub table_bytes: usize,
}

// İşaretçiler yalnız kilit altında ve doğru bağlam etkinken kullanılır.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// Sözcük başına toplu çözüm sonucu.
pub type GpuBest = Option<Raw>;

impl Inner {
    fn upload<T: Copy>(&mut self, data: &[T]) -> Result<u64, GpuError> {
        let bytes = std::mem::size_of_val(data).max(1);
        let mut p: CuDevPtr = 0;
        unsafe {
            self.api.check((self.api.mem_alloc)(&mut p, bytes), "cuMemAlloc")?;
            if !data.is_empty() {
                self.api.check((self.api.memcpy_htod)(p, data.as_ptr() as *const c_void, std::mem::size_of_val(data)), "cuMemcpyHtoD")?;
            }
        }
        self.allocs.push(p);
        Ok(p)
    }
}

impl Gpu {
    /// Varsayılan çözümleyicinin tablolarıyla ilk GPU'yu açar.
    pub fn new(tables: &Tables) -> Result<Gpu, GpuError> {
        Self::with_device(tables, 0)
    }

    /// Bir CUDA aygıtı var mı (sürücü yüklenebiliyor ve aygıt sayısı > 0)?
    pub fn available() -> bool {
        match Api::load() {
            Ok(api) => unsafe {
                if (api.init)(0) != 0 {
                    return false;
                }
                let mut n = 0;
                (api.device_get_count)(&mut n) == 0 && n > 0
            },
            Err(_) => false,
        }
    }

    pub fn with_device(tables: &Tables, ordinal: i32) -> Result<Gpu, GpuError> {
        let api = Api::load()?;
        unsafe {
            api.check((api.init)(0), "cuInit")?;
            let mut count = 0;
            api.check((api.device_get_count)(&mut count), "cuDeviceGetCount")?;
            if count <= ordinal {
                return Err(GpuError(format!("aygıt {ordinal} yok (toplam {count})")));
            }
            let mut dev: CuDevice = 0;
            api.check((api.device_get)(&mut dev, ordinal), "cuDeviceGet")?;
            let mut name = [0 as c_char; 256];
            api.check((api.device_get_name)(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let (mut maj, mut min, mut sms) = (0, 0, 0);
            (api.device_get_attribute)(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            (api.device_get_attribute)(&mut min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
            (api.device_get_attribute)(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
            let mut ctx: CuContext = std::ptr::null_mut();
            api.check((api.primary_ctx_retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            api.check((api.ctx_set_current)(ctx), "cuCtxSetCurrent")?;

            // modül: ortam değişkeni ya da gömülü fatbin
            let image: Vec<u8> = match std::env::var("KOKTEN_CUDA_MODULE") {
                Ok(p) => {
                    let mut b = std::fs::read(&p).map_err(|e| GpuError(format!("{p}: {e}")))?;
                    if p.ends_with(".ptx") {
                        b.push(0);
                    }
                    b
                }
                Err(_) => KERNEL_FATBIN.to_vec(),
            };
            let mut module: CuModule = std::ptr::null_mut();
            api.check((api.module_load_data)(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let mut func: CuFunction = std::ptr::null_mut();
            let fname = CString::new("kokten_best").unwrap();
            api.check((api.module_get_function)(&mut func, module, fname.as_ptr()), "cuModuleGetFunction")?;

            let mut inner = Inner { api, dev, ctx, module, func, dt: DeviceTables::default(), allocs: Vec::new() };
            let t = tables;
            let before = 0usize;
            let mut total = before;
            macro_rules! up {
                ($field:ident, $src:expr) => {{
                    total += std::mem::size_of_val(&$src[..]);
                    inner.dt.$field = inner.upload(&$src[..])?;
                }};
            }
            up!(t_mask, t.trie.mask);
            up!(t_first, t.trie.first);
            up!(t_value, t.trie.value);
            up!(vr_start, t.vr_start);
            up!(vr_len, t.vr_len);
            up!(v_state, t.v_state);
            up!(v_key, t.v_key);
            up!(v_vclass, t.v_vclass);
            up!(v_mask, t.v_mask);
            up!(v_req, t.v_req);
            up!(v_forbid, t.v_forbid);
            up!(v_cost, t.v_cost);
            up!(v_flags, t.v_flags);
            up!(v_posc, t.v_posc);
            up!(st_off, t.st_off);
            up!(st_final, t.st_final);
            up!(tr_morph, t.tr_morph);
            up!(tr_to, t.tr_to);
            up!(tr_cost, t.tr_cost);
            up!(tr_flags, t.tr_flags);
            up!(m_base, t.m_base);
            up!(m_shift, t.m_shift);
            up!(m_mask, t.m_mask);
            up!(m_groups, t.m_groups);
            up!(slot_start, t.slot_start);
            up!(slot_count, t.slot_count);
            up!(a_off, t.a_off);
            up!(a_len, t.a_len);
            up!(a_first, t.a_first);
            up!(a_key, t.a_key);
            up!(a_vclass, t.a_vclass);
            up!(a_mask, t.a_mask);
            up!(a_req, t.a_req);
            up!(a_forbid, t.a_forbid);
            up!(a_pen, t.a_pen);
            up!(a_chars, t.a_chars);
            Ok(Gpu { inner: Mutex::new(inner), name, compute_capability: (maj, min), multiprocessors: sms, table_bytes: total })
        }
    }

    pub fn info(&self) -> String {
        format!(
            "{} (sm_{}{}, {} SM), tablo {:.1} MB",
            self.name,
            self.compute_capability.0,
            self.compute_capability.1,
            self.multiprocessors,
            self.table_bytes as f64 / 1e6
        )
    }

    /// Sözcükleri (alfabe kodları + büyük harf bayrakları) toplu çözer.
    /// Sonuç, CPU'daki [`crate::search::best`] ile birebir aynıdır.
    pub fn best_batch(&self, words: &[&[u8]], caps: &[u8]) -> Result<Vec<GpuBest>, GpuError> {
        assert_eq!(words.len(), caps.len());
        let mut out = Vec::with_capacity(words.len());
        const CHUNK: usize = 1 << 20;
        for (wc, cc) in words.chunks(CHUNK).zip(caps.chunks(CHUNK)) {
            out.extend(self.best_chunk(wc, cc)?);
        }
        Ok(out)
    }

    fn best_chunk(&self, words: &[&[u8]], caps: &[u8]) -> Result<Vec<GpuBest>, GpuError> {
        let n = words.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut flat: Vec<u8> = Vec::with_capacity(words.iter().map(|w| w.len()).sum());
        let mut offs: Vec<u32> = Vec::with_capacity(n + 1);
        offs.push(0);
        for w in words {
            flat.extend_from_slice(w);
            offs.push(flat.len() as u32);
        }
        let mut g = self.inner.lock().unwrap();
        let g = &mut *g;
        unsafe {
            g.api.check((g.api.ctx_set_current)(g.ctx), "cuCtxSetCurrent")?;
        }
        let mark = g.allocs.len();
        let res = (|| -> Result<Vec<GpuBest>, GpuError> {
            let d_words = g.upload(&flat)?;
            let d_offs = g.upload(&offs)?;
            let d_caps = g.upload(caps)?;
            let d_cost = g.upload(&vec![0i32; n])?;
            let d_var = g.upload(&vec![0u32; n])?;
            let d_root = g.upload(&vec![0u8; n])?;
            let d_n = g.upload(&vec![0u8; n])?;
            let d_steps = g.upload(&vec![0u8; n * MAX_DEPTH * 2])?;
            let mut dt = g.dt;
            let mut nw = n as i32;
            let (mut a1, mut a2, mut a3, mut a5, mut a6, mut a7, mut a8, mut a9) = (d_words, d_offs, d_caps, d_cost, d_var, d_root, d_n, d_steps);
            let mut params: [*mut c_void; 10] = [
                &mut dt as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut nw as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
            ];
            let block = 128u32;
            let grid = (n as u32).div_ceil(block);
            unsafe {
                g.api.check(
                    (g.api.launch_kernel)(g.func, grid, 1, 1, block, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()),
                    "cuLaunchKernel",
                )?;
                g.api.check((g.api.ctx_synchronize)(), "cuCtxSynchronize")?;
            }
            let mut cost = vec![0i32; n];
            let mut var = vec![0u32; n];
            let mut root = vec![0u8; n];
            let mut ns = vec![0u8; n];
            let mut steps = vec![0u8; n * MAX_DEPTH * 2];
            unsafe {
                let api = &g.api;
                api.check((api.memcpy_dtoh)(cost.as_mut_ptr() as *mut c_void, d_cost, n * 4), "cuMemcpyDtoH")?;
                api.check((api.memcpy_dtoh)(var.as_mut_ptr() as *mut c_void, d_var, n * 4), "cuMemcpyDtoH")?;
                api.check((api.memcpy_dtoh)(root.as_mut_ptr() as *mut c_void, d_root, n), "cuMemcpyDtoH")?;
                api.check((api.memcpy_dtoh)(ns.as_mut_ptr() as *mut c_void, d_n, n), "cuMemcpyDtoH")?;
                api.check((api.memcpy_dtoh)(steps.as_mut_ptr() as *mut c_void, d_steps, steps.len()), "cuMemcpyDtoH")?;
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if cost[i] == i32::MAX {
                    out.push(None);
                    continue;
                }
                let k = ns[i] as usize;
                let base = i * MAX_DEPTH * 2;
                let st = (0..k).map(|j| Step { morph: steps[base + 2 * j], end: steps[base + 2 * j + 1] }).collect();
                out.push(Some(Raw { variant: var[i], root_end: root[i], steps: st, cost: cost[i] }));
            }
            Ok(out)
        })();
        // geçici tamponları bırak
        for p in g.allocs.drain(mark..) {
            unsafe {
                (g.api.mem_free)(p);
            }
        }
        res
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let g = self.inner.get_mut().unwrap();
        unsafe {
            (g.api.ctx_set_current)(g.ctx);
            for p in g.allocs.drain(..) {
                (g.api.mem_free)(p);
            }
            (g.api.module_unload)(g.module);
            (g.api.primary_ctx_release)(g.dev);
        }
    }
}
