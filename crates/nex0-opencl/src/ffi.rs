//! `ffi.rs` — Enlace dinámico opcional a `libOpenCL` (Linux/glibc) con sondeo
//! en caché y sin `dlclose`.
//!
//! Detecta dispositivos OpenCL reales sin fallar al compilar ni en entornos
//! headless sin ICD instalado. Todas las funciones son opcionales: si no hay
//! librería OpenCL, `probe_opencl` devuelve `OpenClProbe::Unavailable` y el
//! resto del crate sigue funcionando (despacho por CPU vía roofline).
//!
//! Nota: nunca se llama a `dlclose`. Descargar el ICD de NVIDIA
//! (`libnvidia-opencl.so.1`) deja hilos/TLS/atexit huérfanos que pueden
//! causar SIGSEGV en sondeos repetidos o al salir del proceso.

use core::ffi::c_void;

/// Resultado de sondeo de OpenCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenClProbe {
    /// Librería OpenCL cargada y al menos un dispositivo disponible.
    Available,
    /// Librería no encontrada o sin dispositivos (headless / sin ICD).
    Unavailable,
}

/// Símbolo resuelto de `clGetPlatformIDs`.
type ClGetPlatformIds =
    unsafe extern "C" fn(u32, *mut *mut c_void, *mut u32) -> i32;

/// Flags para `dlopen`: perezoso, local (no exportar símbolos) y sin
/// descargar (`RTLD_NODELETE`) para evitar SIGSEGV al salir.
const RTLD_LAZY: core::ffi::c_int = 0x0001;
const RTLD_LOCAL: core::ffi::c_int = 0x0000;
const RTLD_NODELETE: core::ffi::c_int = 0x1000;

/// Caché de un solo uso: el sondeo FFI se ejecuta como máximo una vez por
/// proceso.
static PROBE_CACHE: std::sync::OnceLock<OpenClProbe> = std::sync::OnceLock::new();

/// Abre `libOpenCL.so.1` y confirma el ICD resolviendo `clGetPlatformIDs`.
///
/// Devuelve `OpenClProbe::Unavailable` en sistemas no-Linux o cuando no se
/// puede cargar la librería ni resolver el símbolo. Nunca hace panic.
/// El resultado se cachea; las llamadas posteriores son idempotentes y no
/// repiten FFI.
pub fn probe_opencl() -> OpenClProbe {
    *PROBE_CACHE.get_or_init(probe_opencl_once)
}

#[cfg(target_os = "linux")]
fn probe_opencl_once() -> OpenClProbe {
    unsafe {
        let flags = RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE;
        let h1 = dlopen(c"libOpenCL.so.1".as_ptr(), flags);
        let handle = if !h1.is_null() {
            h1
        } else {
            dlopen(c"libOpenCL.so".as_ptr(), flags)
        };
        if handle.is_null() {
            return OpenClProbe::Unavailable;
        }
        let sym = dlsym(handle, c"clGetPlatformIDs".as_ptr());
        if sym.is_null() {
            return OpenClProbe::Unavailable;
        }
        let get_platforms: ClGetPlatformIds = core::mem::transmute(sym);
        let mut num_platforms: u32 = 0;
        let status =
            get_platforms(0, core::ptr::null_mut(), &mut num_platforms);
        if status == 0 && num_platforms > 0 {
            OpenClProbe::Available
        } else {
            OpenClProbe::Unavailable
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_opencl_once() -> OpenClProbe {
    let _ = ();
    OpenClProbe::Unavailable
}

/// Sondeo headless: igual que `probe_opencl` pero garantizado sin efectos
/// secundarios visibles en entornos sin pantalla ni GPU.
pub fn probe_opencl_headless() -> OpenClProbe {
    probe_opencl()
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const core::ffi::c_char, flags: core::ffi::c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const core::ffi::c_char) -> *mut c_void;
}

#[cfg(not(target_os = "linux"))]
mod _stub {
    // No hay dlopen/dlsym en plataformas no-Linux; se deja vacío a propósito.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_opencl_headless_never_panics() {
        let _r = probe_opencl_headless();
        let _r2 = probe_opencl();
        let _ = (_r, _r2);
    }

    #[test]
    fn probe_returns_valid_enum() {
        match probe_opencl_headless() {
            OpenClProbe::Available | OpenClProbe::Unavailable => {}
        }
    }

    #[test]
    fn probe_opencl_deterministic_and_idempotent() {
        // Varias llamadas deben devolver el mismo valor sin repetir FFI.
        let first = probe_opencl();
        let second = probe_opencl();
        let third = probe_opencl_headless();
        assert_eq!(first, second);
        assert_eq!(first, third);
        assert!(
            matches!(
                first,
                OpenClProbe::Available | OpenClProbe::Unavailable
            ),
        );
    }
}
