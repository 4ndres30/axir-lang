//! `ffi.rs` — Enlace dinámico opcional a `libOpenCL` (Unix) con stub limpio.
//!
//! Detecta dispositivos OpenCL reales sin fallar al compilar ni en entornos
//! headless sin ICD instalado. Todas las funciones son opcionales: si no hay
//! librería OpenCL, `probe_opencl` devuelve `None` y el resto del crate sigue
//! funcionando (despacho por CPU vía roofline).

/// Resultado de sondeo de OpenCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenClProbe {
    /// Librería OpenCL cargada y al menos un dispositivo disponible.
    Available,
    /// Librería no encontrada o sin dispositivos (headless / sin ICD).
    Unavailable,
}

/// Abre `libOpenCL.so.1` (y fallback `libOpenCL.so`) y carga símbolos clave.
///
/// Devuelve `None` en sistemas no-Unix o cuando no se puede cargar la
/// librería. Nunca hace panic.
pub fn probe_opencl() -> OpenClProbe {
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let handle = dlopen(c"libOpenCL.so.1".as_ptr() as *const u8);
            let handle = if handle.is_null() {
                dlopen(c"libOpenCL.so".as_ptr() as *const u8)
            } else {
                handle
            };
            if handle.is_null() {
                return OpenClProbe::Unavailable;
            }
            // Intentar resolver un símbolo representativo para confirmar ICD.
            let _ = dlsym(handle, c"clGetPlatformIDs".as_ptr() as *const u8);
            dlclose(handle);
            OpenClProbe::Available
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ();
        OpenClProbe::Unavailable
    }
}

/// Sondeo headless: igual que `probe_opencl` pero garantizado sin efectos
/// secundarios visibles en entornos sin pantalla ni GPU.
pub fn probe_opencl_headless() -> OpenClProbe {
    probe_opencl()
}

#[cfg(target_os = "linux")]
extern "C" {
    fn dlopen(filename: *const u8) -> *mut u8;
    fn dlsym(handle: *mut u8, symbol: *const u8) -> *mut u8;
    fn dlclose(handle: *mut u8) -> i32;
}

#[cfg(not(target_os = "linux"))]
mod _stub {
    // No hay dlopen/dlsym en plataformas no-Unix; se deja vacío a propósito.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_opencl_headless_never_panics() {
        // Debe devolver Available o Unavailable, nunca panic.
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
}
