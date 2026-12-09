//! `nex0-opencl` — Capa OpenCL para NEX-0 v1.3.0.
//!
//! Ofrece:
//! - `ffi`: enlace dinámico opcional a `libOpenCL` con sondeo headless.
//! - `roofline`: modelo Roofline y despachador Optimus de 3 niveles.
//! - `arena`: `PersistentSoAArena` con presupuesto de VRAM y alineación 128 B.
//! - `clbin_cache`: caché de binarios `.clbin` fuera de `C:` con cuota.

pub mod arena;
pub mod clbin_cache;
pub mod ffi;
pub mod roofline;

// ---------------------------------------------------------------------------
// Pruebas unitarias del crate
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// D3cold vs residente y ahorro de precisión (f16/i8).
    ///
    /// Usa `HardwareProfile::tuf_f15_i5_gtx1650()` y `decide_optimus`.
    #[test]
    fn optimus_d3cold_vs_resident_and_precision_savings() {
        let hw = roofline::HardwareProfile::tuf_f15_i5_gtx1650();
        let elements: u64 = 1_000_000;

        // 1. Datos residentes y dGPU despierta -> DgpuResident.
        let wl_resident = roofline::WorkloadDesc {
            elements,
            dims: 1024,
            precision: roofline::PrecisionProfile::Strict,
            is_resident: true,
            dgpu_sleeping: false,
            flops_per_elem: 10.0,
        };
        let (dec_resident, _traf) = roofline::decide_optimus(&hw, &wl_resident);
        assert_eq!(
            dec_resident,
            roofline::OptimusDecision::DgpuResident,
            "datos residentes + dGPU despierta debe elegir DgpuResident"
        );

        // 2. Datos no residentes, dGPU dormida (D3cold), carga pequeña:
        // el despertar no se amortiza -> no DgpuWakeAndRun.
        let wl_sleeping = roofline::WorkloadDesc {
            elements: 100,
            dims: 10,
            precision: roofline::PrecisionProfile::Strict,
            is_resident: false,
            dgpu_sleeping: true,
            flops_per_elem: 2.0,
        };
        let (dec_sleeping, _traf) = roofline::decide_optimus(&hw, &wl_sleeping);
        assert_ne!(
            dec_sleeping,
            roofline::OptimusDecision::DgpuWakeAndRun,
            "carga pequeña + D3cold no debe despertar la dGPU"
        );

        // 3. Ahorro de tráfico por precisión: f16 = -50%, i8 = -75% vs f32.
        let make_wl = |p: roofline::PrecisionProfile| roofline::WorkloadDesc {
            elements,
            dims: 1024,
            precision: p,
            is_resident: false,
            dgpu_sleeping: false,
            flops_per_elem: 5.0,
        };
        let (_, t32) = roofline::decide_optimus(&hw, &make_wl(roofline::PrecisionProfile::Strict));
        let (_, t16) = roofline::decide_optimus(&hw, &make_wl(roofline::PrecisionProfile::Balanced));
        let (_, t8) = roofline::decide_optimus(&hw, &make_wl(roofline::PrecisionProfile::Fast));
        assert_eq!(t32.bytes_vram, 4_000_000);
        assert_eq!(t16.bytes_vram, 2_000_000);
        assert_eq!(t8.bytes_vram, 1_000_000);
        assert_eq!(t32.saved_pct_vs_f32, 0);
        assert_eq!(t16.saved_pct_vs_f32, 50);
        assert_eq!(t8.saved_pct_vs_f32, 75);
    }

    /// Presupuesto de VRAM y residencia del arena.
    #[test]
    fn arena_budget_and_residency() {
        let mut arena = arena::PersistentSoAArena::default();
        assert_eq!(arena.vram_budget_bytes, arena::VRAM_BUDGET_DEFAULT);
        assert_eq!(arena.used_bytes(), 0);

        let off_a = arena.alloc_buffer("cos_a", 1024).unwrap();
        assert_eq!(off_a, 0);
        assert!(arena.is_resident("cos_a"));
        assert_eq!(arena.used_bytes(), 1024);

        // Reutiliza si existe con suficiente tamaño.
        let off_a2 = arena.alloc_buffer("cos_a", 512).unwrap();
        assert_eq!(off_a, off_a2);
        assert_eq!(arena.used_bytes(), 1024);

        // Nuevo buffer que excede presupuesto reducido.
        let mut small = arena::PersistentSoAArena::new(256);
        small.alloc_buffer("full", 256).unwrap();
        assert_eq!(
            small.alloc_buffer("extra", 1),
            Err("E_VRAM_BUDGET_EXCEEDED".to_string())
        );

        // Liberar y dejar de ser residente.
        assert!(arena.free_buffer("cos_a"));
        assert!(!arena.is_resident("cos_a"));
        assert_eq!(arena.used_bytes(), 0);
    }

    /// Caché `.clbin`: escritura atómica, get/put y cuota con evicción.
    ///
    /// Usa `.cache/tmp/...` del repo, nunca `C:`.
    #[test]
    fn clbin_cache_atomic_and_quota() {
        let dir = std::path::PathBuf::from(env_temp_dir()).join("nex0_clbin_test");
        let _ = std::fs::remove_dir_all(&dir);

        let mut cache = clbin_cache::ClbinCache::from_env_or_default(dir.clone(), 1024);
        let payload = vec![0x42u8; 100];
        let key = clbin_cache::ClbinCache::cache_key("kernel_src", "-cl-opt-disable", "gtx1650");

        cache.put(&key, &payload).unwrap();
        assert!(cache.contains(&key));
        assert_eq!(cache.get(&key).unwrap(), payload);
        assert_eq!(cache.used_bytes(), 100);

        // Escribir de nuevo sobre la misma clave: no duplica, actualiza.
        let payload2 = vec![0x43u8; 50];
        cache.put(&key, &payload2).unwrap();
        assert_eq!(cache.get(&key).unwrap(), payload2);
        assert_eq!(cache.used_bytes(), 50);

        // Una segunda entrada individual que cabe pero que, en conjunto,
        // supera la cuota: obliga a eviccion de la más antigua.
        let big = vec![0x01u8; 500];
        cache.put("big", &big).unwrap(); // used = 550 <= 1024
        assert!(cache.contains(&key));
        assert!(cache.contains("big"));

        let extra = vec![0x02u8; 500];
        cache.put("extra", &extra).unwrap(); // used = 1050 > 1024 -> evicca key (50) -> 1000
        assert!(!cache.contains(&key));      // eviccado por cuota
        assert!(cache.contains("big"));
        assert!(cache.contains("extra"));
        assert!(cache.used_bytes() <= cache.quota_bytes());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Sondeo OpenCL headless: nunca hace panic.
    #[test]
    fn probe_opencl_headless_no_panic() {
        let r = ffi::probe_opencl_headless();
        assert!(
            matches!(
                r,
                ffi::OpenClProbe::Available | ffi::OpenClProbe::Unavailable
            ),
            "probe_opencl_headless debe devolver un enum válido, nunca panic"
        );
        let _ = ffi::probe_opencl();
    }

    /// Directorio temporal dentro del árbol del repo (`.cache/tmp`), nunca `C:`.
    fn env_temp_dir() -> std::path::PathBuf {
        std::env::var("NEX0_TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(".cache/tmp"))
    }
}
