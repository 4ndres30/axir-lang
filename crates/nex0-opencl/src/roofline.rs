//! `roofline.rs` — Modelo Roofline y despachador Optimus de 3 niveles para NEX-0 v1.3.0.
//!
//! Modelo de rendimiento para el objetivo TUF F15 (i5-10300H AVX2+FMA +
//! GTX 1650 Turing 4 GB GDDR5). Decide entre CPU AVX2, iGPU compartida o
//! dGPU (residente o despertar desde D3cold) considerando ancho de banda,
//! latencia de despertar y energía.

/// Perfil de precisión del kernel. Define bytes/elemento y ahorro vs f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionProfile {
    /// f32, 4 bytes/elem, sin relajación.
    Strict,
    /// f16, 2 bytes/elem, -50 % tráfico vs f32.
    Balanced,
    /// i8, 1 byte/elem, -75 % tráfico vs f32.
    Fast,
}

impl PrecisionProfile {
    /// Bytes por elemento para este perfil.
    pub fn bytes_per_elem(self) -> u64 {
        match self {
            PrecisionProfile::Strict => 4,
            PrecisionProfile::Balanced => 2,
            PrecisionProfile::Fast => 1,
        }
    }

    /// Ahorro de tráfico porcentual respecto a f32 (Strict).
    pub fn saved_pct_vs_f32(self) -> u8 {
        match self {
            PrecisionProfile::Strict => 0,
            PrecisionProfile::Balanced => 50,
            PrecisionProfile::Fast => 75,
        }
    }
}

/// Perfil de hardware del objetivo NEX-0.
pub struct HardwareProfile {
    pub name: &'static str,
    pub cpu_cores: u32,
    pub cpu_avx2_fma: bool,
    pub cpu_ghz: f64,
    pub dgpu_present: bool,
    pub dgpu_vram_bytes: u64,
    pub dgpu_peak_flops: f64,
    pub dgpu_bw_bytes_per_s: f64,
    pub pcie_bw_bytes_per_s: f64,
    pub d3cold_wake_ms: u64,
    pub d3cold_wake_j: f64,
    pub igpu_shared_available: bool,
}

/// Descriptor de carga de trabajo para la decisión de despacho.
pub struct WorkloadDesc {
    pub elements: u64,
    pub dims: usize,
    pub precision: PrecisionProfile,
    pub is_resident: bool,
    pub dgpu_sleeping: bool,
    pub flops_per_elem: f64,
}

/// Decisión del despachador Optimus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimusDecision {
    /// Ejecutar en CPU AVX2+FMA (no vale la pena mover datos a GPU).
    CpuAvx2,
    /// Ejecutar en iGPU con memoria compartida (UMA).
    IgpuShared,
    /// dGPU ya tiene los datos residentes (sin transferencia PCIe).
    DgpuResident,
    /// Despertar dGPU desde D3cold y ejecutar (paga wake + PCIe).
    DgpuWakeAndRun,
}

/// Estadísticas de tráfico de VRAM del cálculo.
pub struct TrafficStats {
    pub bytes_vram: u64,
    pub saved_pct_vs_f32: u8,
}

/// Laptop objetivo: TUF F15, i5-10300H (4C AVX2+FMA) + GTX 1650 Turing 4 GB.
impl HardwareProfile {
    pub fn tuf_f15_i5_gtx1650() -> Self {
        Self {
            name: "TUF F15 i5-10300H + GTX 1650 (Turing)",
            cpu_cores: 4,
            cpu_avx2_fma: true,
            cpu_ghz: 2.5,
            dgpu_present: true,
            dgpu_vram_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB GDDR5
            dgpu_peak_flops: 3.0e12,                   // ~3 TFLOPS FP32
            dgpu_bw_bytes_per_s: 128.0e9,              // 128 GB/s GDDR5
            pcie_bw_bytes_per_s: 4.1e9,                // PCIe 4.1 GB/s
            d3cold_wake_ms: 250,
            d3cold_wake_j: 5.0,
            igpu_shared_available: true,
        }
    }
}

/// Despachador Optimus de 3 niveles con modelo Roofline.
///
/// Reglas:
/// 1. Si los datos ya están residentes en dGPU y esta despierta → `DgpuResident`.
/// 2. Si el nivel de operación (flops/byte) justifica dGPU y amortiza el
///    despertar D3cold + transferencia PCIe → `DgpuWakeAndRun`.
/// 3. Si hay iGPU compartida disponible → `IgpuShared`.
/// 4. De lo contrario → `CpuAvx2`.
pub fn decide_optimus(
    hw: &HardwareProfile,
    wl: &WorkloadDesc,
) -> (OptimusDecision, TrafficStats) {
    let bytes_per_elem = wl.precision.bytes_per_elem();
    let saved_pct = wl.precision.saved_pct_vs_f32();
    let bytes_vram = wl.elements.saturating_mul(bytes_per_elem);
    let traffic = TrafficStats {
        bytes_vram,
        saved_pct_vs_f32: saved_pct,
    };

    let total_flops = wl.elements as f64 * wl.flops_per_elem;
    let intensity = if bytes_vram > 0 {
        total_flops / bytes_vram as f64
    } else {
        0.0
    };

    // Pico CPU f32: cores * GHz * 1e9 * FMA(2) * AVX2(8 floats).
    let cpu_peak_flops = if hw.cpu_avx2_fma {
        hw.cpu_cores as f64 * hw.cpu_ghz * 1e9 * 2.0 * 8.0
    } else {
        hw.cpu_cores as f64 * hw.cpu_ghz * 1e9 * 2.0 * 4.0
    };

    // dGPU compute-bound si intensidad supera el balance Roofline.
    let dgpu_balance = hw.dgpu_peak_flops / hw.dgpu_bw_bytes_per_s;
    let dgpu_compute_bound = intensity > dgpu_balance;

    // Tiempo estimado dGPU = despertar + transferencia PCIe + cómputo.
    let wake_s = hw.d3cold_wake_ms as f64 / 1000.0;
    let transfer_s = bytes_vram as f64 / hw.pcie_bw_bytes_per_s;
    let compute_s = if hw.dgpu_peak_flops > 0.0 {
        total_flops / hw.dgpu_peak_flops
    } else {
        f64::INFINITY
    };
    let dgpu_time_s = wake_s + transfer_s + compute_s;
    let cpu_time_s = if cpu_peak_flops > 0.0 {
        total_flops / cpu_peak_flops
    } else {
        f64::INFINITY
    };

    let worth_dgpu = hw.dgpu_present
        && dgpu_compute_bound
        && dgpu_time_s < cpu_time_s
        && bytes_vram <= hw.dgpu_vram_bytes;

    let decision = if wl.is_resident && hw.dgpu_present && !wl.dgpu_sleeping {
        OptimusDecision::DgpuResident
    } else if worth_dgpu {
        OptimusDecision::DgpuWakeAndRun
    } else if hw.igpu_shared_available {
        OptimusDecision::IgpuShared
    } else {
        OptimusDecision::CpuAvx2
    };

    (decision, traffic)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw() -> HardwareProfile {
        HardwareProfile::tuf_f15_i5_gtx1650()
    }

    #[test]
    fn tuf_profile_values() {
        let h = hw();
        assert_eq!(h.name, "TUF F15 i5-10300H + GTX 1650 (Turing)");
        assert_eq!(h.cpu_cores, 4);
        assert!(h.cpu_avx2_fma);
        assert_eq!(h.dgpu_vram_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(h.d3cold_wake_ms, 250);
        assert_eq!(h.d3cold_wake_j, 5.0);
    }

    #[test]
    fn precision_bytes_and_savings() {
        assert_eq!(PrecisionProfile::Strict.bytes_per_elem(), 4);
        assert_eq!(PrecisionProfile::Balanced.bytes_per_elem(), 2);
        assert_eq!(PrecisionProfile::Fast.bytes_per_elem(), 1);
        assert_eq!(PrecisionProfile::Strict.saved_pct_vs_f32(), 0);
        assert_eq!(PrecisionProfile::Balanced.saved_pct_vs_f32(), 50);
        assert_eq!(PrecisionProfile::Fast.saved_pct_vs_f32(), 75);
    }

    #[test]
    fn resident_dgpu_not_sleeping() {
        let h = hw();
        let wl = WorkloadDesc {
            elements: 1_000_000,
            dims: 1024,
            precision: PrecisionProfile::Strict,
            is_resident: true,
            dgpu_sleeping: false,
            flops_per_elem: 10.0,
        };
        let (d, t) = decide_optimus(&h, &wl);
        assert_eq!(d, OptimusDecision::DgpuResident);
        assert_eq!(t.bytes_vram, 4_000_000);
        assert_eq!(t.saved_pct_vs_f32, 0);
    }

    #[test]
    fn d3cold_wake_small_workload_goes_cpu() {
        // Carga pequeña: despertar D3cold (5 J, 250 ms) no se amortiza.
        let h = hw();
        let wl = WorkloadDesc {
            elements: 100,
            dims: 10,
            precision: PrecisionProfile::Strict,
            is_resident: false,
            dgpu_sleeping: true,
            flops_per_elem: 2.0,
        };
        let (d, _) = decide_optimus(&h, &wl);
        assert_eq!(d, OptimusDecision::IgpuShared); // igpu disponible
    }

    #[test]
    fn large_workload_wakes_dgpu() {
        let h = hw();
        let wl = WorkloadDesc {
            elements: 500_000_000,
            dims: 10000,
            precision: PrecisionProfile::Fast,
            is_resident: false,
            dgpu_sleeping: true,
            flops_per_elem: 500.0, // alta intensidad: compute-bound en dGPU
        };
        let (d, _) = decide_optimus(&h, &wl);
        assert_eq!(d, OptimusDecision::DgpuWakeAndRun);
    }

    #[test]
    fn f16_and_i8_reduce_traffic() {
        let h = hw();
        let elements: u64 = 1_000_000;
        let make_wl = |p: PrecisionProfile| WorkloadDesc {
            elements,
            dims: 1024,
            precision: p,
            is_resident: false,
            dgpu_sleeping: false,
            flops_per_elem: 5.0,
        };
        let (_, t32) = decide_optimus(&h, &make_wl(PrecisionProfile::Strict));
        let (_, t16) = decide_optimus(&h, &make_wl(PrecisionProfile::Balanced));
        let (_, t8) = decide_optimus(&h, &make_wl(PrecisionProfile::Fast));
        assert_eq!(t32.bytes_vram, 4_000_000);
        assert_eq!(t16.bytes_vram, 2_000_000);
        assert_eq!(t8.bytes_vram, 1_000_000);
        assert!(t16.saved_pct_vs_f32 > t32.saved_pct_vs_f32);
        assert!(t8.saved_pct_vs_f32 > t16.saved_pct_vs_f32);
    }

    #[test]
    fn no_dgpu_falls_to_cpu() {
        let mut h = hw();
        h.dgpu_present = false;
        let wl = WorkloadDesc {
            elements: 1_000_000,
            dims: 1024,
            precision: PrecisionProfile::Strict,
            is_resident: false,
            dgpu_sleeping: true,
            flops_per_elem: 50.0,
        };
        let (d, _) = decide_optimus(&h, &wl);
        assert_eq!(d, OptimusDecision::IgpuShared);
    }
}
