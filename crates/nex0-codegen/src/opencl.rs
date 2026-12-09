//! `opencl.rs` — Emisión de kernels OpenCL para NEX-0 v1.3.0.
//! Genera kernels de similitud coseno SoA (float4 / half4 / char4 i8)
//! con perfiles de precisión controlados.

/// Perfil de precisión del kernel OpenCL.
/// Controla los flags de compilación OpenCL para equilibrar exactitud vs velocidad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionProfile {
    /// Estricto: sin flags de relajación.
    Strict,
    /// Equilibrado: mad-enable, no signed zeros, denorms are zero.
    Balanced,
    /// Rápido: relaxed math + mad + denorms are zero.
    Fast,
}

impl PrecisionProfile {
    /// Devuelve las opciones de compilación OpenCL para este perfil.
    pub fn build_options(self) -> &'static str {
        match self {
            PrecisionProfile::Strict => "",
            PrecisionProfile::Balanced => "-cl-mad-enable -cl-no-signed-zeros -cl-denorms-are-zero",
            PrecisionProfile::Fast => "-cl-fast-relaxed-math -cl-mad-enable -cl-denorms-are-zero",
        }
    }
}

/// Emite un kernel OpenCL de coseno SoA con `float4` coalescido y `fma`.
///
/// `dim` = longitud del vector; `wg_size` = work group size; `unroll` = factor
/// de desenrollado del bucle principal.
pub fn emit_float4_soa_cosine(dim: usize, wg_size: usize, unroll: usize) -> String {
    let mut s = String::new();
    s.push_str("__kernel void cosine_float4_soa(\n");
    s.push_str("    __global const float4 *restrict a,\n");
    s.push_str("    __global const float4 *restrict b,\n");
    s.push_str("    __global float *restrict out,\n");
    s.push_str("    const int dim\n");
    s.push_str(") {\n");
    s.push_str(&format!(
        "    __attribute__((reqd_work_group_size({}, 1, 1)))\n",
        wg_size
    ));
    s.push_str("    int gid = get_global_id(0);\n");
    s.push_str("    int lid = get_local_id(0);\n");
    s.push_str(&format!("    __local float sq[{}];\n", dim));
    s.push_str("    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);\n");
    s.push_str("    for (int i = gid * unroll; i < dim; i += get_global_size(0) * unroll) {\n");
    if unroll > 1 {
        s.push_str(&format!("        #pragma unroll {}\n", unroll));
    } else {
        s.push_str("        #pragma unroll\n");
    }
    s.push_str("        for (int u = 0; u < unroll; u++) {\n");
    s.push_str("            int idx = i + u;\n");
    s.push_str("            if (idx < dim) {\n");
    s.push_str("                float4 va = vload4(0, a + idx);\n");
    s.push_str("                float4 vb = vload4(0, b + idx);\n");
    s.push_str("                float4 prod = va * vb;\n");
    s.push_str("                acc = fma(prod, (float4)(1.0f), acc);\n");
    s.push_str("                sq[idx] = dot(va, va);\n");
    s.push_str("            }\n");
    s.push_str("        }\n");
    s.push_str("    }\n");
    s.push_str("    barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("    if (lid == 0) {\n");
    s.push_str("        float sum = acc.x + acc.y + acc.z + acc.w;\n");
    s.push_str("        float norm = sqrtf(sum);\n");
    s.push_str("        out[gid] = norm > 0.0f ? sum / norm : 0.0f;\n");
    s.push_str("    }\n");
    s.push_str("}\n");
    s
}

/// Emite un kernel OpenCL de coseno SoA con `half4` y acumulación en `float4`.
pub fn emit_half4_soa_cosine(dim: usize, wg_size: usize, unroll: usize) -> String {
    let mut s = String::new();
    s.push_str("__kernel void cosine_half4_soa(\n");
    s.push_str("    __global const half4 *restrict a,\n");
    s.push_str("    __global const half4 *restrict b,\n");
    s.push_str("    __global float *restrict out,\n");
    s.push_str("    const int dim\n");
    s.push_str(") {\n");
    s.push_str(&format!(
        "    __attribute__((reqd_work_group_size({}, 1, 1)))\n",
        wg_size
    ));
    s.push_str("    int gid = get_global_id(0);\n");
    s.push_str("    int lid = get_local_id(0);\n");
    s.push_str(&format!("    __local float sq[{}];\n", dim));
    s.push_str("    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);\n");
    s.push_str("    for (int i = gid * unroll; i < dim; i += get_global_size(0) * unroll) {\n");
    if unroll > 1 {
        s.push_str(&format!("        #pragma unroll {}\n", unroll));
    } else {
        s.push_str("        #pragma unroll\n");
    }
    s.push_str("        for (int u = 0; u < unroll; u++) {\n");
    s.push_str("            int idx = i + u;\n");
    s.push_str("            if (idx < dim) {\n");
    s.push_str("                half4 va_h = vload_half4(0, a + idx);\n");
    s.push_str("                half4 vb_h = vload_half4(0, b + idx);\n");
    s.push_str("                float4 va = convert_float4(va_h);\n");
    s.push_str("                float4 vb = convert_float4(vb_h);\n");
    s.push_str("                acc = fma(va * vb, (float4)(1.0f), acc);\n");
    s.push_str("                sq[idx] = dot(va, va);\n");
    s.push_str("            }\n");
    s.push_str("        }\n");
    s.push_str("    }\n");
    s.push_str("    barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("    if (lid == 0) {\n");
    s.push_str("        float sum = acc.x + acc.y + acc.z + acc.w;\n");
    s.push_str("        float norm = sqrtf(sum);\n");
    s.push_str("        out[gid] = norm > 0.0f ? sum / norm : 0.0f;\n");
    s.push_str("    }\n");
    s.push_str("}\n");
    s
}

/// Emite un kernel OpenCL de coseno SoA con `char4` (i8) y acumulación en `int4`.
///
/// La escala `scale_corpus * scale_query` se aplica fuera del bucle sobre el
/// acumulador convertido a `float4`.
pub fn emit_char4_i8_soa_cosine(dim: usize, wg_size: usize, unroll: usize) -> String {
    let mut s = String::new();
    s.push_str("__kernel void cosine_char4_i8_soa(\n");
    s.push_str("    __global const char4 *restrict a,\n");
    s.push_str("    __global const char4 *restrict b,\n");
    s.push_str("    __global float *restrict out,\n");
    s.push_str("    const int dim,\n");
    s.push_str("    const float scale_corpus,\n");
    s.push_str("    const float scale_query\n");
    s.push_str(") {\n");
    s.push_str(&format!(
        "    __attribute__((reqd_work_group_size({}, 1, 1)))\n",
        wg_size
    ));
    s.push_str("    int gid = get_global_id(0);\n");
    s.push_str("    int lid = get_local_id(0);\n");
    s.push_str(&format!("    __local char sq[{}];\n", dim));
    s.push_str("    int4 acc = (int4)(0, 0, 0, 0);\n");
    s.push_str("    for (int i = gid * unroll; i < dim; i += get_global_size(0) * unroll) {\n");
    if unroll > 1 {
        s.push_str(&format!("        #pragma unroll {}\n", unroll));
    } else {
        s.push_str("        #pragma unroll\n");
    }
    s.push_str("        for (int u = 0; u < unroll; u++) {\n");
    s.push_str("            int idx = i + u;\n");
    s.push_str("            if (idx < dim) {\n");
    s.push_str("                char4 va_c = vload_half4(0, (const half4 *)(a + idx));\n");
    s.push_str("                char4 vb_c = vload_half4(0, (const half4 *)(b + idx));\n");
    s.push_str("                int4 va = convert_int4(va_c);\n");
    s.push_str("                int4 vb = convert_int4(vb_c);\n");
    s.push_str("                acc = (int4)(acc.x + va.x * vb.x, acc.y + va.y * vb.y,\n");
    s.push_str("                           acc.z + va.z * vb.z, acc.w + va.w * vb.w);\n");
    s.push_str("                sq[idx] = (char)(va.x * va.x);\n");
    s.push_str("            }\n");
    s.push_str("        }\n");
    s.push_str("    }\n");
    s.push_str("    barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("    if (lid == 0) {\n");
    s.push_str("        float4 accf = convert_float4(acc) * (scale_corpus * scale_query);\n");
    s.push_str("        float sum = accf.x + accf.y + accf.z + accf.w;\n");
    s.push_str("        float norm = sqrtf(sum);\n");
    s.push_str("        out[gid] = norm > 0.0f ? sum / norm : 0.0f;\n");
    s.push_str("    }\n");
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_profile_build_options() {
        assert_eq!(PrecisionProfile::Strict.build_options(), "");
        assert_eq!(
            PrecisionProfile::Balanced.build_options(),
            "-cl-mad-enable -cl-no-signed-zeros -cl-denorms-are-zero"
        );
        assert_eq!(
            PrecisionProfile::Fast.build_options(),
            "-cl-fast-relaxed-math -cl-mad-enable -cl-denorms-are-zero"
        );
    }

    #[test]
    fn emit_half4_soa_cosine_contains_reqd_and_vload_half4() {
        let k = emit_half4_soa_cosine(256, 64, 4);
        assert!(k.contains("__attribute__((reqd_work_group_size(64, 1, 1)))"));
        assert!(k.contains("vload_half4"));
        assert!(k.contains("__local float sq[256]"));
        assert!(k.contains("convert_float4"));
    }

    #[test]
    fn emit_char4_i8_soa_cosine_contains_scale_outside_loop() {
        let k = emit_char4_i8_soa_cosine(128, 32, 2);
        assert!(k.contains("__attribute__((reqd_work_group_size(32, 1, 1)))"));
        assert!(k.contains("__local char sq[128]"));
        assert!(k.contains("convert_float4(acc) * (scale_corpus * scale_query)"));
        assert!(k.contains("int4 acc"));
    }
}
