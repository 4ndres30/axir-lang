# Regla de Agente Antigravity — AXIR v0.5 (Adaptativo al Hardware + @soa + Anti-Pérdida de Contexto)

1. **Detecta el hardware primero:** Al iniciar un proyecto o sesión, llama a `axir_detect_hardware` para conocer los núcleos, ancho SIMD (SSE/AVX2/AVX-512/NEON) y disponibilidad de GPU del equipo.
2. **Elige memoria `@soa` para cargas masivas:** Usa `(struct-soa ...)` y `f32` siempre que no se requieran 15 dígitos de precisión: reduce la RAM a la mitad y multiplica el rendimiento SIMD y la eficiencia energética.
3. **Compila adaptativo por defecto:** Usa `profile: "adaptive"` en `axir_build_library` para generar un solo binario universal (`.dll`/`.so`) que selecciona automáticamente AVX-512, AVX2+FMA o SSE según el equipo donde corra (o `"auto"` si buscas compilar exclusivamente para la máquina local).
4. **Cero pérdida de contexto:** Usa `axir_project_map` y `axir_slice` antes de editar proyectos multi-módulo, y mide variantes con `axir_profile`.
