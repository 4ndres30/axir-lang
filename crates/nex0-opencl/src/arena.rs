//! `arena.rs` — `PersistentSoAArena`: asignador persistente de buffers SoA
//! con presupuesto de VRAM y alineación 128 B.
//!
//! NULAS dependencias externas. Todo el estado vive en memoria del host
//! (modelo del espacio de direcciones de VRAM del dGPU).

/// Presupuesto de VRAM por defecto: 3 GiB = 3_221_225_472 bytes.
pub const VRAM_BUDGET_DEFAULT: u64 = 3_221_225_472;

/// Alineación requerida para cada asignación (128 B).
pub const ALIGN_128: u64 = 128;

/// VRAM de la GTX 1650 (Turing): 4 GiB GDDR5.
pub const GTX1650_VRAM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Alinea `value` al múltiplo superior de 128 B.
pub fn align_up_128(value: u64) -> u64 {
    (value + ALIGN_128 - 1) / ALIGN_128 * ALIGN_128
}

/// Entrada de un buffer asignado.
#[derive(Debug, Clone)]
pub struct BufferEntry {
    pub name: String,
    pub bytes: u64,
    pub offset: u64,
    pub aligned_bytes: u64,
}

/// Arena persistente de buffers SoA con presupuesto de VRAM.
pub struct PersistentSoAArena {
    /// Presupuesto total de VRAM (bytes).
    pub vram_budget_bytes: u64,
    buffers: Vec<BufferEntry>,
    used: u64,
    next_offset: u64,
}

impl Default for PersistentSoAArena {
    fn default() -> Self {
        Self::new(VRAM_BUDGET_DEFAULT)
    }
}

impl PersistentSoAArena {
    /// Crea una arena con el presupuesto de VRAM dado (bytes).
    pub fn new(vram_budget_bytes: u64) -> Self {
        Self {
            vram_budget_bytes,
            buffers: Vec::new(),
            used: 0,
            next_offset: 0,
        }
    }

    /// Arena configurada para una GTX 1650 (4 GiB de VRAM).
    pub fn default_gtx1650() -> Self {
        Self::new(GTX1650_VRAM_BYTES)
    }

    /// Bytes actualmente usados (suma de bytes alineados de los residentes).
    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    /// Bytes libres restantes en el presupuesto.
    pub fn free_bytes(&self) -> u64 {
        self.vram_budget_bytes.saturating_sub(self.used)
    }

    /// Verifica si un buffer con ese nombre está asignado (residente).
    pub fn is_resident(&self, name: &str) -> bool {
        self.buffers.iter().any(|b| b.name == name)
    }

    /// Devuelve el offset de un buffer residente, o `None` si no existe.
    pub fn buffer_offset(&self, name: &str) -> Option<u64> {
        self.buffers
            .iter()
            .find(|b| b.name == name)
            .map(|b| b.offset)
    }

    /// Asigna un buffer SoA con alineación 128 B.
    ///
    /// - Si el buffer ya existe con tamaño suficiente, lo reutiliza y devuelve
    ///   su offset.
    /// - Si no cabe en el presupuesto, devuelve `Err("E_VRAM_BUDGET_EXCEEDED")`.
    /// - En caso contrario lo asigna y devuelve su offset.
    pub fn alloc_buffer(&mut self, name: &str, bytes: u64) -> Result<u64, String> {
        let aligned = align_up_128(bytes);

        // Reutilizar residente si ya tiene capacidad suficiente.
        if let Some(entry) = self.buffers.iter_mut().find(|b| b.name == name) {
            if entry.aligned_bytes >= aligned {
                return Ok(entry.offset);
            }
            // Existe pero insuficiente: crecer si el presupuesto lo permite.
            let additional = aligned.saturating_sub(entry.aligned_bytes);
            if self
                .used
                .saturating_add(additional)
                > self.vram_budget_bytes
            {
                return Err("E_VRAM_BUDGET_EXCEEDED".to_string());
            }
            entry.bytes = bytes;
            entry.aligned_bytes = aligned;
            self.used = self.used.saturating_add(additional);
            return Ok(entry.offset);
        }

        // Nueva asignación: verificar presupuesto.
        if self.used.saturating_add(aligned) > self.vram_budget_bytes {
            return Err("E_VRAM_BUDGET_EXCEEDED".to_string());
        }
        let offset = self.next_offset;
        self.next_offset = self.next_offset.saturating_add(aligned);
        self.used = self.used.saturating_add(aligned);
        self.buffers.push(BufferEntry {
            name: name.to_string(),
            bytes,
            offset,
            aligned_bytes: aligned,
        });
        Ok(offset)
    }

    /// Libera un buffer por nombre. Devuelve `true` si existía y se liberó.
    pub fn free_buffer(&mut self, name: &str) -> bool {
        let before = self.buffers.len();
        self.buffers.retain(|b| b.name != name);
        if self.buffers.len() == before {
            return false;
        }
        self.recalculate_used();
        true
    }

    /// Recalcula `used` y `next_offset` compactando los buffers vivos.
    fn recalculate_used(&mut self) {
        self.used = 0;
        self.next_offset = 0;
        for b in &mut self.buffers {
            b.offset = self.next_offset;
            self.next_offset = self.next_offset.saturating_add(b.aligned_bytes);
            self.used = self.used.saturating_add(b.aligned_bytes);
        }
    }

    /// Lista los nombres de buffers residentes.
    pub fn resident_names(&self) -> Vec<String> {
        self.buffers.iter().map(|b| b.name.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_budget_is_3gib() {
        let a = PersistentSoAArena::default();
        assert_eq!(a.vram_budget_bytes, VRAM_BUDGET_DEFAULT);
        assert_eq!(a.used_bytes(), 0);
    }

    #[test]
    fn default_gtx1650_is_4gib() {
        let a = PersistentSoAArena::default_gtx1650();
        assert_eq!(a.vram_budget_bytes, GTX1650_VRAM_BYTES);
        assert_eq!(a.used_bytes(), 0);
    }

    #[test]
    fn align_up_128_values() {
        assert_eq!(align_up_128(0), 0);
        assert_eq!(align_up_128(1), 128);
        assert_eq!(align_up_128(100), 128);
        assert_eq!(align_up_128(128), 128);
        assert_eq!(align_up_128(129), 256);
    }

    #[test]
    fn alloc_and_resident() {
        let mut a = PersistentSoAArena::default();
        let off = a.alloc_buffer("cos_a", 1024).unwrap();
        assert_eq!(off, 0);
        assert!(a.is_resident("cos_a"));
        assert_eq!(a.used_bytes(), 1024);
        assert_eq!(a.buffer_offset("cos_a"), Some(0));
    }

    #[test]
    fn alignment_128b() {
        let mut a = PersistentSoAArena::default();
        let off1 = a.alloc_buffer("x", 100).unwrap(); // 100 -> 128
        let off2 = a.alloc_buffer("y", 100).unwrap(); // 128 -> 256
        assert_eq!(off1, 0);
        assert_eq!(off2, 128);
        assert_eq!(a.used_bytes(), 256);
    }

    #[test]
    fn reuse_existing_sufficient() {
        let mut a = PersistentSoAArena::default();
        let off1 = a.alloc_buffer("a", 1024).unwrap();
        let off2 = a.alloc_buffer("a", 512).unwrap(); // reutiliza, suficiente
        assert_eq!(off1, off2);
        assert_eq!(a.used_bytes(), 1024);
    }

    #[test]
    fn free_buffer_returns_bool() {
        let mut a = PersistentSoAArena::default();
        a.alloc_buffer("a", 1024).unwrap();
        assert!(a.is_resident("a"));
        assert!(a.free_buffer("a"));
        assert!(!a.is_resident("a"));
        assert!(!a.free_buffer("a")); // ya no existe
        assert_eq!(a.used_bytes(), 0);
    }

    #[test]
    fn budget_exceeded_error() {
        let mut a = PersistentSoAArena::new(256);
        a.alloc_buffer("full", 256).unwrap();
        assert_eq!(a.used_bytes(), 256);
        assert_eq!(
            a.alloc_buffer("extra", 1),
            Err("E_VRAM_BUDGET_EXCEEDED".to_string())
        );
    }

    #[test]
    fn used_bytes_monotonic_with_alloc() {
        let mut a = PersistentSoAArena::default();
        let u1 = a.used_bytes();
        a.alloc_buffer("x", 1000).unwrap();
        let u2 = a.used_bytes();
        assert!(u2 > u1);
        assert_eq!(u2, 1024);
    }
}
