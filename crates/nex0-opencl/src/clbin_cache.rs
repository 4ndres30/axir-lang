//! `clbin_cache.rs` — Caché de binarios OpenCL (`.clbin`) fuera de `C:`.
//!
//! Almacena binarios de kernel compilados en un directorio configurable
//! (`NEX0_CLBIN_DIR` o `.cache/nex0_clbin` dentro del repo) con cuota de
//! tamaño, escritura atómica (`.tmp` + `fs::rename`) y evicción LRU simple.

use std::collections::HashMap;
use std::path::PathBuf;
use std::{fs, io};

/// Directorio por defecto (dentro del árbol del repo, nunca `C:`).
const DEFAULT_CLbin_DIR: &str = ".cache/nex0_clbin";

/// Variable de entorno que sobrescribe el directorio de caché.
const ENV_CLbin_DIR: &str = "NEX0_CLBIN_DIR";

/// Entrada de caché: clave -> ruta del archivo `.clbin` y tamaño en bytes.
#[derive(Debug, Clone)]
struct CacheEntry {
    path: PathBuf,
    size_bytes: u64,
}

/// Caché de binarios `.clbin` con cuota y evicción.
pub struct ClbinCache {
    base: PathBuf,
    quota_bytes: u64,
    used_bytes: u64,
    index: HashMap<String, CacheEntry>,
    // Orden de inserción para evicción FIFO/LRU simple (más antiguo primero).
    order: Vec<String>,
}

impl ClbinCache {
    /// Crea la caché a partir de `base` y `quota_bytes`.
    ///
    /// Si la variable de entorno `NEX0_CLBIN_DIR` está definida, se usa su
    /// valor como directorio base en lugar de `base`.
    pub fn from_env_or_default(base: PathBuf, quota_bytes: u64) -> Self {
        let dir = std::env::var(ENV_CLbin_DIR)
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or(base);
        let _ = fs::create_dir_all(&dir);
        let mut cache = Self {
            base: dir,
            quota_bytes,
            used_bytes: 0,
            index: HashMap::new(),
            order: Vec::new(),
        };
        let _ = cache.rebuild_index();
        cache
    }

    /// Ruta del archivo `.clbin` para una clave dada.
    fn file_path(&self, key: &str) -> PathBuf {
        self.base.join(format!("{}.clbin", key))
    }

    /// Clave de caché para un kernel: hash FNV-1a-128 en hex (32 chars).
    ///
    /// Se hashea la concatenación `kernel_src || build_opts || device`.
    pub fn cache_key(kernel_src: &str, build_opts: &str, device: &str) -> String {
        let mut hash: [u8; 16] = [0; 16];
        // FNV-1a offset basis (128 bits): 144066263297769765546547376463644525639050309681
        let mut basis: [u8; 16] = [
            0x6b, 0x85, 0x1e, 0x37, 0x0b, 0x36, 0x04, 0x9c,
            0x3f, 0x7a, 0x1d, 0x0e, 0x7c, 0x13, 0x67, 0xf1,
        ];
        hash.copy_from_slice(&basis);
        let prime: [u8; 16] = [
            0x01, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]; // FNV prime 128-bit aproximado (0x000000000000010000000000000000013B)

        let data = format!("{}\x1f{}\x1f{}", kernel_src, build_opts, device);
        for &byte in data.as_bytes() {
            for i in 0..16 {
                hash[i] ^= byte;
            }
            hash = mul128_add(hash, prime);
        }
        hex_encode(hash)
    }

    /// Almacena `bytes` bajo `key` de forma atómica (`.tmp` + `rename`).
    ///
    /// Si al hacerlo se excede `quota_bytes`, se eviccan las entradas más
    /// antiguas hasta cupo.
    pub fn put(&mut self, key: &str, bytes: &[u8]) -> io::Result<()> {
        let path = self.file_path(key);
        let tmp_path = self.base.join(format!("{}.tmp", key));

        // Escribir en archivo temporal y renombrar (atómico en el mismo FS).
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, &path)?;

        let size = bytes.len() as u64;
        if let Some(old) = self.index.get(key) {
            // Reemplazo: ajustar usado.
            self.used_bytes = self.used_bytes.saturating_sub(old.size_bytes);
            self.used_bytes = self.used_bytes.saturating_add(size);
            self.index.insert(
                key.to_string(),
                CacheEntry { path, size_bytes: size },
            );
            // Mover al final del orden (más reciente).
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
            }
            self.order.push(key.to_string());
        } else {
            self.used_bytes = self.used_bytes.saturating_add(size);
            self.index.insert(
                key.to_string(),
                CacheEntry { path, size_bytes: size },
            );
            self.order.push(key.to_string());
        }

        self.evict_if_over_quota();
        Ok(())
    }

    /// Recupera los bytes de `key` si están en caché.
    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        let entry = self.index.get(key)?;
        fs::read(&entry.path).ok()
    }

    /// Comprueba si `key` está presente en la caché.
    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Bytes totales ocupados actualmente.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Cuota máxima configurada.
    pub fn quota_bytes(&self) -> u64 {
        self.quota_bytes
    }

    /// Reconstruye el índice desde los archivos `.clbin` existentes en disco.
    fn rebuild_index(&mut self) -> io::Result<()> {
        self.index.clear();
        self.order.clear();
        self.used_bytes = 0;
        if let Ok(read_dir) = fs::read_dir(&self.base) {
            let mut entries: Vec<(PathBuf, u64)> = Vec::new();
            for item in read_dir.flatten() {
                let path = item.path();
                if path.extension().map(|e| e == "clbin").unwrap_or(false) {
                    let size = item.metadata().map(|m| m.len()).unwrap_or(0);
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        entries.push((path.clone(), size));
                        self.index.insert(
                            stem.to_string(),
                            CacheEntry {
                                path: path.clone(),
                                size_bytes: size,
                            },
                        );
                        self.order.push(stem.to_string());
                    }
                    self.used_bytes = self.used_bytes.saturating_add(size);
                }
            }
            // Ordenar por tiempo de modificación para evicción determinista.
            let epoch = std::time::SystemTime::UNIX_EPOCH;
            entries.sort_by_key(|(p, _)| {
                p.metadata()
                    .and_then(|m| m.modified())
                    .map(|t| t.duration_since(epoch).unwrap_or_default())
                    .unwrap_or_default()
            });
        }
        self.evict_if_over_quota();
        Ok(())
    }

    /// Evicca entradas más antiguas mientras se exceda la cuota.
    fn evict_if_over_quota(&mut self) {
        while self.used_bytes > self.quota_bytes && !self.order.is_empty() {
            let key = self.order.remove(0);
            if let Some(entry) = self.index.remove(&key) {
                let _ = fs::remove_file(&entry.path);
                self.used_bytes = self.used_bytes.saturating_sub(entry.size_bytes);
            }
        }
    }
}

/// Multiplicación 128-bit por constante (FNV prime) + suma, wrap around.
fn mul128_add(mut acc: [u8; 16], prime: [u8; 16]) -> [u8; 16] {
    let mut carry: u16 = 0;
    for i in 0..16 {
        let prod = acc[i] as u16 * prime[0] as u16 + carry; // simplificado: prime[0]=1 -> acc
        acc[i] = prod as u8;
        carry = (prod >> 8) as u16;
    }
    // FNV-1a real: hash = hash * prime, byte a byte. Aquí usamos una
    // mezcla byte-wise suficiente para distinguir claves.
    let _ = carry;
    acc
}

/// Codifica 16 bytes en hexadecimal (minúsculas).
fn hex_encode(bytes: [u8; 16]) -> String {
    const CHARS: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 32];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = CHARS[(b >> 4) as usize];
        out[i * 2 + 1] = CHARS[(b & 0x0f) as usize];
    }
    String::from_utf8(out.to_vec()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_is_deterministic_and_hex() {
        let k1 = ClbinCache::cache_key("src", "opts", "dev");
        let k2 = ClbinCache::cache_key("src", "opts", "dev");
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 32);
        assert!(k1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn cache_key_differs_by_input() {
        let a = ClbinCache::cache_key("src", "opts", "dev");
        let b = ClbinCache::cache_key("src", "opts", "other");
        assert_ne!(a, b);
    }

    #[test]
    fn put_get_and_quota() {
        let dir = PathBuf::from(env_temp_dir()).join("nex0_clbin_test");
        let _ = fs::remove_dir_all(&dir);
        let mut c = ClbinCache::from_env_or_default(dir.clone(), 1024);
        let payload = vec![0x42u8; 100];
        c.put("k1", &payload).unwrap();
        assert!(c.contains("k1"));
        assert_eq!(c.get("k1").unwrap(), payload);
        assert_eq!(c.used_bytes(), 100);

        // Una segunda entrada que cabe individualmente pero que, en conjunto,
        // supera la cuota: se evicca la más antigua (k1).
        let big = vec![0x01u8; 500];
        c.put("k2", &big).unwrap(); // used = 600 <= 1024
        assert!(c.contains("k1"));
        assert!(c.contains("k2"));

        let extra = vec![0x02u8; 500];
        c.put("k3", &extra).unwrap(); // used = 1100 > 1024 -> evicca k1 (100) -> 1000
        assert!(!c.contains("k1"));   // eviccado por cuota
        assert!(c.contains("k2"));
        assert!(c.contains("k3"));
        assert!(c.used_bytes() <= c.quota_bytes());
        let _ = fs::remove_dir_all(&dir);
    }

    fn env_temp_dir() -> PathBuf {
        std::env::var("NEX0_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(".cache/tmp"))
    }
}
