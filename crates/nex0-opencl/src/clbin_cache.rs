//! `clbin_cache.rs` — Caché de binarios OpenCL `.clbin` fuera de `C:`.
//!
//! Ubicación: `$NEX0_CLBIN_DIR` o `.cache/nex0_clbin` (raíz del proyecto).
//! Clave: hash FNV-1a-128 de `(kernel_src, build_opts, device)`.
//! Escritura atómica: archivo `.tmp` + `rename`.
//! Cuota máxima con evicción LRU (el más antiguo se elimina primero).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Entrada del caché en disco.
#[derive(Debug, Clone)]
pub struct ClbinEntry {
    pub key: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub last_access_ms: u64,
}

/// Caché de binarios `.clbin` con cuota y evicción.
pub struct ClbinCache {
    dir: PathBuf,
    max_bytes: u64,
    index: HashMap<String, ClbinEntry>,
    current_bytes: u64,
}

impl ClbinCache {
    /// Abre (o crea) el caché en `dir` con cuota `max_bytes`.
    pub fn open(dir: &Path, max_bytes: u64) -> std::io::Result<Self> {
        fs::create_dir_all(dir)?;
        let mut cache = Self {
            dir: dir.to_path_buf(),
            max_bytes,
            index: HashMap::new(),
            current_bytes: 0,
        };
        cache.reload_index()?;
        Ok(cache)
    }

    /// Ubicación por defecto: `$NEX0_CLBIN_DIR` o `.cache/nex0_clbin`.
    pub fn default_dir() -> PathBuf {
        if let Ok(d) = std::env::var("NEX0_CLBIN_DIR") {
            PathBuf::from(d)
        } else {
            PathBuf::from(".cache/nex0_clbin")
        }
    }

    /// Carga el índice desde los archivos `.clbin` existentes en disco.
    fn reload_index(&mut self) -> std::io::Result<()> {
        self.index.clear();
        self.current_bytes = 0;
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map_or(false, |e| e == "clbin") {
                    let key = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    let size = entry.metadata()?.len();
                    let last_access = entry.metadata()?.modified()?.elapsed().unwrap_or_default().as_millis() as u64;
                    self.index.insert(
                        key.clone(),
                        ClbinEntry {
                            key,
                            path,
                            size_bytes: size,
                            last_access_ms: last_access,
                        },
                    );
                    self.current_bytes += size;
                }
            }
        }
        Ok(())
    }

    /// Hash FNV-1a-128 de `(kernel_src, build_opts, device)`.
    pub fn hash_key(kernel_src: &str, build_opts: &str, device: &str) -> u128 {
        let mut hash: u128 = 0x6e8f6e10edf878f2889f438e61b185a5;
        let prime: u128 = 0x1010000008002002000020001;
        for byte in kernel_src
            .as_bytes()
            .iter()
            .chain(build_opts.as_bytes())
            .chain(device.as_bytes())
        {
            hash ^= *byte as u128;
            hash = hash.wrapping_mul(prime);
        }
        hash
    }

    /// Clave legible para el nombre de archivo.
    pub fn key_to_filename(key: u128) -> String {
        format!("{:032x}.clbin", key)
    }

    /// Busca un binario en caché por clave. Actualiza `last_access`.
    pub fn get(&mut self, key: u128) -> Option<Vec<u8>> {
        let filename = Self::key_to_filename(key);
        let entry = self.index.get_mut(&filename)?;
        entry.last_access_ms = now_ms();
        let data = fs::read(&entry.path).ok()?;
        Some(data)
    }

    /// Guarda un binario en caché de forma atómica (`.tmp` + `rename`).
    /// Aplica evicción si se excede la cuota.
    pub fn put(&mut self, key: u128, data: &[u8]) -> std::io::Result<()> {
        let filename = Self::key_to_filename(key);
        let path = self.dir.join(&filename);
        let tmp_path = self.dir.join(format!("{}.tmp", filename));

        // Escribir atómicamente: tmp + rename.
        fs::write(&tmp_path, data)?;
        fs::rename(&tmp_path, &path)?;

        let size = data.len() as u64;
        let now = now_ms();

        // Si ya existía, restar tamaño viejo.
        if let Some(old) = self.index.get(&filename) {
            self.current_bytes = self.current_bytes.saturating_sub(old.size_bytes);
        }

        self.index.insert(
            filename.clone(),
            ClbinEntry {
                key: filename,
                path,
                size_bytes: size,
                last_access_ms: now,
            },
        );
        self.current_bytes += size;

        // Evicción si se excede la cuota.
        self.evict()?;
        Ok(())
    }

    /// Elimina las entradas más antiguas hasta caber en la cuota.
    fn evict(&mut self) -> std::io::Result<()> {
        while self.current_bytes > self.max_bytes && !self.index.is_empty() {
            // Encontrar la entrada con menor last_access (LRU).
            let oldest_key = self
                .index
                .iter()
                .min_by_key(|(_, e)| e.last_access_ms)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest_key {
                if let Some(entry) = self.index.remove(&k) {
                    let _ = fs::remove_file(&entry.path);
                    self.current_bytes = self.current_bytes.saturating_sub(entry.size_bytes);
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Elimina una entrada por clave.
    pub fn remove(&mut self, key: u128) -> std::io::Result<()> {
        let filename = Self::key_to_filename(key);
        if let Some(entry) = self.index.remove(&filename) {
            let _ = fs::remove_file(&entry.path);
            self.current_bytes = self.current_bytes.saturating_sub(entry.size_bytes);
        }
        Ok(())
    }

    /// Tamaño total en bytes actualmente en caché.
    pub fn current_bytes(&self) -> u64 {
        self.current_bytes
    }

    /// Cuota máxima configurada.
    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Número de entradas en caché.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_dir_outside_c() {
        let d = ClbinCache::default_dir();
        // Debe ser NEX0_CLBIN_DIR o .cache/nex0_clbin (no C:).
        let s = d.to_string_lossy().to_string();
        assert!(!s.starts_with("C:"));
        assert!(s.ends_with(".cache/nex0_clbin") || s.contains("NEX0_CLBIN_DIR") || s.contains("nex0_clbin"));
    }

    #[test]
    fn fnv1a128_is_deterministic() {
        let k1 = ClbinCache::hash_key("src", "-cl-fast", "gpu0");
        let k2 = ClbinCache::hash_key("src", "-cl-fast", "gpu0");
        assert_eq!(k1, k2);
        let k3 = ClbinCache::hash_key("src", "-cl-strict", "gpu0");
        assert_ne!(k1, k3);
        // Diferente dispositivo -> clave diferente.
        let k4 = ClbinCache::hash_key("src", "-cl-fast", "gpu1");
        assert_ne!(k1, k4);
    }

    #[test]
    fn atomic_put_get_and_eviction() {
        let dir = std::env::temp_dir().join(format!("nex0_clbin_test_{}", now_ms()));
        let mut cache = ClbinCache::open(&dir, 1024).unwrap(); // cuota 1 KiB

        let data1 = vec![0xAAu8; 600];
        let data2 = vec![0xBBu8; 600];
        let k1 = ClbinCache::hash_key("a", "o", "d");
        let k2 = ClbinCache::hash_key("b", "o", "d");

        cache.put(k1, &data1).unwrap();
        cache.put(k2, &data2).unwrap();
        // 1200 > 1024 -> se evictó una (la más antigua, k1).
        assert!(cache.current_bytes() <= 1024);
        assert!(cache.len() <= 2);

        // k2 debe seguir accesible.
        let got = cache.get(k2);
        assert!(got.is_some());
        assert_eq!(got.unwrap(), data2);

        // Limpieza.
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quota_respected() {
        let dir = std::env::temp_dir().join(format!("nex0_clbin_quota_{}", now_ms()));
        let mut cache = ClbinCache::open(&dir, 500).unwrap();
        let data = vec![0xCCu8; 300];
        let k = ClbinCache::hash_key("q", "o", "d");
        cache.put(k, &data).unwrap();
        assert!(cache.current_bytes() <= 500);
        let _ = fs::remove_dir_all(&dir);
    }
}
