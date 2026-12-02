//! Prompt checkpoints on disk: the state of a model after it has read the first N tokens of a prompt,
//! kept in a folder so that a long document read once is not read again, not even after corbul is
//! restarted, and a new question about the same document starts from the checkpoint instead of from
//! the first word.
//!
//! A checkpoint is valid for one model file (a fingerprint of its path, size and date is part of the
//! name) and for the exact first N tokens (a hash of them is too). The file carries a checksum; a
//! file that is cut, changed or from another model is ignored and removed. The folder is kept under a
//! size limit by removing the oldest files first.
use companion_engine::family::{AnyModel, AnyState};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"CKPT0001";
const HEAD: usize = 8 + 8 * 4;

pub struct StateStore {
    dir: PathBuf,
    max_bytes: u64,
    fp: u64,
}

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
const SEED: u64 = 0xcbf29ce484222325;

/// A hash of the first tokens of a prompt.
pub fn hash_tokens(t: &[usize]) -> u64 {
    t.iter()
        .fold(SEED, |h, &x| fnv(h, &(x as u64).to_le_bytes()))
}

/// Identifies a model file: its path, size and modification time.
pub fn fingerprint(path: &Path) -> u64 {
    let mut h = fnv(SEED, path.to_string_lossy().as_bytes());
    if let Ok(m) = fs::metadata(path) {
        h = fnv(h, &m.len().to_le_bytes());
        if let Ok(t) = m.modified()
            && let Ok(d) = t.duration_since(std::time::UNIX_EPOCH)
        {
            h = fnv(h, &d.as_secs().to_le_bytes());
        }
    }
    h
}

impl StateStore {
    pub fn new(dir: &Path, max_bytes: u64, fp: u64) -> std::io::Result<StateStore> {
        fs::create_dir_all(dir)?;
        Ok(StateStore {
            dir: dir.to_path_buf(),
            max_bytes,
            fp,
        })
    }

    fn file(&self, n: usize, h: u64) -> PathBuf {
        self.dir.join(format!("{:016x}-{n}-{h:016x}.ckpt", self.fp))
    }

    /// Is there already a checkpoint for the first `n` tokens of `ids`?
    pub fn has(&self, ids: &[usize], n: usize) -> bool {
        n <= ids.len() && self.file(n, hash_tokens(&ids[..n])).is_file()
    }

    /// Keep `bytes` (a state after reading `tokens`). Written under a temporary name that is unique
    /// to this process, then renamed, so two corbul processes never mix their bytes and a reader
    /// never sees half a file. A state bigger than the whole limit is not kept at all, and a failed
    /// write (disk full) leaves no temporary file behind.
    pub fn save(&self, tokens: &[usize], bytes: &[u8]) -> std::io::Result<()> {
        if bytes.len() as u64 + HEAD as u64 > self.max_bytes {
            return Err(std::io::Error::other(
                "the checkpoint is bigger than the folder's limit",
            ));
        }
        let (n, h) = (tokens.len(), hash_tokens(tokens));
        let path = self.file(n, h);
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let write = || -> std::io::Result<()> {
            let mut o = fs::OpenOptions::new();
            o.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                // a checkpoint is a copy of what the model read: for its owner only
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600);
            }
            let mut f = o.open(&tmp)?;
            f.write_all(MAGIC)?;
            for v in [self.fp, n as u64, h, fnv(SEED, bytes)] {
                f.write_all(&v.to_le_bytes())?;
            }
            f.write_all(bytes)?;
            f.flush()?;
            drop(f);
            fs::rename(&tmp, &path)
        };
        if let Err(e) = write() {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        self.prune(&path);
        Ok(())
    }

    /// The longest checkpoint that is a proper prefix of `ids` (at least one token is left to read),
    /// as the number of tokens it covers and the state.
    pub fn find(&self, ids: &[usize], model: &AnyModel) -> Option<(usize, AnyState)> {
        let prefix = format!("{:016x}-", self.fp);
        let mut ns: Vec<usize> = fs::read_dir(&self.dir)
            .ok()?
            .filter_map(|e| {
                let name = e.ok()?.file_name().to_string_lossy().into_owned();
                let rest = name.strip_prefix(&prefix)?.strip_suffix(".ckpt")?;
                rest.split('-').next()?.parse().ok()
            })
            .filter(|&n: &usize| n > 0 && n < ids.len())
            .collect();
        ns.sort_unstable_by(|a, b| b.cmp(a));
        ns.dedup();
        for n in ns {
            let h = hash_tokens(&ids[..n]);
            let path = self.file(n, h);
            if !path.is_file() {
                continue;
            }
            match self.read(&path, n, h, model) {
                Some(st) => return Some((n, st)),
                None => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        None
    }

    fn read(&self, path: &Path, n: usize, h: u64, model: &AnyModel) -> Option<AnyState> {
        let b = fs::read(path).ok()?;
        if b.len() < HEAD || &b[..8] != MAGIC {
            return None;
        }
        let u = |i: usize| u64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap());
        let body = &b[HEAD..];
        if u(0) != self.fp || u(1) != n as u64 || u(2) != h || u(3) != fnv(SEED, body) {
            return None;
        }
        model.state_from_bytes(body)
    }

    /// Remove the oldest checkpoints while the folder is over its limit (never `keep`).
    fn prune(&self, keep: &Path) {
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
            .filter_map(|e| {
                let e = e.ok()?;
                let p = e.path();
                let ext = p.extension()?.to_str()?;
                if ext != "ckpt" && ext != "tmp" {
                    return None;
                }
                let m = e.metadata().ok()?;
                let when = m.modified().ok()?;
                // a temporary file may be another process writing right now: only old ones go
                if ext == "tmp"
                    && when
                        .elapsed()
                        .is_ok_and(|d| d < std::time::Duration::from_secs(600))
                {
                    return None;
                }
                Some((when, m.len(), p))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        files.sort();
        for (_, len, p) in files {
            if total <= self.max_bytes {
                break;
            }
            if p == keep {
                continue;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::testkit::tmpdir;

    #[test]
    fn hashes_depend_on_every_token_and_on_their_order() {
        assert_ne!(hash_tokens(&[1, 2, 3]), hash_tokens(&[1, 2, 4]));
        assert_ne!(hash_tokens(&[1, 2, 3]), hash_tokens(&[3, 2, 1]));
        assert_eq!(hash_tokens(&[1, 2, 3]), hash_tokens(&[1, 2, 3]));
    }

    #[test]
    fn the_folder_is_kept_under_its_limit_oldest_first() {
        let d = tmpdir("store-prune");
        let s = StateStore::new(&d, 250, 7).unwrap();
        for k in 0..5usize {
            s.save(&[k, k + 1], &[0u8; 60]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        let left: Vec<_> = fs::read_dir(&d).unwrap().collect();
        let total: u64 = left
            .iter()
            .map(|e| e.as_ref().unwrap().metadata().unwrap().len())
            .sum();
        assert!(total <= 250 + 92, "{total}");
        assert!(left.len() < 5);
        assert!(s.has(&[4, 5], 2), "the newest one stays");
        assert!(!s.has(&[0, 1], 2), "the oldest one went");
    }

    #[test]
    fn a_state_bigger_than_the_limit_is_refused_and_leaves_nothing() {
        let d = tmpdir("store-big");
        let s = StateStore::new(&d, 100, 7).unwrap();
        assert!(s.save(&[1, 2], &[0u8; 500]).is_err());
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0);
        s.save(&[1, 2], &[0u8; 10]).unwrap();
        assert!(s.has(&[1, 2], 2));
        assert_eq!(
            fs::read_dir(&d).unwrap().count(),
            1,
            "no temporary file stays"
        );
    }
}
