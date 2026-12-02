//! Big matrices of a model on a [`Backend`] (a GPU), with the fall-backs that make that safe.
//!
//! A model keeps its host weights and asks [`Accel::try_matvec`] first; when that says no — the
//! matrix was not uploaded, the device failed, or an answer was not a number — it multiplies on
//! the CPU. After the first device error the device is left alone for good. Before anything is
//! used, one product is compared with the CPU's, so a device that computes wrongly is refused.
use crate::backend::{Backend, BackendError, Buf, WeightHandle, WeightRef};
use crate::model::{ModelError, Weight};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

/// Device memory left for matrices uploaded while the model runs (routed experts).
struct Budget {
    free: Mutex<Option<u64>>,
    used: AtomicU64,
}
impl Budget {
    fn take(&self, n: u64) -> bool {
        let Ok(mut f) = self.free.lock() else {
            return false;
        };
        if let Some(x) = f.as_mut() {
            if n > *x {
                return false;
            }
            *x -= n;
        }
        self.used.fetch_add(n, Ordering::Relaxed);
        true
    }
    fn give(&self, n: u64) {
        if let Ok(mut f) = self.free.lock()
            && let Some(x) = f.as_mut()
        {
            *x = x.saturating_add(n);
        }
        self.used.fetch_sub(n, Ordering::Relaxed);
    }
}

static OWNERS: AtomicUsize = AtomicUsize::new(1);

/// A matrix uploaded while the model runs. It is owned by the host object it belongs to (an
/// expert in a cache), so it lives exactly as long as that object: when the expert is evicted and
/// dropped, the device copy is released and its memory is given back. There is no address key that
/// could be taken for another matrix after a free.
pub struct Resident {
    h: WeightHandle,
    owner: usize,
    bytes: u64,
    budget: Arc<Budget>,
}
impl Drop for Resident {
    fn drop(&mut self) {
        self.budget.give(self.bytes);
    }
}
impl Resident {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// `out = W · x` on the device copy `r` when there is one that is valid for `acc` and the device
/// still works, otherwise on the CPU (the same numbers as without a device).
pub fn mv_res(
    acc: Option<&Accel>,
    w: &Weight,
    r: Option<&Resident>,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), ModelError> {
    if let (Some(a), Some(r)) = (acc, r)
        && a.try_resident(r, cols, x, out)
    {
        return Ok(());
    }
    w.matvec(cols, x, out)
}

/// A small least-recently-used cache of `Arc<T>` (keyed by expert number). Entries have stable
/// addresses while anyone holds them. Capacity 0 stores nothing.
/// Entries by key, and the keys from oldest to newest use.
type LruInner<T> = (HashMap<usize, Arc<T>>, VecDeque<usize>);

pub struct LruCache<T> {
    cap: AtomicUsize,
    inner: Mutex<LruInner<T>>,
}
impl<T> Default for LruCache<T> {
    fn default() -> Self {
        LruCache {
            cap: AtomicUsize::new(0),
            inner: Mutex::new((HashMap::new(), VecDeque::new())),
        }
    }
}
impl<T> LruCache<T> {
    fn lock(&self) -> std::sync::MutexGuard<'_, LruInner<T>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Empty the cache and set its capacity.
    pub fn reset(&self, cap: usize) {
        let old = {
            let mut g = self.lock();
            g.1.clear();
            std::mem::take(&mut g.0)
        };
        drop(old);
        self.cap.store(cap, Ordering::Relaxed);
    }
    pub fn cap(&self) -> usize {
        self.cap.load(Ordering::Relaxed)
    }
    pub fn len(&self) -> usize {
        self.lock().0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Entries now held (a snapshot).
    pub fn entries(&self) -> Vec<Arc<T>> {
        self.lock().0.values().cloned().collect()
    }
    pub fn get_or_load<E>(
        &self,
        k: usize,
        load: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        if self.cap() == 0 {
            return load().map(Arc::new);
        }
        {
            let mut g = self.lock();
            if let Some(a) = g.0.get(&k).cloned() {
                g.1.retain(|q| *q != k);
                g.1.push_back(k);
                return Ok(a);
            }
        }
        let v = Arc::new(load()?);
        let mut gone = vec![];
        let out = {
            let mut g = self.lock();
            if let Some(a) = g.0.get(&k).cloned() {
                a
            } else {
                g.0.insert(k, v.clone());
                g.1.push_back(k);
                while g.0.len() > self.cap().max(1) {
                    let Some(old) = g.1.pop_front() else { break };
                    gone.extend(g.0.remove(&old));
                }
                v
            }
        };
        drop(gone); // outside the lock: dropping releases the device copies
        Ok(out)
    }
}

/// A matrix to offer to the device: `cols` is its row length.
pub struct Item<'a> {
    pub key: usize,
    pub w: &'a Weight,
    pub cols: usize,
    pub head: bool,
}
impl<'a> Item<'a> {
    pub fn new(w: &'a Weight, cols: usize, head: bool) -> Item<'a> {
        Item {
            key: key_of(w),
            w,
            cols,
            head,
        }
    }
}

/// Matrices are found by the address of the host weight they came from (stable while the model's
/// layer vector is not changed). The output head is found by its flag instead, because it lives
/// inline in the model, which may move.
pub fn key_of(w: &Weight) -> usize {
    w as *const Weight as usize
}

/// What attaching did, in words a person can read.
#[derive(Clone, Debug, Default)]
pub struct AttachReport {
    pub matrices: usize,
    pub total: usize,
    pub bytes: u64,
    pub active: bool,
    pub note: String,
}

pub struct Accel {
    be: Arc<dyn Backend>,
    handles: HashMap<usize, WeightHandle>,
    head: Option<WeightHandle>,
    bufs: Mutex<HashMap<(bool, usize), Buf>>,
    off: AtomicBool,
    why: Mutex<Option<String>>,
    owner: usize,
    budget: Arc<Budget>,
    /// Who reads a piece of a long prompt: 0 = not decided yet (measure), 1 = the device, 2 = the
    /// processor (see [`Accel::batch_mode`]).
    bmode: AtomicU8,
    bsamples: Mutex<(f64, f64, u32)>,
}

/// Bytes a matrix takes on a device, or `None` when it cannot be offered.
pub fn weight_bytes(w: &Weight, cols: usize) -> Option<u64> {
    weight_ref(w, cols, None)?.validate().ok()
}

fn weight_ref<'a>(w: &'a Weight, cols: usize, be: Option<&dyn Backend>) -> Option<WeightRef<'a>> {
    match w {
        Weight::Dense(v) if cols > 0 && !v.is_empty() && v.len() % cols == 0 => {
            Some(WeightRef::dense(v.len() / cols, cols, v))
        }
        Weight::Quant(q) if be.is_none_or(|b| b.supports(q.dtype)) => Some(WeightRef::quant(
            q.dtype,
            q.rows,
            q.cols,
            q.bytes.as_slice(),
        )),
        _ => None,
    }
}

/// How a piece of a long prompt is multiplied (see [`Accel::batch_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Batch {
    Device,
    Host,
    Measure,
}

/// Tokens sent to the device together (see [`Accel::try_matmat`]).
const GPU_BATCH: usize = 32;

impl Accel {
    fn run(
        &self,
        h: &WeightHandle,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let mut bufs = self
            .bufs
            .lock()
            .map_err(|_| BackendError::Device("lock".into()))?;
        for (is_out, len) in [(false, x.len()), (true, out.len())] {
            if let std::collections::hash_map::Entry::Vacant(v) = bufs.entry((is_out, len)) {
                v.insert(self.be.alloc(len)?);
            }
        }
        let (bx, bo) = (&bufs[&(false, x.len())], &bufs[&(true, out.len())]);
        if h.cols != cols || h.rows != out.len() {
            return Err(BackendError::Shape(format!(
                "{}x{} vs {cols}",
                h.rows, h.cols
            )));
        }
        self.be.write(bx, x)?;
        self.be.matvec(h, bx, bo)?;
        self.be.read(bo, out)
    }

    /// `b` token vectors through one matrix in groups of [`GPU_BATCH`] (the last group padded with
    /// zeros), one dispatch and one read per group instead of one per token. Buffers have a fixed size,
    /// so a long prompt does not allocate a new pair for every piece length.
    fn run_batch(
        &self,
        h: &WeightHandle,
        cols: usize,
        x: &[f32],
        b: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let rows = h.rows;
        if h.cols != cols || x.len() != b * cols || out.len() != b * rows {
            return Err(BackendError::Shape(format!(
                "{rows}x{} vs {cols}, batch {b}",
                h.cols
            )));
        }
        for t0 in (0..b).step_by(GPU_BATCH) {
            let n = (b - t0).min(GPU_BATCH);
            let (xs, os) = (
                &x[t0 * cols..(t0 + n) * cols],
                &mut out[t0 * rows..(t0 + n) * rows],
            );
            if n <= 2 {
                // one or two tokens (a rarely chosen expert): padding to a batch would only waste work
                for (xt, ot) in xs.chunks(cols).zip(os.chunks_mut(rows)) {
                    self.run(h, cols, xt, ot)?;
                }
                continue;
            }
            // pad to the next power of two (at most 2x work) so only a few buffer sizes ever exist
            let p = n.next_power_of_two();
            let mut bufs = self
                .bufs
                .lock()
                .map_err(|_| BackendError::Device("lock".into()))?;
            let (lx, lo) = (p * cols, p * rows);
            for (is_out, len) in [(false, lx), (true, lo)] {
                if let std::collections::hash_map::Entry::Vacant(v) = bufs.entry((is_out, len)) {
                    v.insert(self.be.alloc(len)?);
                }
            }
            let (bx, bo) = (&bufs[&(false, lx)], &bufs[&(true, lo)]);
            let mut xin = vec![0.0f32; lx];
            xin[..n * cols].copy_from_slice(xs);
            self.be.write(bx, &xin)?;
            self.be.matmat(h, bx, p, bo)?;
            let mut res = vec![0.0f32; lo];
            self.be.read(bo, &mut res)?;
            os.copy_from_slice(&res[..n * rows]);
        }
        Ok(())
    }

    /// Like [`Accel::try_matvec`] for `b` token vectors at once (`x` is `b × cols`, `out` `b × rows`).
    pub fn try_matmat(
        &self,
        key: usize,
        head: bool,
        cols: usize,
        x: &[f32],
        b: usize,
        out: &mut [f32],
    ) -> bool {
        if self.off.load(Ordering::Relaxed) || b == 0 {
            return false;
        }
        let h = if head {
            self.head.as_ref()
        } else {
            self.handles.get(&key)
        };
        let Some(h) = h else { return false };
        self.finish(self.run_batch(h, cols, x, b, out), out)
    }

    fn fail(&self, e: &BackendError) {
        self.off.store(true, Ordering::Relaxed);
        if let Ok(mut w) = self.why.lock() {
            w.get_or_insert_with(|| e.to_string());
        }
    }

    /// Multiply on the device if this matrix lives there and the device still works. `true` =
    /// `out` is filled; `false` = the caller must do it on the CPU.
    pub fn try_matvec(
        &self,
        key: usize,
        head: bool,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        if self.off.load(Ordering::Relaxed) {
            return false;
        }
        let h = if head {
            self.head.as_ref()
        } else {
            self.handles.get(&key)
        };
        let Some(h) = h else { return false };
        self.finish(self.run(h, cols, x, out), out)
    }

    /// Multiply with a matrix uploaded by [`Accel::upload`] (see [`mv_res`]).
    pub fn try_resident(&self, r: &Resident, cols: usize, x: &[f32], out: &mut [f32]) -> bool {
        if self.off.load(Ordering::Relaxed) || r.owner != self.owner {
            return false;
        }
        self.finish(self.run(&r.h, cols, x, out), out)
    }

    /// Who should do the products for a piece of a long prompt. A graphics card is made for one token
    /// at a time here (each token reads the whole matrix again), while the processor reads a decoded
    /// row once for the whole piece, so on some computers the processor is faster for reading and the
    /// card only for writing. The first few pieces are done both ways and timed ([`Batch::Measure`]),
    /// then the faster way is kept; `CORBUL_PREFILL_DEVICE=gpu|cpu` forces one.
    pub fn batch_mode(&self) -> Batch {
        // reproducible mode promises the same bits on every run: the processor's fixed order only
        if crate::simd::is_reproducible() {
            return Batch::Host;
        }
        match self.bmode.load(Ordering::Relaxed) {
            1 => Batch::Device,
            2 => Batch::Host,
            _ => Batch::Measure,
        }
    }

    /// Switch the device off for the rest of the run, with the reason (shown by `failure`).
    pub fn distrust(&self, why: &str) {
        self.fail(&BackendError::Device(why.into()));
    }

    /// One measurement: seconds on the device and seconds on the processor for the same product. After
    /// a few of them the faster side is kept for good.
    pub fn batch_sample(&self, device: f64, host: f64) {
        const NEEDED: u32 = 7;
        let Ok(mut g) = self.bsamples.lock() else {
            return;
        };
        if g.2 == 0 {
            // the first product on the card pays for compiling its programs: not counted
            g.2 = 1;
            return;
        }
        g.0 += device;
        g.1 += host;
        g.2 += 1;
        if g.2 >= NEEDED && self.bmode.load(Ordering::Relaxed) == 0 {
            let host_wins = g.1 < g.0;
            self.bmode
                .store(if host_wins { 2 } else { 1 }, Ordering::Relaxed);
            eprintln!(
                "[corbul] reading a long prompt: {} is faster here ({:.0} ms on the card, {:.0} ms on the processor for {} sample products)",
                if host_wins {
                    "the processor"
                } else {
                    "the card"
                },
                g.0 * 1e3,
                g.1 * 1e3,
                g.2 - 1
            );
        }
    }

    /// [`Accel::try_resident`] for `b` token vectors at once.
    pub fn try_resident_matmat(
        &self,
        r: &Resident,
        cols: usize,
        x: &[f32],
        b: usize,
        out: &mut [f32],
    ) -> bool {
        if self.off.load(Ordering::Relaxed) || b == 0 || r.owner != self.owner {
            return false;
        }
        self.finish(self.run_batch(&r.h, cols, x, b, out), out)
    }

    /// Upload one matrix now if the memory left after [`Accel::build`] holds it; the copy is
    /// released when the returned value is dropped. `None` = keep it on the CPU.
    pub fn upload(&self, w: &Weight, cols: usize) -> Option<Resident> {
        if self.off.load(Ordering::Relaxed) {
            return None;
        }
        let r = weight_ref(w, cols, Some(self.be.as_ref()))?;
        let need = r.validate().ok()?;
        if !self.budget.take(need) {
            return None;
        }
        match self.be.upload(r) {
            Ok(h) if h.cols == cols && (h.on_device || !self.be.is_accelerator()) => {
                Some(Resident {
                    h,
                    owner: self.owner,
                    bytes: need,
                    budget: self.budget.clone(),
                })
            }
            _ => {
                self.budget.give(need);
                None
            }
        }
    }

    /// Bytes of runtime uploads (experts) on the device now.
    pub fn resident_bytes(&self) -> u64 {
        self.budget.used.load(Ordering::Relaxed)
    }

    /// How many experts of `bytes` each a layer may keep on the device: its share of the memory
    /// left, never more than `experts`; with no memory limit, a few times `used`. 0 = none.
    pub fn expert_cap(&self, bytes: u64, layers: usize, experts: usize, used: usize) -> usize {
        if bytes == 0 || layers == 0 {
            return 0;
        }
        match *self.budget.free.lock().unwrap_or_else(|e| e.into_inner()) {
            None => experts.min(used.max(1) * 4),
            Some(f) => ((f / bytes) as usize / layers).min(experts),
        }
    }

    fn finish(&self, r: Result<(), BackendError>, out: &mut [f32]) -> bool {
        match r {
            Ok(()) if out.iter().all(|v| v.is_finite()) => true,
            Ok(()) => {
                self.fail(&BackendError::Device("non-finite result".into()));
                false
            }
            Err(e) => {
                self.fail(&e);
                false
            }
        }
    }

    /// Why the device was switched off while running, if it was.
    pub fn failure(&self) -> Option<String> {
        self.why.lock().ok()?.clone()
    }

    /// Upload as many of `items` as the device holds, after checking the first against the CPU.
    /// Never fails: the report says what happened, and `None` means "use the CPU for everything".
    pub fn build(be: Arc<dyn Backend>, items: &[Item]) -> (Option<Accel>, AttachReport) {
        let mut rep = AttachReport {
            total: items.len(),
            ..Default::default()
        };
        let mut free = be.device_memory();
        let mut acc = Accel {
            be: be.clone(),
            handles: HashMap::new(),
            head: None,
            bufs: Mutex::default(),
            off: AtomicBool::new(false),
            why: Mutex::default(),
            owner: OWNERS.fetch_add(1, Ordering::Relaxed),
            budget: Arc::new(Budget {
                free: Mutex::new(None),
                used: AtomicU64::new(0),
            }),
            bmode: AtomicU8::new(match std::env::var("CORBUL_PREFILL_DEVICE").as_deref() {
                Ok("gpu") | Ok("device") => 1,
                Ok("cpu") => 2,
                _ => 0,
            }),
            bsamples: Mutex::default(),
        };
        let mut checked = false;
        for it in items {
            let (rows, cols) = match it.w {
                Weight::Dense(v) => (v.len().checked_div(it.cols).unwrap_or(0), it.cols),
                Weight::Quant(q) => (q.rows, q.cols),
            };
            let r = match it.w {
                Weight::Dense(v) if cols > 0 && rows * cols == v.len() => {
                    WeightRef::dense(rows, cols, v)
                }
                Weight::Quant(q) if be.supports(q.dtype) => {
                    WeightRef::quant(q.dtype, q.rows, q.cols, q.bytes.as_slice())
                }
                _ => continue,
            };
            let need = r.validate().unwrap_or(u64::MAX);
            if let Some(f) = free
                && need > f
            {
                rep.note = format!("device memory is full after {} matrices", rep.matrices);
                break;
            }
            let hd = match be.upload(r) {
                Ok(x) => x,
                Err(e) => {
                    rep.note = format!("upload stopped: {e}");
                    break;
                }
            };
            if !hd.on_device && be.is_accelerator() {
                continue;
            }
            if !checked {
                checked = true;
                let x: Vec<f32> = (0..hd.cols)
                    .map(|i| ((i * 7 % 13) as f32 - 6.0) / 6.0)
                    .collect();
                let (mut a, mut b) = (vec![0.0; hd.rows], vec![0.0; hd.rows]);
                let ok = acc.run(&hd, hd.cols, &x, &mut a).is_ok()
                    && it.w.matvec(hd.cols, &x, &mut b).is_ok();
                let scale = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
                let err = a
                    .iter()
                    .zip(&b)
                    .fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                if !ok || err > 0.02 * scale {
                    rep.note = format!(
                        "the device gave a different answer from the CPU in the start-up check (error {err:.3e}); staying on the CPU"
                    );
                    return (None, rep);
                }
            }
            if let Some(f) = free.as_mut() {
                *f = f.saturating_sub(need);
            }
            rep.matrices += 1;
            rep.bytes += need;
            if it.head {
                acc.head = Some(hd);
            } else {
                acc.handles.insert(it.key, hd);
            }
        }
        rep.active = rep.matrices > 0;
        if let Ok(mut f) = acc.budget.free.lock() {
            *f = free;
        }
        if rep.active {
            if rep.note.is_empty() && rep.matrices < rep.total {
                rep.note = "some matrices have no kernel on this device and stay on the CPU".into();
            }
            (Some(acc), rep)
        } else {
            if rep.note.is_empty() {
                rep.note = "no matrix could be placed on the device; staying on the CPU".into();
            }
            (None, rep)
        }
    }
}

#[cfg(test)]
pub mod testbe {
    use crate::backend::*;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    /// A backend that is the CPU one, except for what the test breaks.
    pub struct Odd {
        pub inner: crate::backend::CpuBackend,
        /// matvec calls that work before it starts to fail (`usize::MAX` = never)
        ok_calls: std::sync::atomic::AtomicUsize,
        /// multiply every result by this
        scale: f32,
        memory: Option<u64>,
        /// matvec calls made so far (good or not)
        pub calls: std::sync::atomic::AtomicUsize,
    }
    impl Odd {
        pub fn new(ok_calls: usize, scale: f32, memory: Option<u64>) -> Arc<Odd> {
            Arc::new(Odd {
                inner: crate::backend::CpuBackend::new(),
                ok_calls: std::sync::atomic::AtomicUsize::new(ok_calls),
                scale,
                memory,
                calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }
    type R<T> = crate::backend::Result<T>;
    impl Backend for Odd {
        fn name(&self) -> String {
            "odd".into()
        }
        fn is_accelerator(&self) -> bool {
            false
        }
        fn device_memory(&self) -> Option<u64> {
            self.memory
        }
        fn supports(&self, t: crate::quant::DType) -> bool {
            self.inner.supports(t)
        }
        fn alloc(&self, len: usize) -> R<Buf> {
            self.inner.alloc(len)
        }
        fn write(&self, d: &Buf, s: &[f32]) -> R<()> {
            self.inner.write(d, s)
        }
        fn read(&self, s: &Buf, d: &mut [f32]) -> R<()> {
            self.inner.read(s, d)?;
            d.iter_mut().for_each(|v| *v *= self.scale);
            Ok(())
        }
        fn upload(&self, w: WeightRef<'_>) -> R<WeightHandle> {
            self.inner.upload(w)
        }
        fn matvec(&self, w: &WeightHandle, x: &Buf, o: &Buf) -> R<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let left = self.ok_calls.load(Ordering::Relaxed);
            if left == 0 {
                return Err(BackendError::Device("device lost".into()));
            }
            if left != usize::MAX {
                self.ok_calls.store(left - 1, Ordering::Relaxed);
            }
            self.inner.matvec(w, x, o)
        }
        fn matmat(&self, w: &WeightHandle, x: &Buf, b: usize, o: &Buf) -> R<()> {
            // a batch is one device call, counted and failing like a matrix-vector product
            self.calls.fetch_add(1, Ordering::Relaxed);
            let left = self.ok_calls.load(Ordering::Relaxed);
            if left == 0 {
                return Err(BackendError::Device("device lost".into()));
            }
            if left != usize::MAX {
                self.ok_calls.store(left - 1, Ordering::Relaxed);
            }
            self.inner.matmat(w, x, b, o)
        }
        fn rmsnorm(&self, x: &Buf, w: &Buf, e: f32, o: &Buf) -> R<()> {
            self.inner.rmsnorm(x, w, e, o)
        }
        fn rope(&self, x: &Buf, n: usize, hd: usize, p: usize, t: f64) -> R<()> {
            self.inner.rope(x, n, hd, p, t)
        }
        fn silu_mul(&self, g: &Buf, u: &Buf) -> R<()> {
            self.inner.silu_mul(g, u)
        }
        fn add(&self, a: &Buf, b: &Buf) -> R<()> {
            self.inner.add(a, b)
        }
        fn kv_create(&self, k: usize, h: usize, c: usize) -> R<crate::backend::Kv> {
            self.inner.kv_create(k, h, c)
        }
        fn kv_append(&self, kv: &crate::backend::Kv, p: usize, k: &Buf, v: &Buf) -> R<()> {
            self.inner.kv_append(kv, p, k, v)
        }
        fn attention(
            &self,
            kv: &crate::backend::Kv,
            q: &Buf,
            o: &Buf,
            a: &crate::backend::AttnArgs,
        ) -> R<()> {
            self.inner.attention(kv, q, o, a)
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::backend::CpuBackend;

    /// A matrix applied to 1, 2, 3, 5, 32, 33 and 70 token vectors gives the same rows as one
    /// product at a time, whatever the grouping and padding.
    #[test]
    fn a_batch_on_the_device_equals_the_products_one_by_one() {
        let (rows, cols) = (24usize, 40usize);
        let w = Weight::Dense(
            (0..rows * cols)
                .map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0)
                .collect(),
        );
        let items = [Item::new(&w, cols, false)];
        let (acc, rep) = Accel::build(Arc::new(CpuBackend::new()), &items);
        assert!(rep.active, "{rep:?}");
        let acc = acc.unwrap();
        for b in [1usize, 2, 3, 5, 32, 33, 70] {
            let x: Vec<f32> = (0..b * cols)
                .map(|i| ((i * 13 % 29) as f32 - 14.0) / 15.0)
                .collect();
            let mut got = vec![0.0f32; b * rows];
            assert!(acc.try_matmat(key_of(&w), false, cols, &x, b, &mut got));
            for t in 0..b {
                let mut want = vec![0.0f32; rows];
                w.matvec(cols, &x[t * cols..(t + 1) * cols], &mut want)
                    .unwrap();
                for (g, e) in got[t * rows..(t + 1) * rows].iter().zip(&want) {
                    assert!(
                        (g - e).abs() <= 1e-4 * (1.0 + e.abs()),
                        "b={b} t={t}: {g} vs {e}"
                    );
                }
            }
        }
        // a wrong shape is refused and switches the device off instead of panicking
        let mut short = vec![0.0f32; 3];
        assert!(!acc.try_matmat(key_of(&w), false, cols, &[0.0; 5], 2, &mut short));
        assert!(acc.failure().is_some());
    }

    /// Which side reads a long prompt is decided from timings after a few samples, and kept.
    #[test]
    fn the_faster_side_is_kept_for_reading_a_long_prompt() {
        let w = Weight::Dense(vec![0.5f32; 16 * 8]);
        let (acc, _) = Accel::build(Arc::new(CpuBackend::new()), &[Item::new(&w, 8, false)]);
        let acc = acc.unwrap();
        if acc.batch_mode() != Batch::Measure {
            return; // forced by the environment of this run
        }
        for _ in 0..5 {
            acc.batch_sample(9.0, 1.0);
        }
        assert_eq!(
            acc.batch_mode(),
            Batch::Measure,
            "the warm-up sample and five more are not enough"
        );
        acc.batch_sample(9.0, 1.0);
        acc.batch_sample(9.0, 1.0);
        assert_eq!(acc.batch_mode(), Batch::Host);
        // once decided, later samples change nothing
        for _ in 0..20 {
            acc.batch_sample(1.0, 9.0);
        }
        assert_eq!(acc.batch_mode(), Batch::Host);
    }
}
