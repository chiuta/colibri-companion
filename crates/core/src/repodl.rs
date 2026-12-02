//! Downloading a model from its repository into the person's models folder, for the corbul
//! engine. The catalogue (`corbul_catalog`) already names the exact files; Python (which
//! colibri needs anyway) fetches them over https from Hugging Face, resumes a half-finished
//! file, checks sizes against the repository's own listing and renames each file only when it
//! is whole. Nothing is run or converted here.
//!
//! The address is built from a repository name and file names that are validated first, and the
//! script refuses a redirect to anything but https, so a crafted name cannot reach another
//! host or write outside the folder.

use crate::locate::PythonCmd;
use crate::proc::hide_window;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};

const HOST: &str = "https://huggingface.co";

/// Run as `python -I -c SCRIPT JSON`. Prints `F <file>` when a file starts, `P <done> <total>`
/// while bytes arrive (all files together) and `OK` at the end; failures go to stderr.
const SCRIPT: &str = r#"
import json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
cfg = json.loads(sys.argv[1])
base, repo = cfg["base"].rstrip("/"), cfg["repo"]
dest = os.path.abspath(cfg["dest"])
extras, limit, hint = cfg["extras"], int(cfg["limit"]), int(cfg["total"])
secure = base.startswith("https://")
UA = {"User-Agent": "colibri-companion"}

class Https(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, r, fp, code, msg, headers, newurl):
        if secure and not newurl.lower().startswith("https://"):
            raise RuntimeError("redirected away from https")
        return urllib.request.HTTPRedirectHandler.redirect_request(self, r, fp, code, msg, headers, newurl)
opener = urllib.request.build_opener(Https)

class Retry(Exception):
    pass

def say(*a):
    print(*a, flush=True)

def safe(name):
    # relative, no "..", no drive letter or stream (":"), no backslash, no control character, and no
    # part that Windows would quietly rewrite (trailing dot or space)
    if not name or name.startswith("/") or "\\" in name or ":" in name or any(ord(c) < 32 for c in name):
        return False
    return all(p and p not in (".", "..") and not p.endswith((".", " ")) for p in name.split("/"))

sizes = {}
try:
    req = urllib.request.Request("%s/api/models/%s/tree/main?recursive=true" % (base, repo), headers=UA)
    with opener.open(req, timeout=30) as r:
        for e in json.loads(r.read(8_000_000)):
            if e.get("type") == "file":
                sizes[e["path"]] = int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
except Exception:
    pass  # sizes then come from the server while downloading

files = list(cfg["files"])
pick = cfg.get("pick")
if pick:
    # no file is named: take the best quantisation of the preferred list whose file fits the budget
    # (Q8_0 first, then smaller ones). Parts of a split model and vision files are never chosen.
    if not sizes:
        sys.exit("the repository's file list could not be read")
    found = {}
    for path, size in sizes.items():
        low = path.lower()
        if "/" in path or not low.endswith(".gguf") or "-of-" in low or not safe(path):
            continue
        # vision parts, speculative-decoding drafters and the like are not the model itself
        if any(w in low for w in ("mmproj", "mtp", "draft", "imatrix", "lora", "vocab", "embd")):
            continue
        for q in pick["prefs"]:
            if re.search(r"(^|[-_.])" + re.escape(q.lower()) + r"(\.gguf$|[-_.])", low):
                # two files of the same quantisation: the bigger one is the whole model
                if q not in found or size > found[q][1]:
                    found[q] = (path, size)
    chosen = None
    # first what fits the graphics card (the model then runs from the card's own memory), then what
    # fits the memory budget; the first of the preference list that fits wins in each round
    for limit_q in (int(pick.get("card") or 0), int(pick["max"])):
        if limit_q <= 0:
            continue
        for q in pick["prefs"]:
            if q in found and 0 < found[q][1] <= min(limit_q, int(pick["max"])):
                chosen = found[q][0]
                break
        if chosen:
            break
    if chosen is None:
        if found:
            sys.exit("no quantisation of this model fits the memory budget (the smallest is %.1f GB)" % (min(v[1] for v in found.values()) / 1e9))
        sys.exit("no GGUF file of the wanted kinds in this repository")
    files.append(chosen)
if pick:
    limit = max(limit, int(pick["max"]) + (1 << 30))
wanted = [f for f in files if safe(f)]
if len(wanted) != len(files):
    sys.exit("a file name is not valid")
if extras:
    # what a safetensors model needs beside its weights: configuration and tokenizer, never big
    # files. They go first: they are small, and a model folder without config.json cannot start.
    small = []
    for path, size in sorted(sizes.items()):
        low = path.lower()
        if path in wanted or "/" in path or size > 20_000_000 or not safe(path):
            continue
        if low.endswith((".json", ".jinja", ".tiktoken", ".model")) or low.startswith(("vocab", "merges")):
            small.append(path)
    wanted = small + wanted
if not wanted:
    sys.exit("nothing to download")

total = sum(sizes.get(f, 0) for f in wanted)
if total == 0:
    total = hint
if total > limit:
    sys.exit("the download is larger than expected")

os.makedirs(dest, exist_ok=True)
if os.path.islink(dest):
    sys.exit("the destination is a link: refusing to write through it")
have_now = 0
for f in wanted:
    t = os.path.join(dest, *f.split("/"))
    for p in (t, t + ".part"):
        if os.path.islink(p):
            sys.exit("%s is a link: refusing to write through it" % f)
        if os.path.isfile(p):
            have_now += min(os.path.getsize(p), sizes.get(f, os.path.getsize(p)))
need = max(total - have_now, 0)
free = shutil.disk_usage(dest).free
if need + 512_000_000 > free:
    sys.exit("not enough free disk space: %.1f GB needed, %.1f GB free" % (need / 1e9, free / 1e9))

done_before = 0
last = [0.0]
def progress(done, force=False):
    now = time.monotonic()
    if force or now - last[0] > 0.2:
        last[0] = now
        say("P", min(done_before + done, total), total)

def attempt(url, part, want, have):
    """One try, resuming from `have` bytes. Returns normally when the file is whole."""
    headers = dict(UA)
    if have:
        headers["Range"] = "bytes=%d-" % have
    with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
        status = getattr(r, "status", 200)
        if have and status == 206:
            m = re.match(r"\s*bytes\s+(\d+)-(\d+)?/(\d+|\*)", r.headers.get("Content-Range") or "")
            if not m or int(m.group(1)) != have:
                os.remove(part)  # an answer for another range: never glue it on
                raise Retry("the server answered another range")
        elif have:
            have = 0  # the server ignored the range: the file starts again
        length = r.headers.get("Content-Length")
        expect = have + int(length) if length and length.isdigit() else want
        if want and expect and expect != want:
            raise RuntimeError("the server's size for this file differs from the repository listing")
        if expect > limit:
            raise RuntimeError("the download is larger than expected")
        with open(part, "ab" if have else "wb") as out:
            got = have
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                if got > limit:
                    raise RuntimeError("the download is larger than expected")
                progress(got)
        # a connection that closes early is not an error to urllib: compare with what was promised
        if expect and got != expect:
            raise Retry("the connection closed after %d of %d bytes" % (got, expect))

def pull(name):
    global done_before
    target = os.path.join(dest, *name.split("/"))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    want = sizes.get(name, 0)
    if want and os.path.isfile(target) and os.path.getsize(target) == want:
        done_before += want
        return
    part = target + ".part"
    url = "%s/%s/resolve/main/%s" % (base, repo, urllib.parse.quote(name, safe="/"))
    say("F", name)
    last_error = None
    for tries in range(4):
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        if want and have > want:
            os.remove(part)
            have = 0
        if want and have == want:
            last_error = None
            break
        try:
            attempt(url, part, want, have)
            last_error = None
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:
                os.remove(part)  # more bytes asked for than exist: start again
                last_error = e
            elif e.code in (401, 403):
                raise RuntimeError("%s needs a Hugging Face login (HTTP %d)" % (repo, e.code))
            elif e.code == 404:
                raise RuntimeError("%s was not found in %s (HTTP 404)" % (name, repo))
            else:
                last_error = e
        except RuntimeError:
            raise
        except urllib.error.URLError as e:
            last_error = e
            if "CERTIFICATE" in str(e).upper() and shutil.which("curl") and secure:
                # python.org builds on macOS have no certificates: curl uses the system's. Its
                # output is not ours: if this script is stopped, no pipe stays open behind it.
                code = subprocess.run(["curl", "-fL", "--retry", "2", "-C", "-", "--proto", "=https",
                                       "--proto-redir", "=https", "-o", part, "--", url],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
                if code == 0:
                    last_error = None
                    break
                raise RuntimeError("%s (curl also failed: %d)" % (e, code))
        except Exception as e:
            last_error = e
        time.sleep(1 + 2 * tries)
    if last_error is not None:
        raise RuntimeError("%s: %s" % (name, last_error))
    size = os.path.getsize(part) if os.path.isfile(part) else -1
    if size < 0 or (want and size != want):
        raise RuntimeError("%s is incomplete (%d of %d bytes); run the download again to resume" % (name, max(size, 0), want))
    if name.lower().endswith(".gguf"):
        with open(part, "rb") as f:
            if f.read(4) != b"GGUF":
                os.remove(part)
                raise RuntimeError("%s is not a GGUF file" % name)
    os.replace(part, target)
    done_before += size
    progress(0, True)

for f in wanted:
    pull(f)
progress(0, True)
say("OK")
"#;

/// What the downloader reported on one line of its output.
#[derive(Clone, Debug, PartialEq)]
pub enum Line {
    /// A file started.
    File(String),
    Progress {
        done: u64,
        total: u64,
    },
    Done,
}

pub fn parse_line(line: &str) -> Option<Line> {
    let line = line.trim();
    if line == "OK" {
        return Some(Line::Done);
    }
    if let Some(f) = line.strip_prefix("F ") {
        return Some(Line::File(f.to_string()));
    }
    let mut it = line.strip_prefix("P ")?.split_whitespace();
    Some(Line::Progress {
        done: it.next()?.parse().ok()?,
        total: it.next()?.parse().ok()?,
    })
}

/// `owner/name`, letters, digits, `.`, `_` and `-` only.
pub fn valid_repo(repo: &str) -> bool {
    let ok = |s: &str| {
        !s.is_empty()
            && s != "."
            && s != ".."
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    };
    let mut it = repo.split('/');
    match (it.next(), it.next(), it.next()) {
        (Some(a), Some(b), None) => ok(a) && ok(b),
        _ => false,
    }
}

/// A file path inside the repository: relative, no `..`, no drive letter or stream (`:`), no
/// backslash or control character, and no part Windows would rewrite (a trailing dot or space).
pub fn valid_file(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains(['\\', ':'])
        && !name.chars().any(char::is_control)
        && name
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != ".." && !p.ends_with(['.', ' ']))
}

/// The folder a repository's files go to: `<models folder>/<owner>__<name>`, so two authors
/// with the same model name never share a folder.
pub fn dest_folder(models_root: &Path, repo: &str) -> PathBuf {
    models_root.join(repo.replace('/', "__"))
}

/// One download.
pub struct Job<'a> {
    pub repo: &'a str,
    pub files: &'a [&'a str],
    pub dest: &'a Path,
    /// The catalogue's size, used only when the repository's listing cannot be read.
    pub total_hint: u64,
    /// Also fetch the small configuration and tokenizer files (safetensors models need them).
    pub with_config: bool,
    /// No file is named: the best quantisation from this list (in order of preference, e.g.
    /// `Q8_0`, `Q6_K`) whose file is at most this many bytes is chosen from the repository listing.
    /// The third figure is the memory of the graphics card (0 = unknown or none): a quantisation that
    /// fits there is preferred, because a model that fits whole in the card is the one that runs fast;
    /// when none does, the choice falls back to the first figure.
    pub pick: Option<(&'a [&'a str], u64, u64)>,
}

/// Stops the download and anything it started. The half-written file stays, so a later
/// download continues it.
pub fn kill_tree(child: &mut Child) {
    let pid = child.id();
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", "--", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let mut c = std::process::Command::new(crate::proc::system_exe(r"System32\taskkill.exe"));
        c.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_window(&mut c);
        let _ = c.status();
    }
    let _ = child.kill();
}

/// Reads the downloader's output without ever stopping on bytes that are not text: a pipe that
/// is no longer read would block the downloader for good.
pub fn read_lines(r: impl std::io::Read, mut each: impl FnMut(&str)) {
    use std::io::BufRead;
    let mut r = std::io::BufReader::new(r);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // a line that never ends cannot eat the memory either
        let n = (&mut r)
            .take(1 << 16)
            .read_until(b'\n', &mut buf)
            .unwrap_or(0);
        if n == 0 {
            break;
        }
        each(String::from_utf8_lossy(&buf).trim_end());
    }
}

/// Starts the download; read `stdout` for [`Line`]s and `stderr` for the reason of a failure.
pub fn spawn(python: &PythonCmd, job: &Job) -> io::Result<Child> {
    spawn_from(python, job, HOST)
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.to_string())
}

pub(crate) fn spawn_from(python: &PythonCmd, job: &Job, base: &str) -> io::Result<Child> {
    if !valid_repo(job.repo) {
        return Err(bad("the repository name is not valid"));
    }
    if job.pick.is_some() == !job.files.is_empty() || !job.files.iter().all(|f| valid_file(f)) {
        return Err(bad("a file name is not valid"));
    }
    if let Some((prefs, _, _)) = job.pick
        && (prefs.is_empty()
            || !prefs
                .iter()
                .all(|q| q.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')))
    {
        return Err(bad("the quantisation names are not valid"));
    }
    // only the real host (the tests of this crate use a local server)
    if base != HOST && !(cfg!(test) && base.starts_with("http://127.0.0.1")) {
        return Err(bad("only Hugging Face over https is used"));
    }
    // a path that is not text cannot be passed to the script: say so instead of panicking
    let Some(dest) = job.dest.to_str() else {
        return Err(bad("the folder name is not valid text"));
    };
    let limit = job.total_hint.saturating_mul(2).saturating_add(1 << 30);
    let cfg = serde_json::json!({
        "base": base,
        "repo": job.repo,
        "files": job.files,
        "dest": dest,
        "extras": job.with_config,
        "limit": limit,
        "total": job.total_hint,
        "pick": job.pick.map(|(prefs, max, card)| serde_json::json!({ "prefs": prefs, "max": max, "card": card })),
    });
    let mut c = python.command();
    c.args(["-I", "-c", SCRIPT, &cfg.to_string()]);
    hide_window(&mut c);
    // its own process group (Unix), so stopping it also stops curl, which it may start
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        c.process_group(0);
    }
    let child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    crate::net::record_egress(base, "GET", "model download", child.is_ok());
    child
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};

    #[test]
    fn parses_lines() {
        assert_eq!(
            parse_line("F a/b.gguf\n"),
            Some(Line::File("a/b.gguf".into()))
        );
        assert_eq!(
            parse_line("P 5 10"),
            Some(Line::Progress { done: 5, total: 10 })
        );
        assert_eq!(parse_line(" OK "), Some(Line::Done));
        assert_eq!(parse_line("P x"), None);
        assert_eq!(parse_line("hello"), None);
    }

    #[test]
    fn names_are_checked() {
        assert!(valid_repo("unsloth/gemma-3-1b-it-GGUF"));
        assert!(valid_repo("gpt2/gpt2") && !valid_repo("gpt2"));
        for bad in [
            "", "a", "a/b/c", "../x", "a/..", "a b/c", "a/b?x=1", "a/b#c", "a\\b/c", "/a/b",
        ] {
            assert!(!valid_repo(bad), "{bad:?}");
        }
        assert!(valid_file("UD-Q4_K_XL/x-00001-of-00002.gguf") && valid_file("m.gguf"));
        for bad in [
            "",
            "/etc/passwd",
            "../x",
            "a/../x",
            "a//b",
            "a\\b",
            "a\nb",
            "C:evil.gguf",
            "C:\\x",
            "a:b",
            "x.gguf::$DATA",
            "dir./x",
            "dir /x",
            "x.",
            "./x",
        ] {
            assert!(!valid_file(bad), "{bad:?}");
        }
        assert_eq!(
            dest_folder(Path::new("/m"), "a/b"),
            PathBuf::from("/m/a__b")
        );
    }

    #[test]
    fn only_the_real_host_is_used_outside_tests() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let dest = std::env::temp_dir().join("never-made");
        let job = Job {
            repo: "a/b",
            files: &["x.gguf"],
            dest: &dest,
            total_hint: 1,
            with_config: false,
            pick: None,
        };
        assert!(spawn_from(&py, &job, "https://example.com").is_err());
        assert!(spawn_from(&py, &job, "http://evil.example").is_err());
        let bad_repo = Job {
            repo: "a/../b",
            ..job
        };
        assert!(spawn(&py, &bad_repo).is_err());
        assert!(!dest.exists());
    }

    /// A server that answers each request with exactly the bytes `reply` gives for it, then closes.
    /// `reply(n, request_text)`; the listing request is number 0, so `None`/404 leaves sizes unknown.
    #[cfg(not(windows))]
    fn raw_server(
        reply: impl Fn(usize, &str) -> Vec<u8> + Send + 'static,
    ) -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let h = std::thread::spawn(move || {
            let mut n = 0usize;
            while !st.load(Ordering::SeqCst) {
                let Ok((mut c, _)) = listener.accept() else {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                };
                c.set_nonblocking(false).unwrap();
                let mut req = Vec::new();
                let mut b = [0u8; 1024];
                while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                    match c.read(&mut b) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => req.extend_from_slice(&b[..k]),
                    }
                }
                let out = reply(n, &String::from_utf8_lossy(&req));
                n += 1;
                let _ = c.write_all(&out);
                let _ = c.flush();
            }
        });
        (base, stop, h)
    }

    #[cfg(not(windows))]
    fn http(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
        let mut v = format!("HTTP/1.1 {status}\r\n").into_bytes();
        for (k, val) in headers {
            v.extend(format!("{k}: {val}\r\n").bytes());
        }
        v.extend(b"Connection: close\r\n\r\n");
        v.extend_from_slice(body);
        v
    }

    #[cfg(not(windows))]
    fn run_job(py: &PythonCmd, job: &Job, base: &str) -> (bool, String) {
        let mut child = spawn_from(py, job, base).unwrap();
        let mut err = String::new();
        let mut out = String::new();
        child
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut out)
            .unwrap();
        child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut err)
            .unwrap();
        (child.wait().unwrap().success(), err)
    }

    /// A connection that closes early is not an error to urllib. The file must not be accepted
    /// short, and the retry must continue where it stopped, even when the listing is unreadable.
    #[cfg(not(windows))]
    #[test]
    fn a_truncated_answer_is_retried_not_accepted() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let mut body = b"GGUF".to_vec();
        body.extend((0..100_000u32).map(|i| (i % 253) as u8));
        let whole = body.clone();
        let (base, stop, h) = raw_server(move |n, req| {
            if n == 0 {
                return http("404 Not Found", &[("Content-Length", "0".into())], b"");
            }
            let len = whole.len();
            if let Some(from) = req
                .lines()
                .find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("range: bytes=")
                        .map(str::to_string)
                })
                .and_then(|v| v.trim_end_matches('-').parse::<usize>().ok())
            {
                return http(
                    "206 Partial Content",
                    &[
                        ("Content-Length", (len - from).to_string()),
                        ("Content-Range", format!("bytes {from}-{}/{len}", len - 1)),
                    ],
                    &whole[from..],
                );
            }
            // the first answer promises everything and sends 40000 bytes
            http(
                "200 OK",
                &[("Content-Length", len.to_string())],
                &whole[..40_000],
            )
        });
        let dest = std::env::temp_dir().join(format!("cc-repodl-cut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        let job = Job {
            repo: "u/m",
            files: &["m.gguf"],
            dest: &dest,
            total_hint: 100_004,
            with_config: false,
            pick: None,
        };
        let (ok, err) = run_job(&py, &job, &base);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = h.join();
        assert!(ok, "{err}");
        assert_eq!(std::fs::read(dest.join("m.gguf")).unwrap(), body);
        assert!(!dest.join("m.gguf.part").exists());
        let _ = std::fs::remove_dir_all(&dest);
    }

    /// A server that answers a range request with another range must not get its bytes glued on.
    #[cfg(not(windows))]
    #[test]
    fn an_answer_for_another_range_is_never_glued_on() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let mut body = b"GGUF".to_vec();
        body.extend((0..60_000u32).map(|i| (i % 251) as u8));
        let whole = body.clone();
        let (base, stop, h) = raw_server(move |n, req| {
            if n == 0 {
                return http("404 Not Found", &[("Content-Length", "0".into())], b"");
            }
            let len = whole.len();
            if req.to_ascii_lowercase().contains("range: bytes=") {
                // claims to start at 0 but sends the whole file as the answer to a later offset
                return http(
                    "206 Partial Content",
                    &[
                        ("Content-Length", len.to_string()),
                        ("Content-Range", format!("bytes 0-{}/{len}", len - 1)),
                    ],
                    &whole,
                );
            }
            http("200 OK", &[("Content-Length", len.to_string())], &whole)
        });
        let dest = std::env::temp_dir().join(format!("cc-repodl-rng-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("m.gguf.part"), &body[..20_000]).unwrap();
        let job = Job {
            repo: "u/m",
            files: &["m.gguf"],
            dest: &dest,
            total_hint: 60_004,
            with_config: false,
            pick: None,
        };
        let (ok, err) = run_job(&py, &job, &base);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = h.join();
        assert!(ok, "{err}");
        assert_eq!(std::fs::read(dest.join("m.gguf")).unwrap(), body);
        let _ = std::fs::remove_dir_all(&dest);
    }

    /// A page that is not a GGUF is refused, and nothing named like the model is left behind.
    #[cfg(not(windows))]
    #[test]
    fn a_file_that_is_not_a_gguf_is_refused() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let (base, stop, h) = raw_server(|n, _| {
            if n == 0 {
                return http("404 Not Found", &[("Content-Length", "0".into())], b"");
            }
            http(
                "200 OK",
                &[("Content-Length", "15".into())],
                b"<html>oops</html",
            )
        });
        let dest = std::env::temp_dir().join(format!("cc-repodl-html-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        let job = Job {
            repo: "u/m",
            files: &["m.gguf"],
            dest: &dest,
            total_hint: 15,
            with_config: false,
            pick: None,
        };
        let (ok, err) = run_job(&py, &job, &base);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = h.join();
        assert!(!ok && err.contains("not a GGUF"), "{err}");
        assert!(!dest.join("m.gguf").exists() && !dest.join("m.gguf.part").exists());
        let _ = std::fs::remove_dir_all(&dest);
    }

    /// Never write through a link someone left where the file goes.
    #[cfg(unix)]
    #[test]
    fn a_link_in_the_way_is_refused() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let base_dir = std::env::temp_dir().join(format!("cc-repodl-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let dest = base_dir.join("d");
        std::fs::create_dir_all(&dest).unwrap();
        let victim = base_dir.join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        std::os::unix::fs::symlink(&victim, dest.join("m.gguf.part")).unwrap();
        let job = Job {
            repo: "u/m",
            files: &["m.gguf"],
            dest: &dest,
            total_hint: 10,
            with_config: false,
            pick: None,
        };
        let (ok, err) = run_job(&py, &job, "http://127.0.0.1:9");
        assert!(!ok && err.contains("link"), "{err}");
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn output_that_is_not_text_does_not_stop_the_reader() {
        let data: &[u8] = b"F \xff\xfe.gguf\nP 1 2\n\xc3(\nOK\n";
        let mut got = Vec::new();
        read_lines(data, |l| got.extend(parse_line(l)));
        assert_eq!(got.last(), Some(&Line::Done));
        assert!(got.contains(&Line::Progress { done: 1, total: 2 }));
        // a line without an end is cut, not stored whole
        let endless = vec![b'x'; 1 << 20];
        let mut lines = 0;
        read_lines(endless.as_slice(), |l| {
            assert!(l.len() <= 1 << 16);
            lines += 1;
        });
        assert!(lines >= 1);
    }

    #[cfg(unix)]
    #[test]
    fn stopping_also_stops_what_the_downloader_started() {
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let base_dir = std::env::temp_dir().join(format!("cc-repodl-kill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();
        let pidfile = base_dir.join("pid");
        // the same kind of child as the real script: its own process group, with a grandchild
        let mut c = py.command();
        c.args([
            "-I",
            "-c",
            "import subprocess, sys, time\n\
             p = subprocess.Popen(['sleep', '60'])\n\
             open(sys.argv[1], 'w').write(str(p.pid))\n\
             time.sleep(60)",
        ])
        .arg(&pidfile);
        {
            use std::os::unix::process::CommandExt;
            c.process_group(0);
        }
        let mut child = c.spawn().unwrap();
        for _ in 0..100 {
            if pidfile.is_file() && std::fs::read_to_string(&pidfile).is_ok_and(|t| !t.is_empty()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let grand: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        kill_tree(&mut child);
        let _ = child.wait();
        let mut gone = false;
        for _ in 0..100 {
            // signal 0 only asks whether the process still exists
            let alive = std::process::Command::new("kill")
                .args(["-0", &grand.to_string()])
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if !alive {
                gone = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = std::fs::remove_dir_all(&base_dir);
        assert!(gone, "the grandchild is still running");
    }

    #[cfg(not(windows))]
    #[test]
    fn downloads_resumes_and_checks_files() {
        use std::sync::Arc;
        let Some(py) = crate::locate::find_python() else {
            eprintln!("python >= 3.10 not available: skipping");
            return;
        };
        let weights: Vec<u8> = {
            let mut v = b"GGUF".to_vec();
            v.extend((0..200_000u32).map(|i| (i % 251) as u8));
            v
        };
        let config = br#"{"architectures":["X"]}"#.to_vec();
        let files: Arc<Vec<(String, Vec<u8>)>> = Arc::new(vec![
            ("sub/model.gguf".into(), weights.clone()),
            ("config.json".into(), config.clone()),
            ("tokenizer.json".into(), b"{}".to_vec()),
            ("big.bin".into(), vec![0u8; 10]),
        ]);
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let base = format!(
            "http://127.0.0.1:{}",
            server.server_addr().to_ip().unwrap().port()
        );
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (srv, fl, st) = (server.clone(), files.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            while !st.load(std::sync::atomic::Ordering::SeqCst) {
                let Ok(Some(req)) = srv.recv_timeout(std::time::Duration::from_millis(100)) else {
                    continue;
                };
                let url = req.url().to_string();
                if url.starts_with("/api/models/u/m/tree/main") {
                    let list: Vec<_> = fl
                        .iter()
                        .map(|(n, b)| serde_json::json!({"type":"file","path":n,"size":b.len()}))
                        .collect();
                    let _ = req.respond(tiny_http::Response::from_string(
                        serde_json::to_string(&list).unwrap(),
                    ));
                    continue;
                }
                let Some(name) = url.strip_prefix("/u/m/resolve/main/") else {
                    let _ = req.respond(tiny_http::Response::empty(404));
                    continue;
                };
                let Some((_, body)) = fl.iter().find(|(n, _)| n == name) else {
                    let _ = req.respond(tiny_http::Response::empty(404));
                    continue;
                };
                let range = req
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("Range"))
                    .and_then(|h| h.value.as_str().strip_prefix("bytes=").map(str::to_string))
                    .and_then(|v| v.trim_end_matches('-').parse::<usize>().ok());
                match range {
                    Some(from) => {
                        let _ = req.respond(
                            tiny_http::Response::from_data(body[from..].to_vec())
                                .with_status_code(206),
                        );
                    }
                    None => {
                        let _ = req.respond(tiny_http::Response::from_data(body.clone()));
                    }
                }
            }
        });
        let dest = std::env::temp_dir().join(format!("cc-repodl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        // a half-finished file from an earlier try: the download must continue it
        std::fs::create_dir_all(dest.join("sub")).unwrap();
        std::fs::write(dest.join("sub/model.gguf.part"), &weights[..70_000]).unwrap();
        let job = Job {
            repo: "u/m",
            files: &["sub/model.gguf"],
            dest: &dest,
            total_hint: weights.len() as u64,
            with_config: true,
            pick: None,
        };
        let run = |job: &Job| {
            let mut child = spawn_from(&py, job, &base).unwrap();
            let mut seen = Vec::new();
            for l in BufReader::new(child.stdout.take().unwrap()).lines() {
                seen.extend(parse_line(&l.unwrap()));
            }
            let mut err = String::new();
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err)
                .unwrap();
            (child.wait().unwrap().success(), seen, err)
        };
        let (ok, seen, err) = run(&job);
        assert!(ok, "{err}");
        assert_eq!(seen.last(), Some(&Line::Done));
        assert_eq!(std::fs::read(dest.join("sub/model.gguf")).unwrap(), weights);
        // configuration and tokenizer came along, other files did not, no .part is left
        assert_eq!(std::fs::read(dest.join("config.json")).unwrap(), config);
        assert!(dest.join("tokenizer.json").is_file());
        assert!(!dest.join("big.bin").exists());
        assert!(!dest.join("sub/model.gguf.part").exists());
        // progress never goes backwards and ends at the total
        let mut last = 0;
        for l in &seen {
            if let Line::Progress { done, total } = l {
                assert!(*done >= last && done <= total, "{done} {total}");
                last = *done;
            }
        }
        assert!(last > 0);
        // running again finds everything there and changes nothing
        let (ok2, seen2, err2) = run(&job);
        assert!(ok2, "{err2}");
        assert_eq!(seen2.last(), Some(&Line::Done));
        // a file that is not in the repository is reported, not made up
        let missing = Job {
            files: &["nope.gguf"],
            ..job
        };
        let (ok3, _, err3) = run(&missing);
        assert!(!ok3 && err3.contains("404"), "{err3}");
        assert!(!dest.join("nope.gguf").exists());
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = handle.join();
        let _ = std::fs::remove_dir_all(&dest);
    }

    /// No file is named: the best quantisation that fits the budget is taken from the listing.
    #[cfg(not(windows))]
    #[test]
    fn the_best_quantisation_that_fits_is_picked() {
        use std::sync::Arc;
        let Some(py) = crate::locate::find_python() else {
            return;
        };
        let gguf = |n: usize| {
            let mut v = b"GGUF".to_vec();
            v.resize(n, 7);
            v
        };
        let files: Arc<Vec<(String, Vec<u8>)>> = Arc::new(vec![
            ("M-Q8_0.gguf".into(), gguf(3000)),
            ("M-Q6_K.gguf".into(), gguf(2000)),
            ("M-Q4_K_M.gguf".into(), gguf(1000)),
            ("M-UD-Q4_K_XL.gguf".into(), gguf(900)),
            ("mmproj-F16.gguf".into(), gguf(300)),
            ("M-Q8_0-00001-of-00002.gguf".into(), gguf(100)),
            ("M-MTP-Q8_0.gguf".into(), gguf(400)),
            ("M-Q4_K_M-draft.gguf".into(), gguf(5000)),
        ]);
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let base = format!(
            "http://127.0.0.1:{}",
            server.server_addr().to_ip().unwrap().port()
        );
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (srv, fl, st) = (server.clone(), files.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            while !st.load(std::sync::atomic::Ordering::SeqCst) {
                let Ok(Some(req)) = srv.recv_timeout(std::time::Duration::from_millis(100)) else {
                    continue;
                };
                let url = req.url().to_string();
                if url.starts_with("/api/models/u/m/tree/main") {
                    let list: Vec<_> = fl
                        .iter()
                        .map(|(n, b)| serde_json::json!({"type":"file","path":n,"size":b.len()}))
                        .collect();
                    let _ = req.respond(tiny_http::Response::from_string(
                        serde_json::to_string(&list).unwrap(),
                    ));
                } else if let Some((_, b)) = url
                    .strip_prefix("/u/m/resolve/main/")
                    .and_then(|n| fl.iter().find(|(f, _)| f == n))
                {
                    let _ = req.respond(tiny_http::Response::from_data(b.clone()));
                } else {
                    let _ = req.respond(tiny_http::Response::empty(404));
                }
            }
        });
        let prefs: &[&str] = &["Q8_0", "Q6_K", "Q4_K_M"];
        let run_c = |max: u64, card: u64, tag: &str| {
            let dest = std::env::temp_dir().join(format!("cc-pick-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dest);
            let job = Job {
                repo: "u/m",
                files: &[],
                dest: &dest,
                total_hint: max,
                with_config: false,
                pick: Some((prefs, max, card)),
            };
            let mut child = spawn_from(&py, &job, &base).unwrap();
            let mut out = String::new();
            child
                .stdout
                .take()
                .unwrap()
                .read_to_string(&mut out)
                .unwrap();
            let mut err = String::new();
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err)
                .unwrap();
            let ok = child.wait().unwrap().success();
            let mut got: Vec<String> = std::fs::read_dir(&dest)
                .map(|d| {
                    d.flatten()
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect()
                })
                .unwrap_or_default();
            got.sort();
            let _ = std::fs::remove_dir_all(&dest);
            (ok, got, err)
        };
        let run = |max: u64, tag: &str| run_c(max, 0, tag);
        // the card holds only the 2000-byte file: it wins over the bigger one the memory would take
        let (ok_c, got_c, err_c) = run_c(5000, 2500, "card");
        assert!(ok_c && got_c == ["M-Q6_K.gguf"], "{got_c:?} {err_c}");
        // nothing fits the card: the memory budget decides as before
        let (ok_c, got_c, err_c) = run_c(5000, 500, "card2");
        assert!(ok_c && got_c == ["M-Q8_0.gguf"], "{got_c:?} {err_c}");
        let (ok, got, err) = run(5000, "a");
        assert!(ok && got == ["M-Q8_0.gguf"], "{got:?} {err}");
        let (ok, got, err) = run(2500, "b");
        assert!(ok && got == ["M-Q6_K.gguf"], "{got:?} {err}");
        let (ok, got, err) = run(1500, "c");
        assert!(ok && got == ["M-Q4_K_M.gguf"], "{got:?} {err}");
        let (ok, got, err) = run(500, "d");
        assert!(
            !ok && got.is_empty() && err.contains("fits the memory budget"),
            "{got:?} {err}"
        );
        // a name list and a pick together, or neither, is refused
        let both = Job {
            repo: "u/m",
            files: &["x.gguf"],
            dest: &std::env::temp_dir().join("never-made-2"),
            total_hint: 1,
            with_config: false,
            pick: Some((prefs, 1, 0)),
        };
        assert!(spawn_from(&py, &both, &base).is_err());
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = handle.join();
    }
}
