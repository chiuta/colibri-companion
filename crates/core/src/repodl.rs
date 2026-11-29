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
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};

const HOST: &str = "https://huggingface.co";

/// Run as `python -I -c SCRIPT JSON`. Prints `F <file>` when a file starts, `P <done> <total>`
/// while bytes arrive (all files together) and `OK` at the end; failures go to stderr.
const SCRIPT: &str = r#"
import json, os, shutil, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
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

def say(*a):
    print(*a, flush=True)

def safe(name):
    return bool(name) and not name.startswith("/") and "\\" not in name and ".." not in name.split("/") \
        and not any(ord(c) < 32 for c in name)

sizes = {}
try:
    req = urllib.request.Request("%s/api/models/%s/tree/main?recursive=true" % (base, repo), headers=UA)
    with opener.open(req, timeout=30) as r:
        for e in json.loads(r.read(8_000_000)):
            if e.get("type") == "file":
                sizes[e["path"]] = int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
except Exception:
    pass  # sizes then come from the server while downloading

wanted = [f for f in cfg["files"] if safe(f)]
if extras:
    # what a safetensors model needs beside its weights: configuration and tokenizer, never big files
    for path, size in sorted(sizes.items()):
        low = path.lower()
        if path in wanted or "/" in path or size > 20_000_000 or not safe(path):
            continue
        if low.endswith((".json", ".jinja", ".tiktoken", ".model")) or low.startswith(("vocab", "merges")):
            wanted.append(path)
if not wanted:
    sys.exit("nothing to download")

total = sum(sizes.get(f, 0) for f in wanted)
if total == 0:
    total = hint
if total > limit:
    sys.exit("the download is larger than expected")

os.makedirs(dest, exist_ok=True)
have_now = 0
for f in wanted:
    t = os.path.join(dest, *f.split("/"))
    for p in (t, t + ".part"):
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
        say("P", min(done_before + done, max(total, done_before + done)), total)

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
    for attempt in range(4):
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        if want and have > want:
            os.remove(part)
            have = 0
        if want and have == want:
            break
        headers = dict(UA)
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and getattr(r, "status", 200) != 206:
                    have = 0  # the server ignored the range: start the file again
                if not want:
                    length = int(r.headers.get("Content-Length") or 0)
                    if length:
                        want_now = have + length
                        if want_now > limit:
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
            last_error = None
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:
                break  # nothing more to read: the size check below decides
            if e.code in (401, 403):
                raise RuntimeError("%s needs a Hugging Face login (HTTP %d)" % (repo, e.code))
            if e.code == 404:
                raise RuntimeError("%s was not found in %s (HTTP 404)" % (name, repo))
            last_error = e
        except RuntimeError:
            raise
        except urllib.error.URLError as e:
            last_error = e
            if "CERTIFICATE" in str(e).upper() and shutil.which("curl") and secure:
                # python.org builds on macOS have no certificates: curl uses the system's
                code = subprocess.run(["curl", "-fL", "--retry", "2", "-C", "-", "--proto", "=https",
                                       "--proto-redir", "=https", "-o", part, "--", url]).returncode
                if code == 0:
                    last_error = None
                    break
                raise RuntimeError("%s (curl also failed: %d)" % (e, code))
        except Exception as e:
            last_error = e
        time.sleep(2 * (attempt + 1))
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

/// A file path inside the repository: relative, no `..`, no backslash or control characters.
pub fn valid_file(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.chars().any(char::is_control)
        && name.split('/').all(|p| !p.is_empty() && p != "..")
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
    if job.files.is_empty() || !job.files.iter().all(|f| valid_file(f)) {
        return Err(bad("a file name is not valid"));
    }
    // only the real host (the tests of this crate use a local server)
    if base != HOST && !(cfg!(test) && base.starts_with("http://127.0.0.1")) {
        return Err(bad("only Hugging Face over https is used"));
    }
    let limit = job.total_hint.saturating_mul(2).saturating_add(1 << 30);
    let cfg = serde_json::json!({
        "base": base,
        "repo": job.repo,
        "files": job.files,
        "dest": job.dest,
        "extras": job.with_config,
        "limit": limit,
        "total": job.total_hint,
    });
    let mut c = python.command();
    c.args(["-I", "-c", SCRIPT, &cfg.to_string()]);
    hide_window(&mut c);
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
        for bad in ["", "/etc/passwd", "../x", "a/../x", "a//b", "a\\b", "a\nb"] {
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
}
