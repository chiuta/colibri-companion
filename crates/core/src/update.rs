//! Knowing when colibri (and this app) have something new, so a new model family or a speed-up
//! upstream is not missed. The check is a few small requests to the GitHub API, made through
//! Python (which colibri needs anyway), only when the person asks for it. It only reads: nothing is downloaded or installed by it.

use crate::locate::PythonCmd;
use crate::proc::{hide_window, run_capture};
use serde::Deserialize;
use std::cmp::Ordering;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const COLIBRI_COMMIT_API: &str = "https://api.github.com/repos/JustVugg/colibri/commits/main";
pub const COMPANION_RELEASES_API: &str =
    "https://api.github.com/repos/chiuta/colibri-companion/releases?per_page=100";
/// Asked only when the repository has no published release of the app.
pub const COMPANION_TAGS_API: &str =
    "https://api.github.com/repos/chiuta/colibri-companion/tags?per_page=30";
pub const COMPANION_RELEASES_PAGE: &str = "https://github.com/chiuta/colibri-companion/releases";
const MARKER: &str = ".colibri-companion-fetched";

const GET_SCRIPT: &str = r#"
import sys, urllib.request
url = sys.argv[1]
class Https(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, r, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise RuntimeError("redirected away from https")
        return urllib.request.HTTPRedirectHandler.redirect_request(self, r, fp, code, msg, headers, newurl)
if not url.startswith("https://"):
    sys.exit("only https addresses are read")
req = urllib.request.Request(url, headers={"User-Agent": "colibri-companion", "Accept": "application/vnd.github+json"})
with urllib.request.build_opener(Https).open(req, timeout=15) as r:
    # a few megabytes at most: a release list or one commit
    sys.stdout.write(r.read(4_000_000).decode("utf-8", "replace"))
"#;

/// One GET, through Python. Returns the body.
pub fn http_get(python: &PythonCmd, url: &str) -> Result<String, String> {
    let mut c = python.command();
    c.args(["-I", "-c", GET_SCRIPT, url]);
    hide_window(&mut c);
    let out = run_capture(c, Duration::from_secs(25)).map_err(|e| e.to_string());
    crate::net::record_egress(
        url,
        "GET",
        "update check",
        out.as_ref().is_ok_and(|o| o.status.success()),
    );
    let out = out?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        Err(err
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("request failed")
            .to_string())
    }
}

// ------------------------------------------------------------------ colibri

#[derive(Clone, Debug, PartialEq)]
pub struct Upstream {
    pub sha: String,
    /// `YYYY-MM-DDTHH:MM:SSZ`
    pub date: String,
    /// First line of the commit message.
    pub title: String,
}

pub fn parse_commit(json: &str) -> Result<Upstream, String> {
    #[derive(Deserialize)]
    struct Person {
        date: Option<String>,
    }
    #[derive(Deserialize)]
    struct Inner {
        message: Option<String>,
        committer: Option<Person>,
    }
    #[derive(Deserialize)]
    struct Outer {
        sha: String,
        commit: Inner,
    }
    let o: Outer = from_github(json)?;
    Ok(Upstream {
        sha: o.sha,
        date: o.commit.committer.and_then(|c| c.date).unwrap_or_default(),
        title: o
            .commit
            .message
            .unwrap_or_default()
            .lines()
            .next()
            .unwrap_or("")
            .to_string(),
    })
}

/// The commit a git checkout is at, read from `.git` without running git.
pub fn git_head(root: &Path) -> Option<String> {
    let head = fs::read_to_string(root.join(".git").join("HEAD")).ok()?;
    let head = head.trim();
    match head.strip_prefix("ref: ") {
        None => Some(head.to_string()),
        Some(r) => {
            if let Ok(s) = fs::read_to_string(root.join(".git").join(r)) {
                return Some(s.trim().to_string());
            }
            let packed = fs::read_to_string(root.join(".git").join("packed-refs")).ok()?;
            packed
                .lines()
                .find_map(|l| l.strip_suffix(r).map(|s| s.trim().to_string()))
        }
    }
}

/// Clears the folder an update is unpacked into, but only when it is a leftover of this app (it
/// carries the marker written after a fetch). A folder with that name that someone else made, a
/// neighbour of the colibri folder named `…-update`, is never deleted.
pub fn prepare_update_dir(fresh: &Path) -> Result<(), String> {
    if !fresh.exists() {
        return Ok(());
    }
    if fresh.join(MARKER).is_file() {
        return remove_dir_retrying(fresh);
    }
    Err(format!(
        "{} already exists and was not made by this app; move or delete it, then try again",
        fresh.display()
    ))
}

/// Removing a folder can fail for a moment on Windows while an antivirus scan or the search
/// indexer still holds a file from the previous run, so try a few times before giving up.
fn remove_dir_retrying(dir: &Path) -> Result<(), String> {
    let mut last = String::new();
    for attempt in 0..6u64 {
        match fs::remove_dir_all(dir) {
            Ok(()) => return Ok(()),
            Err(e) if !dir.exists() && e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => last = format!("{}: {e}", dir.display()),
        }
        std::thread::sleep(std::time::Duration::from_millis(150 * (attempt + 1)));
    }
    Err(last)
}

/// Remember when a ZIP copy was fetched (a ZIP has no git history to ask).
pub fn write_fetched_marker(root: &Path) {
    let _ = fs::write(root.join(MARKER), iso_now());
}

fn fetched_marker(root: &Path) -> Option<String> {
    let t = fs::read_to_string(root.join(MARKER)).ok()?;
    let t = t.trim();
    (t.len() == 20).then(|| t.to_string())
}

/// Is `upstream` newer than the copy of colibri in `root`? `None` when that cannot be known.
pub fn colibri_is_outdated(root: &Path, upstream: &Upstream) -> Option<bool> {
    if let Some(sha) = git_head(root) {
        return Some(sha != upstream.sha);
    }
    let fetched = fetched_marker(root)?;
    (!upstream.date.is_empty()).then(|| upstream.date.as_str() > fetched.as_str())
}

pub fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    iso_from_secs(secs)
}

/// UTC civil time from Unix seconds (Howard Hinnant's algorithm), without a date library.
pub fn iso_from_secs(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

// ------------------------------------------------------------------ this app

#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub tag: String,
    pub url: String,
    pub prerelease: bool,
}

/// One part of a pre-release name. A number sorts below text (semantic versioning).
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ident {
    Num(u64),
    Text(String),
}

#[derive(Debug, PartialEq, Eq)]
struct Version {
    core: (u64, u64, u64),
    /// Empty for a final release.
    pre: Vec<Ident>,
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.core.cmp(&other.core).then_with(|| {
            match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater, // a final release is above its pre-releases
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            }
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `v1.2.3-alpha.4` or `1.2.3`. `None` for anything else: `1.2`, `v1.2.3-`, and the tags of the
/// engine's own releases (`engine-v…`), which are not versions of this app.
fn parse_version(s: &str) -> Option<Version> {
    let s = s.trim();
    let s = s.strip_prefix('v').unwrap_or(s);
    let s = s.split('+').next().unwrap_or(s); // build metadata does not count
    let (core, pre) = match s.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (s, None),
    };
    let mut it = core.split('.').map(|n| n.parse::<u64>());
    let core = (it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?);
    if it.next().is_some() {
        return None;
    }
    let pre = match pre {
        None => Vec::new(),
        Some(p) => {
            if p.split('.').any(str::is_empty) {
                return None;
            }
            legacy_pre(p).unwrap_or_else(|| {
                p.split('.')
                    .map(|x| {
                        x.parse()
                            .map_or_else(|_| Ident::Text(x.to_string()), Ident::Num)
                    })
                    .collect()
            })
        }
    };
    Some(Version { core, pre })
}

/// The first tags had no dot (`alpha3`, `alpha13`). Read them as `alpha.0.N`: older than every
/// `alpha.1`, `alpha.2`… and still in order among themselves.
fn legacy_pre(pre: &str) -> Option<Vec<Ident>> {
    if pre.contains('.') {
        return None;
    }
    let (name, number) = pre.split_at(pre.find(|c: char| c.is_ascii_digit())?);
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    Some(vec![
        Ident::Text(name.to_string()),
        Ident::Num(0),
        Ident::Num(number.parse().ok()?),
    ])
}

/// Is `latest` a newer version than `current`? Numbers compare as numbers (`alpha.10` is newer
/// than `alpha.9`), and a final `0.1.0` is newer than every `0.1.0-alpha.N`. An old tag without a
/// dot (`alpha3`) counts as older than `alpha.1`; anything unreadable is never newer.
pub fn is_newer(latest: &str, current: &str) -> bool {
    match (parse_version(latest), parse_version(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

fn from_github<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|e| format!("unexpected answer from GitHub: {e}"))
}

/// The newest published (not draft) release of the app in the list the API returns, pre-releases
/// included; `None` when the list has none. Tags that are not versions are skipped.
pub fn parse_latest_release(json: &str) -> Result<Option<Release>, String> {
    #[derive(Deserialize)]
    struct R {
        tag_name: String,
        html_url: String,
        #[serde(default)]
        draft: bool,
        #[serde(default)]
        prerelease: bool,
    }
    let list: Vec<R> = from_github(json)?;
    Ok(list
        .into_iter()
        .filter(|r| !r.draft)
        .filter_map(|r| parse_version(&r.tag_name).map(|v| (v, r)))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, r)| Release {
            tag: r.tag_name,
            url: r.html_url,
            prerelease: r.prerelease,
        }))
}

/// The newest version tag in the list the API returns (for a repository with no release).
pub fn parse_latest_tag(json: &str) -> Result<Option<Release>, String> {
    #[derive(Deserialize)]
    struct T {
        name: String,
    }
    let list: Vec<T> = from_github(json)?;
    Ok(list
        .into_iter()
        .filter_map(|t| parse_version(&t.name).map(|v| (v, t.name)))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(v, tag)| Release {
            tag,
            url: COMPANION_RELEASES_PAGE.to_string(),
            prerelease: !v.pre.is_empty(),
        }))
}

/// The release of this app that is newer than `current`, if there is one: from the published
/// releases, or from the tags when there is no release at all. `get` reads one address.
pub fn newer_companion(
    get: impl Fn(&str) -> Result<String, String>,
    current: &str,
) -> Result<Option<Release>, String> {
    let latest = match parse_latest_release(&get(COMPANION_RELEASES_API)?)? {
        Some(r) => Some(r),
        None => parse_latest_tag(&get(COMPANION_TAGS_API)?)?,
    };
    Ok(latest.filter(|r| is_newer(&r.tag, current)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_commit_api() {
        let u = parse_commit(
            r#"{"sha":"abc123","commit":{"message":"Add a model\n\nlong text","committer":{"date":"2026-11-14T09:30:00Z"}}}"#,
        )
        .unwrap();
        assert_eq!(u.sha, "abc123");
        assert_eq!(u.title, "Add a model");
        assert_eq!(u.date, "2026-11-14T09:30:00Z");
        assert!(parse_commit("{}").is_err());
        assert!(parse_commit("<html>").is_err());
    }

    #[test]
    fn decides_whether_colibri_is_outdated() {
        let base = std::env::temp_dir().join(format!("cc-upd-compare-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let up = Upstream {
            sha: "new".into(),
            date: "2026-11-14T09:30:00Z".into(),
            title: String::new(),
        };
        // a git checkout compares commits
        fs::create_dir_all(base.join("g/.git/refs/heads")).unwrap();
        fs::write(base.join("g/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(base.join("g/.git/refs/heads/main"), "old\n").unwrap();
        assert_eq!(colibri_is_outdated(&base.join("g"), &up), Some(true));
        fs::write(base.join("g/.git/refs/heads/main"), "new\n").unwrap();
        assert_eq!(colibri_is_outdated(&base.join("g"), &up), Some(false));
        // a ZIP copy compares the fetch time with the upstream commit time
        fs::create_dir_all(base.join("z")).unwrap();
        assert_eq!(colibri_is_outdated(&base.join("z"), &up), None);
        fs::write(base.join("z").join(MARKER), "2026-11-10T00:00:00Z").unwrap();
        assert_eq!(colibri_is_outdated(&base.join("z"), &up), Some(true));
        fs::write(base.join("z").join(MARKER), "2026-11-15T00:00:00Z").unwrap();
        assert_eq!(colibri_is_outdated(&base.join("z"), &up), Some(false));
        // packed refs
        fs::create_dir_all(base.join("p/.git")).unwrap();
        fs::write(base.join("p/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            base.join("p/.git/packed-refs"),
            "# pack\nfeed refs/heads/main\n",
        )
        .unwrap();
        assert_eq!(git_head(&base.join("p")).as_deref(), Some("feed"));
    }

    #[test]
    fn dates_are_written_in_utc() {
        assert_eq!(iso_from_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_from_secs(1_794_787_200), "2026-11-16T00:00:00Z");
        assert_eq!(iso_now().len(), 20);
    }

    #[test]
    fn compares_versions() {
        assert!(is_newer("v0.1.0-alpha.2", "0.1.0-alpha.1"));
        assert!(is_newer("v0.1.0", "0.1.0-alpha.9"));
        assert!(is_newer("v0.2.0-alpha.1", "0.1.0"));
        assert!(!is_newer("v0.1.0-alpha.1", "0.1.0-alpha.1"));
        assert!(!is_newer("v0.1.0-alpha.1", "0.1.0"));
        assert!(!is_newer("nonsense", "0.1.0"));
        assert!(is_newer("v0.1.0-alpha.10", "0.1.0-alpha.9"));
        assert!(!is_newer("v0.1.0-alpha.9", "0.1.0-alpha.10"));
        assert!(is_newer("v0.1.0-alpha.12", "0.1.0-alpha.11"));
        assert!(is_newer("v0.1.0-alpha.1", "0.1.0-alpha3"));
        assert!(!is_newer("v0.1.0-alpha3", "0.1.0-alpha.1"));
        assert!(is_newer("v0.1.0-alpha13", "0.1.0-alpha3"));
        assert!(is_newer("v0.1.0-beta.1", "0.1.0-alpha.5"));
        assert!(is_newer("v0.1.0-rc.1", "0.1.0-beta.2"));
        assert!(is_newer("v0.1.0-rc2", "0.1.0-rc1"));
        assert!(!is_newer("engine-v0.2.0", "0.1.0"));
        for junk in [
            "",
            "v",
            "v1",
            "1.2",
            "v1.2.x",
            "v99999999999999999999.0.0",
            "\u{1F4A9}",
            "v0.1.0-",
        ] {
            assert!(!is_newer(junk, "0.1.0-alpha.1"), "{junk:?}");
        }
    }

    #[test]
    fn picks_the_newest_published_release() {
        let json = r#"[{"tag_name":"v0.2.0","html_url":"u2","draft":true,"prerelease":true},
                       {"tag_name":"v0.1.0-alpha.1","html_url":"u1","draft":false,"prerelease":true}]"#;
        let r = parse_latest_release(json).unwrap().unwrap();
        assert_eq!((r.tag.as_str(), r.prerelease), ("v0.1.0-alpha.1", true));
        assert!(parse_latest_release("[]").unwrap().is_none());
    }

    #[test]
    fn skips_engine_tags_and_takes_the_highest_version_whatever_the_order() {
        // shaped like the real list: ordered by creation time, engine releases in between
        let json = r#"[{"tag_name":"engine-v9.0.0","html_url":"e"},
                       {"tag_name":"v0.1.0-alpha13","html_url":"old"},
                       {"tag_name":"v0.1.0-alpha.14","html_url":"u14"},
                       {"tag_name":"v0.1.0-alpha.9","html_url":"u9"},
                       {"tag_name":"nightly","html_url":"n"}]"#;
        let r = parse_latest_release(json).unwrap().unwrap();
        assert_eq!((r.tag.as_str(), r.url.as_str()), ("v0.1.0-alpha.14", "u14"));
        assert!(
            parse_latest_release(r#"[{"tag_name":"engine-v1.0.0","html_url":"e"}]"#)
                .unwrap()
                .is_none()
        );
        // an error object (rate limit) or a web page is an error, not an empty list
        assert!(parse_latest_release(r#"{"message":"API rate limit exceeded"}"#).is_err());
        assert!(parse_latest_release("<html>").is_err());
    }

    #[test]
    fn reads_the_tags_answer() {
        let json = r#"[{"name":"engine-v9.0.0","commit":{}},{"name":"v0.1.0-alpha.2"},
                       {"name":"v0.1.0-alpha.11"},{"name":"v0.1.0-alpha3"}]"#;
        let r = parse_latest_tag(json).unwrap().unwrap();
        assert_eq!(r.tag, "v0.1.0-alpha.11");
        assert_eq!(r.url, COMPANION_RELEASES_PAGE);
        assert!(r.prerelease);
        assert!(parse_latest_tag("[]").unwrap().is_none());
        assert!(parse_latest_tag("{}").is_err());
    }

    #[test]
    fn asks_the_tags_only_when_there_is_no_release() {
        let tags = |url: &str| -> Result<String, String> {
            Ok(if url == COMPANION_RELEASES_API {
                "[]".into()
            } else {
                assert_eq!(url, COMPANION_TAGS_API);
                r#"[{"name":"v0.1.0-alpha.30"}]"#.into()
            })
        };
        let r = newer_companion(tags, "0.1.0-alpha.29").unwrap().unwrap();
        assert_eq!(r.tag, "v0.1.0-alpha.30");
        assert!(newer_companion(tags, "0.1.0-alpha.30").unwrap().is_none());

        let releases = |url: &str| -> Result<String, String> {
            assert_eq!(url, COMPANION_RELEASES_API);
            Ok(r#"[{"tag_name":"v0.1.0-alpha.27","html_url":"u27"}]"#.into())
        };
        assert!(
            newer_companion(releases, "0.1.0-alpha.29")
                .unwrap()
                .is_none()
        );
        assert!(
            newer_companion(releases, "0.1.0-alpha.26")
                .unwrap()
                .is_some()
        );
        // offline: an error, never "up to date"
        assert!(newer_companion(|_| Err("no route to host".into()), "0.1.0").is_err());
    }

    #[test]
    fn a_foreign_update_folder_is_never_deleted() {
        let base = std::env::temp_dir().join(format!("cc-upd-foreign-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let theirs = base.join("colibri-update");
        fs::create_dir_all(&theirs).unwrap();
        fs::write(theirs.join("notes.txt"), b"mine").unwrap();
        assert!(prepare_update_dir(&theirs).is_err());
        assert!(theirs.join("notes.txt").is_file());
        // a leftover of this app (it has the marker) is cleared; a missing folder is fine
        write_fetched_marker(&theirs);
        assert!(theirs.join(MARKER).is_file(), "the marker was not written");
        prepare_update_dir(&theirs).unwrap();
        assert!(!theirs.exists());
        prepare_update_dir(&theirs).unwrap();
        let _ = fs::remove_dir_all(&base);
    }
}
