//! Asking the person for a folder with the operating system's own dialog, without a graphics
//! toolkit of our own: PowerShell's folder dialog on Windows, `osascript` on macOS, `zenity` or
//! `kdialog` on Linux. Whatever the dialog prints is checked before it is used: one absolute path
//! that is a folder, nothing else.

use crate::proc::{hide_window, run_capture};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

/// What came of asking.
#[derive(Clone, Debug, PartialEq)]
pub enum Picked {
    Folder(PathBuf),
    /// The person closed the dialog.
    Cancelled,
    /// No dialog could be shown; the text says why (a program that is missing, usually).
    Unavailable(String),
}

/// How long the dialog may stay open before it is closed for good.
const OPEN_FOR: Duration = Duration::from_secs(30 * 60);

/// The one absolute folder a dialog printed, or None. Line ends and a trailing separator (the Mac
/// prints `/Users/me/Models/`) are dropped; a root such as `/` or `C:\` is kept as it is.
pub fn parse_pick(out: &str) -> Option<PathBuf> {
    let line = out.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut text = line.to_string();
    while text.len() > 1
        && (text.ends_with('/') || text.ends_with('\\'))
        && !text.ends_with(":\\")
        && text != "/"
    {
        text.pop();
    }
    let p = PathBuf::from(&text);
    (p.is_absolute() && !text.chars().any(char::is_control)).then_some(p)
}

/// Runs one dialog program and reads its answer. A program that cannot be started is
/// `Unavailable`; one that ends without printing a folder is `Cancelled`.
pub fn run_picker(mut cmd: Command) -> Picked {
    hide_window(&mut cmd);
    match run_capture(cmd, OPEN_FOR) {
        Ok(o) => match parse_pick(&String::from_utf8_lossy(&o.stdout)) {
            Some(p) if p.is_dir() => Picked::Folder(p),
            _ => Picked::Cancelled,
        },
        Err(e) => Picked::Unavailable(e.to_string()),
    }
}

/// Shows the dialog with `title` and waits for the answer. Blocks: call it from a thread.
pub fn pick_folder(title: &str) -> Picked {
    #[cfg(windows)]
    {
        let mut c = Command::new(crate::proc::system_exe(
            "System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ));
        // the title travels in the environment, never inside the script text
        c.env("CC_TITLE", title).args([
            "-NoProfile",
            "-STA",
            "-NonInteractive",
            "-Command",
            WINDOWS_SCRIPT,
        ]);
        run_picker(c)
    }
    #[cfg(target_os = "macos")]
    {
        let mut c = Command::new("osascript");
        c.args([
            "-e",
            "on run argv",
            "-e",
            "POSIX path of (choose folder with prompt (item 1 of argv))",
            "-e",
            "end run",
            // the title is the first argument of the script; it never starts with a dash
            title,
        ]);
        run_picker(c)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let mut zenity = Command::new("zenity");
        zenity.args(["--file-selection", "--directory", "--title", title]);
        match run_picker(zenity) {
            Picked::Unavailable(_) => {
                let mut kd = Command::new("kdialog");
                let home = crate::paths::home_dir().unwrap_or_else(|| PathBuf::from("/"));
                kd.arg("--getexistingdirectory")
                    .arg(home)
                    .args(["--title", title]);
                match run_picker(kd) {
                    Picked::Unavailable(_) => {
                        Picked::Unavailable("neither zenity nor kdialog is installed".to_string())
                    }
                    other => other,
                }
            }
            other => other,
        }
    }
}

#[cfg(windows)]
const WINDOWS_SCRIPT: &str = r#"
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description = $env:CC_TITLE
$d.ShowNewFolderButton = $true
$owner = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_printed_folder_is_cleaned_and_checked() {
        #[cfg(unix)]
        {
            assert_eq!(
                parse_pick("/home/me/Models/\n"),
                Some(PathBuf::from("/home/me/Models"))
            );
            assert_eq!(
                parse_pick("\n\n /mnt/archive \r\n"),
                Some(PathBuf::from("/mnt/archive"))
            );
            assert_eq!(parse_pick("/"), Some(PathBuf::from("/")));
            assert_eq!(parse_pick("relative/dir"), None);
        }
        #[cfg(windows)]
        {
            assert_eq!(
                parse_pick("D:\\colibri-models\r\n"),
                Some(PathBuf::from("D:\\colibri-models"))
            );
            assert_eq!(parse_pick("D:\\"), Some(PathBuf::from("D:\\")));
        }
        assert_eq!(parse_pick(""), None);
        assert_eq!(parse_pick("   \n"), None);
        assert_eq!(parse_pick("User canceled."), None);
    }

    #[cfg(unix)]
    fn script(dir: &std::path::Path, name: &str, body: &str) -> Command {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(name);
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        Command::new(p)
    }

    #[cfg(unix)]
    #[test]
    fn a_dialog_that_answers_cancels_or_is_missing() {
        let d = std::env::temp_dir().join(format!("cc-pick-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let models = d.join("models");
        std::fs::create_dir_all(&models).unwrap();
        let ok = script(&d, "ok", &format!("echo '{}/'", models.display()));
        assert_eq!(run_picker(ok), Picked::Folder(models.clone()));
        // closed with the cancel button: exit 1, nothing printed
        assert_eq!(
            run_picker(script(&d, "cancel", "exit 1")),
            Picked::Cancelled
        );
        // a path that is not a folder (or is made up) is never returned
        assert_eq!(
            run_picker(script(&d, "ghost", "echo /no/such/folder")),
            Picked::Cancelled
        );
        let file = d.join("a-file");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(
            run_picker(script(&d, "file", &format!("echo '{}'", file.display()))),
            Picked::Cancelled
        );
        // no such program
        assert!(matches!(
            run_picker(Command::new(d.join("not-installed"))),
            Picked::Unavailable(_)
        ));
        let _ = std::fs::remove_dir_all(&d);
    }
}
