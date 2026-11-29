# Real screenshots without a desktop

The tutorial captures are real windows of the debug/release binary, taken on a virtual X display
(`xvfb-run`, software GL) and driven with XTest clicks (python3-xlib). Needs: Xvfb, ImageMagick
`import`, python3-xlib, a built `target/debug/colibri-companion`.

    xvfb-run -a -s "-screen 0 1280x900x24" tools/screenshots/run.sh fresh c:495:505 c:755:31 s:en/01-models

Steps: `c:X:Y` click, `s:name` save the 1120x780 window to /tmp/cc-shot/name.png, `r:X:Y:N` scroll
(N>0 down), `w:S` wait. Set `CCHOME` for a neutral HOME. Then `python3 docs/tutorial/make.py
--prepare RAWDIR` (RAWDIR/<lang>/<name>.png) and `python3 docs/tutorial/make.py`.
Coordinates are for the 1120x780 window; header button positions shift a little per language.
Not capturable this way: anything that needs a real model, a real download or a real GPU.
