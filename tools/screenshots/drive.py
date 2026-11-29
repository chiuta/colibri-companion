import sys, time, subprocess
from Xlib import display, X
from Xlib.ext import xtest
d = display.Display()
def click(x, y):
    d.screen().root.warp_pointer(x, y); d.sync(); time.sleep(0.2)
    xtest.fake_input(d, X.ButtonPress, 1); d.sync(); xtest.fake_input(d, X.ButtonRelease, 1); d.sync(); time.sleep(1.2)
def shot(name):
    import os; os.makedirs(os.path.dirname(f"/tmp/cc-shot/{name}.png"), exist_ok=True)
    subprocess.run(["import", "-window", "root", "-crop", "1120x780+0+0", "+repage", f"/tmp/cc-shot/{name}.png"], check=True)
def scroll(x, y, n):
    d.screen().root.warp_pointer(x, y); d.sync()
    for _ in range(abs(n)):
        b = 5 if n > 0 else 4
        xtest.fake_input(d, X.ButtonPress, b); d.sync(); xtest.fake_input(d, X.ButtonRelease, b); d.sync(); time.sleep(0.1)
    time.sleep(0.8)
for step in sys.argv[1:]:
    k, *a = step.split(":")
    if k == "c": click(int(a[0]), int(a[1]))
    elif k == "s": shot(a[0])
    elif k == "w": time.sleep(float(a[0]))
    elif k == "r": scroll(int(a[0]), int(a[1]), int(a[2]))
