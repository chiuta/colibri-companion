#!/usr/bin/env python3
"""Checks crates/app/i18n/<code>.json against keys.json: placeholders {} , [BRACKETS], line breaks."""
import json, re, sys, pathlib
d = pathlib.Path(__file__).resolve().parent.parent / "crates/app/i18n"
keys = json.load(open(d / "keys.json"))
codes = sys.argv[1:] or "sq bg hr cs el mk pl rom ru rue sr sk crh tr uk eo la hy yi".split()
bad = 0
for c in codes:
    t = json.load(open(d / f"{c}.json"))
    miss = [k for k in keys if not t.get(k, "").strip()]
    extra = [k for k in t if k not in set(keys)]
    prob = []
    for k, v in t.items():
        if k not in keys: continue
        if v.count("{}") != k.count("{}") or v.count("\n") != k.count("\n"):
            prob.append(k)
        elif sorted(re.findall(r"\[[A-Z_]+\]", k)) != sorted(re.findall(r"\[[A-Z_]+\]", v)):
            prob.append(k)
    print(f"{c}: {len(keys)-len(miss)}/{len(keys)} translated, {len(miss)} missing, {len(prob)} structure problems, {len(extra)} unknown keys")
    bad += len(miss) + len(prob) + len(extra)
sys.exit(1 if bad else 0)
