"""Reads what the practice programs printed (data/runs) and writes data/results.json, the numbers shown in the app."""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent.parent
runs = root / "data" / "runs"
text = lambda name: (runs / name).read_text()
num = r"(-?\d[\d.]*(?:e[-+]?\d+)?)"


def find(name, pattern, group=1):
    m = re.search(pattern, text(name), re.M)
    if not m:
        raise SystemExit(f"{pattern!r} not found in {name}")
    return float(m.group(group))


roof = [[float(v) for v in line.split()[:4]] for line in text("roofline.txt").splitlines() if re.match(r"^\s+\d+\s+\d", line)]
bandwidth = max(r[3] for r in roof[:3])
peak = max(r[2] for r in roof)
cpu_big = find("heat-4096.txt", rf"CPU, all cores\s+{num} ms\s+{num}", 2)

out = {
    "machine": "4 virtual CPU cores of an Intel Xeon with AVX-512 at 2.30 GHz in the cloud, g++ 13.3, no GPU",
    "triad": {"gbs": find("triad.txt", rf"CPU, all cores\s+{num} ms\s+{num}", 2)},
    "heat": {"small": find("heat.txt", rf"CPU, all cores\s+{num} ms\s+{num}", 2), "big": cpu_big, "bigG": cpu_big / 1e3,
             "error": find("heat.txt", rf"GPU logic check\s+largest error {num}"), "error32": find("heat-float.txt", rf"GPU logic check\s+largest error {num}")},
    "dot": {"ref": find("dot.txt", rf"reference {num}"), "race": find("dot.txt", rf"race \(wrong\)\s+{num}"),
            "floaterror": abs(find("dot.txt", rf"plain float sum.*error\s+{num}")), "double": abs(find("dot.txt", rf"OpenMP reduction.*error\s+{num}"))},
    "roof": {"rows": roof, "bandwidth": bandwidth, "peak": peak, "balance": peak / bandwidth, "heatlimit": bandwidth / 24},
    "spmv": {"rows": find("spmv.txt", r"^(\d+) rows"),
             "table": [[m[1].replace("ELLPACK", "ELLPACK").replace("-32-", "-32-"), m[2], m[3]] for m in re.finditer(r"^GPU (\S+)\s+filled\s+([\d.]+) %\s+([\d.]+) MB", text("spmv.txt"), re.M)]},
    "cg": [],
    "asm": {"elements": find("assembly.txt", r"(\d+) triangles"), "colours": find("assembly.txt", r"(\d+) colours"), "difference": max(float(v) for v in re.findall(rf"one core {num}", text("assembly.txt")))},
    "fem": {"rows": []},
    "lbm": {"soa": find("cavity-soa-1024.txt", rf"^CPU\s+{num}"), "aos": find("cavity-aos-1024.txt", rf"^CPU\s+{num}"), "ghia": find("cavity.txt", rf"15 points: {num}"),
            "mass": abs(find("cavity.txt", rf"^CPU.*mass error {num}")), "massfloat": abs(find("cavity-float.txt", rf"^CPU.*mass error {num}")), "limit": bandwidth * 1e3 / 216,
            "line": [[float(v) for v in m] for m in re.findall(r"^   (0\.\d+)\s+(-?\d\.\d+)\s+(-?\d\.\d+)$", text("cavity.txt"), re.M)]},
    "faces": {},
    "mixed": [],
    "routes": {"cpp": [], "python": []},
    "ai": json.loads((root / "practice" / "11-ai" / "learned_start.json").read_text()),
    "inv": {},
}
for level in (4, 5, 6, 7):
    row = {"n": 2**level - 1}
    for m in re.finditer(rf"^CPU\s+(\S+)\s+(\d+)\s+\d+\s+(\d+)\s+{num} ms", text(f"poisson-{level}.txt"), re.M):
        row[m[1]] = {"it": int(m[2]), "dots": int(m[3]), "ms": float(m[4])}
    out["cg"].append(row)
worst = 0
for line in text("matrixfree.txt").splitlines():
    v = line.split()
    if len(v) == 9 and v[0].isdigit():
        out["fem"]["rows"].append(dict(p=int(v[0]), bytesMatrix=float(v[2]), bytesFree=float(v[3]), matrix=float(v[4]), free=float(v[5])))
        out["fem"]["unknowns"] = int(v[1])
        worst = max(worst, float(v[7]), float(v[8]))
out["fem"]["difference"] = worst
ordered, shuffled = text("faces.txt").split("cell numbers shuffled")
for name, part in (("ordered", ordered), ("shuffled", shuffled)):
    ms = [float(v) for v in re.findall(rf"^CPU.*?{num} ms", part, re.M)]
    out["faces"][name] = dict(zip(("one", "atomic", "cells"), ms))
names = {"all double": "Double", "all float": "Float", "float inside double": "Float inside double"}
for m in re.finditer(rf"^CPU\s+(all double|all float|float inside double)[^\d]*(?:\d rounds)?\s+(\d+)\s+{num} GB\s+{num} ms\s+{num}\s+{num}", text("refine-1024.txt"), re.M):
    out["mixed"].append(dict(name=names[m[1]], it=int(m[2]), ms=float(m[4]), believes=float(m[5]), truth=float(m[6])))
for key, name in (("cpp", "routes-cpp.txt"), ("python", "routes-python.txt")):
    out["routes"][key] = [[m[1].strip().replace("OpenMP target, ran on the CPU", "OpenMP target directives").split(", cpu-")[0], float(m[2])] for m in re.finditer(rf"^(.{{34}})\s+{num} ms", text(name), re.M)]
t = text("inverse.txt")
out["inv"] = dict(unknowns=find("inverse.txt", r"all (\d+) derivatives"), cost=find("inverse.txt", rf"= {num} simulations"), fd=find("inverse.txt", r"would need (\d+)"),
                  error=find("inverse.txt", rf"error of the source {num}"), x=find("inverse.txt", rf"x = {num},"), y=find("inverse.txt", rf"y = {num} \("))
lab = {m[1]: float(m[2]) for m in re.finditer(r"^1024 (\w+ \d) Mcells/s (\d+)", text("lab-cpu.txt"), re.M)}
out["lab"] = {"gain": max(v for k, v in lab.items() if k.startswith("simd")) / lab["js 1"]}
json.dump(out, open(root / "data" / "results.json", "w"), indent=1)
print("data/results.json written")
