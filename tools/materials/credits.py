"""Write the credits file from the scans that the shipped manifest really lists.

usage: python -I credits.py <public/materials/materials.json> <polyhaven textures.json> <out.md>
"""
import json
import sys

man, idx = [json.load(open(p)) for p in sys.argv[1:3]]
used = {}
for l in man["layers"] + [man["macro"]]:
    for s in l["sources"]:
        used.setdefault(s, []).append(l["name"])
ph = sorted(s for s in used if s in idx)
acg = sorted(s for s in used if s not in idx)
made = [l["name"] for l in man["layers"] if not l["sources"]]

out = ["# Credits: surface materials", "",
       "All scans are CC0 1.0 (public domain dedication). Attribution is not required, we give it anyway.", "",
       "## Poly Haven (https://polyhaven.com, licence https://polyhaven.com/license)", "",
       "| Scan | Author | Used in |", "|---|---|---|"]
out += [f"| [{s}](https://polyhaven.com/a/{s}) | {', '.join(idx[s]['authors'])} | {', '.join(used[s])} |" for s in ph]
out += ["", "## ambientCG (https://ambientcg.com, by Lennart Demes, licence https://docs.ambientcg.com/license)", "",
        "| Scan | Used in |", "|---|---|"]
out += [f"| [{s}](https://ambientcg.com/a/{s}) | {', '.join(used[s])} |" for s in acg]
out += ["", "## Made from scratch", "",
        f"{', '.join(made)}: computed by the scripts in `tools/materials`, no source images. Plants, moss, flowers, single stones, water",
        "streaks, beds and joints in the other layers are computed as well.", "",
        "## Looked at, not shipped", "",
        "Native 10 cm aerial photos (SWISSIMAGE) were used to compare size, contrast and colour. No pixel of them is in these files.",
        "Source: Federal Office of Topography swisstopo.", "",
        "## Attribution line for the game", "",
        "> Surface scans: Poly Haven and ambientCG (CC0)", ""]
open(sys.argv[3], "w").write("\n".join(out))
print(len(ph), "Poly Haven,", len(acg), "ambientCG,", len(made), "made from scratch:", made)
