#!/usr/bin/env python3
"""Extract convert-vs-direct crossovers from an iqk bench DB.

Consumes rows written by `unit_test --bench-xover --bench-save <label>`
(op=xover, paths direct/convkernel/convert/prod, optional -r8/-r16
variant suffixes), recomputes the sustained crossover per quant type
(same >2% deadband rule as the harness) and prints a markdown table
suitable for the upstream threshold discussion (ik_llama.cpp#3388).

Usage: python bench_xover.py [iqk_bench.db] [--label L]
Without --label, the last label recorded in the file is used.
"""

import re
import sys


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|", 15)
            if len(parts) < 15:
                continue
            # 16-field rows carry build at [3] (contains '@'); legacy
            # 15-field rows omit it (same discriminator as bench.cpp).
            if len(parts) == 16 and "@" in parts[3]:
                r = dict(label=parts[1], simd=parts[2], build=parts[3],
                         op=parts[4], quant=parts[5], path=parts[6],
                         n=int(parts[7]), x=int(parts[8]), y=int(parts[9]),
                         btype=parts[10], ms=float(parts[12]),
                         note=parts[15] if len(parts) > 15 else "")
            else:
                r = dict(label=parts[1], simd=parts[2], build="?",
                         op=parts[3], quant=parts[4], path=parts[5],
                         n=int(parts[6]), x=int(parts[7]), y=int(parts[8]),
                         btype=parts[9], ms=float(parts[11]),
                         note=parts[14] if len(parts) > 14 else "")
            if r["op"] == "xover":
                rows.append(r)
    return rows


def crossover(direct, alt):
    """First Ny where alt beats direct by >2% and stays ahead (sustained)."""
    nys = sorted(set(direct) & set(alt))
    for i, ny in enumerate(nys):
        if alt[ny] > direct[ny] * 0.98:
            continue
        if all(alt[n2] <= direct[n2] * 0.98 for n2 in nys[i + 1:]):
            return ny
    return None


def main(argv):
    db = "iqk_bench.db"
    label = None
    i = 1
    while i < len(argv):
        if argv[i] == "--label" and i + 1 < len(argv):
            label = argv[i + 1]
            i += 2
            continue
        db = argv[i]
        i += 1

    rows = load_rows(db)
    if not rows:
        print(f"no xover rows in {db}", file=sys.stderr)
        return 1
    if label is None:
        label = rows[-1]["label"]
    rows = [r for r in rows if r["label"] == label]
    simd = rows[0]["simd"] if rows else "?"
    build = rows[0]["build"] if rows else "?"

    # Group by quant (insertion order = execution order: flagships first).
    # deq/nx are per-variant (r8/r16 targets differ): take them from the
    # variant's own convert rows, not the shared direct rows.
    groups = {}
    for r in rows:
        g = groups.setdefault(r["quant"], {"n": r["n"], "x": r["x"],
                                            "paths": {}, "notes": {}})
        g["paths"].setdefault(r["path"], {})[r["y"]] = r["ms"]
        if r["path"].startswith("convert"):
            sfx = r["path"][len("convert"):]
            g["notes"][sfx] = r["note"]
            g.setdefault("xs", {})[sfx] = r["x"]

    print(f"# crossover sweep: label={label} simd={simd} build={build} ({db})")
    print("crossover = first sampled Ny where converted beats direct by >2%, sustained above")
    print()
    print("| quant | deq | cur | kernel* | total* | prod regret @cur | n | nx |")
    print("|---|---|---|---|---|---|---|---|")
    for quant, g in groups.items():
        paths = g["paths"]
        direct = paths.get("direct", {})
        # Variant suffixes present on the convert paths ('' = single).
        suffixes = sorted({p[len("convert"):] for p in paths
                           if p.startswith("convert")})
        if not suffixes:
            suffixes = [""]
        for sfx in suffixes:
            note = g["notes"].get(sfx, "")
            m = re.search(r"deq=([^\s]+)", note)
            deq = m.group(1) if m else "?"
            m = re.search(r"cur=(\d+)", note)
            cur = int(m.group(1)) if m else 0
            kern = paths.get("convkernel" + sfx, {})
            conv = paths.get("convert" + sfx, {})
            prod = paths.get("prod" + sfx, {})
            xk = crossover(direct, kern)
            xt = crossover(direct, conv)
            regret = "-"
            if cur > 0 and prod and direct and conv:
                for ny in sorted(set(direct) & set(conv) & set(prod)):
                    if ny < cur:
                        continue
                    best = min(direct[ny], conv[ny])
                    if best > 0:
                        regret = f"{100.0 * (prod[ny] - best) / best:+.1f}%"
                    break
            tag = quant + (sfx if sfx else "")
            vx = g.get("xs", {}).get(sfx, g["x"])
            print(f"| {tag} | {deq} | {cur or '-'} | "
                  f"{xk if xk is not None else 'none'} | "
                  f"{xt if xt is not None else 'none'} | {regret} | "
                  f"{g['n']} | {vx} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
