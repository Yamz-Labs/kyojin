"""Cold-expert list from the route mass: the experts holding the least routed mass, up to `--frac` of each layer's total.
Reads <mass-dir>/L<k>.json {layer, count[E], gate_sum[E]} (conv_generic.py --route-mass-dir), writes {"<layer>": [expert, ...]} for
conv_generic.py --cold-experts."""
import argparse, glob, json, os


def cold_list(count, frac):
    tot = float(sum(count))
    order = sorted(range(len(count)), key=lambda e: (count[e], e))
    out, acc = [], 0.0
    for e in order:
        if tot <= 0 or acc + count[e] > frac * tot:
            break
        acc += count[e]; out.append(e)
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mass_dir"); ap.add_argument("out")
    ap.add_argument("--frac", type=float, default=0.10, help="share of the layer's routed mass the cold experts may hold together")
    a = ap.parse_args(argv)
    res = {}
    for f in sorted(glob.glob(os.path.join(a.mass_dir, "L*.json"))):
        j = json.load(open(f)); res[str(int(j["layer"]))] = cold_list(j["count"], a.frac)
    json.dump(res, open(a.out, "w"))
    print(f"{sum(map(len, res.values()))} cold experts in {len(res)} layers -> {a.out}")


if __name__ == "__main__":
    main()
