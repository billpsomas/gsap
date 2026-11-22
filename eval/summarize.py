"""Mean and std over seeds of the columns of our tables, from the files written by scripts/eval.sh.
Usage: python eval/summarize.py [results]     (run folders named <run>-seed<N>_epoch_<E> are grouped by <run>)"""
import glob, json, os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
RET = ("mscoco_captions", "flickr30k", "flickr8k")
ZS = ("imagenet1k", "imagenetv2", "imagenet-r", "imagenet_sketch")

def mean(xs): return sum(xs) / len(xs)
def std(xs): return (sum((x - mean(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None

groups = {}
for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
    r = {}
    for f in glob.glob(os.path.join(d, "benchmark_*.json")):
        j = json.load(open(f)); m = j["metrics"]; ds = j["dataset"].replace("wds/", "")
        if "acc1" in m: r["zs_" + ds] = 100 * m["acc1"]
        elif "gap" in m:
            r["gap_" + ds] = 100 * m["gap"]; r["t2i_" + ds] = 100 * m["map_text_to_image"]; r["i2t_" + ds] = 100 * m["map_image_to_text"]
    try:
        row = [mean([r["gap_" + x] for x in RET]), mean([r["t2i_" + x] for x in RET]), mean([r["i2t_" + x] for x in RET]),
               r["zs_imagenet1k"], mean([r["zs_" + x] for x in ZS])]
    except KeyError as e:
        print(f"skipping {d}: missing {e}"); continue
    groups.setdefault(re.sub(r"-seed\d+", "", os.path.basename(d)), []).append(row)

print(f"{'run':60s} seeds  {'gAP':>11s} {'mAP t2i':>11s} {'mAP i2t':>11s} {'IN-1k':>11s} {'ZS-4':>11s}")
for name, rows in groups.items():
    cells = []
    for i in range(5):
        xs = [x[i] for x in rows]; s = std(xs)
        cells.append(f"{mean(xs):.1f}" + (f"±{s:.1f}" if s is not None else ""))
    print(f"{name:60s} {len(rows):5d}  " + " ".join(f"{c:>11s}" for c in cells))
