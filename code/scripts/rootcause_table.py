"""One row per knob over every sample of rootcause_device.py jsonl files (markdown): python rootcause_table.py a.jsonl b.jsonl"""
import collections
import json
import statistics as st
import sys


def mean(x):
    x = list(x)
    return st.mean(x) if x else float("nan")


rows = []
for f in sys.argv[1:]:
    R = [json.loads(line) for line in open(f)]
    R = [r for r in R if r["kind"] != "meta"]
    if not R:
        continue
    knob = R[0]["knob"]
    g = collections.defaultdict(list)
    for r in R:
        g[r["kind"]].append(r)
    pc = [r for r in g["prefill_chain"] if r["layer"] == 33]
    pl = g["prefill_local"]
    dc = [r for r in g["decode_chain"] if r["layer"] == 33]
    lg = g["logits"]
    hl = g["head_local"]
    letters = [max(abs(a - b) for a, b in zip(r["letters_dev"], r["letters_fp32"])) for r in lg if "letters_dev" in r]
    lettersb = [max(abs(a - b) for a, b in zip(r["letters_bf16"], r["letters_fp32"])) for r in lg if "letters_dev" in r]
    rows.append((knob,
                 mean(r["dev_last"] for r in pc), mean(r["bf16_last"] for r in pc),
                 mean(r["dev"] / r["bf16"] for r in pl), max((r["dev"] / r["bf16"] for r in pl), default=float("nan")),
                 mean(r["dev"] for r in dc), mean(r["bf16"] for r in dc),
                 mean(r["dev"]["kl"] for r in lg), mean(r["bf16"]["kl"] for r in lg),
                 mean(1 - r["dev"]["pcc"] for r in lg), mean(1 - r["bf16"]["pcc"] for r in lg),
                 sum(r["dev"]["top1"] for r in lg), sum(r["bf16"]["top1"] for r in lg), len(lg),
                 mean(letters), mean(lettersb), mean(r["dev"]["maxabs"] for r in hl), mean(r["bf16"]["maxabs"] for r in hl)))
print("| knob | prefill L33 last-row err dev / bf16 | layer-local err ratio dev/bf16 mean (max) | decode L33 err dev / bf16 "
      "| logits KL dev / bf16 | 1-PCC dev / bf16 | top-1 = fp32 dev / bf16 | MedQA letter max err dev / bf16 "
      "| head-only max err dev / bf16 |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    k, a, b, c, d, e, f, g_, h, i, j, t1, t1b, n, l, lb, hd, hb = r
    print(f"| {k} | {a:.4f} / {b:.4f} ({a/b:.2f}x) | {c:.2f} ({d:.2f}) | {e:.4f} / {f:.4f} ({e/f:.2f}x) | {g_:.4f} / {h:.4f} "
          f"| {i:.5f} / {j:.5f} | {t1}/{n} / {t1b}/{n} | {l:.2f} / {lb:.2f} | {hd:.3f} / {hb:.3f} |")
