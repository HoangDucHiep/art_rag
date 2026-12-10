import json, sys
import numpy as np

W_GRID = [round(0.05 * i, 2) for i in range(0, 21)]  # w_blip 0..1


def minmax(x):
    x = np.asarray(x, float)
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def load(pred_path, gold_path, split):
    gold = {}
    for l in open(gold_path, encoding="utf-8"):
        r = json.loads(l)
        if r["split"] == split:
            gold[r["qid"]] = set(r["gold_artwork_ids"])
    rows = []
    for l in open(pred_path, encoding="utf-8"):
        p = json.loads(l)
        if p["qid"] not in gold:
            continue
        rk = p["ranked"]
        head = [c for c in rk if "s_itm" in c]
        tail = [c["artwork_id"] for c in rk if "s_itm" not in c]
        if not head:
            rows.append((gold[p["qid"]], None, None, None, [c["artwork_id"] for c in rk]))
            continue
        ids = [c["artwork_id"] for c in head]
        ni = minmax([c["s_itm"] for c in head])
        nf = 2 * np.asarray([c["score"] for c in head]) - ni  # đã chạy với w=0.5/0.5
        rows.append((gold[p["qid"]], ids, nf, ni, tail))
    return rows


def evaluate(rows, w):
    r1 = r5 = r10 = mrr = 0.0
    for gold, ids, nf, ni, tail in rows:
        if ids is None:
            order = tail
        else:
            s = (1 - w) * nf + w * ni
            idx = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
            order = [ids[i] for i in idx] + tail
        rank = next((k + 1 for k, a in enumerate(order) if a in gold), None)
        if rank:
            r1 += rank <= 1; r5 += rank <= 5; r10 += rank <= 10; mrr += 1 / rank
    n = len(rows)
    return r1 / n, r5 / n, r10 / n, mrr / n


if __name__ == "__main__":
    gold_path, dev_pred, test_pred = sys.argv[1:4]
    dev = load(dev_pred, gold_path, "dev")
    test = load(test_pred, gold_path, "test")
    print(f"dev n={len(dev)} test n={len(test)}")
    print("w_blip |  DEV r@1  r@5  r@10  mrr  |  TEST r@1  r@5  r@10  mrr")
    best = None
    for w in W_GRID:
        d = evaluate(dev, w); t = evaluate(test, w)
        print(f"{w:5.2f}  | {d[0]:.3f} {d[1]:.3f} {d[2]:.3f} {d[3]:.3f} | {t[0]:.3f} {t[1]:.3f} {t[2]:.3f} {t[3]:.3f}")
        key = (d[3], d[1])
        if best is None or key > best[0]:
            best = (key, w)
    print("best on DEV by (MRR, R@5): w_blip =", best[1])
