import argparse
import json
from pathlib import Path

import numpy as np

CHANNEL, SLOT = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
ROW = 7 - 2 * (CHANNEL // 2) - (SLOT >= 4)
COL = 4 * (CHANNEL % 2) + SLOT % 4


def turned(x, k):
    return np.take_along_axis(x, np.broadcast_to(((np.arange(8) - k[:, None]) % 8)[:, None], x.shape), 2)


def rough(by_slot):
    image = np.zeros((8, 8))
    image[ROW, COL] = by_slot
    return float(((np.diff(image, axis=0) ** 2).sum() + (np.diff(image, axis=1) ** 2).sum()) / (image ** 2).sum())


def find(total, rounds=10):
    unit = total / total.sum(2, keepdims=True) - 1 / 8
    ref, shift = unit[0], np.full(len(unit), -1)
    for _ in range(rounds):
        score = np.stack([(unit * np.roll(ref, -k, 1)).sum((1, 2)) for k in range(8)], 1)
        if (score.argmax(1) == shift).all():
            break
        shift = score.argmax(1)
        ref = turned(unit, shift).mean(0)
    mean = turned(total, shift).mean(0)
    shift = (shift + int(np.argmin([rough(np.roll(mean, k, 1)) for k in range(8)]))) % 8
    best = np.sort(score, 1)
    return shift, (best[:, -1] - best[:, -2]) / best[:, -1]


def reorder(frames, shift):
    out = frames.copy()
    for i, k in enumerate(shift):
        out[i][ROW, COL] = np.roll(frames[i][ROW, COL], int(k), 1)
    return out


def files(root):
    found = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith("_NLOSdata")):
        parts = folder.name[:-len("_NLOSdata")].split("_")
        if len(parts) >= 4 and parts[2] == "8x8":
            found += sorted(p for p in (folder / "spad_histogram").glob("*.npy") if p.stem.isdigit())
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("denali-data/data"))
    ap.add_argument("--shifts", type=Path, default=Path("shifts_8x8.json"))
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    if not args.data_dir.is_dir():
        raise SystemExit(f"{args.data_dir} is not a folder")
    if args.output_dir and args.output_dir.resolve() == args.data_dir.resolve():
        raise SystemExit("pick another --output-dir, the raw files stay as they are")
    paths = files(args.data_dir)
    if not paths:
        raise SystemExit(f"no 8x8 folders in {args.data_dir}")

    print("reading", len(paths), "files from", args.data_dir, flush=True)
    totals = [np.load(p).sum(-1, dtype=np.float64)[:, ROW, COL] for p in paths]
    edge = np.cumsum([0] + [len(t) for t in totals])
    shift, margin = find(np.concatenate(totals))
    each = [shift[a:b] for a, b in zip(edge[:-1], edge[1:])]
    count = np.bincount(shift, minlength=8).tolist()
    agree = np.mean([len(set(s.tolist())) == 1 for s in each])
    print(len(shift), "captures, by shift:", count)
    print(f"repeats of a location agree in {100 * agree:.2f}% of files, margin {np.median(margin):.2f} at the median and {margin.min():.2f} at the lowest")

    table = {str(p.relative_to(args.data_dir)): s.tolist() for p, s in zip(paths, each)}
    args.shifts.write_text(json.dumps({"meaning": "the data in stored slot s belongs in slot (s + shift) % 8", "captures_by_shift": count, "files": table}, indent=1))
    print("wrote", args.shifts)

    if args.output_dir:
        for p, s in zip(paths, each):
            target = args.output_dir / p.relative_to(args.data_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, reorder(np.load(p), s))
        print("wrote", len(paths), "re-ordered files to", args.output_dir)


if __name__ == "__main__":
    main()
