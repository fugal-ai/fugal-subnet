"""Starter train.py for protocol v6 (D31): the recipe a seated head's TD runs.

Runs in the trainer sandbox as
  python -I train.py --matrix DIR [--init HEAD] [--day0 FILE] --output HEAD --seed N
and may import any library the image ships. The work is in fugal_subnet.v6.trainlib; fork
this file to change the recipe (limit: 16 KB, 4 KB after zlib level 9).
"""
import argparse
import json

from fugal_subnet.v6 import trainlib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", required=True)
    p.add_argument("--init")
    p.add_argument("--day0")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lam", type=float, default=1.0)
    a = p.parse_args()
    rep = trainlib.train(a.matrix, a.output, init=a.init, day0=a.day0, seed=a.seed,
                         hidden=a.hidden, epochs=a.epochs, lam=a.lam)
    print(json.dumps({k: rep[k] for k in ("rows", "questions", "head_sha256")}))


if __name__ == "__main__":
    main()
