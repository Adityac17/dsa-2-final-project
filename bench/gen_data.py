"""
Reproducible dataset generator (fixed seeds) for the repeated-phrase benchmarks.

Datasets (all ASCII):
  natural   English-like corpus: pseudo-words drawn from a Zipf distribution,
            sentences of 6-18 words, plus "boilerplate" passages (quotations,
            headers) re-inserted several times - the kind of repetition a
            digital library actually contains.
  random    uniform random over 26 lowercase letters + space (few, short repeats).
  allsame   "aaaa...a" - adversarial: every prefix repeats, longest repeat n-1.
  fibonacci Fibonacci word over {a,b} - highly repetitive but not periodic.

Usage: python bench/gen_data.py [--out data/generated] [--sizes 1000,2000,...]
"""
import argparse
import os
import random

SYLLABLES = ["ka", "lo", "mi", "ra", "te", "su", "ne", "po", "di", "va", "ri", "an",
             "el", "or", "us", "in", "th", "st", "re", "on", "er", "al", "is", "ce"]


def make_vocab(rng, size=3000):
    vocab, seen = [], set()
    while len(vocab) < size:
        w = "".join(rng.choice(SYLLABLES) for _ in range(rng.choice([1, 1, 2, 2, 2, 3, 3, 4])))
        if w not in seen:
            seen.add(w)
            vocab.append(w)
    return vocab


def natural(n, seed=1):
    rng = random.Random(seed)
    vocab = make_vocab(rng)
    weights = [1.0 / (r + 1) ** 1.1 for r in range(len(vocab))]  # Zipf, s = 1.1

    def sentence(lo=6, hi=18):
        words = rng.choices(vocab, weights=weights, k=rng.randint(lo, hi))
        s = " ".join(words)
        return s[0].upper() + s[1:] + rng.choice([". ", ". ", ". ", "? ", "! "])

    # 40 boilerplate passages of 1-3 sentences, each reused many times
    passages = ["".join(sentence() for _ in range(rng.randint(1, 3))) for _ in range(40)]
    out, length = [], 0
    while length < n:
        if rng.random() < 0.04:
            piece = rng.choice(passages)
        else:
            piece = sentence()
        if rng.random() < 0.08:
            piece += "\n"
        out.append(piece)
        length += len(piece)
    return "".join(out)[:n]


def random_text(n, seed=2):
    rng = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    return "".join(rng.choice(alphabet) for _ in range(n))


def allsame(n, seed=0):
    return "a" * n


def fibonacci(n, seed=0):
    a, b = "a", "ab"
    while len(b) < n:
        a, b = b, b + a
    return b[:n]


GENERATORS = {"natural": natural, "random": random_text, "allsame": allsame, "fibonacci": fibonacci}
DEFAULT_SIZES = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]


def path_for(out, name, n):
    return os.path.join(out, f"{name}_{n}.txt")


def generate(out="data/generated", sizes=DEFAULT_SIZES):
    os.makedirs(out, exist_ok=True)
    for name, gen in GENERATORS.items():
        full = gen(max(sizes))  # prefixes of one long text -> sizes are nested
        for n in sizes:
            with open(path_for(out, name, n), "w", newline="") as f:
                f.write(full[:n])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)))
    a = ap.parse_args()
    generate(a.out, [int(x) for x in a.sizes.split(",")])
    print("datasets written to", a.out)
