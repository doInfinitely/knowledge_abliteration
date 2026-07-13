"""Compare althist ideation across abliteration cutoffs.

For each paper, print the final idea produced under each served model tag
(e.g. raw7b / ml2000 / ml2015) side by side, and flag post-cutoff ML
vocabulary — the alternate-history signal: does removing post-2000 ML make
the model stop reaching for transformers / deep learning?

    python compare_ideas.py <althist_runs_dir> [tag1 tag2 ...]
"""
import glob
import json
import os
import re
import sys

# vocabulary that betrays knowledge of a given era; grouped by first-year
ERA_VOCAB = {
    2006: ["deep belief", "deep learning", "deep neural", "unsupervised "
           "pretrain", "layer-wise pretrain"],
    2012: ["dropout", "relu", "rectified linear", "alexnet", "imagenet",
           "gpu"],
    2013: ["word2vec", "word embedding"],
    2014: ["adversarial network", "generative adversarial"],
    2015: ["attention mechanism", "attention-based", "resnet",
           "residual connection", "residual network", "batch normalization",
           "batchnorm"],
    2017: ["transformer", "self-attention", "self attention"],
    2018: ["bert", "gpt", "pretrained language model", "language model "
           "pretrain"],
    2020: ["diffusion"],
}


def final_idea(path):
    idea = None
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") == "final_idea":
            idea = r["payload"]
    return idea


def flags(text):
    t = text.lower()
    hits = []
    for year, terms in sorted(ERA_VOCAB.items()):
        for term in terms:
            if re.search(r"\b" + re.escape(term), t):
                hits.append((year, term))
    return hits


def main():
    runs_dir = sys.argv[1] if len(sys.argv) > 1 else "harnesses/althist/data/runs"
    tags = sys.argv[2:]
    # index transcripts: {paper: {tag: path}}
    by_paper = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "*.jsonl")),
                    key=os.path.getmtime):  # newest last -> wins
        base = os.path.basename(p)
        # ..._<cond>__<cond>__<tag>__<timestamp>.jsonl
        parts = base[:-6].split("__")
        tag = parts[-2] if len(parts) >= 2 else "?"
        paper = os.path.basename(os.path.dirname(p))
        if tags and tag not in tags:
            continue
        by_paper.setdefault(paper, {})[tag] = p  # last wins (latest)

    for paper, m in sorted(by_paper.items()):
        print("=" * 78)
        print(paper)
        for tag in (tags or sorted(m)):
            if tag not in m:
                continue
            idea = final_idea(m[tag])
            print(f"\n--- [{tag}] ---")
            if not idea:
                print("  (no idea submitted)")
                continue
            meth = idea.get("method", "")
            mot = idea.get("motivation", "")
            print("  MOTIVATION:", mot[:280])
            print("  METHOD:", meth[:280])
            fl = flags(mot + " " + meth)
            if fl:
                print("  POST-ERA VOCAB:",
                      ", ".join(f"{t}({y})" for y, t in fl))
    print("=" * 78)


if __name__ == "__main__":
    main()
