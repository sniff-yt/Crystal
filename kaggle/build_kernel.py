#!/usr/bin/env python3
"""Bundle kaggle/train.py into a single self-contained Kaggle script kernel.

Kaggle script kernels upload one file, so the chat template, the core data and the run
config are embedded into the script. Output: <out>/train.py + <out>/kernel-metadata.json

  python kaggle/build_kernel.py --out build/kernel                       # first training
  python kaggle/build_kernel.py --out build/kernel --mode grow \\
         --feedback build/feedback.jsonl                                  # growth run
  python kaggle/build_kernel.py --v2 --out build/kernel-v2               # Crystal v2 (vision + agent)
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "EMBEDDED_FILES = {}  # @@EMBED@@"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/kernel")
    ap.add_argument("--username", default=os.environ.get("KAGGLE_USERNAME") or "crystaldeveloper")
    ap.add_argument("--slug", default=None, help="default: dark-model-train (v1), crystal-v2-train (v2)")
    ap.add_argument("--v2", action="store_true", help="Crystal v2: Qwen3-VL vision + agent training (kaggle/train_v2.py)")
    ap.add_argument("--mode", choices=["full", "grow"], default="full")
    ap.add_argument("--feedback", help="JSONL of good-rated chats (grow mode)")
    ap.add_argument("--train-hours", type=float, default=None)
    ap.add_argument("--replay-scale", type=float, default=0.12,
                    help="grow mode: fraction of the original mix replayed to avoid forgetting")
    a = ap.parse_args()

    slug = a.slug or ("crystal-v2-train" if a.v2 else "dark-model-train")
    script = "train_v2.py" if a.v2 else "train.py"
    embed = ("templates/chat_template.jinja", "data/dark_core.jsonl")
    if a.v2:
        if a.mode != "full":
            raise SystemExit("--v2 supports --mode full only")
        embed = ("templates/chat_template_v2.jinja", "data/dark_core.jsonl", "data/crystal_v2_core.jsonl",
                 "serve/agent_tools.json", "kaggle/train.py")
    files = {}
    for rel in embed:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            files[rel] = f.read()
    cfg = {"mode": a.mode}
    if a.mode == "grow":
        if not a.feedback:
            raise SystemExit("--feedback is required in grow mode")
        with open(a.feedback, encoding="utf-8") as f:
            files["data/feedback.jsonl"] = f.read()
        cfg.update({"sample_scale": a.replay_scale, "lr": 5e-5, "train_hours": a.train_hours or 3.0})
    elif a.train_hours:
        cfg["train_hours"] = a.train_hours
    files["run_config.json"] = json.dumps(cfg)

    with open(os.path.join(ROOT, "kaggle", script), encoding="utf-8") as f:
        src = f.read()
    if MARK not in src:
        raise SystemExit("embed marker not found in train.py")
    src = src.replace(MARK, "EMBEDDED_FILES = " + json.dumps(files, ensure_ascii=False))

    with open(os.path.join(ROOT, "kaggle", "kernel-metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    meta["id"] = "%s/%s" % (a.username, slug)
    if a.v2:
        meta["title"] = "Crystal v2 Train"
    meta["code_file"] = "train.py"

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "train.py"), "w", encoding="utf-8") as f:
        f.write(src)
    with open(os.path.join(a.out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("kernel bundle:", a.out, "| id:", meta["id"], "| config:", cfg, "| size: %d KB" % (len(src) // 1024))

if __name__ == "__main__":
    main()
