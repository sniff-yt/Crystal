#!/usr/bin/env python3
"""Collect good-rated chats from the private HF dataset the proxy pushes to (FEEDBACK_REPO)
and turn them into training rows for a "grow" run.

  python scripts/collect_feedback.py --repo <you>/dark-feedback --out build/feedback.jsonl
  python scripts/collect_feedback.py --local-dir path/with/logs --out build/feedback.jsonl   # offline

Keeps a chat when: rating is thumbs-up, AND the verify score (if any) is >= --min-score.
Rows are merged by completion id (latest update wins), de-duplicated by the last user message.
Prints the number of rows; writes count to $GITHUB_OUTPUT as `count` when running in Actions.
"""
import argparse
import glob
import json
import os
import re
import sys

SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")


def load_rows(paths):
    by_id = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                old = by_id.get(r["id"])
                if old is None or (r.get("updated") or 0) >= (old.get("updated") or 0):
                    by_id[r["id"]] = r
    return list(by_id.values())


def to_example(r):
    req, resp = r.get("request") or {}, r.get("response") or {}
    msgs = [m for m in req.get("messages", []) if m.get("role") in ("system", "user", "assistant", "tool")]
    if not msgs or msgs[-1].get("role") not in ("user", "tool"):
        return None
    out = {"role": "assistant", "content": resp.get("content") or ""}
    if resp.get("tool_calls"):
        out["tool_calls"] = [{"type": "function", "function": {"name": tc["function"]["name"],
                              "arguments": tc["function"].get("arguments", "{}")}} for tc in resp["tool_calls"]]
    if not out["content"] and not out.get("tool_calls"):
        return None
    for m in msgs:  # flatten content parts, drop fields the template does not use
        if isinstance(m.get("content"), list):
            m["content"] = " ".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))
        m["content"] = m.get("content") or ""
    ex = {"messages": msgs + [out]}
    if req.get("tools"):
        ex["tools"] = req["tools"]
    if SECRET.search(json.dumps(ex)):  # belt and braces: the proxy already redacts
        return None
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("FEEDBACK_REPO"))
    ap.add_argument("--local-dir")
    ap.add_argument("--out", default="build/feedback.jsonl")
    ap.add_argument("--min-score", type=float, default=7.0)
    a = ap.parse_args()

    if a.local_dir:
        paths = sorted(glob.glob(os.path.join(a.local_dir, "**", "*.jsonl"), recursive=True))
    else:
        if not a.repo:
            sys.exit("set --repo or FEEDBACK_REPO")
        from huggingface_hub import snapshot_download
        d = snapshot_download(a.repo, repo_type="dataset", allow_patterns=["logs/*.jsonl"],
                              token=os.environ.get("HF_TOKEN"))
        paths = sorted(glob.glob(os.path.join(d, "logs", "*.jsonl")))
    paths = [p for p in paths if not p.endswith("memories.jsonl")]
    rows = load_rows(paths)
    seen, keep = set(), []
    for r in rows:
        if r.get("feedback") != 1:
            continue
        if r.get("verify_score") is not None and r["verify_score"] < a.min_score:
            continue
        ex = to_example(r)
        if not ex:
            continue
        key = next((m["content"] for m in reversed(ex["messages"]) if m["role"] == "user"), "")[:500]
        if key in seen:
            continue
        seen.add(key)
        keep.append(ex)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for ex in keep:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    up = sum(1 for r in rows if r.get("feedback") == 1)
    down = sum(1 for r in rows if r.get("feedback") == -1)
    print("log rows: %d | thumbs up: %d | down: %d | kept for training: %d -> %s" % (len(rows), up, down, len(keep), a.out))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("count=%d\n" % len(keep))


if __name__ == "__main__":
    main()
