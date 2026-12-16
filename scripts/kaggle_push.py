#!/usr/bin/env python3
"""Push a kernel bundle (from kaggle/build_kernel.py) with Kaggle's REST API, no `kaggle` CLI needed.

  python scripts/kaggle_push.py build/kernel-v2          # push (creates the kernel on first push)
  python scripts/kaggle_push.py build/kernel-v2 --status # show run status
  python scripts/kaggle_push.py build/kernel-v2 --dry    # print the payload summary only

Auth: KAGGLE_USERNAME + KAGGLE_KEY env vars, or ~/.kaggle/kaggle.json. With neither, no auth header is sent.
"""
import base64
import json
import os
import sys
import urllib.request

API = "https://www.kaggle.com/api/v1"


def _auth():
    u, k = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (u and k):
        p = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.exists(p):
            j = json.load(open(p))
            u, k = j.get("username"), j.get("key")
    return {"Authorization": "Basic " + base64.b64encode(("%s:%s" % (u, k)).encode()).decode()} if u and k else {}


def _flag(v):
    return v if isinstance(v, bool) else str(v).lower() == "true"


def payload(kdir):
    meta = json.load(open(os.path.join(kdir, "kernel-metadata.json")))
    text = open(os.path.join(kdir, meta["code_file"]), encoding="utf-8").read()
    return meta, {
        "slug": meta["id"], "newTitle": meta.get("title"), "text": text,
        "language": meta.get("language", "python"), "kernelType": meta.get("kernel_type", "script"),
        "isPrivate": _flag(meta.get("is_private", True)), "enableGpu": _flag(meta.get("enable_gpu", False)),
        "enableTpu": False, "enableInternet": _flag(meta.get("enable_internet", True)),
        "datasetDataSources": meta.get("dataset_sources", []), "competitionDataSources": meta.get("competition_sources", []),
        "kernelDataSources": meta.get("kernel_sources", []), "modelDataSources": meta.get("model_sources", []),
        "categoryIds": [], "machineShape": meta.get("machine_shape"),
    }


def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers=dict({"Content-Type": "application/json"}, **_auth()))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:2000]


def main():
    kdir = sys.argv[1] if len(sys.argv) > 1 else "build/kernel"
    meta, body = payload(kdir)
    owner, slug = meta["id"].split("/")
    if "--status" in sys.argv:
        print(call("GET", "/kernels/status?userName=%s&kernelSlug=%s" % (owner, slug)))
        return
    print("kernel %s | %d KB | gpu=%s internet=%s machine=%s" % (meta["id"], len(body["text"]) // 1024,
          body["enableGpu"], body["enableInternet"], body["machineShape"]))
    if "--dry" in sys.argv:
        return
    print(call("POST", "/kernels/push", body))


if __name__ == "__main__":
    main()
