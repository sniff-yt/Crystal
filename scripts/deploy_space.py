#!/usr/bin/env python3
"""Create/update the Hugging Face Space that serves Dark, set its settings, or just restart it.

  HF_TOKEN=... python scripts/deploy_space.py --space <you>/dark-api --model-repo <you>/dark-model
  HF_TOKEN=... python scripts/deploy_space.py --space <you>/dark-api --restart-only

Secrets/variables are read from env: DARK_API_KEY (-> Space secret API_KEY), HF_TOKEN_SPACE
(-> Space secret HF_TOKEN, only needed for a private model repo or chat logging), and optional
VERIFY_DEFAULT, MEMORY, LOG_CONVERSATIONS, FEEDBACK_REPO, CTX_SIZE (-> Space variables).
"""
import argparse
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True)
    ap.add_argument("--model-repo", default=os.environ.get("MODEL_REPO"))
    ap.add_argument("--restart-only", action="store_true")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is required")
    from huggingface_hub import HfApi
    api = HfApi(token=token)

    if a.restart_only:
        api.restart_space(a.space, factory_reboot=True)  # factory reboot = fresh disk, so the new GGUF is fetched
        print("restarted", a.space)
        return

    try:
        api.create_repo(a.space, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)
    except Exception as e:
        sys.exit("Could not create the Space %s: %s\n(Hugging Face currently requires a PRO plan to create "
                 "Docker/Gradio Spaces on personal accounts - see README 'Hosting')." % (a.space, e))

    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "serve"))
        os.makedirs(os.path.join(d, "templates"))
        shutil.copy(os.path.join(ROOT, "serve", "Dockerfile"), os.path.join(d, "Dockerfile"))
        for f in ("start.sh", "proxy.py"):
            shutil.copy(os.path.join(ROOT, "serve", f), os.path.join(d, "serve", f))
        shutil.copy(os.path.join(ROOT, "templates", "chat_template.jinja"), os.path.join(d, "templates"))
        shutil.copy(os.path.join(ROOT, "space", "README.md"), os.path.join(d, "README.md"))
        api.upload_folder(repo_id=a.space, repo_type="space", folder_path=d, commit_message="deploy Dark API")

    if a.model_repo:
        api.add_space_variable(a.space, "MODEL_REPO", a.model_repo)
    for var in ("VERIFY_DEFAULT", "MEMORY", "LOG_CONVERSATIONS", "FEEDBACK_REPO", "CTX_SIZE"):
        if os.environ.get(var):
            api.add_space_variable(a.space, var, os.environ[var])
    if os.environ.get("DARK_API_KEY"):
        api.add_space_secret(a.space, "API_KEY", os.environ["DARK_API_KEY"])
    else:
        print("WARNING: DARK_API_KEY not set - the API will be open to anyone with the URL")
    if os.environ.get("HF_TOKEN_SPACE"):
        api.add_space_secret(a.space, "HF_TOKEN", os.environ["HF_TOKEN_SPACE"])
    sub = a.space.replace("/", "-").replace("_", "-").lower()
    print("deployed: https://huggingface.co/spaces/%s  | API base URL: https://%s.hf.space/v1" % (a.space, sub))


if __name__ == "__main__":
    main()
