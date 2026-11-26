#!/usr/bin/env python3
"""A trainable copy of a summariser whose default chat template already renders the prompt
common.summariser_prompt() renders.

verl applies the chat template itself (add_generation_prompt=True, no template kwargs), so it cannot pass Qwen3's
enable_thinking=False. Patching the template in a copy makes the trained policy see exactly the prompt the
summariser is evaluated with. Weights are symlinked, configs and tokenizer files copied; the patch is checked by
rendering a message both ways and requiring identical text.

    python -m trusuco.train.make_policy_model --key qwen3-4b --out DIR
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from trusuco import common as C

PATCHES = {
    # Qwen3: the non-thinking branch, unconditionally
    "qwen3-1.7b": [("enable_thinking is defined and enable_thinking is false", "true")],
    # Qwen3-4B-Instruct-2507 has no thinking mode; its default template is already the evaluated prompt
    "qwen3-4b": [],
}


def local_dir(path):
    """A local model directory: the path itself, or a Hugging Face Hub snapshot."""
    p = Path(path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, choices=sorted(PATCHES))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    spec = C.SUMMARISERS[args.key]
    src = local_dir(spec["path"])
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    is_w = lambda f: f.suffix in (".safetensors", ".bin") or f.name.endswith(".safetensors.index.json")
    for f in src.iterdir():
        if is_w(f):
            (args.out / f.name).symlink_to(f.resolve())
        elif f.is_file():
            shutil.copy2(f, args.out / f.name)
    # the template lives in tokenizer_config.json or in chat_template.jinja
    jinja = args.out / "chat_template.jinja"
    tc_path = args.out / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text())
    tmpl = jinja.read_text() if jinja.exists() else tc["chat_template"]
    for old, new in PATCHES[args.key]:
        if old not in tmpl:
            raise SystemExit(f"status=failed patch target not in {args.key}'s template: {old!r}")
        tmpl = tmpl.replace(old, new)
    if jinja.exists():
        jinja.write_text(tmpl)
    else:
        tc["chat_template"] = tmpl
        tc_path.write_text(json.dumps(tc, indent=1, ensure_ascii=False))
    from transformers import AutoTokenizer
    t_orig, t_new = AutoTokenizer.from_pretrained(str(src)), AutoTokenizer.from_pretrained(str(args.out))
    content = "Example summariser request.\n\n### MY LAST LINE\nx = 2"
    want = C.summariser_prompt(t_orig, spec, content)
    got = t_new.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True)
    if got != want:
        raise SystemExit(f"status=failed patched template renders differently:\nwant={want!r}\n got={got!r}")
    print(f"policy model {args.key} -> {args.out}: template verified ({len(PATCHES[args.key])} patch(es)); "
          f"generation prompt ends {got[-40:]!r}", flush=True)


if __name__ == "__main__":
    main()
