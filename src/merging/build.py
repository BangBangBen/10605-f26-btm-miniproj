"""
Build one merged model from the provided checkpoints and write a submission directory.

    python3 src/merging/build.py --out runs/ta_best --config runs/merge_search/best.json
    python3 src/merging/build.py --out runs/ta_avg  --config '{"method": "ta", "base": "seed", "lam": 0.25}'
    python3 code/create_submission.py runs/ta_best

--config is a JSON string, a MergeConfig JSON file, or a search result (best.json, its "config" is used).
For the final recipe, paste the chosen config into FINAL_CONFIG below and run without --config: then the
script depends only on the provided files (rule 4).

Writes <out>/model.bin (released format, seed header so the muP fields are kept), model_def.py and train.log.
"""

import argparse
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "common")]
import evalkit  # noqa: E402
import gpt  # noqa: E402  (evalkit put code/ on the path)
from merge import DOMAINS, MergeConfig, merge  # noqa: E402

# Settings chosen by src/merging/search.py on poolval. Replace after the search.
FINAL_CONFIG = {"method": "ta", "base": "seed", "ref": "seed", "lam": 0.25}


def read_config(arg):
    if arg is None:
        d = FINAL_CONFIG
    elif os.path.exists(arg):
        d = json.load(open(arg))
    else:
        d = json.loads(arg)
    if "config" in d and isinstance(d["config"], dict):
        d = d["config"]
    return MergeConfig.from_dict(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    start = time.time()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    cfg = read_config(args.config)
    log(f"merge config: {cfg.key()}")
    log(f"short: {cfg.short()}")
    header, P = evalkit.load_all_params(device)
    merged = merge(cfg, P["seed"], P["generalist"], {d: P[f"expert_{d}"] for d in DOMAINS})
    gpt.write_checkpoint(os.path.join(args.out, "model.bin"), header, merged)
    shutil.copy(os.path.join(evalkit.REPO, "solutions", "gpt_model_def.py"), os.path.join(args.out, "model_def.py"))
    log(f"saved {args.out}/model.bin and model_def.py on {device}; no gradient training")
    log(f"wall time {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
