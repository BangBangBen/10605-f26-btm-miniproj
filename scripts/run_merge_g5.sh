#!/usr/bin/env bash
# Method 1 + 2 (Task Arithmetic / TIES / DARE) end to end on a g5.xlarge. Run from the repo root, in tmux:
#     tmux new -s merge
#     bash scripts/run_merge_g5.sh 2>&1 | tee runs/merge_g5.log
# Re-running resumes the search where it stopped. About 1-1.5 A10G-hours in total.
set -euo pipefail
mkdir -p runs
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"
[ -f models/seed.bin ] || python3 code/download_data.py

# 1. diagnostics (poolval): loss table, task-vector geometry, interpolation curves
[ -f runs/diagnose/diagnose.json ] || python3 scripts/diagnose.py --out runs/diagnose

# 2. search on poolval (resumable); writes runs/merge_search/{results.jsonl,summary.txt,best.json}
python3 src/merging/search.py --out runs/merge_search

# 3. build submission dirs: baselines and the best merge of each family
python3 src/merging/build.py --out runs/m_generalist --config '{"base": "generalist", "lam": 0.0}'
python3 src/merging/build.py --out runs/m_average     --config '{"method": "ta", "base": "seed", "lam": 0.25}'
python3 src/merging/build.py --out runs/m_best        --config runs/merge_search/best.json
python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open("runs/merge_search/results.jsonl")]
fam = {"ta": lambda c: c["method"] == "ta" and not c["dare_p"], "ties": lambda c: c["method"] == "ties" and not c["dare_p"],
       "dare": lambda c: bool(c["dare_p"])}
for name, pred in fam.items():
    cands = [r for r in rows if r["kind"] == "merge" and pred(r["config"])]
    if cands:
        json.dump(min(cands, key=lambda r: r["mean"]), open(f"runs/merge_search/best_{name}.json", "w"), indent=2)
EOF
for f in ta ties dare; do
  [ -f runs/merge_search/best_$f.json ] && python3 src/merging/build.py --out runs/m_best_$f --config runs/merge_search/best_$f.json
done

# 4. official dev score + per-window losses for bootstrap
for d in runs/m_generalist runs/m_average runs/m_best runs/m_best_ta runs/m_best_ties runs/m_best_dare; do
  [ -d "$d" ] || continue
  python3 code/create_submission.py "$d" | tail -3
  python3 scripts/eval_windows.py "$d"
done

# 5. paired bootstrap against the generalist (negative = better than the generalist)
python3 scripts/bootstrap.py runs/m_generalist/windows_dev.npz runs/m_*/windows_dev.npz | tee runs/merge_bootstrap.txt
echo "done. Send back: runs/diagnose/diagnose.txt runs/merge_search/summary.txt runs/merge_bootstrap.txt runs/m_*/submission.log"
