# 10-605 Mini-project · One Model from Four Experts

Work in groups of 2 or 3. Deadlines, grade weights, the late policy and the competition bonus are
announced on the course site.

## The Task

We trained a GPT-2 small model (124M parameters) partway on a general web mix: the seed. Continuing the
seed on one domain gave four experts: math (ClimbMix cluster 01), code (11), medicine (17), and history
and travel (03). Each is strong on its own domain and weak on the others. Continuing the seed the same
amount on the general mix gave the generalist.

**Build one model with the lowest average loss over the four domains**, within the rules below. The best
single expert averages **3.33** on the dev set, while scoring each domain with its own expert would give
**2.78**. How much of that gap one model can recover, and how, is the project.

## Deliverables

Changing only a random seed, a learning rate or the training length does not make a new method.

### Proposal (10%)

Submit one proposal per group. Include your group, at least **3 distinct methods**, your hypotheses,
and an experiment plan with the estimated A10G-hours for each experiment.

### Final (90%)

Submit a leaderboard entry, your code, and a **PDF report of at most 2 pages**.

- **Methodology (20 pts).** Which 3+ methods did you implement? Briefly describe each method's
  objective, constraints, and how it uses the experts and the pool.
- **Comparison (60 pts).** Compare every method against the baselines. Which gave the best dev loss?
  Which was easiest to implement? Which offered the best quality-cost tradeoff?
  - Include a table of cross entropy, perplexity, loss difference, parameters, active parameters
    and training A10G-hours.
  - Plot dev loss against training compute and give paired bootstrap intervals over dev windows
    for loss differences.
  - Include ablations and unsuccessful results.
- **Reflection (10 pts).** Did the results match what you expected? What did you learn about combining
  experts? Discuss limitations, possible overfitting, and one follow-up experiment.

## Setup (AWS g5.xlarge, one A10G GPU)

### Install dependencies and check CUDA

```bash
pip install --no-cache-dir torch==2.10.0 numpy huggingface_hub
python3 -c "import torch; print(torch.cuda.is_available())"
```

The CUDA check must print `True`. Keep PyTorch at **2.10.0** because newer builds need a newer NVIDIA
driver than the g5 images have.

### Clone the repository and download the release

```bash
git clone https://github.com/aditya-gupta-04/10605-f26-btm-miniproj.git
cd 10605-f26-btm-miniproj
python3 code/download_data.py
```

`download_data.py` fetches `models/` and `pool/` from Hugging Face (about 2 GB) and checks every file
listed in `MANIFEST.sha256`. Run long jobs inside `tmux` so they survive an SSH disconnect.

### Project files

| Path | Description |
| --- | --- |
| `models/seed.bin`, `models/generalist.bin`, `models/expert_<domain>.bin` | the six provided models |
| `pool/<domain>.bin` | training data: 60M tokens per domain, never seen by the experts |
| `dev/<domain>.bin` | dev set: about 1M tokens per domain |
| `code/gpt.py` | the models' architecture: load, run and save the provided checkpoints |
| `code/data.py` | read the token files (GPT-2 token ids) |
| `code/create_submission.py` | check a solution, score it on the dev set, write `submission.log` |
| `solutions/` | two placeholder solutions to copy and change |

## Starter Code

### Run the examples

```bash
# Average the experts without training
python3 solutions/average_experts.py --out runs/average

# Train the generalist plus one extra layer for 200 steps on an equal mix of the pools
python3 solutions/short_training.py --out runs/short

# Check the solution, score it on dev, and write submission.log
python3 code/create_submission.py runs/short
```

`short_training.py` is the place to start your own training script. It is split into labeled sections
(settings, model and weight loading, data, optimizer, train loop, saving), and `--steps`, `--batch-size`,
`--micro-batch`, `--lr` and `--warmup` are plain arguments.

### Solution output

- `model_def.py` defines `load_model(directory, device)`, returning a `torch.nn.Module` that maps token
  ids `[batch, length]` (`int64`) to logits `[batch, length, 50257]`.
- Your weights, in any format.
- `train.log`, your training log, in any format.

Any architecture is allowed: put its class in `model_def.py` (or in files next to it) so `load_model` can
rebuild it. `solutions/gpt_model_def.py` loads the provided architecture, and
`solutions/extra_layer_model_def.py` shows a changed one. When saving in the provided format, use `gpt.save`
or `gpt.write_checkpoint` (they keep the models' muP settings). Train with `gpt.optimizer_groups` (the
per-group learning rates).

## Rules

1. **Data.** Train only on `pool/`, in any mix or order, plus text the provided models generate inside
   your final recipe. Exclude other ClimbMix data, dev tokens and outside text.

2. **Models.** Use only the provided models, in any way. No other pretrained models or model APIs.

3. **Architecture and parameters.** Any causal architecture is allowed, so each prediction depends
   only on earlier tokens. The limits are **300M total parameters** and **150M active parameters per
   token**. `create_submission.py` checks the total and causality and estimates active parameters
   (about 124M for the provided models). Staff check the 150M limit for the top groups.

4. **Compute.** Your final recipe is one script from the provided files to your output directory.
   It must finish within **2 hours on a fresh `g5.xlarge`**, including all steps. Earlier experiments
   may contribute only settings written into the script (at most **1 MB**). Weights, cached model
   outputs and generated data from earlier experiments are excluded.

5. **Dev set.** Use it to compare and choose, never to train.

6. **Code.** Use Python and PyTorch. `torch.compile` and custom kernels are allowed.

## Evaluation and Submitting

### Dev score and submission

The score is mean next-token cross-entropy (nats, bf16) over non-overlapping 2,048-token windows in each
domain, averaged over the four domains. **Lower is better.**

```bash
python3 code/create_submission.py "<output directory>"
```

Upload these files to Gradescope.

- `<output directory>/submission.log`
- `train.log`
- Your code, including the final recipe and `model_def.py`

The leaderboard shows the dev score from `submission.log`.

### Final ranking

After the deadline, staff re-run the final recipes of the top 3 groups on a fresh `g5.xlarge` with only
the provided files and no network. They score the results on a hidden test set of never-released
ClimbMix text (about 1M tokens per domain).

A group drops out and the next group's recipe is re-run in its place if the recipe:

- Takes longer than **2 hours**.
- Breaks a rule, including the **150M active-parameter** limit.
- Gives a dev score more than **0.005** away from the reported one.

Run-to-run noise is about 0.001, so fix your random seeds.

### Baselines

| Baseline | Dev score |
| --- | ---: |
| Best single expert (math) | 3.331 |
| Average of the four experts (`average_experts.py`) | 3.516 |
| Generalist | 3.156 |
