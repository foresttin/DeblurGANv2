#!/usr/bin/env bash
# Step 6: evaluate the three fine-tuned runs, then build every table and figure.
# Run from the repo root after train.py has finished for config/finetune_mobilenet_adv{0,0.01,0.1}.yaml.
#   bash scripts/run_step6.sh
# Uses the last-epoch checkpoint of each run (same rule for all three weights).
set -euo pipefail
P=${PYTHON:-/root/envs/deblurgan/bin/python}
mkdir -p experiments/eval/logs

for lam in 0 0.01 0.1; do
  $P scripts/evaluate.py --model_tag ft_adv${lam} --g_name fpn_mobilenet \
     --weights experiments/train/ft_adv${lam}/last_ft_adv${lam}.h5 \
     --conditions linear_mid linear_strong traj_mid traj_strong \
     > experiments/eval/logs/eval_ft_adv${lam}.log 2>&1
  echo "eval done: ft_adv${lam} $(date +%H:%M:%S)"
done

$P scripts/plot_training.py
$P scripts/summarize_results.py
$P scripts/plot_eval_examples.py
echo "step 6 done $(date +%H:%M:%S)"
