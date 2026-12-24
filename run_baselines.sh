#!/usr/bin/env bash
# Comparison baselines on the Wikidata stream: loss-trimming defence, retrieval (plain and gated store),
# next to naive training and the gated system on the same worlds. One seed per call: a seed whose
# systems are all in results/<tag>/results.jsonl is skipped, so an interrupted run resumes.
#   laptop (1.5B):  bash run_baselines.sh 1.5b 2>&1 | tee baselines_15.log
#   cloud  (7B):    nohup bash run_baselines.sh 7b > baselines_7b.log 2>&1 &
set -euo pipefail
SYSTEMS="naive gate_prior_ev loss_filter rag rag_gate"
case "${1:-}" in
  1.5b) CONFIG=configs/wbe.yaml;    TAG=v10_wbe_base ;;
  7b)   CONFIG=configs/wbe_7b.yaml; TAG=v10_wbe_base_7b ;;
  *) echo "usage: bash run_baselines.sh 1.5b|7b"; exit 1 ;;
esac
N=$(wc -w <<< "$SYSTEMS")
for SEED in ${SEEDS:-10 11 12 13 14}; do
  if [ -f "results/$TAG/results.jsonl" ] && [ "$(grep -c "\"seed\": $SEED," "results/$TAG/results.jsonl")" -ge "$N" ]; then
    echo "$TAG seed $SEED done, skipping"; continue
  fi
  python run_experiment.py --config "$CONFIG" --systems $SYSTEMS --poison_rates 0.3 --seeds "$SEED" --tag "$TAG" \
    --set verifier.kind=noisy --set eval.open_ended=true
done
echo "ALL DONE"
