#!/bin/bash

cd ~/sol-arb-scanner

source .venv/bin/activate

mkdir -p data
mkdir -p logs

echo "===============================" >> logs/cron.log
echo "Starting scheduled scan at $(date)" >> logs/cron.log

python scanner.py >> logs/cron.log 2>&1
python summarize_routes.py >> logs/cron.log 2>&1
python top_candidates.py >> logs/cron.log 2>&1
python src/build_decision_features.py >> logs/cron.log 2>&1
python src/probe_routes.py >> logs/cron.log 2>&1
python src/build_confirmation_summary.py >> logs/cron.log 2>&1

echo "Finished scheduled scan at $(date)" >> logs/cron.log
echo "" >> logs/cron.log
