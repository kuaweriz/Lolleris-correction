#!/usr/bin/env bash
set -euo pipefail

SUPPORT_DIR="${LOLLERIS_SUPPORT_DIR:-$HOME/Library/Application Support/Lolleris}"
STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR="$SUPPORT_DIR/backups/learning-reset-$STAMP"

mkdir -p "$BACKUP_DIR"

patterns=(
  "reading_samples.csv"
  "reading_samples_trained_*.csv"
  "reading_samples_reset_*.csv"
  "reading_model.json"
  "reading_model_previous.json"
  "reading_model_deleted_*.json"
  "reading_model_autopilot_*.json"
  "optimization_profile.json"
  "training_state.json"
  "training_config.json"
  "rit_trace.jsonl"
  "rit_trace.jsonl.1"
  "rit_replay_report.json"
  "read_replay_summary.json"
  "read_agent_state.json"
  "read_agent_decisions.jsonl"
  "read_agent_decisions.jsonl.1"
  "personal_eye_neutral.json"
  "screen_context_state.json"
)

shopt -s nullglob
moved=0
for pattern in "${patterns[@]}"; do
  for path in "$SUPPORT_DIR"/$pattern; do
    if [ -e "$path" ]; then
      mv "$path" "$BACKUP_DIR/"
      moved=$((moved + 1))
    fi
  done
done

if [ "$moved" -eq 0 ]; then
  rmdir "$BACKUP_DIR"
  echo "No Lolleris learning data found to reset."
else
  echo "Moved $moved Lolleris learning files to:"
  echo "$BACKUP_DIR"
fi
