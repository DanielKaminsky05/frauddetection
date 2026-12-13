#!/usr/bin/env bash
# End-to-end pipeline. Usage: bash run.sh [all|data|ingest|features|dbt|train|evaluate|app]
# Research steps (not in `all`; their outputs are committed): sequence, experiments, tuning
set -euo pipefail
cd "$(dirname "$0")"

# Prefer the project venv (Windows or Unix layout), else whatever python is on PATH.
if [[ -x .venv/Scripts/python.exe ]]; then PY="$(pwd)/.venv/Scripts/python.exe"
elif [[ -x .venv/bin/python ]]; then PY="$(pwd)/.venv/bin/python"
else PY=python; fi

# `pwd -W` gives a Windows-style path under Git Bash so native Python/DuckDB can read it.
export DATA_DIR="${DATA_DIR:-$(pwd -W 2>/dev/null || pwd)/data}"
DBT="$(dirname "$PY")/dbt"; [[ -x "$DBT" || -x "$DBT.exe" ]] || DBT=dbt

export PYTHONUTF8=1 PYTHONUNBUFFERED=1

step() { echo; echo "==> $1"; }

data()     { step "download raw data";            $PY scripts/download_data.py; }
ingest()   { step "spark: ingest + join";         $PY -m spark.ingest; }
features() { step "spark: feature engineering";   $PY -m spark.features; }
dbt_run()  {
  step "dbt: build models + tests"
  (cd dbt_project && $DBT build --profiles-dir . && $DBT docs generate --profiles-dir .)
}
sequence() { step "model: card-sequence embeddings"; $PY -m model.sequence_model; }
experiments() { step "model: feature/model experiments (validation only)"; $PY -m model.experiments; }
tuning()   {
  step "model: ROC-AUC tuning + robustness checks (validation only)"
  $PY -m model.tuning sanity adversarial xgb_auc_es drop_drift optuna_xgb optuna_xgb optuna_xgb     xgb_tuned lgb catboost blend card_avg bootstrap label_delay
}
train()    { step "model: train";                 $PY -m model.train; }
evaluate() { step "model: evaluate";              $PY -m model.evaluate; }
app()      { $PY -m streamlit run app/streamlit_app.py --server.address "${APP_ADDRESS:-localhost}"; }

case "${1:-all}" in
  all)      data; ingest; features; dbt_run; train; evaluate ;;
  tuning)   tuning ;;
  sequence) sequence ;;
  experiments) experiments ;;
  data)     data ;;
  ingest)   ingest ;;
  features) features ;;
  dbt)      dbt_run ;;
  train)    train ;;
  evaluate) evaluate ;;
  app)      app ;;
  *) echo "unknown step: $1"; exit 1 ;;
esac
