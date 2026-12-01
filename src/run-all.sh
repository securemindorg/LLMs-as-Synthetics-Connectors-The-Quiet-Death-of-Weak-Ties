set -euo pipefail
{
  # 1. Download & verify SNAP datasets
  #python download_data.py --out-dir ../data/raw

  # 2. Ingest empirical graphs + generate synthetic SBM benchmarks
  #python ingest.py --raw-dir ../data/raw --out-dir ../data/processed --seed 42

  # 3. Compute baseline Connector, Maven & Salesman scores
  #python roles.py --all-in data/processed --top-quantile 0.90

  # 4. Null-model (alpha=0) calibration diagnostics
  #python abm.py --graph ../data/processed/eu_core.graphml       --calibrate
  python abm.py --graph ../data/processed/sbm_corporate.graphml --calibrate

  # 5. Smoke test
  python sweep.py --preset quick --data-dir ../data/processed --out-dir ../results/runs/quick --n-jobs 4

  # 6. Main factorial sweeps + Managerial interventions
  for g in eu_core sbm_siloed sbm_corporate sbm_flat enron_core; do
    python sweep.py --preset main          --graphs "$g" --seeds 20 --data-dir ../data/processed --out-dir "../results/runs/$g" --n-jobs 4
    python sweep.py --preset interventions --graphs "$g" --seeds 20 --data-dir ../data/processed --out-dir "../results/runs/$g" --n-jobs 4
  done

  # 7. Robustness checks
  for g in eu_core sbm_corporate enron_core; do
    python sweep.py --preset robustness    --graphs "$g" --seeds 20 --data-dir ../data/processed --out-dir "../results/runs/$g" --n-jobs 4
  done

  echo "Full pipeline complete! Results saved under ../results/runs/."
} 2>&1 | tee pipeline.log
