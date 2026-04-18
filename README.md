# DUAL_DPO

DUAL_DPO experiments for preference tuning on LIBERO tasks.

## Visualize Experiment Results

Generate a static HTML report and CSV summary from the existing experiment
artifacts:

```bash
python3 visualize_results.py
# or
python visualize_results.py
```

Default outputs:

- `outputs/visualizations/experiment_results.html`
- `outputs/visualizations/dual_dpo_runs_summary.csv`

The report reads:

- `dual_dpo_runs/results.json`
- `dual_dpo_runs/status.json`
- `eval_results/*.log`
- `eval_results/*.json`

It does not rerun training or evaluation.
