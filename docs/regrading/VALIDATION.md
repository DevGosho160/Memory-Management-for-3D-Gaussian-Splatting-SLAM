# Remediation validation

Executed on 2026-12-17.

| Check | Observed outcome |
|---|---|
| Submission provenance | The ZIP comment and independently rebuilt Git tree matched remote `60944554a341aa8bb71b81579d3c618e1328cba6` and tree `522c75773329d1651fcb09184b7df8c2d9e27ec7`. The remediation checkout uses that actual commit as its shallow base |
| Config resolution | The actual MonoGS loader opened all three restored RGB-D TUM configs and inherited their shared base. Checked sensor type, 5000 depth scale, 0.7 reference threshold and 150 mapping iterations |
| Python launchers | Core sources and generated MonoGS launchers for `reference`, `infrastructure`, `upstream`, `custom` and `mlp` compiled. The generated Taylor collection worker compiled. A subprocess test stub confirmed deterministic seed statements, fixed IDs, resolved config output, and failure propagation. These checks exercise generated source without CUDA |
| Paired summary | Both standard-library tests passed. They cover paired deltas, unavailable latency values, small-sample intervals, failed trials and missing trials. The default ablation command produced the requested 24-cell plan |
| Quantitative reanalysis | Recomputed Table III and Section V-C arithmetic. Independently evaluated the older A/B archive on 1,287,265 rows with NumPy 2.2.6 under CPython 3.12. The archived LGR weights and data are hash-pinned. See [replica_visibility_recheck.json](replica_visibility_recheck.json) |
| Historical Git artifact recovery | Read October opacity and density pilot summaries at `12d6b91`, including completed `fr1_desk` and `fr2_xyz` opacity runs. Retained file paths and blob IDs in `october_tum_archive.json`. The files are distinct from the December runs |
| Submitted checkpoint | SHA-256 `0640cde469bb725c9d5f339f09800a2923cb0734da860266700a8b18fe7b5247`. Inspected stored weights and metadata without loading PyTorch. The checkpoint has ten features, two 64-wide hidden layers and 4,929 trainable scalar weights/biases. Stored Spearman 0.5403989974 and bottom-20 recall 0.3503495763 match the rounded report. The holdout membership is not independently encoded in the checkpoint |
| Online smoke | Planned a two-arm `fr1_desk`, seed 0, 100-frame, 0.5 GiB run. The runner process exited before import completion with `ModuleNotFoundError: No module named 'torch'`. Both planned trial records were unavailable. No frames were processed and no CUDA result is present. See [smoke evidence](smoke_attempt.json) |
| System constraints | Windows NVIDIA CLI reported RTX 5070, driver 616.56 and 12,227 MiB. The restricted session denied starting Ubuntu WSL with `Wsl/E_ACCESSDENIED`. The visible WSL virtualenv contains Linux builds. The visible datasets are Replica and the TUM directories were absent. Direct shell clone failed DNS, so the submission came from its GitHub ZIP |
| Remaining runtime checks | Candidate installation, CUDA extension compilation, GPU test suite, TUM offline scoring against actual Taylor snapshots, active-pruning calibration and online ablation all remain pending |

CPU and source commands run from the remediation checkout:

```bash
python -m unittest discover -s tests -p test_regrading_runner.py -v
python -m py_compile run_experiments.py train_surrogate_weights.py train_ft_transformer.py regrading_offline.py
python scripts/check_reported_metrics.py
python scripts/regrading_online.py --scenes fr1_desk fr3_office --seeds 0 1 2 \
  --budgets 0.5 --modes reference infrastructure custom mlp --output benchmark_results/paired_ablation
```

The older Replica recheck requires the two original local run artifacts identified in its source and NumPy. These were read from the earlier project checkout, then independently scored and summarized. A causal test of map size versus FPS requires same-camera phase timing. The original archival runs alone cannot settle it.
