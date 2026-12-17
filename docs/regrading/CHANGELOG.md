# Supplemental changelog

Changes are relative to the original submission `6094455`.

- **Reproducibility.** Added the root README, candidate dependency pins, 25 restored configuration files and a CPU-only configuration/checkpoint check. The submitted online runner, trainers and core SLAM/scoring sources match the original commit.
- **Evidence.** Preserved the transcribed report tables and the earlier Replica visibility recheck. Added summaries from six historical TUM process traces and a reproducible table of earlier Replica online runs and paired fixed-pose diagnostics.
- **Presentation.** Added a standard-library script that updates seven of the original slide XML files and slide order. The revised deck is delivered separately. The source PPTX remains the original.
- **Review materials.** Updated the six-item re-evaluation summary and added the English email draft. The validation log distinguishes CPU/source checks from GPU work.
- **Scope.** The earlier experimental runner, held-out scorer and online ablation scaffolding remain in the branch's history at `8d1f8d7`. The current review tip removes them from the submission diff. No extra training or GPU sweep was performed.

To inspect the exact supplement:

```bash
git diff --stat 6094455 HEAD
git diff 6094455 HEAD
```
