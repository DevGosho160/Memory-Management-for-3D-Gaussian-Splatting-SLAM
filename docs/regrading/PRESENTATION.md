# Presentation edits for the re-evaluation

The revised PowerPoint is generated from the original 30-slide deck. It retains the existing slide masters, charts, images, original mathematical content, and embedded recordings. The edited sequence is for a live walkthrough. The embedded recordings still reflect the original presentation and order.

| Original slide | Edit |
|---|---|
| 12, Research question | Moved immediately after the title. Presents the shared-controller comparison and distinguishes the two baselines. The metric equations remain. |
| 21–25, Results | Titles state the measured takeaway. The original graphics remain. |
| 29, Closing | Uses the existing slide to summarize the TUM system result and the mixed online policy result. |
| 7–9 and 18–19, Derivations and scoring details | Moved after the references as an appendix. Slide 14's controller math and slides 16 and 20 on Taylor/MLP training remain in the main talk. |

To generate an editable copy from the repository root, run:

```bash
mkdir -p benchmark_results
python scripts/revise_presentation.py benchmark_results/CSCE585-Reevaluation.pptx
```

For the walkthrough, introduce the budget controller and shared opacity step before explaining the two scorers. When discussing the memory graph, say **peak process allocation** and identify the lower-budget failures. For the policy comparison, point to the PSNR direction change. At 1 GiB, neither ranker triggered. Use the appendix if asked for derivations.
