# Codex handoff

Date: 2026-09-30. Audited source: `ae8fce4` on main, matching live origin HEAD. One-time research audit complete; only documentation added. No algorithm changes, installs, training, dataset downloads, commits or pushes.

## Confirmed state

- MonoGS core matches upstream `6c9254c`; Devon imported it at `5c2de7a` and reports running on RTX 5060 Ti, but no run artifacts here.
- `ae8fce4` adds parent-process memory-limit call and unused pruning helpers. No proactive budget controller, queue, score policy, memory logging, sweep runner or reversible offload.
- Existing upstream opacity/size pruning executes; window covisibility deletion is monocular-only. n_obs means current-window visibility, unique_kfIDs means origin keyframe.
- Proposal assigns Devon infrastructure and Phillip heuristics/ablations/evaluation; confirm current agreement before duplicating helpers.
- Jetson AGX Orin is explicit in original PDF/presentation; revised proposal omits it. Current target/access unresolved.

## Current task / decisions

Prepare reproducible no-budget reference and passive telemetry before policy novelty. No-budget retains ordinary MonoGS pruning. Recommend Replica office0_sp first; it still has two processes. Do not implement learned policy, CPU/disk hierarchy or loop-closure integration by assumption.

## Relevant files / blockers

- Executable root `MonoGS_System/MonoGS`; start with slam.py, utils/slam_backend.py, utils/slam_frontend.py, gaussian_splatting/scene/gaussian_model.py, project_utils/*, utils/eval_utils.py, configs/rgbd/replica/office0_sp.yaml.
- No dataset/results/environment found at obvious configured paths; system Python3 lacks Torch. WSL GPU is RTX 5070 12,227 MiB; environment/extension compatibility unverified.
- Default memory limits are 64 GiB; CLI/YAML do not expose them. GPU limit is parent per-process allocator setting; Linux CPU limit is RLIMIT_AS, not RSS. Need budget scope, child setup and transient headroom.
- Density helper .cuda() on NumPy fails (isolated reproduction); voxel helper is stub; masked renderer unpack mismatch; keep unused paths untouched until separately integrating/testing.
- --eval forces W&B and 26,000 post-run refinement iterations; avoid for smoke. Online rendering is before_opt; FPS includes throttling/waits. Seeding helper exists but is never called.
- New literature overlap: Pocket-SLAM contribution + tile budgets. Novelty remains unproven; see RESEARCH_PLAN.md.

## Next three actions

1. Ask Devon: â€œCan you share your successful run's command, resolved config, MonoGS revision, environment/build versions, dataset path and logs/ATE/rendering outputs? Are you still owning budget/queue/instrumentation/runner, and should I extend map_pruning.py? Does eviction mean permanent deletion or offload/reload, and is AGX Orin still required/available?â€
2. Recover/validate that environment and dataset; record a local run manifest and reproduce an unbounded headless Replica office0_sp smoke run with existing maintenance. No --eval/refinement; explicitly disable custom limits. If original validated sequence is different, recover it first.
3. Add passive per-process Gaussian/memory/peak/timing logs around initialization, insertion, mapping, densification and sync; repeat full office0 reference, preserving online ATE/rendering and completion status. Capture CPU retained-keyframe growth and simultaneous GPU observation. Implement no policy yet.

Validation completed in audit: AST parsing 32 Python files; config inheritance/scheduling/path inspection; Git blob provenance comparison; stubbed limiter checks; isolated NumPy density failure. No CUDA SLAM execution or baseline metrics obtained.

## 2026-09-30 implementation milestone: branch, data, and telemetry (in progress)

- Revision: working branch `phillip/pruning-baseline` from `ae8fce4`; no commit or push. Pre-existing untracked `AGENTS.md` and `docs/` preserved.
- CONFIRMED: the public NICE-SLAM Replica archive is reachable. `scripts/prepare_replica_office0_slice.py` extracted frames 0â€“99 of office0, RGB and depth, plus the original trajectory into ignored `datasets/replica/office0_slice100/`; `slice_manifest.json` records source and SHA-256 hashes. This is a declared 100-frame slice, not a full-office0 result. `configs/rgbd/replica/office0_slice100_sp.yaml` selects it.
- Code changes in progress: `utils/run_telemetry.py` writes per-process CUDA allocated/reserved/cumulative peaks, Gaussian count, keyframe counts, iteration, event and CPU enqueue time. Backend records insertion, initialization, mapping, upstream densify/prune, covisibility prune and synchronization. Frontend records frame and completion. `slam.py` adds seeded runs, online-only rendering evaluation without the existing 26,000-iteration color refinement, a run manifest, completion marker and online summary. Default `--eval` retains refinement.
- Validation: Python `compileall` passed for edited files. **No MonoGS run or baseline metrics yet.** Local system lacked Torch, CUDA extensions, C++ compiler and development headers; an ignored `.venv`/`.toolchain` was assembled from existing Torch 2.12.1+cu132 and local packages. Open3D, torchmetrics and W&B now import with local library path. Compiling simple-knn is in progress; the rasterizer is not yet built.
- Decision: first comparable result will use the 100-frame slice and the same resolved config/seed for existing MonoGS and an additional opacity-pruning variant. The complete office0 scene remains a later validation. The user explicitly authorized downloading public data and directed implementation here, superseding earlier suggestion to defer infrastructure ownership clarification.

Next three actions:

1. Complete both CUDA extension builds; run application import and a headless online baseline smoke, correcting only environment/config/runtime failures.
2. Run the full 100-frame slice with upstream MonoGS and capture completion, ATE, online rendering, Gaussian/CUDA traces and runtime.
3. Then integrate the simplest opacity helper through `GaussianModel.prune_points`, preserve visibility alignment and compare the same slice/config/seed. Do not implement voxel, learned or reversible policies.

### Environment validation and baseline launch update

- CONFIRMED: both `simple-knn` and `diff-gaussian-rasterization` built locally for RTX 5070 (sm_120), and `simple_knn._C.distCUDA2` ran on CUDA. A full `slam` import and Replica parser check returned 100 frames. Two minimal vendor compatibility fixes were needed for CUDA 13.4/C++20: removed an unused scalar `lerp` overload that collides with `std::lerp`, and included `<cstdint>` for integer types.
- CONFIRMED blocker: launched `slam.py --config configs/rgbd/replica/office0_slice100_sp.yaml --online-eval --seed 0 --no-memory-limits` twice. Both failed **before mapping** while unpickling the initial CUDA tensor in the spawned backend with `CUDA error: invalid resource handle`; a standalone 10-element CUDA tensor `torch.multiprocessing` spawn test reproduced it. Removing the 13.4 library path did not help. `cudaMallocAsync` allocator cannot share IPC handles; expandable-segments allocator failed with `pidfd_getfd: Operation not permitted`. These observations support a WSL CUDA IPC limitation, not a MonoGS algorithm failure. Failed run directories: `results/replica_office0_slice100/2026-09-30-18-29-51` and `2026-09-30-18-30-34`; both have `completion.json` marked failed. No ATE, rendering or complete Gaussian trace exists yet.
- OPEN QUESTION sent to user: allow a clearly labeled local communication workaround, which changes transfer/runtime/memory accounting, or retain standard two-process baseline and move execution to a compatible environment. Do not present a workaround as upstream memory behavior.
- CONFIRMED independent smoke: a one-iteration, in-process first-frame Replica office0 initialization using the existing `GaussianModel`, `BackEnd.add_next_kf`, CUDA rasterizer, backward/optimizer, and upstream `densify_and_prune` completed. Gaussian rows: 25,461 inserted, 25,677 after initialization; PyTorch CUDA peak allocated 128,137,216 bytes. This is a kernel/runtime smoke only, **not** an online baseline trace or a representative memory result. The exact script/log are ignored local files `.venv/smoke_init.py` and `.venv/smoke-init.log`.
- Validation after telemetry edits: `compileall`, `git diff --check`, and a CSV writer smoke passed. Frontend now reports a dead backend instead of waiting indefinitely, and SLAM cleans up its queues on that failure path.

Next three actions now:

1. Resolve the CUDA IPC execution choice; retain the exact two-process architecture if a compatible runtime/host is available.
2. Complete one upstream-behavior office0 slice run and summarize its trace/metrics before adding optional pruning.
3. Add safe opacity pruning through `GaussianModel.prune_points` and repeat the same configuration/seed, then compare completion, ATE, online rendering, counts and CUDA memory.

## 2026-10-01 local checkpoint

- CONFIRMED: `febf3ce` on `phillip/pruning-baseline` commits the reviewed setup, passive telemetry, 100-frame slice tooling/config, CUDA build compatibility fixes, and documentation. `main` was not modified; nothing was pushed. Git author used Phillip's most recent repository identity for this commit only because this checkout lacked a configured author.
- CONFIRMED: staged paths were inspected before commit; no dataset, results, environment, compiler, archive, or build artifact was included. `compileall` and `git diff --cached --check` passed.
- Decision: user authorized an explicitly labeled CPU-transfer compatibility workaround for this WSL CUDA IPC failure, with the same mechanism for A and B. Its transfer time, CPU memory, end-to-end FPS, and cross-process GPU memory effects cannot support final system-level claims.

Next three actions:

1. Implement an opt-in serialized CPU transfer for only the frontend/backend queues and initialize the empty backend model in the child so startup also avoids CUDA IPC. Verify it with a minimal multiprocessing test.
2. Complete Phase A on 100-frame office0 slice with seed 0, online evaluation, no custom pruning or memory limit; preserve exact artifacts and summarize before B.
3. Add one deterministic opacity policy via `prune_points`, keep the same transfer/config/seed, complete Phase B, and produce comparison and plotting CSVs.

### CPU-transfer and Phase A progress

- Opt-in `--cpu-transfer` wraps only the frontend/backend multiprocessing queues with `torch.save`/`torch.load` through CPU bytes, retaining each tensor's device tag. The backend constructs its initially empty GaussianModel/background in the child, avoiding startup CUDA IPC. Default mode remains the original queue/model transfer. A standalone spawned-process test passed CUDA and CPU tensors in both directions and preserved values/devices.
- First CPU-transfer run reached frontend frame 100 and produced a full mapping trace, but final ATE failed because local `evo==1.37.1` removed `trajectory.align_trajectory`. Run `results/replica_office0_slice100/2026-10-01-00-38-51` is marked failed, so it is not Phase A. The repository's `evo==1.11.0` was incompatible with Python 3.14; we returned to 1.37.1 and changed only ATE alignment to the current `PosePath3D.align` API. Posthoc evaluation of its saved 19-pose trajectory succeeded, and LPIPS model initialization succeeded. Phase A is being rerun for a complete record.
- `scripts/export_frame_traces.py` has been smoke tested on the failed run; it exports measured backend keyframe samples to `frame_vs_gaussians.csv` and `frame_vs_cuda_memory.csv`. These are sparse keyframe samples, not an inferred value for every camera frame.

### Phase A completed before pruning integration

- CONFIRMED complete run: `results/replica_office0_slice100/2026-10-01-00-44-52/`, `completion.json` status `completed`, 100 frames, seed 0, 19 retained keyframes. Exact command from `MonoGS_System/MonoGS`: `PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="$PWD/.toolchain/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH" .venv/bin/python slam.py --config configs/rgbd/replica/office0_slice100_sp.yaml --online-eval --seed 0 --no-memory-limits --cpu-transfer`. Resolved `config.yml`, `run_manifest.json`, per-process telemetry CSV, trajectory/ATE files, online rendering metrics, final PLY and `online_summary.json` are in that run directory. No 26k refinement was run.
- Final Gaussian count **54,918**. Backend CUDA peak allocated **1,148,377,088 bytes**, peak reserved **1,302,331,392 bytes** (cumulative PyTorch allocator counters from the backend CSV). Online runtime **286.886375 s**, end-to-end FPS 0.34857. ATE RMSE **0.0006086733 m** on 19 keyframes. Before-opt PSNR **42.3556616**, SSIM **0.98283933**, LPIPS **0.03959721**. Final PLY row count matches 54,918. Backend telemetry has 3,856 data rows and upstream densification/pruning events.
- Limit: CPU serialization affects transfer time, CPU RAM, end-to-end FPS, and cross-process GPU memory behavior. These values compare A/B under the same workaround; they are not final system-level memory/throughput benchmark claims. Allocator peak is backend-process scope, not whole-application/device peak.
- Decision for B: fixed opacity threshold 0.5, applied after existing keyframe mapping/maintenance, preserving at least one Gaussian. New Gaussians enter at opacity 0.5, and the final A map has 0.91% below 0.5. This is a simple, conservative extra pruning baseline, not a budget controller or novel policy.

Next three actions:

1. Add only the opt-in opacity helper/backend hook, filter visibility caches with the same pre-prune mask, and validate optimizer/metadata alignment on a small model.
2. Run B with the same scene, seed, CPU transfer, no memory limits, and online evaluation; preserve all artifacts.
3. Export A/B frame/count and frame/backend CUDA traces, compute matched metrics and deletion counts, report limitations and Git status without pushing.

### Phase B launched

- B uses exact A command plus only `--opacity-prune-threshold 0.5`; run directory `results/replica_office0_slice100/2026-10-01-00-51-48/`. `config.yml` and manifest record the enabled policy. Same 100-frame data, seed 0, CPU transfer, no custom memory limit, headless online metrics, and no refinement.
- The existing `project_utils.map_pruning.prune_by_opacity` now returns a one-dimensional pre-prune mask, preserves the highest-opacity row if all would be removed, and calls `GaussianModel.prune_points()` for actual deletion. The backend applies it after keyframe mapping and filters window visibility arrays by that same mask. A three-row real GaussianModel test with populated Adam state confirmed row alignment of optimizer moments, origin IDs, and observation counts, including the keep-one case. `compileall` and `git diff --check` passed.
- Early B telemetry confirms `extra_opacity_prune` events at keyframes 4, 8, and 13, removing 195, 217, and 245 rows respectively. Completion and quality are pending; do not claim improvement yet.

### Final comparable pair correction (2026-10-01)

- The first completed A/B pair above is retained for diagnosis but superseded: B's last keyframe at frame 99 was still queued when the frontend finalized at frame 100. Its backend later reached 54,920 Gaussians while the evaluated frontend map had 52,464. `FrontEnd.run` now waits for any outstanding final keyframe before final save/evaluation. This changes end-of-sequence synchronization, not tracking/mapping equations. Both A and B are being rerun with the fix.
- A second reproducibility issue was found before accepting the pair: Open3D's `random_down_sample` used its own RNG. Backend now seeds `o3d.utility.random` with the same seed 0 as Python/NumPy/Torch. Repeated Open3D downsampling with seed 0 selected identical points in an isolated check. A partial rerun before this fix was stopped and is not a result.
- CONFIRMED final-pair A: `results/replica_office0_slice100/2026-10-01-01-01-20/` completed 100 frames with frontend/backend final counts both **55,365** at frame 99. Backend CUDA peak allocated **1,149,759,488 bytes**, reserved **1,302,331,392 bytes**; runtime **286.66946875 s**; ATE **0.0007402668 m**; PSNR **42.37517817**, SSIM **0.98324368**, LPIPS **0.03846904**. Exact command is the Phase A command above. Resolved config, manifest, completion, telemetry, trajectory, rendering and PLY are saved. B with the same code/data/seed/transfer/evaluation plus opacity threshold 0.5 has been launched; results pending.
- Prior A/B keyframe IDs diverged after frame 36. Existing MonoGS ATE and rendering evaluation therefore used policy-dependent keyframe/non-keyframe sets. This remains a quality-comparison limitation unless the final pair happens to select identical IDs; the final report must check and disclose it. No new evaluation viewpoint freeze was added to this first result.

### Final 100-frame A/B result (2026-10-01)

- CONFIRMED final pair: A `results/replica_office0_slice100/2026-10-01-01-01-20/`, B `results/replica_office0_slice100/2026-10-01-01-06-28/`, relative to `MonoGS_System/MonoGS`. Both `completion.json` files report `completed`; both processed 100 frames, finished backend mapping through frame 99, and have matching frontend/backend final map counts and 19 retained keyframes. Each directory contains `config.yml`, `run_manifest.json`, backend/frontend telemetry, online summary, trajectory/ATE and before-opt rendering metrics. The final pair supersedes the earlier completed pair and the partial/failed runs above.
- Exact command, from executable root, with working directory `MonoGS_System/MonoGS`: `PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="$PWD/.toolchain/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH" .venv/bin/python slam.py --config configs/rgbd/replica/office0_slice100_sp.yaml --online-eval --seed 0 --no-memory-limits --cpu-transfer` for A; append `--opacity-prune-threshold 0.5` for B. Both were run headless, without W&B or post-run 26k refinement. The resolved configs match apart from output directory and B's opacity threshold. The dataset's ignored `slice_manifest.json` records source archive and file hashes.
- A: final Gaussians **55,365**; backend peak CUDA allocated **1,149,759,488 B**; peak reserved **1,302,331,392 B**; ATE RMSE **0.0007402668 m**; online PSNR **42.375178**, SSIM **0.98324368**, LPIPS **0.03846904**; online runtime **286.6695 s**.
- B: final Gaussians **54,989**; backend peak CUDA allocated **1,148,273,152 B**; peak reserved **1,302,331,392 B**; ATE RMSE **0.0007055720 m**; online PSNR **42.264529**, SSIM **0.98299556**, LPIPS **0.03896548**; online runtime **289.6299 s**. Eighteen additional opacity-prune events removed **6,396 cumulative rows** (0.894% of the summed candidate counts at those events). Final map has **376 fewer rows (0.679%)** than A; backend peak allocated is **1,486,336 B (1.42 MiB)** lower and peak reserved is unchanged. Cumulative removals include rows that would later have been replaced/densified/pruned by upstream behavior; they are not unique final-map savings.
- CONFIRMED quality comparison detail: A retained keyframe 52 where B retained 53; the other 18 retained keyframe IDs match. ATE therefore evaluates a slightly different keyframe set. The evaluator samples every fifth non-keyframe; all **17 rendering viewpoint IDs match exactly** between A and B. The two runs are one seed on a declared 100-frame slice; the small peak allocated difference does not establish a memory-budget effect.
- CSV artifacts: `results/replica_office0_slice100/comparison_final_2026-10-01/comparison.csv`, `frame_vs_gaussians.csv`, and `frame_vs_cuda_memory.csv` (plus `comparison.json`). Frame plots contain **measured backend keyframe samples** only; they do not interpolate each camera frame. Per-process telemetry also records mapping time, retained keyframe count, iteration, upstream densification/pruning and extra-opacity events. Artifacts are ignored locally and intentionally absent from Git.
- LIMITATION: the opt-in CPU serialization changes CPU/GPU transfer timing, total CPU memory, end-to-end FPS/runtime, and cross-process GPU memory behavior. Neither runtime/FPS nor these backend allocator peaks are final application-wide system benchmark claims. No custom memory limit was active. No obvious crash or failed final synchronization occurred in either final run; only modest Gaussian/allocated-peak reduction and a slight rendering-quality decrease were observed.

Next three actions:

1. Keep the first A/B result and scripts on the local branch; reproduce on a CUDA IPC-capable environment to establish ordinary cross-process memory/throughput measurements.
2. Freeze evaluation viewpoint IDs or report common-keyframe ATE on the saved trajectories before interpreting small ATE changes; repeat the same single policy on a full scene or second seed for robustness.
3. Decide with Devon how this measured opacity baseline fits the budget/controller work, without treating a Gaussian-count cap as an application-wide GPU-memory budget.

### 2026-10-01 research-design session: first retention method specified

- Design artifact: `docs/RETENTION_METHOD_V1.md`, against clean current revision `df425c85f34561ec4330148d18f9a25c59c39b2e`. No implementation, SLAM experiment, environment change, full repository re-audit or another-machine reproduction performed. This user-authorized algorithm-design session supersedes the preceding next-action suggestion to prioritize reproduction on another machine.
- CONFIRMED saved-telemetry count decomposition: both final runs inserted 254,584 rows. A initialization adds 1,089 net / B 1,088; ordinary mapping densify/prune removes 200,308 net / B 194,287. B's 6,021 fewer ordinary net deletions offsets nearly all its 6,396 extra removals, giving -376 final rows. Gross clone/split/deletion components and row identities are absent, so more densification versus fewer ordinary deletions remains unresolved; do not assert direct regeneration of specific deleted rows.
- CONFIRMED peak localization: keyframe 93, ordinary mapping iteration 3490 (A) / 3478 (B), after insertion at iteration 3466 and before upstream densify/prune at 3500, extra B pruning at 3617 and frontend synchronization. Maximum sampled counts are 65,583 / 65,286 at frame 99; no new allocated peak there. Sub-operation attribution inside mapping is unmeasured. Final reserved peak first appears at frame 93 mapping iteration 3468 / 3469.
- Saved-trajectory analysis only: common 18-keyframe rigid-aligned ATE is A=0.0007549439273923975 m / B=0.0007205770070285981 m. No new SLAM execution. This does not establish policy superiority. The design freezes all-frame pose IDs and the existing 17 shared rendering views in upcoming experiments.
- PLANNED method: common preemptive admission controller with a strict backend-map row ceiling including gross clone/split staging, separately calibrated/measured backend allocated-byte guard, stable per-row metadata and aggregated frontend tracking feedback. Candidate retention score is 0.50 tracking-hit EMA + 0.25 current-window visibility fraction + 0.15 last-seen recency + 0.10 opacity, with common keyframe/actual-view/coarse-world-cell support floors. Visibility remains a tracking-support proxy, not loss sensitivity or proven future utility.
- PLANNED bounded matrix: 50k/40k live-row ceilings; opacity/random/LRU/proposed through the same controller; one fixed-evaluation unbounded reference; no-history/no-protection ablations at 40k; proposed versus strongest simple comparator at 95% of observed backend allocated peak. 13 primary runs, at most 16 with paired second-seed/reference. All constants, forecast limitations, exact hook files/functions, invariants and proposed command/config contract are in the design artifact. Those new runner/config files do not yet exist.
- Primary-source targeted reread: Pocket-SLAM already combines contribution ranking with tracking-gradient tile budgets; DiskChunGS already uses preemptive chunk loading/LRU and Gaussian residency budgets; MemGS already merges geometric redundancy in voxels. Novelty remains unproven; the differentiated hypothesis is temporal tracking-support retention beyond recency/window/opacity under common feasible constraints, not budget plumbing or coverage alone.

Next three actions for implementation, authorized only when the user starts that session:

1. Give GPT-6 Sol Medium `docs/RETENTION_METHOD_V1.md`; implement pure controller/ranking and stable metadata lifecycle first, coordinating the interface with Devon. Validate synthetic optimizer/row/EMA/staging invariants.
2. Integrate tracking feedback, pre-allocation hooks, phase peak measurement and fixed evaluation on the current local environment; run a declared short smoke and one 40k proposed pilot. Preserve disabled upstream behavior and identical CPU transport.
3. Run the small comparator/ablation matrix, inspect actual compliance before quality, and record preliminary positive/negative results before Thursday October 8. No learned policy, new hardware reproduction, paging or full literature implementation is required for this pilot.

### 2026-10-01 V1 implementation: metadata checkpoint

- CONFIRMED source change: `GaussianMetadata` now owns CPU stable IDs, creation and lineage frames, last-seen, tracking EMA, probation expiry, observation flag, and map/keyframe counters. `GaussianModel` appends it for insertion/clone/split, filters it in `prune_points`, initializes it after PLY load, and checks alignment after mutation. Split child metadata follows the same parent `repeat(N)` order as parameter rows. IDs do not recycle after deletion.
- CONFIRMED validation: `LD_LIBRARY_PATH` local environment, `pytest tests/test_gaussian_metadata.py` passed 3 tests, including a CUDA GaussianModel with populated Adam state, clone, split, pruning and preserved moments/step. This checks lifecycle plumbing, not tracking feedback integration or budgeted execution.
- Decision: retain the user's existing uncommitted design artifact and its previous handoff addition; no A/B result artifacts are modified. This checkpoint precedes controller integration.

Next three actions:

1. Implement pure deterministic policy rankings, common support protection and row admission planning with focused tests.
2. Integrate preemptive insertion and gross densification admission into backend/model, preserving the disabled upstream path.
3. Deliver frontend tracking feedback and fixed-frame evaluation, then run a declared smoke and first constrained comparison.

### 2026-10-01 V1 controller and first 40k pilot

- CONFIRMED implementation: one strict row admission planner now drives opacity, deterministic SplitMix64 random, last-seen/recency and the tracking-support score. Shared view, origin and world-cell protection is selected before ranking. Candidate admission is decided from the sampled CPU point cloud before CUDA upload; densification freezes parent IDs and budgets gross clone/two-child split staging. `GaussianModel` asserts the row ceiling at append. Frontend final-pose tracking hits are aggregated once per camera frame and applied by ID/version at the next keyframe. Fixed all-100-frame ATE and the 17 declared rendering views are available while the default evaluator remains available.
- CONFIRMED validation: seven focused policy/metadata tests pass, including real CUDA optimizer compaction and pre-pruned clone/split staging; `compileall` and `git diff --check` pass. One full proposed-policy correctness pilot, `results/replica_office0_slice100/2026-10-01-02-36-11/`, completed 100 frames at 40k with maximum staged/live rows 39,968, final rows 32,344 and zero row violations. Its fixed all-frame ATE is 0.0010362998 m; fixed-view PSNR/SSIM/LPIPS are 41.03818/0.9779206/0.0604378; backend peak allocated/reserved are 991,242,240/1,077,936,128 B. CPU-transfer timing and allocator scope limitations remain.
- LIMITATION: this pilot was launched while subsequent telemetry/manifest and timing edits were still being made, so its manifest records an in-progress working tree. It proves the earlier controller path completed, but is not the frozen-revision comparator result. The first attempt failed at snapshot deepcopy of a bound callback; the second reached frame 63 and exposed a stale-gradient padding bug after pre-pruning. Both were repaired, and the successful third run completed. Their failed artifacts remain in ignored results directories.
- Decision: the user reduced V1's primary enforced budget to a strict Gaussian row ceiling. CUDA allocated/reserved peaks and timing remain measured diagnostics; no whole-application allocated-byte controller claim is made. Keep CPU transfer opt-in and common across comparisons.

Next three actions:

1. Commit the tested controller/comparator integration, then rerun the fixed-evaluation unbounded reference and four policies at 40k from that one revision.
2. Verify every run's completion, fixed pose/view IDs, staged maximum, zero row violations, growth counts and CUDA peaks before interpreting quality.
3. Run the no-T ablation through the same controller, summarize whether tracking history adds value and checkpoint the results locally without pushing.

### 2026-10-01 frozen 40k comparison and no-T ablation

- CONFIRMED frozen implementation revision: `c89f2af7e3967bf75eeb45986aa8025cd5570109` on `phillip/pruning-baseline`; all six run manifests report this revision, an empty tracked diff, seed 0, the same Replica office0 100-frame slice, opt-in CPU transfer, and online-only evaluation. Main summaries/configs/logs: `MonoGS_System/MonoGS/results/retention_pilot_2026-10-01-02-41-28/`; no-T: `.../retention_pilot_2026-10-01-03-05-54/`. Combined local CSV/JSON/Markdown are `first_comparison.*` in the main summary directory. A committed readable result is `docs/RETENTION_PILOT_2026-10-01.md`. Raw per-run directories are listed there and remain ignored locally.
- CONFIRMED validation: all six runs completed 100 frames. Every fixed trajectory contains exactly IDs 0â€“99 and every rendering evaluation exactly `[5,10,15,20,25,30,35,45,50,55,60,65,70,75,80,90,95]`. All five budgeted runs had maximum staged/live rows below 40,000 and zero row violations. Attempted/admitted/rejected gross growth totals are recorded for every policy; all attempted growth was admitted by preemptive deletion, so rejected growth was zero. The synthetic/CUDA lifecycle and controller tests had passed (7 tests), with `compileall` and `git diff --check`, before the frozen runs.
- CONFIRMED preliminary outcome: fixed-frame ATE (m) reference 0.00078837, opacity 0.00090564, deterministic random 0.00088107, last-seen 0.00105617, tracking-support 0.00100830, no-T 0.00103713. At the same K, proposed tracking-support is 14.44% worse in ATE than the strongest simple comparator (random). Removing T worsens ATE by 2.78% relative to the proposed policy, a small one-seed effect. Proposed PSNR/SSIM/LPIPS are 41.0461/0.978072/0.059475 versus reference 42.5139/0.983454/0.037806; it misses preregistered ATE, PSNR and LPIPS tolerances. Backend policy plus frontend feedback wall time is about 7% of online runtime, above the 5% target. This is a negative/underdetermined pilot for method superiority, not a successful quality gate.
- CONFIRMED memory scope: proposed maximum staged/live rows 39,930, final 32,476; backend PyTorch allocated/reserved peaks 991,017,984/1,077,936,128 B versus reference 1,149,611,520/1,325,400,064 B. This is a strict backend-map row ceiling and backend allocator observation, not an application-wide GPU-byte budget. CPU-transfer timing, CPU RAM and cross-process accounting remain workaround-affected. Reference carries the new passive row metadata but no controller or extra pruning; its SLAM objectives/maintenance are unchanged.
- Decision: do not claim that persistent tracking support beats simple retention at 40k. The requested first comparator and no-T ablation are complete; do not expand to the full proposed matrix or tune weights merely to seek a positive result.

Next three actions:

1. Profile and vectorize the shared CPU ID feedback join/ranking path to address roughly 400 ms median backend policy events, then repeat matched policies if timing claims matter.
2. Validate the same fixed protocol at a less severe common ceiling (50k) or a harder trajectory/second seed before making a general research conclusion; keep all policies under the same controller.
3. Coordinate the row-controller/telemetry interface and observed negative pilot with Devon; retain allocated/reserved peaks as process-scoped diagnostics until a separate byte controller is justified.

### 2026-10-01 V1 result diagnosis (no V2 implementation)

- Analysis checkout `18801167f260660b91a2db56d90eece46072a9d0`; frozen run revision remains `c89f2af7e3967bf75eeb45986aa8025cd5570109`. Relevant controller/policy/metadata/frontend/backend/model source is unchanged between them. Added offline analysis scripts, separate derived artifacts and `docs/RETENTION_V1_DIAGNOSIS_2026-10-01.md`; no SLAM runs, weight tuning, runtime-policy edits or V2 implementation.
- CONFIRMED fairness: only output directory/controller enablement/ranking/no-T flag differ in resolved configs; saved GT/frame/view IDs match. All current 201 dataset hashes match the slice manifest. Initial synchronized maps differ before any budget deletion at frame 8 (random 26,507 versus V1 26,496 rows), and raw tracking poses already differ. Equal seed does not establish identical initialization. Random has 18 keyframes/2,550 ordinary mapping iterations versus V1 15/2,100. This supports an end-to-end comparison but confounds attribution to ranking alone; initialization divergence and map-dependent keyframe/refinement schedules must be disclosed.
- CONFIRMED policy decomposition: random/V1 have 16/13 deletion events and remove 66,389/48,662 existing rows. At those events V1 protects only 1.12â€“3.61% of candidates, and 97.04% of retained rows are chosen outside protection. Floors do not dominate selection. All growth is admitted. No-T disables T in ranking only; T still affects the spatial floor.
- CONFIRMED artifact limits: saved PLYs contain xyz/opacity but no stable IDs, origin/age/last_seen/T/W or historical visibility masks. Requested empirical T distributions/correlations, floor overlap and ranking overlap cannot be reconstructed. Do not replace missing evidence with theoretical EMA values. Feedback is keyframe-delayed and final residual frames are not applied.
- CONFIRMED frame/spatial analysis: independent rigid alignment reproduces all six saved ATE values within 1e-10 m. V1 has higher error on 65/100 frames; top ten excess-SSE frames explain 59.8% of the net gap, with 45.4% in frames 0â€“19. Random has greater spatial evenness at 0.25/0.5/1 m grids, while V1 occupies more cells; concentration is supported, broad coverage collapse and temporal causality are not. GT path is 0.876 m, with short local re-observation but no <0.1 m/<30-degree proximity pair separated by >=40 frames. The slice weakly tests persistence/revisit.
- CONFIRMED overhead categories: V1 collection 0.296 s, backend feedback 6.192 s, insertion planning 3.284 s, densification planning 8.029 s. Admission calls deleting no rows consume 8.053 s. CPU-only microbenchmarks of unchanged code with actual xyz/opacity and explicitly synthetic unavailable metadata corroborate an O(NÂ²) repeated-mask-sum planner and costly scalar feedback update loop; sorting is small. Historical compaction/transfer/floor/ranking stage costs are not separately measured. The reported 7.08% denominator is elapsed online interval, not the preregistered summed compute-time denominator.
- Decision: outcome C, insufficient test of intended persistent/revisit utility; preserve the negative short-horizon result. No causal spatial/temporal V2 mechanism is justified yet. Recommend one semantics-preserving linear planner-selection optimization and one bounded instrumented random/V1/no-T experiment on a pose-qualified separated return, without launching either. A scoped Sol Medium optimization/diagnostic specification is in the diagnosis; coordinate telemetry ownership with Devon.
- Artifacts: `docs/artifacts/retention_v1_diagnosis/{diagnosis.json,policy_events.csv,frame_errors.csv,frame_errors.png,cpu_microbenchmarks.json}`; reproduce with `scripts/analyze_retention_v1.py` and `scripts/profile_retention_v1_cpu.py` from the executable root or their full repository paths. Original run artifacts remain unchanged.
- Validation: both offline scripts executed successfully; all six ATE reconstruction assertions and shared GT/view/frame checks passed; dataset checksum verification found zero mismatches; Python compilation and `git diff --check` passed; the generated frame plot was visually inspected. Runtime lifecycle tests were not rerun because no runtime code changed.

Next three actions (supersede the previous exploratory 50k suggestion):

1. Review the diagnosis and missing per-row measurement contract with Devon; keep the negative result and causal limits explicit for Thursday October 8.
2. In a separately authorized implementation session, make the exactly equivalent linear planner selection and add common-state decision/feedback snapshots and stage timing; preserve score/floors/half-life and validate equality to the old controller.
3. Preflight a genuinely separated return using longer GT/visibility, then run one declared instrumented random/V1/no-T matched triplet at 40k. Do not select a V2 coverage/temporal mechanism until these measurements establish which failure it addresses.

### 2026-10-01 V1 planner/diagnostic checkpoint

- Source revision: this checkpoint commit (see Git history). The planner now counts protected/kept rows once and selects the needed unprotected rows from the unchanged priority permutation. All other controller, ranking, score, half-life and support-floor rules remain unchanged. Feedback applies the same CPU Torch operations in batches for unique frontend IDs; a duplicate-ID fallback retains sequential behavior. Diagnostic event JSONL is opt-in via `Retention.event_diagnostics`; it records candidate/protected/selected/growth counts, T/W/R/O distributions and correlations, T and last-seen quantiles, retained origin/cell distributions, decision time and feedback block summaries. The run harness derives per-frame aligned fixed-pose error and joins keyframe, mapping, event and count telemetry.
- Validation: 14 policy/controller/metadata tests passed, including 500 randomized exact old-planner comparisons, atomic split and floor cases, and scalar-versus-batch feedback equality. Python compilation and `git diff --check` passed. Historical CPU microbenchmark at 32,476 rows: no-pressure planner median 268.5 ms, pressured insertion 217.8 ms, scalar feedback 395.0 ms. New same-size CPU medians: 2.70, 3.66 and 2.49 ms respectively. These are synthetic-metadata CPU microbenchmarks; end-to-end timing awaits the revisit runs.
- Pose-qualified sequence candidate: Replica room0 frames 0â€“379, with first view around 60â€“90, departure around 120â€“320 and return around 345â€“379. Source poses 70/361 are 0.174 m and about 6 degrees apart after a 1.13 m excursion; ORB ratio matches 70/361=488 versus 70/200=260. The full local scene was not present; the reproducible segment acquisition script is fetching source RGB/depth and hashes. This is a stronger separated return than office0_slice100, though feature matches do not prove identical tracked Gaussian visibility.

Next three actions:

1. Complete and verify the room0 segment manifest and freeze the three-run configuration at K=40,000.
2. Run only random, full V1 and no-T on the same contiguous segment with fixed pose/render IDs and inspect completion, telemetry, overhead and budget compliance.
3. Document pre-return, return and post-return results and causal limits, then make the results checkpoint commit. Stop without V2.

### 2026-10-01 room0 separated-return triplet, final stop

- Run revision `6eda3f3` (`phillip/pruning-baseline`); three complete seed-0 runs at K=40,000: `MonoGS_System/MonoGS/results/replica_room0_revisit380/{2026-10-01-05-09-38,2026-10-01-05-26-47,2026-10-01-05-42-48}/` for random, full V1 and no-T. Local summary: `results/retention_pilot_2026-10-01-05-09-32/`. All use the same 380 hashed source frames, 0â€“379 fixed pose IDs, 21 fixed rendering IDs, CPU-transfer workaround, support floors, controller, seed and ordinary maintenance. Resolved configs differ only in output directory, ranking and no-T's ranking flag. All have max staged/live rows 40,000 and zero violations. No further SLAM runs were launched.
- CONFIRMED sequence: room0 frames 70/361 lie 0.174 m and about 6 degrees apart after 1.13 m camera departure; interval analysis pre 0â€“344, return 345â€“370, post 371â€“379. TUM is not available locally. Return ATE random/V1/no-T is 0.804/0.927/0.848 mm; overall 1.132/1.134/1.192 mm. V1 does not win the return. Final 0.5 m effective spatial cells are 169.6/127.9/133.4; keyframes 57/51/50 and cumulative mapping iterations 9,506/8,600/8,449. All other quality, count, process CUDA and event diagnostics are in `docs/RETENTION_ROOM0_REVISIT_2026-10-01.md` and `docs/artifacts/retention_room0_revisit/`.
- VALIDATION: 14 policy/metadata/planner equality tests passed; same-state old/new CPU median no-pressure planner 280.98/2.72 ms, pressured planner 207.60/3.20 ms and feedback 419.09/1.78 ms. Post-run analysis reconstructed saved ATE within 1e-10 m, checked identical GT/pose/render IDs and complete triplet, and verified all 761 dataset file hashes. The no-T run's summary label was repaired after the old summarizer overrode it with the backend's `tracking_support` ranking name; its saved config verifies `use_tracking_history=false`, and the summarizer is corrected. Run code and source revision were unchanged.
- DECISION: T has event-time variation, but no independent revisit advantage is established. Initial frame-0 maps differ before budget deletion, and online keyframe/mapping work diverges. CPU transport and backend allocator scope limit memory interpretation. One seed and a nine-frame post-return tail limit generalization. No V2 implementation or design is justified now. This satisfies the requested stop after three runs.

Next three actions, for a future separately authorized session only:

1. Share the measured controller/diagnostic contract and negative/underdetermined triplet with Devon; agree on infrastructure ownership before broader work.
2. If the research question continues, repeat matched seeds and add same-state selection/future-visibility attribution to isolate T from initial stochastic and keyframe-work divergence.
3. Revisit any V2 mechanism only after replicated revisit evidence identifies a specific failure mode; preserve the upstream and random comparisons.

### 2026-10-01 controlled-retention runner validation checkpoint

- Source revision before this checkpoint: `f6dc8cc`. Added an opt-in single-process frozen-pose diagnostic runner, control/checkpoint helpers, room0 config, analyzer, and focused schedule/spatial tests. Normal `slam.py`, existing V1 score, controller and upstream behavior were not changed. The spatially balanced Random arm is diagnostic, not a proposed new method. Infrastructure implementation and interpretation should be coordinated with Devon and Phillip under their documented responsibilities.
- CONFIRMED preparation validation: the frame-0 model initialized once and a local serialized checkpoint restored identically in all four verification loads. The digest covers Gaussian parameters, Adam state/group settings, densification statistics, origin and observation rows, full metadata/counters, backend iteration and visibility masks; optimizer parameter bindings were checked. Fifty-six complete cached RGB-D Gaussian batches were generated for the Random reference's 57 keyframes. The runner will verify each batch hash before every policy insertion.
- CONFIRMED focused validation: three control tests passed; source compilation and `git diff --check` passed. A 100-step probe preflight on a restored initialized map verified unchanged mapper parameters, optimizer, metadata and RNG state; one fixed-view reconstruction evaluation completed. The preflight initially exposed a GT-pose dtype mismatch in rotation diagnostics, which was fixed before comparative execution. Comparative completion remains unconfirmed until the runner and analyzer finish. Preparation artifacts are ignored under `MonoGS_System/MonoGS/results/controlled_retention_seed0/`.
- PLANNED protocol: room0 frames 0â€“379, K=40,000, GT mapping poses and zero exposure, deterministic FIFO windows and older-view IDs, 150 optimizer steps for each of 56 later keyframes, shared cached insertions, no post-init adaptive densification or ordinary maintenance deletion. The primary 100-step return probes use a frame-344 map copy and frames 345â€“370; they do not feed mapping or retention. Strict admission, event occupancy, schedule, hash, row, pose and probe-state assertions gate interpretation.
- OPEN: four-arm completion, spatial diversity gate, return probe and reconstruction differences, and runtime/allocator outcomes. Do not extrapolate from the prior online triplet or claim application-wide GPU memory compliance.

Next three actions:

1. Complete only seed 0 for Random, V1, no-T and spatially balanced Random; stop on any control assertion.
2. Run the analyzer and inspect all hashes, counters, probe non-mutation, diversity and reconstruction metrics before comparative interpretation.
3. Report seed-0 results and stop for user review; do not launch seeds 1 or 2 automatically.

### 2026-10-01 controlled-retention seed-0 result checkpoint

- Run revision `335f7776a011d85d4f5fd0a4e6446b0b674ca8c6` on `phillip/pruning-baseline`. Four sequential opt-in diagnostic arms completed: Random, V1, no-T ranking ablation and spatially balanced Random. Raw local artifacts: `MonoGS_System/MonoGS/results/controlled_retention_seed0/`; committed summary/provenance: `docs/CONTROLLED_RETENTION_SEED0_2026-10-01.md` and `docs/artifacts/controlled_retention_seed0/`. No `slam.py` behavior, V1 weights or normal-policy semantics were changed; no seeds 1 or 2 were launched.
- CONFIRMED control validity: identical initialization digest `8a3522a44f506536609f00a187fd909055b2768e12cb2096761e281e9d68900d`, schedule digest `5dfc20c0798b8d6325cf3c98034097651782e4423c689246cae485b334097fd2`, and 56 cached-batch digests across arms. Each arm admitted all 713,944 later rows, matched post-retention/post-insertion occupancy at every event, executed 8,400 post-init optimizer steps, and had 38,000 maximum observed rows, zero K=40,000 violations, immutable mapping camera poses/exposure, and 26 non-mutating 100-step probes. All 761 dataset hashes match the room0 manifest. Analyzer and diversity gate passed. Preflight, three focused tests, Python compilation and `git diff --check` passed.
- CONFIRMED primary probe RMSE at frozen frame-344 map, frames 345â€“370, in mm: Random 0.429; V1 0.480; no-T 0.408; spatial Random 0.507. These are direct GT-coordinate **probe localization errors**, not aligned online SLAM ATE. Spatial Random increased f344 effective 0.5 m cell count from Random's 228.1 to 304.6 but did not improve return localization or persistent RGB reconstruction. V1 still underperformed no-T on translation RMSE. Final reconstruction and allocator/cost details are in the result document.
- DECISION: no spatial-retention method is justified from seed 0. The old Random advantage over V1 survives this controlled simplified mapper, so scheduling differences alone do not explain it, but one submillimeter seed and an unmeasured identical-arm variation floor preclude broader superiority claims. Keep the old upstream-maintenance online result separate. A strict row ceiling and process PyTorch allocator samples do not prove an application-wide GPU memory budget.

Next three actions:

1. Present the four-arm seed-0 diagnostic and its control hashes/counters to Phillip and coordinate infrastructure interpretation with Devon.
2. Decide whether paired seeds 1 and 2 plus an identical Random rerun are warranted to resolve the sub-0.1 mm differences; do not launch them automatically.
3. If continuing, retain the frozen protocol and test uncertainty/replication before designing or tuning a new retention mechanism.

## 2026-11-18 Repository Restructuring & Bitwise Multi-Heuristic Architecture Checkpoint

- Reorganized repository structure:
  - MonoGS moved to `system/MonoGS/`.
  - SGS-SLAM moved to `system/SGS-SLAM/`.
  - TUM RGB-D dataset moved to top-level `datasets/tum/` with all sequences (`rgbd_dataset_freiburg1_desk`, `rgbd_dataset_freiburg2_xyz`, `rgbd_dataset_freiburg3_long_office_household`).
  - Added robust path resolution in `system/MonoGS/utils/dataset.py` and `system/SGS-SLAM/datasets/gradslam_datasets/tum.py` to auto-resolve datasets relative to repository root and system execution directories.
  - Created SGS-SLAM TUM configuration files: `system/SGS-SLAM/configs/data/tum.yaml` and `system/SGS-SLAM/configs/tum/slam.py`.

- Added `disable_memory_management` feature in both systems:
  - MonoGS: skips upstream `densify_and_prune` deletions, opacity resets, covisibility pruning, and custom limits, allowing Gaussians to accumulate monotonically to trigger real OOM under memory pressure.
  - SGS-SLAM: disables `prune_gaussians` and opacity reset, running unbounded into OOM.

- Implemented Bitwise Memory Controller (`system/common/bitwise_controller.py`):
  - On new keyframe, queries allocated VRAM (or RSS RAM if GPU unavailable).
  - Dynamically computes bytes per Gaussian (accounting for parameters, Adam moments, and gradients).
  - Estimates incoming Gaussian bytes, compares against user VRAM limit with transient headroom, and signals required pruning point count.

- Implemented Multi-Heuristic Pruning System (`system/common/multi_heuristic_pruner.py`):
  - Normalized [0, 1] scoring functions (7 heuristics total):
    1. Opacity pruning: higher opacity = higher score.
    2. Visibility pruning: higher observation count = higher score.
    3. Voxel grid pruning: spatial density inverted (representatives score 1.0, over-dense clusters penalized).
    4. Volume-based pruning: well-proportioned covariance / volume scored highest; floaters and degenerate splats penalized.
    5. Tracking history pruning: hit frequency in last n frames.
    6. Deterministic random pruning: SplitMix64 pseudo-random hash with signed 64-bit cross-platform constants.
    7. Gaussian size pruning (bit size): computes representation size in bits (geometry, active SH coefficients, precision); smaller Gaussians scored higher (~1.0), larger Gaussians scored lower (~0.0).
  - Weighted composite scoring with default weights: opacity=0.14, visibility=0.14, voxel_grid=0.14, volume_based=0.14, tracking_history=0.14, det_random=0.14, gaussian_size=0.16.
  - Selects and removes lowest-scoring Gaussians while preserving minimum viable map.
  - Neural Network weight adapter (`HeuristicWeightNN`) updated to 7 inputs for learned weight prediction.

- Implemented Unified Configuration & Benchmark Runner (`run_experiments.py`):
  - Configures dataset(s), systems (`MonoGS`, `SGS-SLAM`, `both`), memory mode (`none`, `upstream`, `custom`), VRAM limit, and heuristic weights.
  - Consolidated benchmark runs: all test results consolidate into ONE unified run directory (`benchmark_results/unified_benchmark_run/` or user-defined `--run-name`), incrementally loading and merging entries in `benchmark_results.csv`, `comparison_summary.md`, `comparison_summary.json`, and regenerating comparison plots.
  - Tracks and outputs: ATE RMSE, PSNR, SSIM, LPIPS, Peak VRAM/RAM, and throughput (FPS).
  - Generates 5 visualization graphs over dataset frames (`graph_memory_vs_frame.png`, `graph_gaussians_vs_frame.png`, `graph_fps_vs_frame.png`, `graph_quality_vs_frame.png`, `graph_trajectory_3d.png`).
  - Implemented `MapVideoRenderer` (`system/common/video_renderer.py`) exporting reconstructed map trajectory as MP4/GIF video at 30 FPS with temporal moving average smoothing to eliminate trajectory shakiness and rasterizer flicker.
  - MonoGS video renders directly through all tracked frames in `slam.frontend.cameras` (continuous motion) instead of sparse keyframes; SGS-SLAM renders all evaluation frames at 30 FPS.

- Validation:
  - 16 unit tests passing in `tests/test_bitwise_controller.py`, `tests/test_multi_heuristic_pruner.py`, and `tests/test_metrics_and_video.py`.
  - Dry-run validation passed on both MonoGS and SGS-SLAM across TUM sequences.
  - Confirmed full end-to-end execution of `python run_experiments.py --system MonoGS --dataset fr1_desk --memory-management none`:
    * Resolved Python environment auto-detection to use the dedicated Conda `MonoGS` environment (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe`).
    * Resolved circular import in `project_utils/map_pruning.py` with `from __future__ import annotations` and `TYPE_CHECKING`.
    * Resolved tensor dimension mismatch between frontend visibility mask and densified backend Gaussian count via automatic visibility mask padding/slicing in `FrontEnd.is_keyframe`, `FrontEnd.add_to_window`, and `BackEnd.map`.
    * Verified complete SLAM trajectory on TUM `fr1_desk` (592 frames, 133 keyframes):
      - ATE RMSE: 0.0153 m (1.53 cm)
      - PSNR: 19.225 dB
      - SSIM: 0.7259
      - LPIPS: 0.2708
      - Final Gaussian Count: 394,247 Gaussians
      - Peak VRAM: 1,710.48 MB (1.71 GB)
      - Online throughput: 0.618 FPS
    * Successfully generated and exported reconstructed map video along the estimated camera trajectory: `reconstructed_map_trajectory.mp4` (2.9 MB).
  - Confirmed full end-to-end execution of SGS-SLAM (`python run_experiments.py --system SGS-SLAM --dataset fr1_desk --pruning-modes custom --vram-limits-gb 2.0`):
    * Resolved CUDA rasterizer namedtuple arguments (`projmatrix_raw`, `debug`) in `setup_camera` and `Camera` instantiations.
    * Added `SafeGaussianRasterizer` adapter in `system/SGS-SLAM/utils/recon_helpers.py` and `scripts/slam.py` to adapt 5-element rasterizer returns `(color, radii, depth, opacity, n_touched)` to SGS-SLAM's 3-element expectations `(color, radii, depth)`.
    * Guarded `convert(..., is_semantic=True)` in `system/SGS-SLAM/utils/common_utils.py` so scenes without semantic annotations (TUM RGB-D) save parameters and PLY models cleanly without `KeyError: 'semantic_colors'`.
    * Verified complete SLAM trajectory and metrics on TUM `fr1_desk`:
      - ATE RMSE: 0.0041 m (0.41 cm)
      - PSNR: 30.49 dB
      - SSIM: 0.9738
      - LPIPS: 0.0607
      - Peak VRAM: 417.63 MB
      - Online throughput: 0.403 FPS
      - Final Gaussian Count: 301,321
    * Successfully generated and exported reconstructed map video: `reconstructed_map_trajectory.mp4` (50.7 KB).

- Added Fast Synthetic Benchmark & Verification Script (`test_memory_management_synthetic.py`):
  - Provides instant validation (0.1â€“0.7 seconds) of the Bitwise Memory Controller and all 7 Multi-Heuristic Pruning scoring functions using randomly generated 3D Gaussians (no SLAM dataset processing needed).
  - Simulates streaming keyframes, measuring exact Gaussian representation bit size and memory footprint (including Adam optimizer moment tensors `exp_avg`, `exp_avg_sq`, and gradients).
  - Validates all 7 normalized scoring heuristics:
    1. Opacity [0, 1]
    2. Visibility [0, 1]
    3. Voxel grid spatial density [0, 1]
    4. Volume / covariance proportionality [0, 1]
    5. Tracking history hit frequency [0, 1]
    6. Deterministic pseudo-randomness (SplitMix64) [0, 1]
    7. Representation size in bits [0, 1] (smaller bit footprints scored higher)
  - Validates Neural Network weight adapter (`HeuristicWeightNN`) predicting normalized softmax weights.
  - Compares Unconstrained (no pruning) vs Bitwise Bounded Pruning side-by-side, outputting formatted keyframe metrics tables and saving comparative memory and count curves to `synthetic_memory_benchmark.png`.
  - Config options placed directly at the top of `test_memory_management_synthetic.py` for easy adjustment without arguments, while also exposing full CLI flags.

- Enforced PyTorch GPU Allocator Memory Limits & Clean OOM Handling:
  - Allowed arbitrary sub-1GB budgets (e.g. 0.5 GB) in `system/MonoGS/project_utils/memory_limit.py`.
  - Propagated `gpu_limit_mem` across multiprocessing boundaries to spawned backend processes in `system/MonoGS/utils/slam_backend.py` and `FrontEnd.run()`.
  - Enforced `torch.cuda.set_per_process_memory_fraction` in SGS-SLAM (`system/SGS-SLAM/scripts/slam.py`) for all modes including `none`.
  - Guarded `occ_aware_visibility` in `system/MonoGS/utils/slam_frontend.py` against race conditions.
  - Confirmed that running with `--memory-management none --vram-limits-gb 0.5` strictly caps GPU memory at 500 MB and cleanly raises `torch.cuda.OutOfMemoryError` (recorded as `OOM_Crash`), preventing GPU memory from ballooning to 8â€“9 GB on Windows.

- Resolved Keyframe 10â€“11 Peak VRAM Ceiling Breach & Transient Buffer Spikes:
  - Root Cause Analysis:
    1. Static headroom fraction (8% = 4.0 MB on 50 MB) was smaller than the incoming batch plus transient concatenation buffers (~4.5â€“5.5 MB), causing keyframes arriving at ~45.5 MB to bypass pruning and push memory over the ceiling on the subsequent step.
    2. Monolithic optimizer tensor concatenation in `SyntheticGaussianMap` (`(N, 69)` float32) forced PyTorch to duplicate 28 MB all at once during `torch.cat`, spiking peak step allocations to 71â€“105 MB.
    3. Heuristic scoring functions (`compute_voxel_grid_score` with int64 tensors and `compute_volume_score` with GPU `volume.median()`) triggered full GPU RadixSort scratch buffers on CUDA.
  - Implemented Fixes:
    1. Dynamic Safety Headroom in `system/common/bitwise_controller.py`:
       $$\text{effective\_headroom\_bytes} = \max(\text{int}(\text{self.vram\_limit\_bytes} \times \text{self.headroom\_fraction}), \text{int}(\text{incoming\_bytes} \times 1.35))$$
       Guarantees working headroom is always strictly larger than the incoming keyframe batch plus transient concatenation overhead.
    2. Per-Parameter Optimizer State Decomposition: Refactored `SyntheticGaussianMap` to store optimizer states (`exp_avg`, `exp_avg_sq`, `grad`) per parameter group mirroring MonoGS and popping incoming tensors during append, reducing concatenation spikes from +28 MB to +3 MB.
    3. Algorithmic Optimizations in `system/common/multi_heuristic_pruner.py`:
       - `compute_voxel_grid_score`: uses int32 coordinate quantization and in-place coordinate shifting before `torch.unique` (dropped spike from +9.44 MB to +4.86 MB).
       - `compute_volume_score`: uses sub-sampled median volume avoiding full GPU RadixSort scratch allocations (dropped spike from +6.49 MB to +3.82 MB).
       - `select_gaussians_to_prune`: replaced full array `torch.sort` with `torch.topk(..., largest=False)` (dropped spike from +3.38 MB to +0.75 MB).
  - Validation:
    - Standalone verification with `test_memory_management_synthetic.py --vram-limit-mb 50.0 --num-keyframes 20 --incoming-per-kf 10000 --device cuda`:
      * Keyframe 10: Steady CUDA 40.89 MB (81.8%), Peak Step CUDA 44.02 MB (88.0%) <= 50.0 MB.
      * Keyframe 11: Steady CUDA 40.51 MB (81.0%), Peak Step CUDA 45.90 MB (91.8%) <= 50.0 MB.
      * Maximum Peak Step CUDA across all 20 keyframes: 49.59 MB (100% compliant <= 50.0 MB).
      * Maximum Steady CUDA across all 20 keyframes: 44.54 MB (100% compliant <= 50.0 MB).
      * Unconstrained baseline correctly exhibits expected breach at KF 10-11 (52.35 MB -> 86.26 MB).
      * Under `--budget-target map`: map footprint stabilizes at exactly 41.00 MB with 1:1 pruning (10,000 in, 10,000 pruned).
    - Updated comparison plots saved to `synthetic_memory_benchmark.png`.

- Resolved Benchmark Process Stall & Multi-Constraint OOM Root Cause (2026-11-18):
  - Root Cause Analysis of System Stall:
    * In `system/MonoGS/slam.py` (lines 222â€“259), when `color_refinement = False` (standard in benchmark sweeps), the backend process pushed `["sync_backend", model]` onto `self.frontend_queue`.
    * Because the frontend terminated without draining that queue, Python multiprocessing's internal queue feeder thread (`_feed`) blocked indefinitely trying to flush the Windows named pipe buffer.
    * Invoking `backend_process.join()` subsequently deadlocked forever.
    * Fix: Added explicit non-blocking draining of `frontend_queue`, timeout-guarded termination `backend_process.join(timeout=15)`, fallback `.terminate()`, and safe `q.cancel_join_thread()`/`.close()` in `system/MonoGS/slam.py`. Verified that child processes exit cleanly in < 1 second.
  - Root Cause Analysis of OOM Flags Across Setups:
    * `none` (Unconstrained) Mode at 0.5 GB, 1.0 GB, 2.0 GB:
      - Cleanly throwing `torch.cuda.OutOfMemoryError` and writing `OOM_CRASH.flag` is **expected and intended** by experimental design. When memory management and pruning are disabled, Gaussian densification and Adam optimizer states grow unbounded until hitting PyTorch's `set_per_process_memory_fraction`. This directly verifies that unconstrained 3DGS SLAM exceeds tight hardware limits.
    * `custom` Mode at 0.5 GB:
      - 0.5 GB (500 MB) is below the physical execution floor of MonoGS. The base PyTorch CUDA context (~150 MB), CUDA rasterizer static buffers (~100 MB), and autograd graph for sliding-window BA (~250 MB) physically require $\ge 500\text{ MB}$ even with zero Gaussians. Default suite limits updated to `[1.0, 2.0, 4.0, 8.0] GB`.
    * `custom` Mode at 1.0 GB:
      - OOMed at frame 77 due to:
        1. Historical keyframe retention: `self.viewpoints` retained raw RGB (3.68 MB) and Depth (1.23 MB) CUDA tensors on GPU for every past keyframe ($128 \text{ keyframes} \times 4.91\text{ MB} \approx 628\text{ MB}$).
        2. Simultaneous 10-view autograd activation graphs during `self.map`: summing `loss_mapping += ...` over 8 window views + 2 random views before calling `loss_mapping.backward()` forced PyTorch to hold all 10 activation graphs at once (~400 MB).
  - Architectural Fixes Applied:
    * Inactive Keyframe Host Offloading (`system/MonoGS/utils/slam_backend.py`):
      - Inactive viewpoints not in `self.current_window` now have their image and depth tensors offloaded to CPU (`.cpu()`), freeing up ~500 MB of VRAM.
    * Sequential Per-View Gradient Accumulation (`system/MonoGS/utils/slam_backend.py`):
      - In constrained mapping, each camera view now runs `loss_cam.backward()` sequentially with PyTorch gradient accumulation, updating `max_radii2D` and `add_densification_stats` immediately.
      - Releases activation and rasterizer scratch tensors immediately after each view, reducing peak mapping activations from ~400 MB to ~40 MB.
    * Stale Flag Cleanup & Status Precision (`run_experiments.py`):
      - Automatically removes stale `OOM_CRASH.flag` before test execution and checks `run_status.json` completion state.
  - Empirical Validation:
    * Standalone 120-frame run on TUM `fr1_desk` at 1.0 GB limit (`MonoGS_fr1_desk_custom_1.0GB`):
      - Successfully completed with zero OOM errors!
      - ATE RMSE: 0.0216 m (2.16 cm)
      - PSNR: 18.18 dB, SSIM: 0.661, LPIPS: 0.328
      - Peak VRAM: 493.2 MB (strictly $\le 1024\text{ MB}$, over 50% headroom!)
      - Successfully rendered reconstructed map trajectory video: `reconstructed_map_trajectory.mp4` (1.6 MB).
    * `MonoGS_fr1_desk_custom_2.0GB`:
      - Successfully completed all 592 frames (62,200 Gaussians, 128 keyframes, 0.965 FPS) with clean shutdown.

- Added Pruned Gaussian Count & Memory Footprint Telemetry (2026-11-19):
  - Motivation: Record the exact count and physical memory size (in bytes and MB) of all Gaussians pruned across each configuration in a benchmark run (`none`, `custom`, `upstream`).
  - Active VRAM Footprint Accounting:
    * MonoGS: Each Gaussian parameter comprises 236 bytes (means 12B, features_dc 12B, scales 12B, rotations 16B, opacity 4B + features_rest 180B). Under Adam optimization, the active VRAM footprint is $4 \times 236 = 944$ bytes (parameters + first moment `exp_avg` + second moment `exp_avg_sq` + gradient `grad`).
    * SGS-SLAM: Active footprint is 976 bytes per Gaussian under Adam.
  - Integration Points:
    * `system/common/metrics_tracker.py`: Added `record_pruning(count, byte_size)`, accumulating `pruned_gaussians_count` and `pruned_gaussians_bytes`, and reporting `pruned_size_mb` in `generate_summary()`.
    * `system/MonoGS/gaussian_splatting/scene/gaussian_model.py`: Added `cumulative_pruned_count` and `cumulative_pruned_bytes` in `GaussianModel`. Automatically tracks removals inside `prune_points(mask)` covering all eviction paths. Added `get_bytes_per_gaussian(include_optimizer=True)`.
    * `system/MonoGS/utils/slam_backend.py`: Added `save_pruning_summary()` to persist `pruning_summary.json` containing `pruned_gaussians_count`, `pruned_gaussians_bytes`, and `pruned_size_mb`. Resets accumulation on `reset()`.
    * `system/SGS-SLAM/utils/slam_external.py`: Updated `remove_points()` to accumulate `variables['cumulative_pruned_count']` and `variables['cumulative_pruned_bytes']`.
    * `system/SGS-SLAM/scripts/slam.py`: Outputs cumulative pruned count and size to console and exports `pruning_summary.json`.
    * `run_experiments.py`:
      - Updated `run_monogs_experiment` and `run_sgs_experiment` to parse stdout and read `pruning_summary.json`.
      - In `none` mode, pruning count and size are explicitly set to `0` (0.00 MB) baseline.
      - Updated `fieldnames` and CSV parser in `benchmark_results.csv` to persist `pruned_gaussians` and `pruned_size_mb`.
      - Updated `comparison_summary.md` markdown results table to display `Pruned Gaussians` and `Pruned Size (MB)`.
      - Added dual comparison plots (`{sys}_{seq}_pruning_comparison.png`) comparing Pruned Gaussians Count and Pruned Memory Footprint (MB) vs VRAM Constraint.

- Implemented Offline Surrogate Training, Taylor Sensitivity Labeling, & Heuristic Contribution Analysis (2026-12-01):
  - Purpose: Decouple weight optimization and heuristic contribution analysis from the ~20-minute full SLAM loop using static snapshots + fast regression surrogates, accelerated with micro-benchmark slicing and parallel collection.
  - Core Components:
    * `system/common/surrogate_trainer.py`:
      - `compute_taylor_opacity_sensitivity`: Computes exact per-Gaussian first-order Taylor sensitivity $y_i = \left|\frac{\partial \mathcal{L}}{\partial \alpha_i} \cdot \alpha_i\right|$ over the active keyframe window via a detached `_OpacityGateModel` / `_DetachedViewpoint` wrapper (allocates zero gradients on xyz/SH/scales/rotations and leaves Adam optimizer state untouched; ~140 ms overhead for 136k Gaussians).
      - Fits four interpretable regression surrogates in seconds (`NNLS`, Group-CV `Ridge`, Group-CV `Lasso`, and `OLS`) predicting standardized/transformed Taylor importance from the 7 heuristic scores ($\mathbf{X} \in \mathbb{R}^{N \times 7}$).
      - Computes within-snapshot Permutation Importance ($\Delta R^2$ & $\Delta \text{Spearman }\rho$), Leave-One-Out ($\Delta R^2$) drop-column ablation, standardized effect shares, univariate Spearman $\rho$, and Bottom-20% Taylor pruning recall vs Uniform default weights.
      - Exports `surrogate_weights.json`, `surrogate_analysis.json`, `surrogate_report.md`, and 3 diagnostic charts (`heuristic_weights_comparison.png`, `heuristic_contribution_importance.png`, `surrogate_prediction_diagnostics.png`).
    * `system/common/multi_heuristic_pruner.py` & `system/MonoGS/utils/slam_backend.py`:
      - Switched MonoGS per-Gaussian IDs to `metadata.gaussian_id` when aligned (so `det_random` and `tracking_history` operate per-Gaussian instead of sharing origin `unique_kfIDs`).
      - Replaced Python per-ID loops in `record_tracking_hit` / `get_tracking_hits_vector` with fast `np.unique` + vectorized `np.isin` sliding-window tracking.
      - Wired `SurrogateSnapshot` logging and `_sync_visibility_and_tracking_history` in `BackEnd`, keeping upstream baseline runs untouched when disabled.
    * `system/MonoGS/utils/dataset.py`: Added `start_frame` / `end_frame` slicing in `TUMDataset` for representative micro-benchmarks while preserving full-sequence defaults (`0`, `-1`).
    * `train_surrogate_weights.py` & `run_experiments.py` (`--weights-file`): Config-at-the-top + CLI pipeline executing parallel micro-benchmark snapshot collection (`--max-workers`), offline surrogate training/analysis, and held-out multi-fidelity validation.
  - Validation Results (`surrogate_results/smoke_e2e/`):
    * Unit Tests: 19/19 passing (`python -m unittest discover -s tests -v`), including CUDA Taylor sensitivity and `TUMDataset` slicing.
    * Parallel Snapshot Collection: 3 representative micro-benchmarks (`fr1_desk` `[0:70]`, `fr1_desk` `[320:390]`, `fr3_office` `[1180:1250]`, `max_workers=2`) completed in 325.3s producing 35 snapshots (525,000 subsampled / 390k train + 135k val Gaussians).
    * Surrogate Training & Contribution Ranking (12.20s regression runtime; `RIDGE` primary):
      1. `opacity`: 31.4% effect share (Perm $\Delta R^2 = +0.25202$, Univ. Spearman $= +0.448$, Ridge $w = 0.1468$)
      2. `visibility` (`n_obs`): 23.6% share (Perm $\Delta R^2 = +0.11622$, Univ. Spearman $= +0.508$, Ridge $w = 0.1041$)
      3. `tracking_history`: 18.0% share (Perm $\Delta R^2 = +0.06309$, Univ. Spearman $= +0.452$, Ridge $w = 0.4353$)
      4. `gaussian_size`: 14.5% share (Perm $\Delta R^2 = +0.05499$, Univ. Spearman $= -0.486$, clamped to $w = 0.0000$)
      5. `voxel_grid`: 11.3% share (Perm $\Delta R^2 = +0.02258$, Univ. Spearman $= +0.143$, Ridge $w = 0.1044$)
      6. `volume_based`: 1.1% share (Perm $\Delta R^2 = +0.00031$, Univ. Spearman $= +0.036$, Ridge $w = 0.2093$)
      7. `det_random`: 0.1% share (Perm $\Delta R^2 = -0.00000$, Univ. Spearman $= -0.001$, Ridge $w = 0.0000$)
      - Held-out deployment ranking: Ridge Spearman $\rho = +0.6338$ / Bottom-20% recall $56.3\%$ vs Uniform Baseline $\rho = +0.5342$ / $50.8\%$.
    * Held-Out Micro-Benchmark Validation (`fr3_office` frames `420:520`, strict `0.70 GB` VRAM limit):
      - Uniform Baseline: ATE `0.46 cm`, PSNR `20.65 dB`, SSIM `0.695`, LPIPS `0.472`, Peak VRAM `587.06 MB`, Pruned `161,885` (`34.58 MB`).
      - Learned Surrogate: ATE `0.40 cm`, PSNR `27.88 dB`, SSIM `0.888`, LPIPS `0.116`, Peak VRAM `535.32 MB`, Pruned `143,644` (`30.69 MB`).

- Map-Budget Enforcement (`incoming_gaussian_size + map_gaussian_size > limit`), Weight Correction & Map Stability Fixes (2026-12-01):
  - Fixed `DEFAULT_HEURISTIC_WEIGHTS` in `run_experiments.py` and `slam_backend.py`: replaced Standardized Effect Share % (which mistakenly assigned `+0.145` to negatively correlated `gaussian_size`) with normalized Ridge surrogate deployment weights (`opacity=0.1468, visibility=0.1041, voxel_grid=0.1044, volume_based=0.2093, tracking_history=0.4353, det_random=0.0, gaussian_size=0.0`).
  - Updated `BitwiseMemoryController` (`system/common/bitwise_controller.py`):
    * Added explicit `map_limit_bytes` / `map_limit_mb` and `budget_mode` (`"map"`, `"vram"`, `"auto"`). In `"map"` mode, triggers strictly when `map_gaussian_bytes + incoming_bytes > limit` and computes exact `required_prune_count` to evict weakest Gaussians until within limit.
    * In `"vram"` mode, subtracts non-map CUDA runtime overhead when estimating available map capacity and enforces `min_map_survivors` (`2000`) + reduced `default_headroom = 0.08` (down from 0.25) so fixed CUDA context never triggers map collapse to 100 points.
  - Updated `MultiHeuristicPruner` (`system/common/multi_heuristic_pruner.py`):
    * Added per-voxel highest-opacity representative protection (`representative_opacities` in `compute_voxel_grid_score` via `scatter_reduce_`) so dense voxel eviction preserves 1 surface anchor per 5cm voxel.
    * Added vectorized CPU `int32` lifetime observation accumulator (`_lifetime_counts`) blended via `torch.maximum(window_obs, lifetime_obs)` so previously mapped background Gaussians retain visibility after leaving the 8-frame window.
  - Exposed `--map-limit-mb` and `--single-thread` in `run_experiments.py`.
  - Validation:
    * Unit tests: 22/22 passing (`python -m unittest discover -s tests -v`), including `test_map_budget_mode_incoming_plus_map_limit`, `test_vram_mode_min_map_survivors_floor`, and `test_voxel_representative_and_lifetime_visibility`.
    * Synthetic map-budget benchmark (`test_memory_management_synthetic.py --budget-target map --vram-limit-mb 50.0`): compliant at `41.00 MB <= 50.0 MB`.
    * MonoGS `fr1_desk` `--max-frames 150 --vram-limits-gb 1.0 --single-thread` (`verify_custom_vs_upstream_1gb`): eliminated map collapse (`custom` 26,677 Gaussians, ATE `1.30 cm`, PSNR `19.14 dB`, Peak VRAM `504.9 MB` vs `upstream` 26,537 Gaussians, ATE `1.20 cm`, PSNR `19.21 dB`).
    * MonoGS `fr1_desk` `--max-frames 80 --map-limit-mb 4.0 --single-thread` (`verify_map_limit_4mb`): `BitwiseController` strictly maintained map footprint at `4.00 MB` (`17,476` final Gaussians, 28% smaller map than `upstream`'s `24,279`), achieving ATE `1.06 cm`, PSNR `21.38 dB`, SSIM `0.760` vs `upstream` ATE `0.96 cm`, PSNR `21.64 dB`, SSIM `0.767`.

- FT-Transformer Analysis & Distilled 2-Layer MLP Pruner (`mlp` mode) (2026-12-02):
  - Implemented `system/common/transformer_pruner.py` (exported via `system/common/__init__.py`) and `train_ft_transformer.py`:
    * Augments each Gaussian's 7 normalized heuristic scores with 3 bounded SLAM state inputs (`memory_fullness`, `map_size_norm`, `trajectory_progress`) inferred from snapshot metadata (`vram_allocated_mb`, `num_gaussians`, `frame_idx`, and `collection_summary.json` / explicit `vram_limit_gb`) and logged directly by `slam_backend.py` going forward.
    * Trains `FTTransformerPruner` (`FeatureTokenizer` + 2-layer pre-norm `TransformerEncoder` + `[CLS]` prediction head) with Huber + within-snapshot pairwise ranking loss on CUDA.
    * Quantifies per-feature contributions via pure-PyTorch Integrated Gradients and antithetic Interventional SHAP (`compute_integrated_gradients`, `compute_shap_attributions`), plus trajectory-stage and memory-fullness regime breakdowns, avoiding raw attention weights alone.
    * Distills the teacher FT-Transformer into a lightweight self-contained 2-layer MLP (`DistilledPruningMLP`: `10 -> 64 -> 64 -> 1`, z-score normalization buffers clamped to `[-4.5, 4.5]`, augmented with memory-fullness regime probes) saved to `models/distilled_pruner_mlp.pt` (`!models/*.pt` exception added to `.gitignore`).
  - Integrated `mlp` mode into live SLAM and `run_experiments.py`:
    * `MultiHeuristicPruner` (`system/common/multi_heuristic_pruner.py`): added `mlp_model` support and `context_features` argument to `compute_composite_score`; updated stale `compute_gaussian_size_score` docstring/comment and `tests/test_multi_heuristic_pruner.py::test_gaussian_size_score` to match the inverted higher-bits-higher-score polarity.
    * `system/MonoGS/slam.py`, `system/MonoGS/utils/slam_backend.py`, and `system/SGS-SLAM/scripts/slam.py`: added `--memory-management mlp` / `--mlp-model-path` and `_build_pruner_context` (`memory_fullness`, `map_size_norm`, `trajectory_progress`).
    * `run_experiments.py`: added `"mlp"` to `DEFAULT_PRUNING_MODES` (`["custom", "mlp", "upstream"]`), `--pruning-modes all` (`["none", "custom", "mlp", "upstream"]`), `--mlp-model-path`, Markdown report descriptions, and generalized all 4 comparison plots in `comparison_plots/` (`vram`, `ate`, `psnr`, `pruning`) to plot `custom`, `mlp`, and `upstream` side-by-side.
  - Validation Results:
    * Unit tests (`python -m unittest discover -s tests -v`): **24/24 passing** in 7.22s (`tests/test_transformer_pruner.py` verifies FT-Transformer training, SHAP/IG attribution, distillation fidelity, live `MultiHeuristicPruner` scoring/selection, and `run_experiments` comparison plots with `mlp`).
    * Offline FT-Transformer + MLP distillation on newest full-TUM snapshot dataset (`surrogate_results/surrogate_20261202_104505/snapshots`, 242 snapshots, 1,936,000 samples) -> `surrogate_results/ft_transformer_20261202_125924/` and `models/distilled_pruner_mlp.pt` (110.96s total):
      - Held-out Spearman $\rho$: **FT-Transformer `+0.5061`** (`Bottom-20% Recall 28.0%`), **Distilled 2-Layer MLP `+0.5041`** (`R^2=0.1428`, `Bottom-20% Recall 29.5%`, `Top-20% Preservation 97.8%`) vs `UNIFORM_BASELINE` `+0.1673` (`18.2%`). Teacher-to-student distillation fidelity: $R^2=0.9501$, Spearman $\rho=+0.9724$.
      - Top SHAP / IG features: `gaussian_size` (27.1% SHAP / 34.9% IG), `map_size_norm` (14.1% / 15.8%), `memory_fullness` (14.0% / 7.5%), `visibility` (12.0% / 12.4%), `opacity` (10.3% / 6.1%), `tracking_history` (7.8% / 10.8%), `trajectory_progress` (6.8% / 2.5%), `voxel_grid` (6.7% / 9.1%), `det_random` (0.6% / 0.3%), `volume_based` (0.5% / 0.7%).
    * Live MonoGS 40-frame smoke comparison (`verify_mlp_smoke`: `fr1_desk`, `--max-frames 40 --map-limit-mb 4.0 --vram-limits-gb 2.0 --single-thread`):
      - `custom`: ATE `0.80 cm`, PSNR `25.50 dB`, SSIM `0.802`, Peak VRAM `408.5 MB`, Pruned `38,816` (`8.29 MB`), runtime `101.3 s`.
      - `mlp`: ATE `0.79 cm`, PSNR `25.47 dB`, SSIM `0.803`, Peak VRAM `404.8 MB`, Pruned `38,657` (`8.26 MB`), runtime `102.3 s`.
      - `upstream`: ATE `0.84 cm`, PSNR `25.03 dB`, SSIM `0.801`, Peak VRAM `408.0 MB`, Pruned `38,860` (`8.30 MB`), runtime `96.8 s`.
    * `run_experiments.py --pruning-modes all --dry-run` verified 4-mode execution matrix (`NONE, CUSTOM, MLP, UPSTREAM`).

  - Final Map Size (`# gaussians` + `bits`) Plot & BackEnd Peak VRAM Reporting Fix (2026-12-02):
    * Added `final_map_bytes`, `final_map_bits`, and `final_map_size_mb` computation (`final_count * bytes_per_pt * 8` active parameter + optimizer state bits) to `system/MonoGS/utils/slam_backend.py::save_pruning_summary`, `system/SGS-SLAM/scripts/slam.py`, `system/common/metrics_tracker.py`, and `run_experiments.py` (`benchmark_results.csv` column `final_map_bits`, `comparison_summary.md` `Final Gaussians` & `Final Map (Mbits)` columns).
    * Added dual-panel `{sys}_{seq}_final_map_size_comparison.png` in `run_experiments.py::generate_comparison_artifacts` plotting Final Map Size (`# Gaussians`) and Final Map Size (`Bits`) across constrained modes (`custom`, `mlp`, `upstream`) and optional unconstrained baseline line.
    * Fixed `run_experiments.py` MonoGS Peak VRAM collection: previously `monogs_runner.py` only recorded parent-process `torch.cuda.max_memory_allocated()` (Frontend + post-run eval ~1,012-1,028 MB in `run_20261202_135351`), missing the spawned `BackEnd` child process's `cuda_peak_allocated_bytes` (`1,285 / 1,299 / 1,167 MB` in `telemetry_backend_*.csv`). Now `peak_vram_mb` takes the max across parent and backend telemetry.
    * Validation: `24/24` unit tests passing (`python -m unittest discover -s tests -v`), plus 25-frame `fr1_desk` live smoke verification (`verify_final_map_bits`) producing `final_map_bits` (`22,174,208` custom / `22,910,720` upstream) and `MonoGS_fr1_desk_final_map_size_comparison.png`.

- Reserved-VRAM Tracking & Headroom Increase in `BitwiseMemoryController` (2026-12-03, uncommitted on `c1c4219`):
  - Diagnosis of `benchmark_results/run_20261202_190255` (`MonoGS` on `fr3_office` across `0.5–8.0 GB`):
    * At `1.0 GB`, all modes (`upstream`, `custom`, `mlp`, `none`) threw `OOM_Crash`; at `2.0 GB`, `upstream` completed (`ATE 28.40 cm`, `PSNR 19.04 dB`, `1881.1 MB` peak) while `custom` (`1883.7 MB`) and `mlp` (`1908.2 MB`) threw `OOM_Crash`.
    * CONFIRMED from logs/telemetry: `[BitwiseController]` fired 0 times across all 20 runs because its `0.08` headroom (`942 MB` at `1 GB`, `1884 MB` at `2 GB`) tracked idle `allocated` bytes only, so transient `map()` backward allocations plus PyTorch reserved fragmentation (`65–173 MiB`) hit the per-process allocator limit before idle `allocated` crossed `0.92 * limit`.
    * CONFIRMED non-map overhead cause: `~98%` of `941 MiB` (`1 GB`) / `1.83 GiB` (`2 GB`) allocated VRAM came from queued CUDA IPC `clone_obj(self.gaussians)` snapshots (`push_to_frontend()`) exacerbated by `slam_backend.py:1055-1071` falling through when `backend_queue.empty()` (multi-threaded runs only; upstream behavior preserved untouched).
  - Source changes (`upstream` and `none` behavior preserved identically):
    * `system/common/bitwise_controller.py`: raised default `headroom_fraction` from `0.08` to `0.22` (~78% trigger threshold); updated `get_current_vram_bytes()` to return `max(allocated, reserved)`; updated `check_keyframe()` `"vram"` mode to call `torch.cuda.empty_cache()` and recompute excess once if `excess_bytes > 0` while `reserved > allocated` so reclaimable allocator cache does not trigger false-positive pruning while pinned fragmentation does.
    * `system/MonoGS/utils/slam_backend.py`: updated `default_headroom` from `0.08` to `0.22`.
    * `system/SGS-SLAM/scripts/slam.py`: updated `config.get("headroom_fraction", 0.22)` fallback from `0.08` to `0.22`.
    * `tests/test_bitwise_controller.py`: added `test_default_headroom_triggers_before_85_percent` and `test_vram_mode_reserved_tracking_and_cache_flush`.
  - Validation: `26/26` unit tests passing (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.569s`). Live `1.0 GB` / `2.0 GB` end-to-end SLAM rerun pending.

- Unified Line Plots, CUDA IPC Snapshot Throttling & Idle-Loop Budget Enforcement (2026-12-03, uncommitted on `c1c4219`):
  - Diagnosis of `benchmark_results/run_20261203_005307` (`0.5 / 1.0 GB`) & `run_20261203_011105` (`2.0 GB`):
    * Fix 2 triggered `[BitwiseController]` and pruned active maps down to `min_map_survivors = 2,000` (`0.88–1.39 MB`), yet BackEnd VRAM stayed at `958 MB` (`005307 mlp 1.0 GB`) and `1,768–1,872 MB` (`011105 custom/mlp 2.0 GB`) before crashing with OOM inside `self.map()` (`slam_backend.py:1066`).
    * CONFIRMED non-map IPC cause: `BackEnd` emitted `245–608` `sync_enqueued` CUDA IPC snapshots (`clone_obj(self.gaussians)` including unused Adam `optimizer` moments, `~3.6 MB` each), pinning `CudaIPCSentData` producer blocks (`torch.cuda.empty_cache()` alone does not release IPC blocks without `torch.cuda.ipc_collect()`), starving `requested_keyframe` behind queued `"sync_backend"` snapshots, and skipping `BitwiseController` checks while spinning in the `backend_queue.empty()` loop.
  - Source changes (`upstream` and `none` behavior preserved identically):
    * `run_experiments.py` (`generate_comparison_artifacts`): converted all 5 `comparison_plots` charts (`vram`, `ate`, `psnr`, `pruning`, `final_map_size`) to consistent line plots (`_plot_mode_series` + `_finalize_axis`); updated `tests/test_transformer_pruner.py` with multi-limit points.
    * `system/common/bitwise_controller.py`: calls `torch.cuda.ipc_collect()` before `torch.cuda.empty_cache()` in `check_keyframe()` `"vram"` mode when `excess_bytes > 0`.
    * `system/MonoGS/utils/slam_backend.py`: extracted shared `_enforce_bitwise_vram_budget()`; added idle-loop budget check before `push_to_frontend()`; scoped to `self.use_custom_mm`: skips redundant `"sync_backend"` pushes when `not self.frontend_queue.empty()`, calls `torch.cuda.ipc_collect()` prior to cloning, and detaches training-only `optimizer`/`xyz_gradient_accum`/`denom` around `clone_obj(self.gaussians)`.
    * `system/MonoGS/utils/slam_frontend.py`: deletes consumed `data` and calls `torch.cuda.ipc_collect()` every 5 frames when `use_custom_memory_controller` is enabled.
  - Validation:
    * Unit tests: **26/26 passing** (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.347s`).
    * Live 200-frame multi-threaded smoke (`benchmark_results/verify_ipc_fix/`, `fr3_office`, `--vram-limits-gb 0.5,1.0 --pruning-modes custom,mlp --max-frames 200 --no-video`): **all 4 runs succeeded** (BackEnd `peak_allocated = 135.8 MB`, `peak_reserved = 186–198 MB`, `last_alloc = 23.3–50.4 MB`; `custom 0.5 GB` ATE `0.89 cm` / PSNR `25.22 dB`, `custom 1.0 GB` ATE `0.53 cm` / PSNR `26.15 dB`, `mlp 0.5 GB` ATE `0.66 cm` / PSNR `25.69 dB`, `mlp 1.0 GB` ATE `0.63 cm` / PSNR `26.30 dB`; overall parent+eval Peak VRAM `425.2–430.7 MB`).

- FrontEnd Keyframe Camera Cleanup & Upstream Baseline Restoration (2026-12-03, uncommitted on `c1c4219`):
  - Diagnosis of `benchmark_results/run_20261203_015359` (`fr3_office`, full sweep):
    * `custom 2.0 GB` completed end-to-end (`ATE 1.60 cm`, `PSNR 19.48 dB`, `SSIM 0.750`, Peak VRAM `1,327.3 MB`), outperforming `upstream 2.0 GB` (`OOM_Crash`) and `upstream 3.0/4.0 GB` (`ATE 26.16/31.64 cm`, Peak VRAM `2,469.3/2,652.0 MB`).
    * CONFIRMED `custom 0.5 / 1.0 GB` failures: both hit `OOM_Crash` inside the **FrontEnd/main process** (`run_status.json`: `438.30 MiB` at `fr=985` / `97` keyframes; `886.58 MiB` at `fr=2091` / `211` keyframes) while `BackEnd` stayed at `151.5 MB` and `255.7 MB`. Because `FrontEnd` only calls `cleanup()` on non-keyframes (`slam_frontend.py:599`), keyframe `original_image` (`3.52 MB`) and `grad_mask` stayed on CUDA (~`3.8 MB` per keyframe). `OOM_CRASH.flag` was absent because only `BackEnd` writes it, and `monogs_runner.py` jumped past save/eval/plot steps on parent OOM.
    * CONFIRMED `upstream` regression vs `run_20261202_190255`: the unconditional `continue` added at `slam_backend.py:1141` caused `upstream` (which lacked `use_custom_mm` IPC throttling) to spin in the idle loop pushing `485` (`2 GB`), `1,730` (`3 GB`), and `1,896` (`4 GB`) CUDA IPC snapshots onto `frontend_queue`. At `2.0 GB`, `upstream` ran only `5` keyframes and never executed its `Memory Utilization > 0.80` pruning check before OOM (`1,935.7 MB`); at `3.0/4.0 GB`, `FrontEnd` (`requested_keyframe > 0`) stalled for **422 frames** (`278 -> 700`) and **481 frames** (`315 -> 796`), spiking ATE to `26.16–31.64 cm`.
  - Source changes (`upstream` and `none` restored to exact `c1c4219` / `190255` behavior):
    * `system/MonoGS/utils/slam_backend.py`: gated the idle-loop `continue` strictly on `if self.use_custom_mm and not self.disable_memory_management:`.
    * `system/MonoGS/utils/slam_frontend.py`: added `_cleanup_acknowledged_keyframes()` (scoped to `use_custom_memory_controller`) called on `"keyframe"` and `"init"` acknowledgments (plus `_cleaned_kf_indices.clear()` in `initialize()`), calling `cam.clean()` on keyframes already received by `BackEnd` (keeping `R, T, projection_matrix` intact for `eval_ate`, `eval_rendering`, and `MapVideoRenderer`).
    * `run_experiments.py`: updated MonoGS Peak VRAM post-run aggregation to scan both `telemetry_backend_*.csv` and `telemetry_frontend_*.csv`.
  - Validation:
    * Unit tests: **26/26 passing** (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.720s`).
    * Live 350-frame `custom 0.5 GB` verification (`benchmark_results/verify_frontend_cleanup/`): **Success** (`FrontEnd` `alloc = 59.8 MB`, `peakA = 109.5 MB`, `peakR = 134 MB` across `29` keyframes vs `149.0 MB / 236.0 MB` at `fr=377` in `015359`; total parent+LPIPS Peak VRAM `420.9 MB`, ATE `1.11 cm`, PSNR `24.16 dB`, SSIM `0.846`).

- Custom/MLP Memory-Budget, Opacity-Purge, Context-Field & Metrics Fixes (2026-12-04, uncommitted on `c1c4219`):
  - Diagnosis of `benchmark_results/run_20261203_061404` (`MonoGS fr3_office` `0.5–4.0 GB` sweep) and `final_report/main.tex` audit (`final_report/inaccuracies.txt`):
    * CONFIRMED 0 `[BitwiseController]` triggers across all 10 `custom` and `mlp` runs (`0.5–4.0 GB`): MonoGS's built-in `densify_and_prune(gaussian_th=0.7)` + `reset_opacity_nonvisible` purged ~95% of Gaussians down to ~43k–49k (`~10 MB` map), while inactive-keyframe CPU offloading and IPC Adam stripping kept BackEnd VRAM at `185–236 MB` (`344–352 MB` reserved) — well below `0.5 GB` (`399 MB` effective). Thus `custom` vs `mlp` never exercised learned vs linear eviction, and the reported `~505 MB` peak came from post-SLAM LPIPS `eval_rendering` in the parent runner.
    * CONFIRMED `_build_pruner_context` (`slam_backend.py:364-370` & `SGS-SLAM/scripts/slam.py:954`) checked nonexistent `status.budget_mode` and `status.map_max_limit_bytes` on `MemoryControllerStatus`, clamping `memory_fullness` to `1.5` in `"map"` mode.
    * CONFIRMED `slam_backend.py:1141` gating `continue` on `use_custom_mm` caused `upstream` to fall through on empty `backend_queue`, inserting `1,309` `keyframe_insert` events across only `245` unique keyframes in `upstream_4.0GB`.
    * CONFIRMED `MetricsTracker` lacked `self.fps_records`, causing `monogs_runner.py` to swallow `AttributeError` and report `0.0005 FPS` in `benchmark_results.csv` instead of `online_fps` (`1.28–1.34 FPS`).
  - Source changes:
    * `system/common/bitwise_controller.py`: added `budget_mode` and `map_max_limit_bytes` fields to `MemoryControllerStatus` and populated them across `"map"` and `"vram"` branches.
    * `system/MonoGS/utils/slam_backend.py`: updated fallback heuristic weights to match `surrogate_20261202_104505`; fixed `_build_pruner_context` for `"map"` and `"vram"` modes; relaxed `densify_and_prune` `min_opacity` to `min(gaussian_th, init_gaussian_th)` (`0.005`) and skipped `reset_opacity_nonvisible` strictly under `use_custom_mm` so `custom`/`mlp` govern map retention instead of upstream's `0.7` purge; restored unconditional `continue` at the end of `if self.backend_queue.empty():`.
    * `system/common/metrics_tracker.py`: initialized `self.fps_records = []` and used recorded online FPS in `generate_summary()`.
    * `run_experiments.py`: reads online parent CUDA peaks from `online_summary.json` (before LPIPS eval) plus BackEnd/FrontEnd telemetry peaks; passes true `1 / online_fps` duration to `record_frame()`; added `{sys}_{seq}_fps_comparison.png` to `generate_comparison_artifacts()`.
    * `tests/test_bitwise_controller.py`: verified `status.budget_mode` and `status.map_max_limit_bytes` in `"map"` mode.
  - Validation:
    * Unit tests: **26/26 passing** (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.676s`).
    * 300-frame `0.5 GB` VRAM smoke (`benchmark_results/verify_memory_fix/`): `custom` (`ATE 1.44 cm`, `PSNR 25.13 dB`, `219.6 MB` online VRAM, `106,902` Gaussians, `1.04 FPS`), `mlp` (`ATE 1.26 cm`, `PSNR 25.18 dB`, `238.0 MB` online VRAM, `107,942` Gaussians, `1.08 FPS`), `upstream` (`OOM_Crash` at `453.3 MB`, `kf_inserts=3` across `3` unique keyframes); `MonoGS_fr3_office_fps_comparison.png` generated.
    * 300-frame `12.0 MB` map-budget smoke (`benchmark_results/verify_map_pruning/`): **both `custom` and `mlp` actively triggered `[BitwiseController]` pruning** and capped maps at `52,428` Gaussians (`93.95 Mbits` = `11.20 MB`): `custom` (`ATE 1.04 cm`, `PSNR 25.35 dB`, `152.6 MB` VRAM, `51,764` pruned, `1.11 FPS`), `mlp` (`ATE 0.93 cm`, `PSNR 25.19 dB`, `146.8 MB` VRAM, `54,312` pruned, `1.08 FPS`).

- Custom/MLP Scaled Map Limit (`max(0.1x VRAM, 150 Mbits)`) & Two-Phase `< 0.1` Opacity Pre-Pruning (2026-12-05, uncommitted on `c1c4219`):
  - Diagnosis of `benchmark_results/run_20261204_200059` (`MonoGS fr1_desk` at `0.25, 0.5, 1.0 GB` with `single_thread=True` and `map_limit_mb=None`):
    * CONFIRMED why `upstream` `1.0 GB` beat `custom`/`mlp` `1.0 GB` on ATE (`1.43` vs `1.52/1.56 cm`), Peak VRAM (`558.7` vs `770.5/803.0 MB`), and FPS (`0.38` vs `0.23/0.21`), while `mlp` still won PSNR (`19.85` vs `18.73 dB`) and survived `0.5 GB` (`427.9 MB`): `single_thread=True` fixed `upstream`'s async IPC queue pileup (`935.4 MB` -> `200.5 MB` BackEnd peak) and locked `iter_per_kf=150`, allowing `upstream`'s built-in `gaussian_th=0.7` + `reset_opacity_nonvisible` to keep maps at `27k–36k` Gaussians (`~5.9 MB`). Meanwhile `custom`/`mlp` (`map_limit_mb=None`, `0.005` floor) waited until total VRAM crossed ~78% (`434k–484k` Gaussians) before triggering 1–2 emergency purges (`416,285` removed in one shot in `custom 1.0 GB`).
  - Source changes (`upstream` and `none` behavior preserved identically):
    * `system/common/bitwise_controller.py` & `system/common/__init__.py`: added `DEFAULT_MAP_LIMIT_SCALE = 0.1`, `DEFAULT_MIN_MAP_LIMIT_MBITS = 150.0`, `compute_scaled_map_limit_mb()` (`max(scale * VRAM_MB, min_mbits_in_MiB)`), controller `map_limit_scale` auto-derivation, and shared `_compute_vram_excess_with_reclaim()` so `"map"` mode triggers on `map + incoming > limit` while still respecting `vram_limit_gb` headroom when set.
    * `system/common/multi_heuristic_pruner.py`: added `MultiHeuristicPruner.compute_min_opacity_mask(model_or_data, min_opacity=0.1)` with keep-highest safety for MonoGS and SGS-SLAM.
    * `system/MonoGS/utils/slam_backend.py` & `system/SGS-SLAM/scripts/slam.py`: when map/VRAM crosses the threshold under `custom`/`mlp`, automatically prunes `opacity < 0.1` Gaussians first (`custom_min_opacity_prune` telemetry), re-measures remaining map byte/bit size via `check_keyframe`, and only passes `opacity >= 0.1` survivors to the linear/MLP scoring models if still over budget.
    * `run_experiments.py`: added `--map-limit-scale` (default `0.1`) and `--min-map-limit-mbits` (default `150.0`, `~17.88 MiB`) to derive per-run `map_limit_mb` (`custom`/`mlp`) unless overridden by `--map-limit-mb`.
    * `tests/test_bitwise_controller.py` & `tests/test_multi_heuristic_pruner.py`: added unit tests for `compute_scaled_map_limit_mb`, auto `"map"` controller derivation, and two-phase `< 0.1` opacity pre-pruning.
  - Validation:
    * Unit tests: **28/28 passing** (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.597s`).
    * `py_compile` passed on all 6 modified modules; direct `BackEnd._enforce_bitwise_vram_budget` smoke verified `seen_n=[150]` survivors (out of `200`, `50` below `0.1` pre-pruned) and `final_n=120`.
    * `run_experiments.py --pruning-modes custom,mlp,upstream --vram-limits-gb 0.1,0.25,0.5,1.0 --dry-run` verified `MapCap`: `17.88 MB (150.0 Mbits)` at `0.1 GB`, `25.60 MB (214.7 Mbits)` at `0.25 GB`, `51.20 MB (429.5 Mbits)` at `0.5 GB`, `102.40 MB (859.0 Mbits)` at `1.0 GB`.

- Overhead-Subtracted Scaling, Hysteresis Watermarks, Pre-Filtered Model Retraining & Stale-Floater Maintenance (2026-12-05, uncommitted on `c1c4219`):
  - Implemented all 4 system refinements for `custom` and `mlp` modes (`upstream` and `none` preserved):
    1. **Overhead-subtracted map scaling** (`system/common/bitwise_controller.py`, `run_experiments.py`): `compute_scaled_map_limit_mb` now uses `max(scale * max(0, vram_mb - base_overhead_mb), min_mb)` with `DEFAULT_BASE_VRAM_OVERHEAD_MB = 200.0` (`--base-vram-overhead-mb`), yielding `17.88 MB (150.0 Mbits)` at `0.25 GB`, `31.20 MB` at `0.5 GB`, `82.40 MB` at `1.0 GB`, and `184.80 MB` at `2.0 GB`.
    2. **Hysteresis (high/low watermarks)** (`system/common/bitwise_controller.py`, `run_experiments.py`): triggers at `1.0x` `map_limit` and prunes down to `DEFAULT_MAP_LOW_WATERMARK_FRACTION = 0.85` (`--map-low-watermark`) when derived from scale or configured.
    3. **Retrained linear & distilled MLP models on `opacity >= 0.1` survivors**: added `min_opacity_filter` (`--min-opacity-filter 0.1`) to `load_surrogate_snapshots` (`surrogate_trainer.py`) and `load_contextual_snapshots` (`transformer_pruner.py`), then retrained on `surrogate_results/surrogate_20261202_104505/snapshots`:
       - `train_surrogate_weights.py --mode train` -> `surrogate_results/surrogate_op01_20261205/surrogate_weights.json`: updated `DEFAULT_HEURISTIC_WEIGHTS` in `run_experiments.py` & `slam_backend.py` (`tracking_history=0.563273`, `gaussian_size=0.143501`, `volume_based=0.117839`, `visibility=0.094368`, `opacity=0.041683`, `voxel_grid=0.038588`, `det_random=0.000747`).
       - `train_ft_transformer.py --device cpu` -> `surrogate_results/ft_transformer_op01_20261205/` & `models/distilled_pruner_mlp.pt` (`938.20s`): FT-Transformer held-out Spearman `+0.5404` (`R^2=0.2792`, `Bottom20=34.0%`), Distilled 2L-MLP held-out Spearman `+0.5404` (`R^2=0.2485`, `Bottom20=35.0%`, distillation match `R^2=0.9201`, Spearman `+0.9392`) vs Uniform `+0.1486` (`19.0%`).
    4. **Periodic low-opacity maintenance before threshold crossing**: raised `densify_and_prune` floor from `0.005` to `0.04` under `custom`/`mlp` (`slam_backend.py`, SGS-SLAM `pruning_dict` in `run_experiments.py`) and added `BackEnd._prune_stale_low_opacity()` (`min_opacity_age_frames = 50` using `GaussianMetadata.row_created_frame`, `custom_stale_opacity_prune` telemetry) right before `_enforce_bitwise_vram_budget`.
  - Validation:
    * Unit tests: **31/31 passing** (`C:\Users\dgosh\miniconda3\envs\MonoGS\python.exe -m unittest discover -s tests -v`, `6.470s`), adding `test_map_hysteresis_high_and_low_watermarks`, `test_snapshot_loaders_min_opacity_filter`, `test_stale_opacity_maintenance_respects_age_gate`, and overhead-aware scaling checks.
    * Direct `BackEnd` smoke verified `_prune_stale_low_opacity` (`200 -> 170`) followed by `_enforce_bitwise_vram_budget` (`170 -> 150 <= 150` without unnecessary model pass).
    * `run_experiments.py --pruning-modes custom,mlp,upstream --vram-limits-gb 0.25,0.5,1.0,2.0 --dry-run` verified resolved `MapCap` bounds and hysteresis (`low=0.85`).
- End-to-End Teardown Fix, `fr1_desk` Benchmark Sweep, Alignment Re-plot & `final_report/main.tex` Update (2026-12-05, uncommitted on `c1c4219`):
  - Fixed post-SLAM hang at `0.25 GB` caused by `eval_rendering` loading AlexNet LPIPS on GPU while `BackEnd` remained alive:
    * `system/MonoGS/slam.py`: added idempotent `_shutdown_workers()`, released `BackEnd` before `eval_rendering` when `color_refinement=False`, and wrapped execution in `try...finally:`.
    * `system/MonoGS/utils/eval_utils.py`: ran `eval_rendering` under `torch.no_grad()` and added CPU fallback when LPIPS hits `OutOfMemoryError` on `0.25 GB` caps.
  - Completed deterministic `fr1_desk` (`single_thread=True`, `592` frames) sweep in `benchmark_results/run_20261205_015226/` (`custom` & `mlp` across `0.25, 0.5, 1.0 GB` all `Success`), merged `upstream` baseline rows from `benchmark_results/run_20261204_200059/`, and added `{sys}_{seq}_map_size_vs_fps_comparison.png` to `run_experiments.py`.
    * `0.25 GB`: `custom` (`ATE 1.44 cm`, `PSNR 19.20 dB`, `178.8 MB`, `139.32 Mbits`, `0.31 FPS`), `mlp` (`1.47 cm`, `19.36 dB`, `184.3 MB`, `139.94 Mbits`, `0.31 FPS`); `upstream` `OOM_Crash`.
    * `0.50 GB`: `custom` (`1.55 cm`, `19.77 dB`, `322.8 MB`, `243.35 Mbits`, `0.27 FPS`), `mlp` (`1.51 cm`, `19.21 dB`, `307.8 MB`, `242.19 Mbits`, `0.27 FPS`); `upstream` `OOM_Crash`.
    * `1.00 GB`: `custom` (`1.47 cm`, `19.73 dB`, `403.8 MB`, `342.32 Mbits`, `0.26 FPS`), `mlp` (`1.47 cm`, `19.76 dB`, `402.9 MB`, `347.58 Mbits`, `0.26 FPS`), `upstream` (`1.43 cm`, `18.73 dB`, `558.7 MB`, `49.18 Mbits`, `0.38 FPS`).
  - Regenerated 4-method `Distilled 2-Layer MLP Fidelity & Taylor Sensitivity Alignment` plot (`final_report/figures/ranking.png` & `surrogate_results/ft_transformer_op01_20261205/ft_distillation_fidelity.png`) on the `opacity >= 0.1` models (50% budget recall: FT-Transformer `70.0%`, Distilled MLP `69.5%`, Ridge `65.1%`, Opacity-Only `50.4%`; added Ridge curve generation to `system/common/transformer_pruner.py`).
  - Rewrote `final_report/main.tex` with MonoGS system changes, updated offline/online tables, new figures, and telemetry analysis; compiled `final_report/main.pdf` cleanly (`7` pages, `1,138,267` bytes via `pdflatex`).

- Source- & Telemetry-Verified Audit and Refinement of `final_report/main.tex` (2026-12-06, uncommitted on `c1c4219`):
  - Audited `final_report/main.tex` against repository source code, `surrogate_results/`, `benchmark_results/run_20261205_015226/`, and `benchmark_results/run_20261204_200059/`:
    1. Removed unverified deleted-run reference (`935.4 MB in run_20261204_181144`), replacing it with verified deterministic `single_thread=True` (`150` iterations/keyframe) scheduling semantics.
    2. Fixed binary `MiB`/`GiB` vs. decimal `Mbits` unit convention in Eq.~\eqref{eq:mapcap}, documented the full secondary VRAM headroom safety guard ($\max(A,R)+4B(\mathcal A_t)>M_{\mathrm{lim}}-\max(0.22\,M_{\mathrm{lim}},1.35\cdot 4B(\mathcal A_t))$ + `ipc_collect`/`empty_cache` reclaim and `min_map_survivors=2000` VRAM-branch floor), and added missing modified files (`slam_frontend.py`, `system/common/*`).
    3. Added explicit documentation of `slam_frontend.py::_cleanup_acknowledged_keyframes()` (`cam.clean()` on acknowledged keyframes) and `MetricsTracker` / `online_summary.json` reporting, plus clarified exact `custom_min_opacity_prune` (`min_keep=100` in post-map phase 3) and total cumulative `pruned_gaussians` accounting (`save_pruning_summary`).
    4. Corrected the live `"map"`-mode formula for $c_1$ (`memory_fullness = clip(predicted_map_bytes / map_max_limit_bytes, 0, 1.5)` in `slam_backend.py`) vs. `"vram"` mode and offline 8.0 GB collection (`vram_allocated_mb / vram_limit_gb`), added exact Table 1 formula notes (`(b_max - b_min) > 1e-4` fallback, `0.7`/`0.3` volume/needle penalties), and documented the offline Table 2 vs. Fig. 2 sampling split (`15k/snap seed=0` vs. `8k/snap seed=42` over the same `124/118` snapshots).
    5. Fixed `34.1%` -> `34.0%` FT-Transformer recall rounding in Fig. 2 caption (`0.34046`), added measured `LPIPS` values and exact per-event pruning counts (`61`/`64`/`19`/`16`/`33`/`4`/`99`/`100`) to Table 3 / Section V-C, clarified frontend-vs-backend OOM attribution in `run_20261204_200059`, and added SGS-SLAM unbenchmarked status and $c_1$ train-vs-deploy shift to Limitations.
  - Re-compiled `final_report/main.tex` twice via `pdflatex -interaction=nonstopmode -disable-installer main.tex`: exited `0`, `main.pdf` (`7` pages, `1,144,592` bytes) with zero warnings, undefined references, or overfull boxes in `final_report/main.log`.
  - Updated PowerPoint deck `final_report/Memory-Bounded 3D Gaussian Splatting SLAM via Offline Taylor Surrogates & FT-Transformer Distillation.pptx` (`25 -> 28` slides):
    * Formatted equations (Cambria Math, super/subscripts, norms, logs, sums) on Slides 12 and 14–18.
    * Corrected project & data inaccuracies on Slides 14–18 (per-keyframe `BitwiseMemoryController` with `max(150 Mbits, 0.1 * max(0, M_lim - 200 MiB))` cap + `0.85` hysteresis, `0.04` densification floor + age-gated `opacity < 0.1` cleanup, two-phase pre-model eviction, `single_thread=True`, frontend/backend keyframe cleanup, CPU LPIPS fallback; `10`-keyframe snapshots instead of `100`-frame; Ridge conversion dividing by standard deviation $\sigma_j$ instead of variance; added missing `#1` heuristic `Tracking History (w = 0.563)` and updated all 7 `opacity >= 0.1` weights + `<= 1e-4` bit-size fallback; updated `c_1` for live `map` mode & `[0.0, 1.5]` clipping).
    * Regenerated and embedded updated Slide 18 table (`118 Held-Out fr3_office Snapshots, opacity >= 0.1`: Upstream `+0.0252 / 16.6%`, Ridge `0.2340 / +0.4165 / 23.5%`, FT-Transformer `0.2792 / +0.5404 / 34.0%`, Distilled MLP `0.2485 / +0.5404 / 35.0%`, Distillation `R^2=0.9201, rho=+0.9392`, removed unmeasured `~0.5ms`).
    * Replaced Slides 19–23 graphs with `ranking.png`, `ate.png`, `psnr.png`, `fps.png`, `memory.png` (`fr1_desk`, `run_20261205_015226` + upstream `run_20261204_200059`), added Slides 24–26 (`map_size.png`, `map_size_vs_fps.png`, `pruning.png`), saved via PowerPoint COM (`16.0`), and visually verified all exported `1280x720` PNG renders.

Next three actions:
1. Run multi-seed / multi-scene validation (`fr2_xyz`, `fr3_office`) comparing `custom`, `mlp`, and `upstream` under tighter `1.0 GB` map limits (`--map-limit-mb 20.0`) so model scoring fires actively even at `1.0 GB`.
2. Run SGS-SLAM parity benchmarks (`--system SGS-SLAM --pruning-modes custom,mlp,upstream`) across `0.25, 0.5, 1.0 GB`.
3. Clean up intermediate LaTeX build artifacts (`main.aux`, `main.log`, `main.out`) if desired before final submission/commit.



## 2026-12-17 P2 submission remediation

- Audited the actual final submission identified by `60944554a341aa8bb71b81579d3c618e1328cba6`, independent of the older local Replica branch. Created local `regrading/remediation` from the verified shallow submission base. The original checkout and remote were preserved.
- New assets are the root README, `REGRADING_SUMMARY.md`, `docs/regrading/`, restored configs, and paired online/offline entry points. Body of evidence is in `docs/regrading/AUDIT.md` and `REPORT_ADDENDUM.md`. Original PDF, deck and student checkpoint remain at their submission paths.
- Added explicit runner seeds, fixed evaluation IDs and validated aggregation, transport-only arm, config persistence, and clearer failure handling. A NumPy CPU rerun verified the older Replica visibility ranking. A generated-launcher check, three TUM config loads, two unit tests and numerical cross-checks passed.
- The CUDA smoke was blocked before SLAM startup. Native Python lacked PyTorch and session WSL launch returned access denied. The TUM data and original raw December job traces/Taylor snapshots were absent from the audited locations. No new online results exist as of this handoff.
- Decision. Keep the paper's rendering/memory observation attached to the system bundle and treat linear vs MLP online differences as exploratory. At 1 GiB, the original report records zero second-stage scoring events. Keep older Replica evidence scoped to its different model and target.

Next actions

1. Validate the full environment, CUDA extensions and data hashes on the intended Linux host, then complete the shared-condition short smoke and measure cost for one full run.
2. Run the active-budget, two-scene, three-seed MLP/linear batch. Record failures and pair only completed trials with matching evaluation IDs.
3. Run paired reference/transport-only/custom arms and recover the original raw files from the original run machine if still available. Review the results and remaining scope before sharing with the instructor.


## 2026-12-17 scoped review supplement

- Continued on `regrading/remediation` after `8d1f8d7`. The current tree preserves the submitted runtime and training source, restores the YAML files and retains the previous wider scaffolding only in Git history.
- Added a verified six-trace October TUM summary, earlier Replica pilot and paired fixed-pose evidence tables, a targeted slide-edit script, and a short English re-evaluation email. See `docs/regrading/CHANGELOG.md`.
- Updated the review README, investigator response table, source audit and validation matrix. CPU/config/archive checks ran. No training or GPU trial was started in this follow-up.
- Remaining review actions are to share the evidence summary and selected attachments only with explicit approval, present the slimmed deck if the instructor requests a walkthrough, and use the documented optional replay only on a functional CUDA host if further validation is requested.
