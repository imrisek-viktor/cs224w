# Edge-selection project: status (Dec 6, evening)

## The story in one paragraph
Force-field GNNs pay for every edge. A 3 Å graph is cheap but misses longer-range interactions, and bigger cutoffs add many edges that barely matter. We keep the 3 Å graph and add a **fixed list of k extra pairs per atom**, chosen once in advance, that go through their own channel (own filter, distance basis to 7 Å, layers 2–3). On MD22 AT-AT (60 atoms) and AT-AT-CG-CG (118 atoms) this beats every plain cutoff by 15–20% with fewer edges than a 4 Å graph. **How you choose the list** matters a lot at small budgets:
- Influence (‖∂F_i/∂r_j‖ from a trained model) is mostly distance plus atom type.
- Influence picks pairs the 3 Å graph already reaches in two hops, so those edges are redundant.
- Ranking by what the model actually uses, i.e. message size in a model given all pairs, works best.

## Main results (test force MAE in kcal/mol/Å, blocked split; mean of 2 seeds, * = 1 seed)
Seed-to-seed spread is 0.01–0.05, so only gaps above about 0.05 count.

| | AT-AT edges | AT-AT MAE | AT-AT-CG-CG edges | AT-AT-CG-CG MAE |
|---|---|---|---|---|
| cutoff 3 Å | 449 | 1.99* | 865 | 2.27* |
| cutoff 4 Å | 768 | 1.38* | 1532 | 2.02 |
| cutoff 5 Å | 1187 | 1.32 | 2364 | 2.01 |
| cutoff 6 Å | | | 3318 | 2.08* |
| 3 Å + all candidate pairs | 998 | 1.05* | 3017 | 1.90* |
| 3 Å + random k=4 | 682 | 1.46* | 1333 | 2.33* |
| **k=4** teacher / nearest / msg | ~665 | 1.09 / 1.12 / **1.07** | ~1320 | **1.61** / 1.66 / 1.65 |
| **k=2** teacher / nearest / msg | ~550 | 1.61 / 1.50 / **1.36** | ~1095 | 1.98 / 1.82 / **1.79** |

Rankings: **teacher** = influence from a trained cutoff model; **nearest** = shortest median distance; **msg** = mean extra-channel message size in the all-pairs model ([src/prune_score.py](src/prune_score.py)). Val gives the same ordering, except at k=4 on AT-AT-CG-CG where teacher leads more clearly (1.57 vs 1.60 vs 1.66).

## Takeaways
1. **Selected edges beat cutoffs, and the choice matters.** Random edges are no better than the 3 Å graph alone.
2. **More is not better on AT-AT-CG-CG.** 6 Å is worse than 4 Å, k=8 is worse than k=4, and all pairs is worse than k=4. Likely limited data (2,000 training frames); untested, so state it as a limitation.
3. **Part of the gain comes from the separate channel.** On AT-AT, all 3–5 Å pairs in the extra channel (1.05) beat the 5 Å cutoff (1.29) over the same pairs.
4. **Reviewer Q1, what influence adds beyond distance:**
   - Influence agrees with distance at rank correlation 0.80 (AT-AT-CG-CG) and 0.63 (AT-AT). At the same distance, heavy-atom pairs score about 2× and H pairs about 0.5×.
   - The teacher's size doesn't matter: rankings from 3, 4, 5 and 6 Å models share 89–97% of their top pairs.
   - Where influence and distance disagree (k=2), influence loses, because its picks are two-hop redundant. The 3 Å model already reproduces the teacher's influence on those pairs (ratio 1.00–1.03).
   - Message size, which is conditional on the short graph, wins.
   - At k=4 the lists overlap about 75%, so all rankings are close.
5. **Reviewer Q2, direct energy + force timing** ([src/bench_eval.py](src/bench_eval.py), all models in one interleaved run: [runs/bench/v2/](runs/bench/v2/), script [runs/bench/run_v2.sh](runs/bench/run_v2.sh)). Each call builds the edge list, runs the model and computes forces by backprop. AT-AT-CG-CG, ms per configuration:

   | | edges | MAE | CPU, 1 config | GPU, 1 config | GPU, 32 configs |
   |---|---|---|---|---|---|
   | cutoff 3 Å | 865 | 2.27 | 2.04 | 3.07 | 0.25 |
   | **msg k=2** | 1087 | 1.78 | **2.53** | 5.24 | **0.32** |
   | msg k=4 | 1321 | 1.65 | 2.73 | 5.25 | 0.35 |
   | cutoff 4 Å | 1532 | 2.00 | 2.91 | 3.35 | 0.46 |
   | cutoff 5 Å | 2364 | 2.01 | 3.97 | 3.49 | 0.65 |
   | cutoff 6 Å | 3318 | 2.08 | 5.35 | 3.29 | 0.88 |

   - **On CPU, and on the GPU with 32 configurations per call, time follows edge count.** Message-size k=2 is faster *and* more accurate than every cutoff from 4 Å up; k=4 costs about the same as 4 Å with an 18% lower MAE.
   - **On the GPU with a single configuration, everything is launch-overhead bound.** The extra channel's additional work makes our models about 2 ms slower.
   - **On AT-AT (60 atoms) the speed gain is small.** k=4 costs about the same as 4 Å on CPU (1.56 vs 1.54 ms), with a much lower MAE (1.07 vs 1.38).
   - The GPU is Apple MPS, not CUDA.
6. **MD stability** ([src/md.py](src/md.py); Langevin, 3 start frames per model; [runs/md/screen/](runs/md/screen/) at 400 K for 5 ps, [runs/md/screen300/](runs/md/screen300/) at 300 K for 10 ps; summary with [runs/md_summary.py](runs/md_summary.py)):
   - **Almost every model breaks a bond within 0.1–10 ps, even at 300 K.** An N–H stretches first, then a ring bond breaks.
   - Energy is conserved and forces match DFT, so the failure comes from holes in the learned surface (small model, little data).
   - **At 300 K, extra-edge models break sooner than cutoffs.**
     - Median time to failure on AT-AT-CG-CG: about 1.0 ps for k=2/k=4 lists against 4.7 ps for 3–5 Å cutoffs.
     - On AT-AT: about 1.6 ps against >10 ps.
     - "All pairs" is the worst; the 3 Å cutoff is the most stable (AT-AT 3/3 runs survive 10 ps).
     - Only 3 runs per model, but the direction is the same in both molecules.
   - **It isn't caused by extra pairs moving outside their training distances.** Several of the fastest failures (0.1 ps) happen with no extra pair out of range.
   - Report this as a trade-off and a limitation: low force error does not guarantee stable MD, and the more expressive models are less robust off the training distribution.

## Running now (started 14:00 Dec 6, done about 18:30; `runs/overnight2/`, log `runs/overnight2/queue.log`)
These are controls for the finding that the best extra edges are pairs **three bonds apart** (i–a–b–j, which set a torsion angle a distance-only model can't see). Message size at k=2 spends 80% of its budget on them ([src/edge_stats.py](src/edge_stats.py), [figs/sel_dist_hist.png](figs/sel_dist_hist.png)). One seed each.

| run | what it is | compare with | question |
|---|---|---|---|
| chem14 | 3 Å + every pair three bonds apart beyond 3 Å (66 / 126 pairs, k ≈ 2) | msg k=2 | Does bond topology alone match the learned ranking? |
| chem14hb | chem14 + H-bond partner-base pairs at 3–4.5 Å (k ≈ 3.7) | msg k=4 | Same, at the k=4 budget |
| rc3_global | 3 Å cutoff + global node | cutoff 3 Å | Does reach between bases help by itself? |
| msg_k4_global | msg k=4 + global node | msg k=4 | Does it add anything on top of the best list? |

- Lists: [src/chem_pairs.py](src/chem_pairs.py).
- Global node: `--global_node` in [src/train.py](src/train.py) and [src/pyg_model.py](src/pyg_model.py). In layers 2–3, every atom receives an MLP of the molecule's mean atom state. It is zero-initialised, so it starts switched off.
- Reach between bases (fraction of atom pairs in different bases that can affect each other within 3 layers) is low for every edge list: 44–62% to stacked neighbour bases, against 82–99% for 4–5 Å cutoffs. The cutoffs are still worse. Prediction: the global node adds little.

## Caveats to state in the report
- The message-size ranking was first chosen after looking at test results in short exploratory runs. Fresh seeds at full training and val confirm it.
- Two seeds at most. 1-seed rows are marked.
- Energy MAEs are noisy; we train mainly for forces.
- 2,000 / 3,000 training frames out of about 6,500 / 13,400.

## To do
**Experiments (small, laptop)**
- [x] Add the k=2 and message-size models to the timing benchmark ([runs/bench/v2/](runs/bench/v2/)).
- [x] MD at 300 K ([runs/md/screen300/](runs/md/screen300/)). Trajectories that survive 10 ps, usable for GIFs:
  - AT-AT 3 Å cutoff, all 3 start frames;
  - AT-AT nearest k=4, start frames 500 and 1000;
  - AT-AT all pairs and the 4–5 Å cutoffs, start frame 500.
- [ ] Optional: CUDA timing on Google Cloud (minutes). Skip the full-data runs.

**Code**
- [x] PyG port: [src/pyg_model.py](src/pyg_model.py), the building blocks for the blog snippets.
  - `CFConv` as a `MessagePassing` layer; `Interaction` with a short and an extra channel; `radius_graph` and `extra_graph` build the two edge sets; `ForceField`, `energy_and_forces`, `load_checkpoint`.
  - [src/pyg_check.py](src/pyg_check.py) checks all 41 trained checkpoints ([runs/pyg_check.log](runs/pyg_check.log)). Energies are identical, forces agree to within 1e-4, and test MAEs agree, so every result counts as a PyG result.
  - [src/test_pyg.py](src/test_pyg.py) has 11 tests, all passing:
    - graphs match brute force (no self or cross-molecule edges);
    - batching changes nothing;
    - rotation, translation and atom relabelling;
    - forces equal finite differences;
    - energy is smooth across the cutoffs;
    - zero-initialised extra channel = 3 Å model;
    - training works;
    - NVE conserves energy;
    - MPS matches CPU.
  - `torch_geometric` 2.8.1 is installed in `.venv`. PyG's own `radius_graph` needs the compiled `pyg-lib`, so `pyg_model.py` has a 6-line drop-in version.
- [ ] A short demo (notebook or README): load a model → build the graph → forces → a few MD steps. The blog's PyG snippets come from it.
- [ ] Clean the repo, write the README, commit (when you say). Submit the repo link; make sure the mentor has access.

**Figures** ([src/figures.py](src/figures.py) makes figs 1–7 in story order; each title states the takeaway. Rerun it after tonight's controls to fill in the chemistry and global-node points.)
- [ ] Concept: a molecule render with the 3 Å graph plus the k=2 extra edges dashed (PyMOL, [src/render_traj.py](src/render_traj.py)).
- [ ] Model diagram: two message channels, which layers use them.
- [x] fig1 main result: 3 Å + 4 chosen edges beats every cutoff (bars with seed dots and edge counts).
- [x] fig2 rankings at k=2 and k=4: when edges are scarce, the rule matters, and influence picks worst.
- [x] fig3 what gets selected: message size spends 80% of its budget on pairs three bonds apart (torsions).
- [x] fig4 influence vs distance, coloured by atom type, with each rule's picks overlaid.
- [x] fig5 reach between bases vs error: more reach doesn't buy accuracy (global node points come tonight).
- [x] fig6 learning curves. The gap holds on AT-AT-CG-CG; on AT-AT the cutoffs are still catching up (val gap 0.2 → 0.08).
- [x] fig7 MD time to failure at 300 K.
- [ ] MD GIFs: DFT reference, a stable 300 K model trajectory with extra edges dashed, a failure.
- Timing goes in a table, not a cost-vs-error plot. GPU single-config timing reverses the ranking, so the plot would be misleading.
- [ ] Transfer AT-AT → AT-AT-CG-CG (Emiyare's part).

**Blog post (Medium)**
- [ ] Motivation → background (SchNet, cutoffs, MD22) → method (two channels, selection rules) → results → ablations → why influence ≠ usefulness → speed → MD and limitations → PyG snippets → conclusion. Include the Medium account name.

## Files (uncommitted)
- Code: [src/bench_eval.py](src/bench_eval.py), [src/analyze_selection.py](src/analyze_selection.py), [src/prune_score.py](src/prune_score.py), [src/md.py](src/md.py), [src/render_traj.py](src/render_traj.py).
- Runs:
  - [runs/edges_blocked/](runs/edges_blocked/): main sweep, seed 0;
  - [runs/overnight/](runs/overnight/): seed 1, message size, k=2 at full training;
  - [runs/edges_k2/](runs/edges_k2/): short exploratory k=2 runs;
  - [runs/sel_checks/](runs/sel_checks/): teacher agreement;
  - [runs/bench/](runs/bench/): timing;
  - [runs/md/](runs/md/): MD.
- Figures so far: [figs/test_dft_atcg.gif](figs/test_dft_atcg.gif) (test render).
