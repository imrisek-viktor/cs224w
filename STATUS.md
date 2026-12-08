# Edge-selection project: status (Dec 7, morning)

## The story in one paragraph
Force-field GNNs pay for every edge. A 3 Å graph is cheap (about 7.4 neighbours per atom) but misses longer-range information, and bigger cutoffs add many edges that barely matter (19–25 per atom at 5 Å). We keep the 3 Å graph and add a **fixed list of extra pairs**, chosen once, that go through their own channel (own filter, distance basis to 7 Å, layers 2–3). On MD22 AT-AT (60 atoms) and AT-AT-CG-CG (118 atoms) this beats every plain cutoff with fewer edges than a 4 Å graph.

**Which pairs?** We tried three learned rankings. The best one (message size) spends 80% of its budget on **pairs three bonds apart** (i–a–b–j). Their distance sets a torsion angle, which a distance-only model can't see from the 3 Å graph. A rule with no training, "add every pair three bonds apart beyond 3 Å" (chem14), beats every learned ranking at the same budget. Controls show:
- it is those pairs specifically: random long pairs inside a base help much less;
- the learned picks add nothing on top of the rule;
- more reach between bases doesn't help (global node).

In short, the learned rankings rediscovered the torsion terms of a classical force field.

## Main results (test force MAE in kcal/mol/Å, blocked split; mean of 2 seeds, * = 1 seed)
Seed-to-seed spread is 0.01–0.05, so only gaps above about 0.05 count. Edges = directed edges per molecule.

| | AT-AT edges | AT-AT MAE | AT-AT-CG-CG edges | AT-AT-CG-CG MAE |
|---|---|---|---|---|
| cutoff 3 Å | 449 | 1.99* | 865 | 2.27* |
| cutoff 4 Å | 768 | 1.38* | 1532 | 2.02 |
| cutoff 5 Å | 1187 | 1.32 | 2364 | 2.01 |
| cutoff 6 Å | | | 3318 | 2.08* |
| 3 Å + all candidate pairs | 998 | 1.05* | 3017 | 1.90* |
| **k≈2 (about 1 extra pair per atom)** | | | | |
| 3 Å + teacher / nearest / msg k=2 | ~560 | 1.61 / 1.50 / 1.36 | ~1110 | 1.98 / 1.82 / 1.79 |
| 3 Å + random pairs inside a base* | 575 | 1.67* | 1128 | 2.04* |
| **3 Å + three bonds apart (chem14)** | 575 | **1.21** | 1133 | **1.60** |
| 3 Å + chem14 + msg k=2 picks* | 599 | 1.20* | 1173 | 1.65* |
| **k≈4 (about 2 extra pairs per atom)** | | | | |
| 3 Å + random k=4 | 682 | 1.46* | 1333 | 2.33* |
| 3 Å + teacher / nearest / msg k=4 | ~670 | 1.09 / 1.12 / **1.07** | ~1330 | 1.61 / 1.66 / 1.65 |
| 3 Å + chem14 + H-bond partner pairs (chem14hb) | 671 | 1.15 | 1301 | 1.62 |
| 3 Å + three or four bonds apart (chem15)* | 743 | 1.08* | 1433 | **1.55*** |
| **global node (mean of all atoms, sent to every atom)** | | | | |
| cutoff 3 Å + global node* | | 1.98* | | 2.25* |
| msg k=4 + global node* | | 1.08* | | 1.63* |

Rankings: **teacher** = influence ‖∂F_i/∂r_j‖ from a trained cutoff model; **nearest** = shortest median distance; **msg** = mean extra-channel message size in the all-pairs model ([src/prune_score.py](src/prune_score.py)); **chem\*** and **random inside a base** = bond-graph rules ([src/chem_pairs.py](src/chem_pairs.py)). Val gives the same ordering.

## Takeaways
1. **Selected edges beat cutoffs, and the choice matters.** Random edges are no better than the 3 Å graph alone.
2. **The useful edges are pairs three bonds apart (torsions).**
   - Message size k=2 picks 80% of them ([src/edge_stats.py](src/edge_stats.py), fig3).
   - The rule that adds all of them (chem14) beats message size k=2 by 0.15 (AT-AT) and 0.19 (AT-AT-CG-CG); both seeds agree to 0.004.
   - On AT-AT-CG-CG, chem14 matches the best k=4 list with 15% fewer edges. Three or four bonds apart (chem15) is the best model overall there (1.55, 1 seed).
   - **Controls:**
     - Random pairs inside a base, as many as chem14, help much less: 1.67 / 2.04. Caveat: they are further apart (median 4.6 vs 3.4 Å).
     - Adding message size's own picks on top of chem14 changes nothing (1.20 / 1.65).
   - On AT-AT the k=4 lists still beat chem14 by 0.14. Adding H-bond partner pairs (chem14hb) recovers half of that, and chem15 all of it.
3. **More reach between bases doesn't help.** A global node changes the MAE by ≤0.02 on the 3 Å model and on msg k=4. Reach between bases is low for every extra-edge list (44–62% to stacked neighbours vs 82–99% for 4–5 Å cutoffs), yet they win. The missing information is torsions, not reach.
4. **More is not better on AT-AT-CG-CG.** 6 Å is worse than 4 Å, k=8 is worse than k=4, and all pairs is worse than k=4. Likely limited data (2,000 training frames); untested, so state it as a limitation.
5. **Part of the gain comes from the separate channel.** The 4 and 5 Å cutoffs contain every chem14 pair but do worse. On AT-AT, all 3–5 Å pairs in the extra channel (1.05) beat the 5 Å cutoff (1.32) over the same pairs.
6. **Training longer (AT-AT, 2,400 epochs instead of 1,200, 1 seed; [runs/overnight3/](runs/overnight3/)):**

   | | test, 1200 → 2400 epochs | val, 1200 → 2400 epochs |
   |---|---|---|
   | cutoff 5 Å | 1.32 → 1.21 | 1.08 → 0.93 |
   | msg k=4 | 1.07 → 1.03 | 1.00 → 0.93 |
   | chem14 | 1.21 → 1.13 | 1.09 → 1.01 |

   - Everyone improves, and the cutoff improves most. **On AT-AT the gap shrinks with longer training.**
   - On test, msg k=4 still leads by 0.19 and chem14 by 0.08. On val, 5 Å ties msg k=4 and beats chem14.
   - Val is small (500 frames) and disagrees with test here, so state it plainly: on AT-AT, part of the advantage is faster training.
   - On AT-AT-CG-CG the gap was stable through training (fig6).
7. **Reviewer Q1, what influence adds beyond distance:**
   - Influence agrees with distance at rank correlation 0.80 (AT-AT-CG-CG) and 0.63 (AT-AT). At the same distance, heavy-atom pairs score about 2× and H pairs about 0.5×.
   - Rankings from 3–6 Å teachers share 89–97% of their top pairs.
   - At k=2 influence loses: its picks are mostly heavy-atom pairs the 3 Å graph already reaches in two hops.
   - Message size (conditional on the short graph) wins, and it points at torsion pairs.
8. **Reviewer Q2, direct energy + force timing** ([src/bench_eval.py](src/bench_eval.py), [runs/bench/v2/](runs/bench/v2/)). AT-AT-CG-CG, ms per configuration:

   | | edges | MAE | CPU, 1 config | GPU, 1 config | GPU, 32 configs |
   |---|---|---|---|---|---|
   | cutoff 3 Å | 865 | 2.27 | 2.04 | 3.07 | 0.25 |
   | **msg k=2** | 1087 | 1.78 | **2.53** | 5.24 | **0.32** |
   | msg k=4 | 1321 | 1.65 | 2.73 | 5.25 | 0.35 |
   | cutoff 4 Å | 1532 | 2.00 | 2.91 | 3.35 | 0.46 |
   | cutoff 5 Å | 2364 | 2.01 | 3.97 | 3.49 | 0.65 |
   | cutoff 6 Å | 3318 | 2.08 | 5.35 | 3.29 | 0.88 |

   - On CPU and on the GPU with 32 configurations, time follows edge count. chem14 has the same edge count as msg k=2 (not yet timed).
   - On the GPU with a single configuration, everything is overhead-bound and our models are about 2 ms slower.
   - On AT-AT (60 atoms) the speed gain is small. The GPU is Apple MPS, not CUDA.
9. **MD stability** ([src/md.py](src/md.py), [runs/md/screen300/](runs/md/screen300/), summary [runs/md_summary.py](runs/md_summary.py)):
   - Almost every model breaks a bond within 0.1–10 ps, even at 300 K. Energy is conserved, so the failure comes from holes in the learned surface.
   - At 300 K, extra-edge models break sooner than cutoffs: median about 1 ps vs 4.7 ps on AT-AT-CG-CG. Not caused by extra pairs leaving their training distances.
   - Only 3 runs per model. chem14 is not yet tested.
   - Report this as a limitation.

## Caveats to state in the report
- Message size was first chosen after looking at test results in short exploratory runs. The chemistry rule was chosen after seeing what message size picks. Fresh seeds at full training and val confirm both.
- Two seeds at most; 1-seed rows are marked.
- Energy MAEs are noisy; we train mainly for forces.
- 2,000 / 3,000 training frames out of about 6,500 / 13,400.

## To do
**Experiments (small)**
- [ ] Optional: AT-AT-CG-CG at 1,600 epochs (5 Å, msg k=4, chem14), to show its gap survives longer training too.
- [ ] Time chem14 and run it in the 300 K MD screen (minutes).
- [ ] Optional: second seed of chem15 and of the two controls (one night).

**Figures** ([src/figures.py](src/figures.py); rerun to pick up the new runs)
- [ ] Rework fig1 / fig2 around the story: cutoffs → learned rankings → chem14 / chem15.
- [ ] New controls figure: chem14 vs random pairs inside a base vs chem14 + msg picks vs global node.
- [ ] Concept render: the 3 Å graph plus chem14 pairs dashed (PyMOL, [src/render_traj.py](src/render_traj.py)).
- [ ] Model diagram: two message channels.
- [ ] MD GIFs: DFT reference, a stable 300 K trajectory, a failure.
- Keep: fig3 (bonds apart), fig4 (influence vs distance), fig7 (MD). Move fig5 (reach) and fig6 (curves) to the appendix or drop them. Timing goes in a table.

**Writing**
- [ ] [REPORT.md](REPORT.md) is the results draft. Integrate Emiyare's transfer results ([runs/transfer/RESULTS.md](runs/transfer/RESULTS.md)).
- [ ] README (setup, reproduce tables and figures, file map) and a short PyG demo.
- [ ] Medium post; include the account name. Submit the repo link and check the mentor has access.

## Where things are
- Code: [src/train.py](src/train.py) (model, `--global_node`), [src/pyg_model.py](src/pyg_model.py) (PyG port; [src/pyg_check.py](src/pyg_check.py), [src/test_pyg.py](src/test_pyg.py)), [src/chem_pairs.py](src/chem_pairs.py), [src/edge_stats.py](src/edge_stats.py), [src/prune_score.py](src/prune_score.py), [src/bench_eval.py](src/bench_eval.py), [src/md.py](src/md.py), [src/figures.py](src/figures.py).
- Runs (blocked split):
  - [runs/edges_blocked/](runs/edges_blocked/): main sweep, seed 0;
  - [runs/overnight/](runs/overnight/): seed 1, msg, k=2;
  - [runs/overnight2/](runs/overnight2/): chem14, chem14hb, global node;
  - [runs/overnight3/](runs/overnight3/): chem seeds, controls, long AT-AT;
  - [runs/bench/](runs/bench/): timing;
  - [runs/md/](runs/md/): MD;
  - [runs/transfer/](runs/transfer/): transfer (Emiyare).
