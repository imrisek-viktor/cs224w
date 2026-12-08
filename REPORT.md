# Which Atoms Need to Talk? Selecting Edges for Fast GNN Force Fields
*CS224W final report, results draft (Dec 8). Numbers are test force MAE in kcal/mol/Å unless stated. Figure numbers refer to `figs/`, to be redone.*

## 1. Motivation
Machine-learned force fields are GNNs on a radius graph: atoms closer than $r_c$ exchange messages, and forces are $\mathbf{F}_i = -\partial E/\partial \mathbf{r}_i$. Cost scales with the number of edges, which grows as $r_c^3$. At 3 Å each atom has about 7 neighbours; at 5 Å it has 19–25. Small radii are cheap but lose accuracy. **Can a 3 Å graph plus a few well-chosen extra edges match a large radius at a fraction of the cost, and which edges are they?**

## 2. Setup
- **Data.** MD22 AT-AT (60 atoms, two stacked A–T base pairs) and AT-AT-CG-CG (118 atoms, adds two G–C pairs). Train / val / test = 3000 / 500 / 5000 and 2000 / 500 / 2000 frames.
- **Split.** Blocked: val and test frames are at least 101 MD steps from any training frame. All model choices are made on val.
- **Training.** Energy + force MSE, Adam, warmup-stable-decay schedule, 1200 (AT-AT) / 800 (AT-AT-CG-CG) epochs. Two seeds for the main rows; one-seed rows are marked *.

## 3. Model
A SchNet-style network ($L=3$ layers, 64 features) with two message channels:
$$
\mathbf{h}_i \leftarrow \mathbf{h}_i + \sum_{j:\,d_{ij}<3\,\text{Å}} \phi\big(\mathbf{h}_j, \mathrm{rbf}(d_{ij})\big) f_c(d_{ij})
\;+\; \sum_{j \in \mathcal{S}(i)} \tilde\phi\big(\mathbf{h}_j, \widetilde{\mathrm{rbf}}(d_{ij})\big) \tilde f(d_{ij}).
$$
- The first sum is the usual 3 Å cutoff graph.
- The second is a **fixed list $\mathcal{S}$ of extra pairs**, chosen once per molecule. It has its own filter and a distance basis on [0, 7] Å, is used in layers ≥ 2, and starts at zero.
- Because the list is fixed, edges never switch on or off, so the energy stays smooth for MD. Building the graph costs one distance computation per pair.
- A budget of $k$ means $k$ extra edges per atom, i.e. $kN/2$ pairs.

*[Fig: model diagram. PyG snippets: `CFConv(MessagePassing)`, `extra_graph`, `Interaction`.]*

## 4. Choosing the extra pairs
| ranking | how pairs are chosen | needs a trained model |
|---|---|---|
| nearest | shortest median distance beyond 3 Å | no |
| teacher influence | $I_{ij} = \lVert \partial \mathbf{F}_i / \partial \mathbf{r}_j \rVert$ in a trained 5–6 Å cutoff model | yes |
| message size | mean message size $\lVert \tilde\phi \tilde f \rVert$ in a 3 Å model given all pairs | yes |
| random | uniform among candidates | no |
| **three bonds apart (chem14)** | every pair i–a–b–j (three covalent bonds) beyond 3 Å | no |

## 5. Results

### 5.1 A few chosen edges beat every cutoff
| | AT-AT edges | AT-AT | AT-AT-CG-CG edges | AT-AT-CG-CG |
|---|---|---|---|---|
| cutoff 3 Å | 449 | 1.99 | 865 | 2.27 |
| cutoff 4 Å | 768 | 1.38 | 1532 | 2.02 |
| cutoff 5 Å | 1187 | 1.32 | 2364 | 2.01 |
| cutoff 6 Å | | | 3318 | 2.08 |
| cutoff 4 Å, same parameters as ours (F=76) | 768 | 1.32* | 1532 | 1.92 |
| cutoff 5 Å, same parameters as ours (F=76) | 1187 | 1.28* | 2364 | 1.88 |
| 3 Å + random, k=4 | 682 | 1.46 | 1333 | 2.33 |
| 3 Å + best learned, k=2 (message size) | 563 | 1.36 | 1115 | 1.79 |
| 3 Å + best learned, k=4 | ~670 | 1.07 (message size) | ~1320 | 1.61 (teacher) |
| **3 Å + three bonds apart (chem14)** | 575 | **1.21** | 1133 | **1.60** |
| 3 Å + three or four bonds apart (chem15) | 743 | 1.08 | 1433 | 1.55 |

*Edges: directed edges per molecule. Our two-channel model has 85,953 parameters, a 64-feature cutoff model 62,913; the F=76 cutoffs have 86,109.*
- On AT-AT-CG-CG, 3 Å plus about one extra pair per atom (chem14) is 15% more accurate than the best cutoff with the same number of parameters (1.60 vs 1.88), with half its edges.
- Giving the cutoffs the same parameter count helps them by 0.04–0.13 but does not close the gap.
- Random extra edges don't help, so which edges you add matters.
- Larger graphs stop helping on AT-AT-CG-CG: 6 Å is worse than 4 Å.

*[Fig 1: main bars with seed dots and edge counts.]*

### 5.2 Speed
Energy + forces per configuration, AT-AT-CG-CG (Apple M4 Pro; "GPU" is MPS):

| | edges | MAE | CPU, 1 config (ms) | GPU, 32 configs (ms) |
|---|---|---|---|---|
| cutoff 3 Å | 865 | 2.27 | 2.22 | 0.25 |
| 3 Å + message size k=2 | 1087 | 1.79 | 2.72 | 0.33 |
| **3 Å + chem14** | 1133 | **1.60** | **2.82** | **0.33** |
| cutoff 4 Å | 1532 | 2.02 | 3.13 | 0.46 |
| cutoff 5 Å | 2364 | 2.01 | 4.58 | 0.66 |

*All rows from one interleaved run (`runs/bench/v3/`).*
- Time follows edge count. chem14 is 38% faster than 5 Å on CPU and 2× faster on the GPU with 32 configurations, and it is more accurate.
- On the GPU with a single configuration, launch overhead dominates and the two-channel model is about 2 ms slower.

### 5.3 Which ranking? Influence is mostly distance
| | AT-AT k=2 | AT-AT k=4 | AT-AT-CG-CG k=2 | AT-AT-CG-CG k=4 |
|---|---|---|---|---|
| nearest | 1.50 | 1.12 | 1.82 | 1.66 |
| teacher influence | 1.61 | 1.09 | 1.98 | 1.61 |
| message size | **1.36** | **1.07** | **1.79** | 1.65 |

- **What influence adds beyond distance (reviewer question):**
  - Influence and distance agree at rank correlation 0.80 (AT-AT-CG-CG) and 0.63 (AT-AT).
  - The rest is atom type: at the same distance, heavy-atom pairs score about 2× and H pairs about 0.5×.
- **When edges are scarce (k=2), influence is the worst ranking.** Its picks are heavy-atom pairs that the 3 Å graph already connects in two hops, so a direct edge adds little.
- **Message size wins at k=2.** It measures what a model actually uses given the 3 Å graph, rather than what matters in the abstract.
- **At k=4 the lists overlap about 75%, and all rankings are close.**

*[Fig 4: influence vs distance by atom type, with each ranking's picks.]*

### 5.4 What the best ranking found: torsion pairs
**80% of message size's k=2 picks are pairs three bonds apart**, mostly H–heavy. *[Fig 3: selected pairs by number of bonds apart.]*

Why these pairs matter:
- Pairs one or two bonds apart are always within 3 Å. They fix bond lengths and angles.
- A pair three bonds apart (i–a–b–j) is at about 3.0–3.6 Å. Its distance encodes the **torsion angle** around the a–b bond.
- A distance-only model can't easily infer that angle from short edges.
- Classical force fields have a dedicated term for exactly these pairs.

So we tested the rule directly:

| | AT-AT | AT-AT-CG-CG | question |
|---|---|---|---|
| message size k=2 | 1.36 | 1.79 | |
| **chem14: all pairs three bonds apart** | **1.21** | **1.60** | is the rule enough? |
| random pairs inside a base, same count | 1.66 | 2.02 | is it torsion pairs specifically? |
| chem14 + message size's picks | 1.20 | 1.66 | does the learned ranking add anything? |
| three or four bonds apart (chem15, k≈5) | 1.08 | **1.55** | rule-only at a larger budget |
| best learned k=4 | 1.07 | 1.61 | |

*Two seeds each; seed spread is 0.00–0.03 for these rows.*

- **The rule beats every learned ranking at the same budget.** It has no training and no teacher. Both seeds of chem14 agree to within 0.004.
- **It is the torsion pairs specifically.** Random long pairs inside a base help much less. Caveat: those random pairs sit further apart (median 4.6 vs 3.4 Å).
- **The learned ranking adds nothing on top of the rule.**
- **At a larger budget the rule still matches or beats the learned lists.** On AT-AT-CG-CG chem15 is the best model overall.
- **Takeaway:** the learned rankings rediscovered the torsion terms of a classical force field.

**How many bonds apart?** Same rule, different bond counts (pairs beyond 3 Å only; 4 and 3–5 bonds are one seed):

| bonds apart | AT-AT pairs | AT-AT | AT-AT-CG-CG pairs | AT-AT-CG-CG |
|---|---|---|---|---|
| 3 (chem14) | 66 | 1.21 | 126 | 1.60 |
| 4 only | 84 | 1.41* | 150 | 1.82* |
| 3–4 (chem15) | 150 | 1.08 | 276 | 1.55 |
| 3–5 | 206 | 1.07* | 380 | 1.56* |
| all candidate pairs, any bond count | 285 | 1.05* | 1087 | 1.90* |

- **Three bonds is the key number.** Four-bond pairs alone are clearly worse than three-bond pairs alone, even though there are more of them.
- **Four-bond pairs help on top of three-bond pairs; five-bond pairs add nothing.** Beyond that, more pairs hurt on AT-AT-CG-CG.

### 5.5 Reach between bases is not the bottleneck
- **Our hypothesis was over-squashing.** Atoms in different bases interact only through a few hops, so their information gets diluted along the way.
- **Reach is low for every extra-edge list, yet they win.**
  - We measure reach as the fraction of atom pairs in different bases that can affect each other within 3 layers.
  - For stacked neighbour bases, reach is 44–62% with the extra-edge lists vs 82–99% with 4–5 Å cutoffs.
  - The cutoffs reach further but are still less accurate.
- **A global node adds nothing.** We tried one that sends an MLP of the mean atom state to every atom in layers 2–3:
  - cutoff 3 Å: 1.99 → 1.98 (AT-AT), 2.27 → 2.25 (AT-AT-CG-CG);
  - message size k=4: 1.07 → 1.08 and 1.65 → 1.63.
- What the 3 Å model lacks is local angular information, not long-range reach. *[Fig 5: reach vs error, optional.]*

### 5.6 Training twice as long (1 seed)
| | AT-AT test, 1200 → 2400 epochs | AT-AT val, 2400 | AT-AT-CG-CG test, 800 → 1600 epochs | AT-AT-CG-CG val, 1600 |
|---|---|---|---|---|
| cutoff 5 Å | 1.32 → 1.21 | 0.93 | 2.01 → 1.74 | 1.78 |
| message size k=4 | 1.07 → **1.03** | **0.93** | 1.65 → 1.52 | 1.53 |
| chem14 | 1.21 → 1.13 | 1.01 | 1.60 → **1.48** | **1.46** |

- **Every model improves, and the cutoff improves most, so the gap shrinks.**
- **On AT-AT-CG-CG the extra-edge models still clearly lead:** chem14 is 15% better than 5 Å on test and 18% on val (gap 0.41 → 0.26).
- **On AT-AT the gap nearly closes:** on test the extra-edge models still lead, but on val 5 Å ties message size k=4 and beats chem14.
- **So part of the advantage is faster training.** It is a large part on the small molecule and a smaller part on the large one. We have not trained to convergence.

### 5.7 MD stability (300 K, 10 ps, 3 starting frames per model)
- **Every model eventually breaks a bond.** Energy is conserved, so the failures come from holes in the learned energy surface: a small model with little data.
- **Stability does not follow force error; if anything, the more accurate models break sooner.** Median time to failure on AT-AT-CG-CG:
  - 4.7 ps for the 3–5 Å cutoffs at 64 features;
  - 1.9 ps for the larger or longer-trained cutoffs (F=76, 1600 epochs);
  - 1.2 ps for the extra-edge models.
- So the earlier failures are not specific to extra edges: bigger cutoff models fail early too.
- With three starts per model the spread is large (0.1 to >10 ps), so we do not rank models by stability. We report it as a limitation.

*[Fig 7: time to failure. GIFs: DFT reference, a stable trajectory, a failure.]*

## 6. Transfer AT-AT → AT-AT-CG-CG (Emiyare)
Fine-tuning a 5 Å AT-AT model on AT-AT-CG-CG (`runs/transfer/RESULTS.md`, random-split pretraining, blocked split on the target):

| labelled AT-AT-CG-CG frames | from scratch | fine-tuned |
|---|---|---|
| 25 | 7.94 | 2.89 |
| 100 | 6.88 | 2.45 |
| 1000 | 4.64 | 2.13 |
| 2000 | 3.79 | 2.05 |

- With 25 labelled frames, fine-tuning beats training from scratch on 2000 frames.
- Zero-shot works on A and T (1.5–3.8) but not on C and G (10–15), which AT-AT never contains.
- **Link to the edge story:** the bond rule needs no teacher, so it gives the extra-edge list for a new molecule for free. *To do: fine-tune a 3 Å + chem14 model.*

## 7. Limitations
- One or two seeds per model (seed spread 0.00–0.05).
- The chemistry rule was proposed after inspecting message size's picks; it was then confirmed on fresh seeds.
- Small data (2000–3000 training frames). This likely explains why bigger graphs hurt on AT-AT-CG-CG.
- Longer training shrinks the gap to the 5 Å cutoff: nearly closed on AT-AT, still 0.26 on AT-AT-CG-CG (5.6). No model is trained to convergence.
- MD instability, as in 5.7.
- Timing on Apple hardware only.

## 8. Conclusion
- A 3 Å graph plus about one extra pair per atom, routed through its own channel, beats cutoffs up to 6 Å at roughly half the edges. This holds with the same parameter count and with twice the training on AT-AT-CG-CG.
- The extra pairs that matter are atoms three bonds apart, which carry torsion information.
- A one-line bond-graph rule finds them as well as or better than any learned ranking.
- Which atoms need to talk? The ones three bonds apart.
