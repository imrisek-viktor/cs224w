# Drop-in replacements for report_draft_v2 (Dec 9)

Each block says where it goes. Numbers come from REPORT.md and STATUS.md (commit 1a67874). "Two runs" means two seeds.

---

## 1. Motivation, last paragraph (replaces "With four extra edges per atom ... 44% fewer edges.")

> With four extra edges per atom, our model's test error is 15 to 20% lower than that of the best plain cutoff on both molecules we tried, with 44% fewer edges. When we give the cutoff models as many parameters as ours, the gap is 12 to 16%. The most useful edges turned out to connect atoms three covalent bonds apart, and simply adding all of those pairs, with no learned ranking, works as well as anything else we tried.

(Keep the red sentences before and after it as they are.)

---

## 2. Results: replace the paragraph "Part of the improvement comes from the second channel itself ..."

> Part of the improvement comes from the second channel itself. It gives the model more parameters (86,000 against 63,000) and lets it treat close and distant neighbors differently. To see how much of the gain is just parameters, we widened the cutoff models from 64 to 76 features, which also gives them 86,000 parameters. This helped them a little. The 5 Å cutoff went from 1.32 to 1.28 on AT-AT and from 2.01 to 1.88 on AT-AT-CG-CG. Four chosen edges per atom still do better (1.07 to 1.12 and 1.61 to 1.65). On AT-AT-CG-CG the gap is clear on both the test and validation sets. On AT-AT it is small, and on the validation set the wider 5 Å model is about as good as ours (1.02 against 1.00 to 1.05). On AT-AT-CG-CG the choice of edges also matters. With the same number of parameters, random edges give 2.33, all candidate pairs 1.90, and four chosen edges 1.61 to 1.65.

Optional for Figure 3: add the two 76-feature cutoffs as hollow grey circles at the same edge counts as 4 Å and 5 Å (AT-AT 1.32 and 1.28; AT-AT-CG-CG 1.92 and 1.88), and add "hollow: cutoff with as many parameters as ours" to the caption.

---

## 3. The PLACEHOLDER: replace the whole yellow block with this section

### Three bonds apart

> If most of the useful edges are pairs three bonds apart, we might not need a learned ranking at all. We tested this with a simple rule: add every pair of atoms that are three covalent bonds apart and more than 3 Å apart in the median training configuration. This gives 66 pairs for AT-AT and 126 for AT-AT-CG-CG, about two edges per atom, so it compares directly with the two-edge budget above.
>
> The rule beats every learned ranking at that budget: 1.21 against 1.36 for message size on AT-AT, and 1.60 against 1.79 on AT-AT-CG-CG. Its two runs agree to within 0.004. On AT-AT-CG-CG it is as good as the best four-edge lists (1.61 to 1.65) with about 15% fewer edges. It is also 20% better than the best plain cutoff with half its edges, or 15% better than a cutoff with as many parameters. Picking the edges needs no teacher model and no training, only the bond graph.
>
> We ran three checks, with two runs each unless noted:
>
> - **Is it these pairs specifically, or any distant pair inside a base?** Random pairs inside a base, as many as the rule adds, give 1.66 and 2.02, which is far worse. The random pairs are a bit further apart on average (4.6 Å against 3.4 Å), so this comparison is not perfect.
> - **Does the learned ranking add anything on top?** Adding message size's picks to the rule changes nothing (1.20 and 1.66).
> - **Does the number three matter?**
>   - Pairs exactly four bonds apart, on their own, give 1.41 and 1.82 (one run). That is much worse than three bonds, even though there are more of them.
>   - Adding the four-bond pairs on top of the three-bond pairs helps: 1.08 and 1.55, our best result on AT-AT-CG-CG.
>   - Adding five-bond pairs as well changes nothing (1.07 and 1.56, one run).
>
> So the learned rankings found the same pairs that classical force fields handle with a separate torsion term. A distance-only model with a 3 Å graph has a hard time inferring the twist around a bond, and one extra edge per torsion pair gives it that directly.

Table version, as a figure or image since Medium has no tables. Test force MAE; AT-AT / AT-AT-CG-CG:

| extra pairs (beyond 3 Å) | edges per atom | AT-AT | AT-AT-CG-CG |
|---|---|---|---|
| none (3 Å cutoff) | 0 | 1.99 | 2.27 |
| message size, best learned at this budget | 2 | 1.36 | 1.79 |
| **three bonds apart** | 2 | **1.21** | **1.60** |
| random pairs inside a base | 2 | 1.66 | 2.02 |
| three bonds apart + message size's picks | 2.5 | 1.20 | 1.66 |
| four bonds apart only* | 2.5–2.8 | 1.41 | 1.82 |
| three or four bonds apart | 5 | 1.08 | 1.55 |
| three to five bonds apart* | 6.5–7 | 1.07 | 1.56 |

\* one run

> **What about long-range contacts?** Our original idea was that a short radius loses information between bases (over-squashing). To check this, we added a global node: it averages all atoms and sends the result back to every atom, so any two atoms can exchange information in one step. It changed the error by at most 0.02, for both the 3 Å model (1.99 to 1.98, 2.27 to 2.25) and the four-edges-per-atom model (1.07 to 1.08, 1.65 to 1.63). Together with the result above, this suggests that the 3 Å graph is missing local information about twists, not long-range information between bases.

### Training longer
(New short subsection after the one above, before Speed.)

> Our models are not trained to convergence, so we trained three of them for twice as long (one run each). Everything improved, and the 5 Å cutoff improved most.
>
> - **On AT-AT-CG-CG the gap shrank but stayed clear:** 1.74 for 5 Å, against 1.52 for four message-size edges per atom and 1.48 for three bonds apart.
> - **On AT-AT it nearly closed:** 1.21 against 1.03 and 1.13 on the test set, and on the validation set the 5 Å model tied the best of ours.
>
> So part of our advantage is that the extra-edge models learn faster. On the small molecule this may be most of it.

---

## 4. Speed: add one sentence at the end of the paragraph after Figure 6

> The three-bonds-apart list has about as many edges as two message-size edges per atom (1,133 against 1,087), and when we timed the two together they ran at the same speed: 2.8 against 2.7 ms on the CPU, and 0.33 ms each on the GPU with 32 configurations.

(Figure 6 and the rest of the paragraph use the earlier timing run. The new run was about 10% slower across all models, so I didn't mix its numbers into the figure.)

---

## 5. Running MD: replace the paragraph after Figure 7 ("Most runs broke a bond before 10 ps ...")

> Most runs broke a bond before 10 ps (Figure 7 shows one example of each outcome). At first the models with extra edges seemed to break sooner. On AT-AT-CG-CG the median time was about 1 ps for them and about 5 ps for the plain cutoffs. But the cutoff models with more parameters, or trained for twice as long, also broke early, with a median of about 2 ps. So the early failures seem to come with fitting the training data more closely, not with the extra edges themselves. Our guess is that the more accurate models fit the training configurations better but behave worse on geometries they have never seen. With three runs per model these numbers are rough, but none of the models is ready for real simulations. More training data, especially of stretched bonds, would be the first thing to try.

---

## 6. Conclusion: replace both paragraphs before "The code, trained models ..."

> Adding a few well-chosen edges per atom to a 3 Å graph gave a lower error than any plain cutoff we tried, including cutoffs with as many parameters as our model. On the larger molecule it was also faster on a CPU than cutoffs of 4 Å and up. The edges that help most connect atoms three covalent bonds apart, which tell the model about the twist around bonds that the 3 Å graph often misses. A simple rule that adds all such pairs works as well as any learned ranking. The main weakness is stability in MD, although the cutoff models that fit the data as well were not stable either.
>
> There are some limits to keep in mind.
>
> - **Edge lists.** A learned edge list refers to specific atoms in one molecule, so it can't be used directly on another, and influence and message size need an extra model to be trained first. The three-bonds-apart rule avoids both problems, since it only needs the bond graph.
> - **Faster training.** Part of our advantage is faster training. With twice as many epochs the cutoffs caught up on AT-AT and narrowed the gap on AT-AT-CG-CG.
> - **Few runs.** We tested two related molecules with at most two runs per setting.
> - **How we found the methods.** We first noticed that message size worked well by looking at test results from short runs. We came up with the three-bonds-apart rule after looking at what message size picked. Both were then confirmed with full-length runs on new seeds.
>
> Next, we would like to try this on a larger MD22 system. We would also like to combine the two halves of the project by fine-tuning a model with three-bonds-apart edges from AT-AT to AT-AT-CG-CG, which the rule makes possible without choosing new edges.

**Repo link:** GitHub says the repository moved to https://github.com/imrisek-viktor/cs224w. Update the link in the last paragraph, or rename it back.
