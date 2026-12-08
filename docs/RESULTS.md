# Results

What was measured, how, and what it shows. To reproduce any of it, see the
[user guide](USER_GUIDE.md).

Contents: [setup and baselines](#results) · [learned fixed weights](#learned-fixed-weights) ·
[status against the proposal](#status-against-the-proposal). The tables come from
`python -m adhoc_teamwork.scripts.report_tables` and
`python -m adhoc_teamwork.scripts.gain_breakdown`.

## Results

Everything below is on real Overcooked, against ZSC-Eval's 20 held-out biased
evaluation partners (10 distinct agents, at two checkpoints each) unless a table says
otherwise, with 20 episodes in each player position. Returns are sparse team reward, 20
per soup. Files are in `adhoc_teamwork/results/overcooked/`.

**Statistics.** Differences are paired over partners, with 95% bootstrap intervals over
the distinct partner agents. Each column of a table asks one question across layouts and
populations, so it is treated as one family of comparisons: p-values come from exact
sign-flip tests over the same agents and are Holm-corrected within the column, and **†**
marks a difference that is significant at 0.05 after that correction. With 10 agents no
p-value can be below 2/1024, so a correction over a whole table could leave nothing
significant by construction. With the 5 E3T agents it is 2/32, so E3T differences are
never significant. The number of distinct partners, not training seeds, is what limits
these tests. They also treat each method's mean over its training seeds as fixed, so they
ask whether a difference holds across partners, not across training runs: where one seed
behaves very differently from the rest, a difference can be significant and still come
from that seed (see **Leaving one generator out of training**). Tables without †
(cross-play, the gain breakdown, the policies trained here) are uncorrected. `python -m adhoc_teamwork.scripts.report_tables` prints every corrected
table.

**Partner groups.** Besides the biased agents, every method also played against unseen
agents from other generators: a MEP population, 8 self-play agents, a TrajeDi population,
10 COLE agents (from populations of 25 and 50, not the baseline's 75) and the 5 E3T agents.
A group is left out for a population whose members trained with its agents (ZSC-Eval's
stage-2 agents trained with self-play seeds 1-15 and, through the swapped folder labels,
possibly the TrajeDi population; they never saw `mep-S1-s10`), and a baseline is left out
of a group it trained with or is part of (`experiment.GROUP_SEEN_BY_BASELINES`).

The rest of `adhoc_teamwork/results/` is the small gridworld run, which
only shows that the pipeline runs.

**Validation.** Replaying ZSC-Eval's published pairings through our adapter,
wrappers and rollout code reproduces its numbers: mean return 258.8 vs. 258.5
published on `unident_s` (r = 0.997 over 240 pairings) and 119.4 vs. 119.5 on
`random0_medium` (r = 0.995 over 240 pairings), and 63.8 vs. 64.4 on `random3` (r = 0.986
over 320 pairings, including COLE and E3T). COLE and E3T also reproduce on the other two
layouts: 267.4 vs. 268.5 on `unident_s` (r = 0.992) and 131.9 vs. 130.6 on `random0_medium`
(r = 0.997), over 80 pairings each. A second replay on different hardware gives the same
result (see [running locally](USER_GUIDE.md#running-real-overcooked-locally)).

**Layouts.** `unident_s` and `random0_medium`, plus `random3`, where self-play collapses (20.6)
while stage-2 agents reach 75-92, and picking the best of the 12 `s2-mix` members for each
partner beats the best family by about 30% (118.7 vs. 91.6). `small_corridor` was the other candidate, but returns there top out
around 2.4 soups per episode.

**Baselines.** All ZSC-Eval's own trained agents, 5 seeds each, sampled / argmax:

| Layout | MAPPO | TrajeDi | HSP | FCP | MEP | COLE | E3T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unident_s` | 179.8 / 165.5 | 298.9 / 301.7 | 290.5 / 293.7 | 304.7 / 307.3 | **305.6 / 308.6** | 253.2 / 240.7 | 275.4 / 268.6 |
| `random0_medium` | 118.4 / 113.5 | 103.8 / 104.0 | **134.3 / 140.8** | 118.3 / 115.6 | 116.3 / 119.1 | 125.8 / 126.1 | 125.6 / 130.9 |
| `random3` | 20.6 / 18.1 | 77.6 / 73.6 | 87.2 / 84.7 | 88.6 / **88.3** | **91.6** / 85.9 | 75.1 / 71.3 | 76.5 / 73.7 |

COLE (its largest, 75-member population) and E3T are not the best baseline on any layout.

**The populations.** Each ensemble combines one of three populations, with a weighting
network trained for 1000 iterations with an actor-critic estimator. The main runs, like
the baselines, have 5 training seeds; ablations and other variants have 3 unless noted.

- `traj-full10`: a whole 10-member TrajeDi stage-1 population. Each member trained in
  self-play with a bonus for differing from the others, and never with anyone else.
- `s2-mix`: 12 stage-2 agents (3 seeds each of TrajeDi, HSP, FCP, MEP). These are the
  baselines themselves, each already trained to work with many partners.
- `hsp-w1`: 10 specialists, each the teammate co-trained with one biased agent outside
  the benchmark set.

Unless noted, `traj-full10` trained against self-play partners, and `s2-mix` and
`hsp-w1` against self-play partners plus biased agents outside the benchmark set. Those
biased agents are never evaluation partners, but they come from the same generator, so
that is a weaker test of generalization (see **Training partners** below).

Every method ran both ways: sampling its action, or taking the most probable one
(argmax, which is how Section 4 describes the ensemble). Compare within a column.

| Layout | Population | Uniform, sampled | Adaptive, sampled | Uniform, argmax | Adaptive, argmax |
|---|---|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | 175.9 | 175.1 | 171.2 | 176.6 |
| | `s2-mix` | 297.1 | 301.6 | 316.9 | **320.8** |
| | `hsp-w1` | 192.8 | 266.3 | 236.0 | 273.3 |
| | *Best baseline (MEP)* | | *305.6* | | *308.6* |
| `random0_medium` | `traj-full10` | 90.9 | 139.9 | 115.0 | 141.8 |
| | `s2-mix` | 112.5 | 141.1 | 156.4 | **162.0** |
| | `hsp-w1` | 97.2 | 142.2 | 115.2 | 151.9 |
| | *Best baseline (HSP)* | | *134.3* | | *140.8* |
| `random3` | `traj-full10` | 21.4 | 27.7 | 20.4 | 30.4 |
| | `s2-mix` | 82.5 | 97.7 | 104.7 | **105.1** |
| | `hsp-w1` | 38.0 | 86.6 | 30.3 | 83.5 |
| | *Best baseline (MEP, FCP)* | | *91.6* | | *88.3* |

**Adaptive against uniform weights, same population.** It helps in most cases, by an
amount that depends heavily on the population. With sampled actions the gain survives the
correction in seven of nine cases. With argmax actions, five intervals lie above zero but
only `hsp-w1` on `random3` survives: the gains are as large, but vary more between partners.
Uniform weights learn nothing, so this credits adaptation with any benefit of favoring better
members; [learned fixed weights](#learned-fixed-weights) are the stricter test.

| Layout | Population | Sampled | Argmax |
|---|---|---:|---:|
| `unident_s` | `traj-full10` | -0.8 [-3.5, +0.9] | +5.3 [-0.3, +13.5] |
| | `s2-mix` | +4.5 [+2.4, +6.6] † | +4.0 [-2.5, +11.5] |
| | `hsp-w1` | +73.5 [+57.0, +93.3] † | +37.3 [+15.7, +57.0] |
| `random0_medium` | `traj-full10` | +48.9 [+27.8, +72.4] † | +26.7 [+4.9, +49.8] |
| | `s2-mix` | +28.6 [+22.1, +35.6] † | +5.6 [+0.9, +10.7] |
| | `hsp-w1` | +45.1 [+20.6, +74.1] † | +36.7 [+11.5, +67.2] |
| `random3` | `traj-full10` | +6.3 [-0.4, +16.4] | +10.0 [-0.5, +26.6] |
| | `s2-mix` | +15.2 [+9.7, +20.6] † | +0.4 [-4.2, +5.2] |
| | `hsp-w1` | +48.7 [+33.8, +63.4] † | +53.2 [+30.6, +75.4] † |

**Adaptive against the best baseline, like for like.**

| Layout | Population | Sampled | Argmax |
|---|---|---:|---:|
| `unident_s` | `traj-full10` | -130.5 [-183.2, -77.7] † | -132.0 [-185.5, -78.4] † |
| | `s2-mix` | -4.0 [-5.4, -2.5] † | **+12.3 [+4.7, +20.7]** |
| | `hsp-w1` | -39.2 [-60.5, -21.1] † | -35.3 [-57.3, -17.0] † |
| `random0_medium` | `traj-full10` | +5.5 [-11.0, +20.0] | +1.0 [-14.3, +14.0] |
| | `s2-mix` | +6.8 [-0.9, +13.9] | **+21.2 [+10.6, +30.9]** |
| | `hsp-w1` | +7.9 [-4.8, +19.5] | +11.1 [-3.7, +24.6] |
| `random3` | `traj-full10` | -63.9 [-82.2, -42.9] † | -57.9 [-77.3, -37.2] † |
| | `s2-mix` | +6.1 [-2.0, +15.0] | **+16.8 [+9.9, +23.6] †** |
| | `hsp-w1` | -4.9 [-18.4, +10.7] | -4.8 [-19.7, +11.4] |

Only `s2-mix` with argmax is ahead of the best baseline on all three layouts, with intervals
above zero on each, though only the `random3` difference survives the correction. Most of
that does not come from adaptation. The same ensemble with *uniform* weights and argmax
already gets +8.3 [-5.2, +20.7], +15.6 [+0.6, +29.2] and +16.4 [+11.4, +21.8].

On `random3`, `hsp-w1` is statistically level with the best baseline, although none of its
members scores above 39.8 alone: adapting takes it to about the best member per partner in
hindsight (86.6 vs. 88.0).

**Is the gain from observing the partner's trajectory?** The encoder ablations test this.
Each row is the complete encoder minus an ablated one, so a positive number means the
removed part helped:

| Layout | Population | No memory, sampled | No memory, argmax | Partner actions hidden, sampled | Partner actions hidden, argmax |
|---|---|---:|---:|---:|---:|
| `unident_s` | `hsp-w1` | +33.8 [+16.5, +52.4] † | +6.6 [-14.1, +27.3] | -0.5 [-3.1, +2.3] | +2.1 [-4.4, +8.9] |
| | `s2-mix` | +3.2 [+1.3, +5.0] † | +3.1 [-2.2, +9.3] | not run | not run |
| `random0_medium` | `hsp-w1` | +6.3 [+3.0, +9.9] † | +6.9 [+2.9, +10.8] | -0.7 [-2.8, +1.3] | -0.7 [-2.2, +0.7] |
| | `s2-mix` | +7.5 [+4.5, +10.8] † | +1.2 [-1.2, +3.5] | not run | not run |
| | `traj-full10` | +3.3 [+0.8, +5.7] | -2.6 [-9.1, +2.7] | -0.2 [-2.0, +2.0] | -3.7 [-5.4, -2.2] † |
| `random3` | `hsp-w1` | +5.6 [+1.7, +11.5] † | +14.7 [+3.9, +31.6] † | -2.6 [-4.4, -0.9] | -1.3 [-3.6, +1.0] |
| | `s2-mix` | +5.7 [+3.7, +7.7] † | +6.0 [+2.3, +9.7] | not run | not run |
| | `traj-full10` | +0.3 [-1.8, +2.3] | +3.1 [-1.2, +7.4] | -0.4 [-1.2, +0.3] | +0.0 [-0.7, +0.8] |

- **`hsp-w1` shows real partner adaptation.** Compare
  `adhoc_teamwork/results/overcooked/unident_s/hsp-w1/weight_traces_actor_critic-sp+biased.png` with
  the `-memoryless` version. With memory, the weights split by partner within about the
  first 50 steps, and the two checkpoints of one agent tend to go the same way. Without
  memory, all 20 panels look almost the same (std between partners 0.065 vs. 0.010 on
  `unident_s`; the drop is smaller on `random3`, 0.064 vs. 0.045). `s2-mix` and
  `traj-full10` show less of this on every layout (0.009-0.038, against 0.047-0.065 for
  `hsp-w1`), which fits members not specialized to partner styles.
- **Memory helps, but is not most of the gain.** Removing it costs significantly in six
  of eight comparisons with sampled actions, but only one of eight with argmax. Where the
  gain over uniform weights is above 10, the no-memory version keeps 54-93% of it with
  sampled actions and 69% or more with argmax. So much of the benefit is gating between
  sub-policies on the current state, which does include the partner's position and held
  item.
- **The partner's action input adds nothing measurable.** Hiding it makes no detectable
  difference in nine of ten comparisons and slightly helps in the tenth. This does not
  mean information about the partner is useless: weights still split by partner without
  it (std 0.064 on `unident_s`), since memory can infer behavior from the observations.

**Training partners.** The `hsp-w1` results above depend on the training partners
resembling the evaluation partners. Trained against self-play partners only, the gain on
`unident_s` mostly disappears, and on `random3` it shrinks to about 40% and is no longer
clearly above zero, which is the risk Section 9 warns about. It holds up better on
`random0_medium`.

| Layout | Trained against | Adaptive, sampled | Against uniform | Adaptive, argmax | Against uniform |
|---|---|---:|---:|---:|---:|
| `unident_s` | Self-play only | 219.7 | +26.9 [-3.9, +60.3] | 216.5 | -19.5 [-45.3, +5.4] |
| | Self-play + other biased agents | 266.3 | +73.5 [+57.0, +93.3] † | 273.3 | +37.3 [+15.7, +57.0] |
| `random0_medium` | Self-play only | 138.8 | +41.6 [+13.2, +75.4] † | 142.7 | +27.5 [-0.2, +60.4] |
| | Self-play + other biased agents | 142.2 | +45.1 [+20.6, +74.1] † | 151.9 | +36.7 [+11.5, +67.2] |
| `random3` | Self-play only | 57.4 | +19.4 [-2.5, +43.2] | 52.3 | +22.0 [-7.7, +53.5] |
| | Self-play + other biased agents | 86.6 | +48.7 [+33.8, +63.4] † | 83.5 | +53.2 [+30.6, +75.4] † |

**Unseen generators.** The biased agents are one generator of partners. The weighting
networks above trained against self-play agents and, for two populations, other biased
agents from the same generator as the evaluation partners. The next tables ask what
happens with partners from generators they never saw. First, the main runs on the other
partner groups, with argmax actions ("n/a" marks a group left out for that population):

| Against uniform weights | Population | MEP | Self-play | TrajeDi | COLE | E3T |
|---|---|---:|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | +1.7 [-0.6, +4.8] | +15.7 [-7.4, +44.4] | n/a | +1.7 [-4.0, +7.0] | -1.3 [-15.3, +8.1] |
| | `s2-mix` | +5.1 [-2.7, +13.7] | n/a | n/a | +6.0 [+4.0, +7.8] † | +4.6 [+2.5, +7.1] |
| | `hsp-w1` | +43.1 [+26.2, +60.6] † | +19.0 [+3.4, +33.7] | -11.5 [-22.8, +0.5] | -38.2 [-52.8, -24.4] † | -8.8 [-13.5, -4.4] |
| `random0_medium` | `traj-full10` | +51.4 [+27.4, +79.1] † | +37.3 [+10.6, +71.0] † | n/a | +30.6 [+11.7, +52.2] † | +49.8 [+29.8, +69.6] |
| | `s2-mix` | +8.1 [+2.4, +16.2] | n/a | n/a | +1.4 [-0.8, +3.4] | +6.1 [+3.3, +9.5] |
| | `hsp-w1` | +133.9 [+107.5, +159.3] † | +124.8 [+86.0, +165.0] † | +73.0 [+37.5, +114.0] † | +95.9 [+60.6, +127.9] † | +104.4 [+72.1, +134.9] |
| `random3` | `traj-full10` | +24.3 [+14.5, +34.4] † | +32.8 [+22.7, +43.1] † | n/a | +53.6 [+40.1, +67.1] † | +21.8 [+11.3, +32.2] |
| | `s2-mix` | -9.6 [-22.4, +2.2] | n/a | n/a | +1.5 [-2.3, +7.2] | +11.4 [+0.3, +22.6] |
| | `hsp-w1` | +84.4 [+69.2, +100.2] † | +88.0 [+71.5, +102.8] † | +99.2 [+80.1, +117.9] † | +35.9 [+13.7, +55.9] | -16.7 [-41.3, +8.0] |

| Against the best baseline | Population | MEP | Self-play | TrajeDi | COLE | E3T |
|---|---|---:|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | -3.8 [-13.1, +4.0] | -51.1 [-96.8, -15.9] | n/a | -143.5 [-171.4, -115.5] † | -90.4 [-110.9, -71.0] |
| | `s2-mix` | +5.6 [+1.2, +10.1] | n/a | n/a | -29.3 [-31.7, -26.9] † | -7.3 [-12.0, -2.6] |
| | `hsp-w1` | -6.1 [-12.5, +0.5] | -24.2 [-41.4, -10.6] † | -30.6 [-42.8, -15.3] † | -94.0 [-110.0, -78.0] † | -24.2 [-31.7, -15.8] |
| `random0_medium` | `traj-full10` | +15.7 [+8.1, +23.4] | +20.0 [+9.0, +30.5] | n/a | -2.6 [-5.9, +0.4] | -1.2 [-8.6, +6.2] |
| | `s2-mix` | +15.1 [+6.4, +24.1] | n/a | n/a | +3.0 [-0.7, +7.0] | +6.2 [+1.2, +11.1] |
| | `hsp-w1` | -10.0 [-27.6, +4.1] | -30.1 [-65.4, -1.6] | -20.0 [-54.3, +6.5] | -32.4 [-49.2, -19.1] † | -7.1 [-9.6, -4.4] |
| `random3` | `traj-full10` | -31.8 [-58.0, -5.1] | -1.7 [-22.1, +16.7] | n/a | -50.9 [-66.5, -35.4] † | -107.8 [-126.9, -92.7] |
| | `s2-mix` | +10.3 [+2.7, +17.7] | n/a | n/a | -5.7 [-12.9, +0.5] | -5.2 [-21.2, +7.4] |
| | `hsp-w1` | -26.6 [-37.8, -14.5] | -20.9 [-38.1, -1.9] | -20.2 [-37.3, -1.9] | -44.8 [-60.4, -30.5] † | -84.7 [-98.7, -68.7] |

- **Adapting still helps on most other generators, but not everywhere.** `hsp-w1` gains
  73-134 over uniform weights on every group on `random0_medium`, and 84-99 with MEP,
  self-play and TrajeDi partners on `random3`. On `unident_s`, the same network is
  significantly *worse* than uniform weights with COLE partners (-38.2), and below it with
  E3T partners (-8.8); every one of its five seeds is. What it learned from biased training
  partners does not carry over there. Its -11.5 with TrajeDi partners comes from one
  collapsed seed (365 against 486-487 for the other four, which beat uniform weights; see
  below).
- **No population beats the baselines on other generators the way `s2-mix` does on biased
  partners.** On MEP partners `s2-mix` is level with the best baseline after correction
  (+5.6 to +15.1, none significant). On COLE partners it is behind COLE's own baseline on
  `unident_s` (-29.3), slightly on `random3` (-5.7), and level on `random0_medium`; that
  baseline shares the group's generator, much as HSP's shares the biased one. `hsp-w1`
  trails the best baseline on every other group. Its members were each trained for one
  biased partner.

**Leaving one generator out of training.** `hsp-w1` was retrained against four generators
of training partners (self-play, biased, MEP and TrajeDi agents, none of them evaluation
partners), sampling a generator and then one of its agents. It was also trained four more
times, each leaving one generator out. Each held-out generator is then tested on its own
unseen agents. COLE and E3T appear in no training set. Mean return, argmax actions:

| Layout | Trained against | Biased | MEP | Self-play | TrajeDi | COLE | E3T |
|---|---|---:|---:|---:|---:|---:|---:|
| `unident_s` | *Uniform weights* | 236.0 | 439.6 | 436.7 | 473.6 | 424.9 | 406.2 |
| | Self-play | 216.5 | 496.7 | 467.8 | 486.0 | 392.0 | 392.0 |
| | Self-play + biased | 273.3 | 482.7 | 455.7 | 462.1 | 386.6 | 397.4 |
| | All four | 256.3 | 495.1 | 457.2 | 485.7 | 374.2 | 387.9 |
| | All but self-play | 265.4 | 484.7 | 458.7 | 460.1 | 377.9 | 395.1 |
| | All but biased | 203.9 | 454.3 | 454.1 | 433.0 | 382.7 | 382.0 |
| | All but MEP | 263.6 | 493.1 | 462.3 | 483.6 | 378.3 | 393.9 |
| | All but TrajeDi | 248.0 | 465.9 | 451.3 | 445.1 | 368.3 | 380.9 |
| `random0_medium` | *Uniform weights* | 115.2 | 182.8 | 168.1 | 116.1 | 201.6 | 165.3 |
| | Self-play | 142.7 | 328.9 | 328.7 | 211.3 | 312.9 | 275.7 |
| | Self-play + biased | 151.9 | 316.7 | 292.9 | 189.1 | 297.5 | 269.7 |
| | All four | 145.8 | 326.5 | 326.3 | 223.1 | 309.4 | 273.9 |
| | All but self-play | 147.9 | 320.5 | 306.4 | 208.5 | 304.4 | 273.0 |
| | All but biased | 143.0 | 327.3 | 328.1 | 212.9 | 307.2 | 273.0 |
| | All but MEP | 148.1 | 323.4 | 323.9 | 209.2 | 308.4 | 272.6 |
| | All but TrajeDi | 147.2 | 316.9 | 301.7 | 202.4 | 302.6 | 272.1 |
| `random3` | *Uniform weights* | 30.3 | 27.9 | 25.6 | 0.1 | 100.5 | 78.4 |
| | Self-play | 52.3 | 125.3 | 137.1 | 117.7 | 141.2 | 60.8 |
| | Self-play + biased | 83.5 | 112.4 | 113.7 | 99.4 | 136.3 | 61.7 |
| | All four | 75.2 | 123.2 | 122.9 | 98.8 | 142.1 | 75.2 |
| | All but self-play | 74.7 | 120.2 | 126.3 | 90.3 | 141.4 | 63.5 |
| | All but biased | 66.6 | 122.7 | 125.5 | 103.5 | 150.0 | 49.5 |
| | All but MEP | 75.2 | 122.1 | 125.9 | 93.8 | 144.7 | 66.7 |
| | All but TrajeDi | 78.1 | 121.5 | 121.8 | 104.8 | 138.3 | 71.5 |

The cost of leaving a generator out, on that generator's unseen agents:

| Layout | Held-out generator | Trained with it | Trained without it | With minus without | Without, against uniform |
|---|---|---:|---:|---:|---:|
| `unident_s` | Self-play | 457.2 | 458.7 | -1.5 [-11.0, +7.4] | +22.0 [+5.7, +38.3] |
| | Biased | 256.3 | 203.9 | +52.4 [+27.3, +79.2] | -32.1 [-58.6, -7.2] |
| | MEP | 495.1 | 493.1 | +2.0 [-0.2, +4.7] | +53.5 [+38.3, +69.8] † |
| | TrajeDi | 485.7 | 445.1 | +40.6 [+36.6, +44.4] † | -28.5 [-38.5, -16.3] † |
| `random0_medium` | Self-play | 326.3 | 306.4 | +19.9 [+7.9, +37.0] | +138.3 [+98.0, +180.3] † |
| | Biased | 145.8 | 143.0 | +2.8 [+0.5, +5.0] | +27.8 [+0.9, +60.6] |
| | MEP | 326.5 | 323.4 | +3.1 [+1.0, +5.6] | +140.6 [+116.3, +163.5] † |
| | TrajeDi | 223.1 | 202.4 | +20.6 [+7.4, +36.4] | +86.3 [+43.6, +133.8] † |
| `random3` | Self-play | 122.9 | 126.3 | -3.4 [-12.1, +4.4] | +100.7 [+89.9, +112.1] † |
| | Biased | 75.2 | 66.6 | +8.7 [+3.1, +15.1] | +36.2 [+12.8, +60.0] |
| | MEP | 123.2 | 122.1 | +1.1 [-1.9, +3.6] | +94.2 [+78.1, +108.8] † |
| | TrajeDi | 98.8 | 104.8 | -6.0 [-15.2, +2.1] | +104.7 [+81.5, +125.1] † |

- **The self-play-style generators mostly stand in for each other.** A network that never
  saw MEP, TrajeDi or self-play agents still beats uniform weights on them in eight of nine
  cases, seven significantly, and leaving them out costs -3.4 to +20.6 on their agents. The
  exception, TrajeDi on `unident_s`, is one collapsed seed (below). Self-play training
  alone already does about as well on these generators as all four.
- **Biased partners are the real exception.** On `unident_s`, every seed trained without
  biased partners scores below every seed trained with them on biased partners (174-221
  against 245-267). Leaving them out costs +52.4 there and puts the network below uniform
  weights (-32.1). On the other layouts they are worth less (+2.8 and +8.7), and the network
  beats uniform weights even without them.
- **Some runs collapse on `unident_s`.** Of the 30 runs across the six training sets above,
  5 do badly against strong self-play-style partners (TrajeDi mean 286-421, against
  477-488 for the rest). They are spread over four of the sets, so they do not come from
  holding out any one generator; none of the "all four" or "all but MEP" runs collapsed. One is seed 4 of "all but TrajeDi" (295), and it alone makes that
  row's +40.6 and -28.5 significant: without it, leaving TrajeDi out costs about 5. The
  tests resample partners, not seeds, so they cannot see this.
- **More generators did not buy generalization to new ones.** On the COLE and E3T agents,
  which no training set contains, training on all four generators does about the same as
  self-play alone. Every trained network is below uniform weights on `unident_s` (COLE
  368-392 against 424.9, E3T 381-397 against 406.2) and with E3T partners on `random3`. On
  `random0_medium`, every trained network is far above uniform weights.

**Cross-play.** Mean return when a member plays itself against when it plays another
member, over all ordered pairs with 20 episodes each (`crossplay_matrix.png` in each
population's folder):

| Layout | Population | Self-play | Cross-play | Gap |
|---|---|---:|---:|---:|
| `unident_s` | `traj-full10` | 479.1 | 472.1 | +7.0 |
| | `s2-mix` | 409.2 | 403.3 | +5.8 |
| | `hsp-w1` | 228.1 | 277.0 | -48.9 |
| `random0_medium` | `traj-full10` | 253.1 | 147.9 | +105.2 |
| | `s2-mix` | 240.1 | 230.3 | +9.8 |
| | `hsp-w1` | 44.9 | 35.8 | +9.1 |
| `random3` | `traj-full10` | 194.5 | 114.7 | +79.8 |

`traj-full10` shows a large convention mismatch on `random0_medium` and `random3`, but
not on `unident_s`. Cross-play for `s2-mix` and `hsp-w1` has not been run on `random3`; on the other two
layouts, `s2-mix` members work well together. The `hsp-w1` gap does not measure the usual mismatch,
since each member was trained to partner one biased agent rather than itself.

**What each population could reach by choosing among its members, in hindsight:**

| Layout | Population | Best single member | Best member per partner |
|---|---|---:|---:|
| `unident_s` | `traj-full10` | 176.6 | 182.0 |
| | `s2-mix` | 310.2 | 323.0 |
| | `hsp-w1` | 217.7 | 278.7 |
| `random0_medium` | `traj-full10` | 125.5 | 140.5 |
| | `s2-mix` | 148.9 | 156.7 |
| | `hsp-w1` | 115.4 | 154.6 |
| `random3` | `traj-full10` | 28.5 | 32.8 |
| | `s2-mix` | 104.6 | 118.7 |
| | `hsp-w1` | 39.8 | 88.0 |

The per-partner figure is a reference rather than a strict bound, since switching within
an episode can beat it. On `random0_medium`, `traj-full10` and `s2-mix` with argmax score
above it, though within noise (+1.3 [-7.0, +10.5] and +5.3 [-4.2, +14.1]). On `unident_s`,
TrajeDi members are limited both by this and by being mutually compatible, with almost no self-play/cross-play gap
(479.1 vs. 472.1, against 253.1 vs. 147.9 on `random0_medium`), so there is little to
choose between.

**Where the gain comes from.** Each cell is a paired difference on the biased partners.
This first table needs no trained network, and adds single members with argmax actions.
It replaces an earlier version evaluated on a local machine, which differed from it by
at most 3.2 in any cell.

| Layout | Population | Ensembling, sampled | Argmax on the ensemble | Argmax on one member | Difference |
|---|---|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | +2.1 [+0.6, +3.8] | -4.7 [-12.4, +1.1] | -1.4 [-3.2, +0.0] | -3.3 [-9.7, +1.7] |
| | `s2-mix` | -4.7 [-7.1, -1.3] | +19.8 [+7.3, +30.4] | +0.1 [-2.5, +2.5] | +19.7 [+8.0, +30.0] |
| | `hsp-w1` | +21.5 [+11.8, +30.6] | +43.2 [+19.7, +64.7] | -6.6 [-10.1, -3.1] | +49.8 [+28.1, +69.6] |
| `random0_medium` | `traj-full10` | +11.6 [+4.7, +18.5] | +24.1 [+12.4, +36.1] | -5.5 [-7.2, -3.9] | +29.7 [+17.8, +41.6] |
| | `s2-mix` | -3.1 [-9.3, +2.0] | +43.8 [+31.0, +56.0] | +1.0 [-1.5, +3.4] | +42.8 [+31.1, +54.0] |
| | `hsp-w1` | +22.9 [+14.7, +29.8] | +18.1 [+9.6, +26.5] | -4.0 [-5.8, -2.2] | +22.1 [+12.6, +31.5] |
| `random3` | `traj-full10` | +5.4 [+2.6, +8.6] | -1.0 [-6.8, +3.2] | -3.3 [-5.5, -1.7] | +2.3 [-1.9, +6.2] |
| | `s2-mix` | -3.6 [-7.0, +0.3] | +22.2 [+15.2, +28.9] | -4.6 [-7.8, -1.7] | +26.8 [+21.4, +32.2] |
| | `hsp-w1` | +11.4 [+2.9, +20.0] | -7.6 [-14.7, -0.4] | -5.9 [-8.6, -3.1] | -1.8 [-8.7, +6.3] |

The weighting steps with argmax actions. `python -m adhoc_teamwork.scripts.gain_breakdown`
prints both tables, the same steps for sampled actions, and the vote ensemble.

| Layout | Population | State-based weights | Memory | Both |
|---|---|---:|---:|---:|
| `unident_s` | `traj-full10` | not run | not run | +5.3 [-0.3, +13.5] |
| | `s2-mix` | +0.9 [-1.2, +2.8] | +3.1 [-2.2, +9.3] | +4.0 [-2.5, +11.5] |
| | `hsp-w1` | +30.7 [+1.4, +62.6] | +6.6 [-14.1, +27.3] | +37.3 [+15.7, +57.0] |
| `random0_medium` | `traj-full10` | +29.3 [+10.8, +50.3] | -2.6 [-9.1, +2.7] | +26.7 [+4.9, +49.8] |
| | `s2-mix` | +4.4 [-0.4, +9.8] | +1.2 [-1.2, +3.5] | +5.6 [+0.9, +10.7] |
| | `hsp-w1` | +29.7 [+6.0, +57.9] | +6.9 [+2.9, +10.8] | +36.7 [+11.5, +67.2] |
| `random3` | `traj-full10` | +6.9 [-0.3, +20.3] | +3.1 [-1.2, +7.4] | +10.0 [-0.5, +26.6] |
| | `s2-mix` | -5.6 [-8.9, -2.2] | +6.0 [+2.3, +9.7] | +0.4 [-4.2, +5.2] |
| | `hsp-w1` | +38.4 [+15.7, +61.3] | +14.7 [+3.9, +31.6] | +53.2 [+30.6, +75.4] |

- **Argmax helps ensembles, not single policies.** Argmax changes a single member by -6.6 to
  +1.0, but helps the uniform ensemble by clearly more than that in six of nine cases. The
  exceptions are `traj-full10` on `unident_s` and `random3`, and `hsp-w1` on `random3`. So
  the gain is not from acting deterministically as such. One possible reason, not tested
  here, is that the most probable action of a mixture acts like a vote between members,
  while sampling follows each of them in turn.
- **`s2-mix` gains from argmax ensembling, and little from weights.** Its members are
  already strong, and sampling from them gains nothing.
- **`hsp-w1`, and `traj-full10` on `random0_medium`, gain at every step but memory.** Weights
  add about 27-37 on top of argmax, mostly without memory, and `hsp-w1` on `random3` gains
  most of its 53.2 the same way. Memory's gain with argmax is only clearly above zero for
  `hsp-w1` on `random0_medium` and `random3`, and `s2-mix` on `random3`; only `hsp-w1` on
  `random3` survives the correction (see the ablation table).
- **Nothing helps `traj-full10` on `unident_s`,** which has almost nothing to choose between.

These intervals have no correction for multiple comparisons, and the steps depend on their
order: weights gain more with sampled actions, where argmax has not already taken its share.

**Policies trained here.** To check that these results are not specific to one set of
pretrained agents, `hsp-w1` and `traj-full10` were retrained with ZSC-Eval's own trainers
and new random seeds (see [training new policies](USER_GUIDE.md#training-new-policies)). `hsp-w1-new` uses the same 10 biased
reward styles as `hsp-w1`, and its ensembles train against the same partners (the pool's
biased agents, not the new ones). Each policy was trained once, for 10M steps.

| Layout | Population | Mean member | Best member | Best member per partner | Uniform | Adaptive, sampled | Adaptive, argmax | Adaptive vs. uniform, sampled |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unident_s` | `hsp-w1` | 171.3 | 217.7 | 278.7 | 192.8 | 266.3 | 273.3 | +73.5 [+57.0, +93.3] |
| | `hsp-w1-new` | 180.0 | 236.6 | 286.0 | 201.8 | 253.9 | 271.7 | +52.1 [+40.8, +63.6] |
| | `traj-full10` | 173.8 | 176.6 | 182.0 | 175.9 | 175.1 | 176.6 | -0.8 [-3.5, +0.9] |
| | `traj-new10` | 175.3 | 178.3 | 181.9 | 173.9 | 174.9 | 174.1 | +1.0 [-1.9, +3.7] |
| `random0_medium` | `hsp-w1` | 74.2 | 115.4 | 154.6 | 97.2 | 142.2 | 151.9 | +45.1 [+20.6, +74.1] |
| | `hsp-w1-new` | 85.3 | 141.1 | 164.7 | 99.2 | 143.2 | 153.7 | +44.0 [+18.5, +72.8] |
| | `traj-full10` | 79.3 | 125.5 | 140.5 | 90.9 | 139.9 | 141.8 | +48.9 [+27.8, +72.4] |
| | `traj-new10` | 110.8 | 136.2 | 154.2 | 127.4 | 143.8 | 144.5 | +16.4 [+6.1, +27.7] |
| `random3` | `hsp-w1` | 26.5 | 39.8 | 88.0 | 38.0 | 86.6 | 83.5 | +48.7 [+33.8, +63.4] |
| | `hsp-w1-new` | 17.9 | 40.4 | 80.5 | 23.2 | 84.4 | 85.5 | +61.2 [+38.1, +85.2] |
| | `traj-full10` | 16.0 | 28.5 | 32.8 | 21.4 | 27.7 | 30.4 | +6.3 [-0.4, +16.4] |
| | `traj-new10` | 19.0 | 25.8 | 37.7 | 27.8 | 42.6 | 37.1 | +14.8 [+6.3, +23.4] |

- **The main results replicate.** The new specialists again gain a lot from adapting, are
  again statistically level with the best baseline on `random3` (-7.2 [-22.7, +10.6]
  sampled, -2.8 [-17.1, +13.1] argmax) and below it on `unident_s`, and memory again helps
  with sampled actions (+17.2 [+13.4, +20.0], +6.8 [+4.0, +9.7] and +9.2 [+6.4, +12.1]).
  The new TrajeDi population again gains nothing on `unident_s` and stays far below the
  baselines on `random3`.
- **One difference, on `unident_s`.** The new specialists are a little stronger on their
  own, so uniform weights with argmax already reach 265.6, and adapting adds only
  +6.1 [-4.8, +18.6] with argmax. Their weights also depend less on the partner there
  (std 0.021 vs. 0.065).
- **The new TrajeDi members are stronger on `random0_medium`** (110.8 vs. 79.3 on average),
  so adapting has less to add over uniform weights, and ends up at about the same return.

**Training the way it acts.** The main runs train the weighting network by sampling from
the mixture, but Section 4's ensemble takes its most probable action. These action rules
make training match evaluation (`--action-rule`, the fourth field of an arm), with 3 seeds:

- `argmax`: Gaussian noise on the weight logits, then the noisy mixture's most probable
  action. The policy gradient is that of the noisy weights, and evaluation drops the noise.
- `select` / `select_argmax`: draw one sub-policy with probability equal to its weight and
  act with it. Evaluation (policy selection) then uses the highest-weighted one.
- `anneal` (Saurav's): see **Annealed temperature** below.

Each cell is the matched rule minus training by sampling, both evaluated the same way:

| Layout | Population | Ensemble, argmax (noisy weights) | Policy selection, sampled | Policy selection, argmax |
|---|---|---:|---:|---:|
| `unident_s` | `traj-full10` | -3.3 [-7.0, -0.4] | +0.2 [-1.2, +1.3] | -1.2 [-2.2, -0.3] |
| | `s2-mix` | -3.5 [-7.8, +0.5] | -3.9 [-7.9, -1.2] † | -3.9 [-8.5, +0.5] |
| | `hsp-w1` | -8.3 [-18.4, +2.3] | -0.1 [-6.3, +5.8] | -1.8 [-19.0, +16.6] |
| `random0_medium` | `traj-full10` | -10.5 [-21.6, +1.1] | -6.3 [-10.2, -2.2] | -2.6 [-7.0, +1.9] |
| | `s2-mix` | -0.9 [-2.8, +0.8] | -1.7 [-3.9, +0.0] | -9.9 [-17.4, -3.5] |
| | `hsp-w1` | -5.4 [-12.8, +0.7] | -3.6 [-6.9, -0.5] | -6.8 [-11.1, -2.5] |
| `random3` | `traj-full10` | -3.4 [-7.3, +0.4] | -0.3 [-1.2, +0.7] | -5.5 [-9.0, -2.7] † |
| | `s2-mix` | +0.7 [-5.2, +6.0] | -7.9 [-13.3, -2.9] | -6.3 [-11.5, -1.5] |
| | `hsp-w1` | -15.2 [-23.0, -8.3] † | -2.3 [-6.9, +1.3] | -6.7 [-9.9, -3.6] |

- **These rules never helped.** None is significantly better anywhere, and they are
  significantly worse in three cells. Training by sampling gives better weights, even for
  argmax actions.
- **Noisy weights learn less.** The learned noise scale never moves from its starting 0.5,
  and the weights stay closer to uniform than when sampling (for `hsp-w1`, mean weight
  entropy at the end of training is 2.0-2.1 nats against 1.2-1.7, where uniform over 10
  members is 2.30). A small change in the weights only changes the most probable action
  near a tie, so most steps give the network little learning signal.

**Annealed temperature.** Saurav's `anneal` rule samples training actions from
`softmax(log(mixture) / T)`, with T falling linearly from 1 over training (`anneal`: to 0.3,
`anneal@0.5`: to 0.5, `anneal@0.5-0.5`: 0.5 throughout), and is evaluated with argmax.
Each cell is annealed minus training by sampling, argmax actions, biased partners, 3 seeds:

| Layout | Population | T 1 to 0.3 | T 1 to 0.5 | T 1 to 0.7 | T 0.5 throughout |
|---|---|---:|---:|---:|---:|
| `unident_s` | `hsp-w1` | +4.9 [-2.3, +11.3] | +8.3 [+4.5, +11.9] | +7.1 [+1.9, +14.2] | +10.3 [+1.7, +20.5] |
| | `s2-mix` | +1.1 [-3.7, +5.6] | +0.5 [-4.6, +4.9] | not run | not run |
| | `mix-g4s8` | not run | -0.2 [-4.9, +4.1] | not run | not run |
| | `traj-full10` | not run | +0.4 [-0.1, +1.0] | not run | not run |
| `random0_medium` | `hsp-w1` | +3.1 [-1.8, +8.7] | +3.5 [-0.5, +8.0] | +1.9 [-0.1, +4.2] | -0.8 [-3.1, +1.6] |
| | `s2-mix` | -0.4 [-1.8, +0.8] | -0.8 [-2.6, +1.0] | not run | not run |
| | `mix-g4s8` | not run | +3.9 [-0.3, +8.0] | not run | not run |
| | `traj-full10` | not run | +2.2 [-0.3, +4.8] | not run | not run |
| `random3` | `hsp-w1` | +5.5 [-1.6, +14.2] | +3.8 [-3.5, +12.8] | +3.1 [+0.8, +5.9] | +5.5 [-0.0, +13.4] |
| | `s2-mix` | +1.6 [-4.4, +7.2] | +1.3 [-3.7, +6.2] | not run | not run |
| | `mix-g4s8` | not run | +8.3 [+3.5, +14.0] | not run | not run |
| | `traj-full10` | not run | -1.7 [-2.7, -0.6] | not run | not run |

Starting instead from each seed of the main `hsp-w1` run (1000 iterations by sampling), then
training 1000 more iterations either annealed from 1 to 0.5 or by sampling (`:ft` in the arm):

| Layout | Original | Sampling, 1000 more | Annealed 1 to 0.5, 1000 more | Annealed minus sampling, same start | Sampling 1000 more minus original | From the trained network minus from scratch (both annealed) |
|---|---:|---:|---:|---:|---:|---:|
| `unident_s` | 273.3 | 276.4 | 285.4 | +9.0 [+5.6, +12.4] † | +3.1 [-4.1, +9.6] | +3.8 [-5.5, +13.2] |
| `random0_medium` | 151.9 | 156.9 | 158.9 | +2.0 [-0.7, +4.8] | +5.1 [-0.2, +11.7] | +3.5 [+0.6, +6.5] |
| `random3` | 83.5 | 92.9 | 91.8 | -1.1 [-4.3, +1.5] | +9.4 [+3.8, +15.8] † | +4.5 [-3.3, +12.1] |

- **Annealing helps `hsp-w1` a little, and nothing else.** For `hsp-w1`, 11 of 12 cells are
  positive (+1.9 to +10.3) and four have intervals above zero, but none survives the
  correction. Elsewhere it is about zero: `s2-mix` within ±1.6, `traj-full10` -1.7 to +2.2,
  `mix-g4s8` -0.2 to +8.3. Where T ends (0.3, 0.5 or 0.7, or held at 0.5) makes no clear
  difference.
- **Annealing a trained network helps on `unident_s`.** It beats the same 1000 iterations
  of sampling by +9.0 [+5.6, +12.4], significant after correction: the only significant gain
  from training for the argmax rule anywhere in these results. It reaches 285.4, still 23
  below the best baseline (308.6). On the other layouts it adds +2.0 and -1.1, and on
  `random3` more sampling alone gains +9.4.
- **Annealing makes the weights less extreme.** For `hsp-w1` on `unident_s`, final weight
  entropy is 1.98 nats at T 0.3, 1.85 at 0.5 and 1.67 at 0.7, against 1.19 when sampling,
  and annealing a trained network raises it from 1.23 to 1.74 while its argmax return
  improves. Two readings fit. The argmax rule may work best with flatter weights, where the
  mixture's top action acts like a vote. Or, as T falls, the sampled action is almost always
  the top one, the policy gradient shrinks, and the entropy bonus on the weights (0.01)
  pulls them towards uniform. Training without the entropy bonus would tell them apart;
  that has not been run.

**Policy selection with argmax.** With the same trained network (each population's main
run), acting with the highest-weighted sub-policy against acting with the weighted mixture:

| Layout | Population | Selection | Ensemble | Ensemble minus selection |
|---|---|---:|---:|---:|
| `unident_s` | `traj-full10` | 174.7 | 176.6 | +1.8 [+0.6, +3.1] |
| | `s2-mix` | 314.3 | 320.8 | +6.6 [-3.2, +16.6] |
| | `hsp-w1` | 253.2 | 273.3 | +20.2 [+12.6, +29.0] † |
| `random0_medium` | `traj-full10` | 143.5 | 141.8 | -1.8 [-6.6, +3.0] |
| | `s2-mix` | 156.7 | 162.0 | +5.4 [+0.2, +11.4] |
| | `hsp-w1` | 142.1 | 151.9 | +9.8 [+1.0, +19.1] |
| `random3` | `traj-full10` | 24.7 | 30.4 | +5.7 [+3.8, +8.1] † |
| | `s2-mix` | 96.0 | 105.1 | +9.0 [+6.3, +11.6] † |
| | `hsp-w1` | 77.7 | 83.5 | +5.8 [+2.7, +9.6] † |

Blending beats selecting in eight of nine cases, four significantly, and is never
significantly worse. Training a selector by selecting does not close the gap (above).

**How concentrated are the weights, and how often does blending change the action?**
`scripts/blending_stats.py` plays argmax episodes of each main run (training runs 0-2, 4
episodes each) with every biased partner in both seats, and records at every step the largest
weight, the effective number of members (exp of the weights' entropy), and whether the blended
action differs from the one the top-weighted member alone would take. Means over the 120 cells
(run x partner x seat) per row:

| Layout | Population | Top weight | Steps with top weight > 0.9 | Effective members | Blend differs from top member | Cells with mean top weight > 0.8 |
|---|---|---:|---:|---:|---:|---:|
| `unident_s` | `hsp-w1` | 0.57 | 6% | 3.8 | 10.9% | 7% |
| | `s2-mix` | 0.18 | 0% | 10.3 | 13.5% | 0% |
| | `traj-full10` | 0.14 | 0% | 9.6 | 19.7% | 0% |
| `random0_medium` | `hsp-w1` | 0.34 | 7% | 6.8 | 22.5% | 0% |
| | `s2-mix` | 0.30 | 0% | 7.7 | 25.3% | 0% |
| | `traj-full10` | 0.41 | 0% | 5.0 | 14.8% | 0% |
| `random3` | `hsp-w1` | 0.54 | 18% | 4.0 | 9.4% | 1% |
| | `s2-mix` | 0.31 | 0% | 7.0 | 17.0% | 0% |
| | `traj-full10` | 0.48 | 11% | 5.2 | 19.4% | 5% |

The weights rarely sit on one member: specialists spread over about 4 to 7 of 10, generalists
over 7 to 10 of 12. Members mostly agree on the action, so blending changes it on 9-25% of
steps (17% over all 1,080 cells). That is where the ensemble and policy selection part ways.
`hsp-w1` with `bias6_mid` in seat 1 (the first live demo) is an outlier, at the 92nd percentile
of top weight on `unident_s`.

**Mixed populations.** Stage-2 generalists (`s2-mix`'s agents), specialists (`hsp-w1`'s)
and TrajeDi members in different ratios, 12 members in all (`experiment.MIXED_POPULATIONS`),
trained against self-play and biased partners. Argmax actions, biased partners:

| Layout | Generalists : specialists : TrajeDi | Uniform | Adaptive (trained sampling) | Adaptive (trained argmax) | Adaptive against uniform | Adaptive against best baseline |
|---|---|---:|---:|---:|---:|---:|
| `unident_s` | 12 : 0 : 0 (`s2-mix`) | 316.9 | 320.8 | 317.4 | +4.0 [-2.5, +11.5] | +12.3 [+4.7, +20.7] |
| | 8 : 4 : 0 | 311.5 | 316.7 | 316.6 | +5.2 [-2.0, +12.8] | +8.1 [-2.2, +18.4] |
| | 4 : 8 : 0 | 246.5 | 315.2 | 310.5 | +68.6 [+38.2, +103.7] † | +6.6 [-0.7, +13.9] |
| | 4 : 4 : 4 | 231.6 | 310.7 | 309.5 | +79.1 [+44.9, +114.3] † | +2.1 [-7.0, +11.4] |
| | 0 : 10 : 0 (`hsp-w1`) | 236.0 | 273.3 | 265.0 | +37.3 [+15.7, +57.0] | -35.3 [-57.3, -17.0] |
| `random0_medium` | 12 : 0 : 0 (`s2-mix`) | 156.4 | 162.0 | 161.2 | +5.6 [+0.9, +10.7] | +21.2 [+10.6, +30.9] |
| | 8 : 4 : 0 | 153.8 | 159.5 | 159.9 | +5.7 [+1.9, +9.9] | +18.7 [+7.9, +28.5] |
| | 4 : 8 : 0 | 149.4 | 154.5 | 154.5 | +5.0 [-3.3, +13.4] | +13.7 [-4.6, +30.0] |
| | 4 : 4 : 4 | 129.2 | 151.4 | 153.5 | +22.2 [+7.0, +38.7] | +10.7 [-2.5, +22.7] |
| | 0 : 10 : 0 (`hsp-w1`) | 115.2 | 151.9 | 146.5 | +36.7 [+11.5, +67.2] | +11.1 [-3.7, +24.6] |
| `random3` | 12 : 0 : 0 (`s2-mix`) | 104.7 | 105.1 | 105.8 | +0.4 [-4.2, +5.2] | +16.8 [+9.9, +23.6] |
| | 8 : 4 : 0 | 98.0 | 104.4 | 102.9 | +6.4 [+0.7, +14.4] | +16.1 [+1.7, +34.1] |
| | 4 : 8 : 0 | 63.9 | 95.0 | 91.9 | +31.2 [+18.6, +45.9] † | +6.7 [-3.5, +18.2] |
| | 4 : 4 : 4 | 40.1 | 89.8 | 89.5 | +49.7 [+31.0, +75.8] † | +1.5 [-9.3, +13.6] |
| | 0 : 10 : 0 (`hsp-w1`) | 30.3 | 83.5 | 68.3 | +53.2 [+30.6, +75.4] † | -4.8 [-19.7, +11.4] |

On the generators every mix is held out from (MEP, COLE and E3T together, 25 agents),
the adaptive ensemble against `s2-mix`'s:

| Layout | 8 : 4 : 0 | 4 : 8 : 0 | 4 : 4 : 4 | 0 : 10 : 0 (`hsp-w1`) |
|---|---:|---:|---:|---:|
| `unident_s` | -2.7 [-4.1, -1.3] † | -2.8 [-4.2, -1.5] † | -12.8 [-18.6, -6.9] † | -34.0 [-46.3, -22.5] † |
| `random0_medium` | -3.9 [-5.2, -2.8] † | -11.5 [-14.6, -8.7] † | -10.6 [-13.0, -8.1] † | -26.9 [-34.8, -20.3] † |
| `random3` | -9.5 [-14.2, -5.1] † | -5.8 [-10.1, -1.5] † | -9.1 [-15.2, -3.4] † | -46.3 [-56.8, -36.3] † |

- **In a mix, the network does adapt.** Specialists drag the uniform ensemble down (316.9
  to 231.6 on `unident_s`), and the learned weights recover nearly all of it (310.7):
  +68.6 and +79.1 over uniform weights on `unident_s`, and +31.2 and +49.7 on `random3`,
  all significant.
- **But no mix beats the all-generalist `s2-mix`.** On biased partners the best mix is
  0.7-4.1 behind it, and on unseen generators every mix is behind it, significantly in all
  nine cases. Specialists for biased partners add nothing on top of strong
  generalists, even when the network learns to use them.

**Actor-critic against REINFORCE.** The same main runs trained with the whole-episode
REINFORCE estimator instead:

| Layout | Population | REINFORCE, sampled | Actor-critic minus REINFORCE, sampled | REINFORCE, argmax | Actor-critic minus REINFORCE, argmax |
|---|---|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | 175.7 | -0.6 [-1.5, +0.1] | 174.9 | +1.7 [+0.0, +3.8] |
| | `s2-mix` | 304.8 | -3.2 [-5.4, -0.9] | 309.7 | +11.1 [+5.2, +17.6] † |
| | `hsp-w1` | 221.1 | +45.3 [+30.9, +62.7] † | 217.0 | +56.3 [+37.9, +74.2] † |
| `random0_medium` | `traj-full10` | 130.0 | +9.9 [+5.3, +14.6] † | 123.9 | +17.8 [+11.7, +24.8] † |
| | `s2-mix` | 131.2 | +9.9 [+7.4, +12.4] † | 136.6 | +25.4 [+20.4, +30.4] † |
| | `hsp-w1` | 126.0 | +16.2 [+13.0, +19.6] † | 125.9 | +26.0 [+17.0, +36.3] † |
| `random3` | `traj-full10` | 27.5 | +0.2 [-3.1, +4.1] | 27.1 | +3.3 [-0.2, +6.9] |
| | `s2-mix` | 97.1 | +0.6 [-7.2, +7.8] | 92.7 | +12.4 [+1.3, +22.9] |
| | `hsp-w1` | 58.8 | +27.8 [+21.1, +35.3] † | 44.5 | +38.9 [+26.5, +53.2] † |

Actor-critic is ahead in 16 of 18 cells, 11 significantly, with the largest gaps where
adapting matters most (`hsp-w1`, +16 to +56). REINFORCE's weights collapse onto one or two
members (weight entropy 0.1-1.0 nats at the end of training, against 1.2-2.3 for
actor-critic), so it adapts less. REINFORCE is slightly ahead in the other two cells
(`unident_s`, sampled actions: -0.6 and -3.2), neither significantly.

**Argmax beats sampling for ensembles.** Sampling from a mixture of incompatible policies
produces incoherent behavior. Taking the mixture's most probable action is better for every
population with uniform weights on `random0_medium` (e.g. 112.5 vs. 156.4 for `s2-mix`),
while it barely changes the stage-2 baselines (at most 6.4 for any family) and makes MAPPO
worse (-14.3 on `unident_s`, -4.8 on `random0_medium`). Section 4's choice of argmax was
the right one for the ensemble.

**A note on `traj-s10`.** The pool's `traj-S1-s10` folder actually holds 15 members and
`traj-S1-s15` holds 10, in the public pool too, so those labels appear to be swapped.
`traj-s10` is members 1-10 of the apparent 15-member population, used before this was
noticed, and `traj-full10` is the real 10-member one. Both lead to the same conclusions,
and `traj-s10`'s results are kept in `adhoc_teamwork/results/overcooked/`.

## Learned fixed weights

**Is the gain from adapting to the partner, or from learning which members to favor?** The
comparisons above set the adaptive ensemble against *uniform* weights, which learn nothing, so
they credit adaptation with any benefit of simply favoring the better members. The evaluations
also included the trained network's weights averaged over its training partners and then held
fixed (`learned_static_ensemble`), but that is not optimized as a fixed vector either. This
section adds fixed weights that are learned directly, in two ways:

- **CMA-ES** (`scripts/evolve_static_weights.py`): a search over the K weight logits, starting at
  uniform, for the highest mean return with the same training partners as the network. Each
  generation scores 16 weight vectors on 32 episodes each (16 partners, both seats; every vector
  meets the same partners), for 125 generations: 64,000 episodes, as many as the network. It is
  run separately for sampled and argmax actions, and the result is the mean of the final search
  distribution. 5 seeds, each population's main training partners.
- **Policy gradient**: the network's own trainer (actor-critic, sampled actions) with the
  weighting network replaced by one constant weight vector (the `static` ablation). This
  separates *conditioning on the partner* from *the optimizer*. 3 seeds.

Mean return on the biased partners. *Best member* is the single member with the best mean on
these test partners, chosen in hindsight:

| Layout | Population | Actions | Uniform | Network's average | CMA-ES | Policy gradient | Best member | Adaptive |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | Sampled | 175.9 | 174.5 | 176.1 | 174.1 | 176.6 | 175.1 |
| `unident_s` | `traj-full10` | Argmax | 171.2 | 175.8 | 175.6 | 176.5 | 176.6 | 176.6 |
| `unident_s` | `s2-mix` | Sampled | 297.1 | 297.5 | 305.3 | 299.2 | 310.2 | 301.6 |
| `unident_s` | `s2-mix` | Argmax | 316.9 | 317.4 | 316.4 | 319.3 | 310.2 | 320.8 |
| `unident_s` | `hsp-w1` | Sampled | 192.8 | 197.5 | 217.7 | 213.1 | 217.7 | 266.3 |
| `unident_s` | `hsp-w1` | Argmax | 236.0 | 232.3 | 262.4 | 233.1 | 217.7 | 273.3 |
| `random0_medium` | `traj-full10` | Sampled | 90.9 | 122.8 | 121.3 | 128.6 | 125.5 | 139.9 |
| `random0_medium` | `traj-full10` | Argmax | 115.0 | 116.3 | 122.2 | 124.1 | 125.5 | 141.8 |
| `random0_medium` | `s2-mix` | Sampled | 112.5 | 117.0 | 134.1 | 121.8 | 148.9 | 141.1 |
| `random0_medium` | `s2-mix` | Argmax | 156.4 | 157.6 | 160.5 | 156.3 | 148.9 | 162.0 |
| `random0_medium` | `hsp-w1` | Sampled | 97.2 | 109.2 | 114.4 | 115.7 | 115.4 | 142.2 |
| `random0_medium` | `hsp-w1` | Argmax | 115.2 | 137.5 | 142.2 | 144.2 | 115.4 | 151.9 |
| `random3` | `traj-full10` | Sampled | 21.4 | 24.4 | 26.1 | 25.5 | 28.5 | 27.7 |
| `random3` | `traj-full10` | Argmax | 20.4 | 27.1 | 24.7 | 27.0 | 28.5 | 30.4 |
| `random3` | `s2-mix` | Sampled | 82.5 | 89.6 | 96.2 | 92.9 | 104.6 | 97.7 |
| `random3` | `s2-mix` | Argmax | 104.7 | 106.4 | 111.3 | 104.9 | 104.6 | 105.1 |
| `random3` | `hsp-w1` | Sampled | 38.0 | 40.8 | 48.0 | 42.8 | 39.8 | 86.6 |
| `random3` | `hsp-w1` | Argmax | 30.3 | 25.1 | 50.2 | 36.3 | 39.8 | 83.5 |

The same comparisons as paired differences. Weights learned for sampled actions are evaluated
sampling, and those learned for argmax with argmax:

| Layout | Population | Actions | CMA-ES minus uniform | CMA-ES minus network's average | CMA-ES minus policy gradient | CMA-ES minus best baseline | Adaptive minus CMA-ES | Adaptive minus policy gradient |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | Sampled | +0.2 [-1.9, +2.0] | +1.6 [+0.3, +3.0] | +2.0 [+0.2, +3.9] | -129.5 [-183.3, -75.8] | -1.0 [-2.2, +0.2] | +1.0 [+0.4, +1.8] |
| `unident_s` | `traj-full10` | Argmax | +4.3 [-0.5, +11.3] | -0.2 [-1.2, +0.7] | -1.0 [-2.8, +0.6] | -133.0 [-186.9, -78.9] | +1.0 [-0.1, +2.4] | +0.0 [-0.8, +1.1] |
| `unident_s` | `s2-mix` | Sampled | +8.3 [+4.8, +11.6] | +7.9 [+3.7, +11.6] | +6.2 [+1.9, +10.6] | -0.2 [-3.8, +2.9] | -3.8 [-7.2, +0.7] | +2.4 [-0.6, +5.4] |
| `unident_s` | `s2-mix` | Argmax | -0.5 [-6.9, +5.9] | -1.0 [-8.6, +5.7] | -2.9 [-12.3, +4.8] | +7.8 [-2.3, +17.4] | +4.4 [-3.2, +13.0] | +1.5 [-1.6, +5.8] |
| `unident_s` | `hsp-w1` | Sampled | +24.9 [+9.1, +42.3] | +20.2 [+8.2, +34.7] | +4.7 [-13.5, +23.5] | -87.8 [-121.1, -51.9] | +48.6 [+23.8, +72.3] | +53.3 [+35.9, +75.2] † |
| `unident_s` | `hsp-w1` | Argmax | +26.4 [+5.3, +48.6] | +30.1 [+4.5, +55.5] | +29.3 [+6.9, +51.1] | -46.2 [-74.8, -25.7] † | +10.9 [-4.0, +25.7] | +40.2 [+15.0, +64.4] |
| `random0_medium` | `traj-full10` | Sampled | +30.4 [+12.0, +51.0] | -1.4 [-9.0, +7.8] | -7.2 [-13.2, -0.9] | -13.0 [-29.9, +3.1] | +18.5 [+9.3, +28.9] | +11.3 [+3.9, +19.2] |
| `random0_medium` | `traj-full10` | Argmax | +7.1 [-8.8, +25.2] | +5.9 [-0.7, +12.7] | -1.9 [-5.3, +2.2] | -18.6 [-37.2, -1.5] | +19.6 [+7.9, +32.2] | +17.7 [+4.3, +31.5] |
| `random0_medium` | `s2-mix` | Sampled | +21.6 [+13.6, +29.1] † | +17.1 [+10.5, +22.9] | +12.3 [+7.7, +16.5] | -0.2 [-5.6, +4.5] | +7.0 [+3.7, +10.3] | +19.3 [+16.2, +22.4] † |
| `random0_medium` | `s2-mix` | Argmax | +4.2 [-1.6, +10.4] | +3.0 [-1.4, +7.1] | +4.2 [+0.4, +8.0] | +19.8 [+10.5, +28.2] | +1.5 [-0.3, +3.4] | +5.7 [+2.9, +8.4] |
| `random0_medium` | `hsp-w1` | Sampled | +17.2 [-11.1, +49.1] | +5.2 [-13.2, +24.9] | -1.3 [-12.1, +9.7] | -19.9 [-29.9, -10.5] | +27.8 [+19.1, +37.7] † | +26.5 [+19.8, +34.5] † |
| `random0_medium` | `hsp-w1` | Argmax | +27.0 [+3.4, +56.6] | +4.8 [-3.7, +17.2] | -2.0 [-4.5, +0.2] | +1.5 [-14.6, +16.6] | +9.6 [+4.4, +15.3] | +7.7 [+2.2, +14.3] |
| `random3` | `traj-full10` | Sampled | +4.7 [-1.7, +13.5] | +1.7 [-2.1, +6.1] | +0.6 [-1.8, +3.0] | -65.5 [-84.6, -45.4] † | +1.7 [-2.5, +6.5] | +2.3 [-1.7, +6.8] |
| `random3` | `traj-full10` | Argmax | +4.3 [-3.1, +16.3] | -2.3 [-5.4, +0.4] | -2.3 [-4.9, +0.2] | -63.6 [-82.7, -44.7] † | +5.7 [+1.0, +11.1] | +3.4 [-0.9, +7.9] |
| `random3` | `s2-mix` | Sampled | +13.7 [+8.4, +18.5] | +6.6 [+2.8, +10.2] | +3.3 [-0.1, +6.7] | +4.6 [-3.1, +12.5] | +1.5 [-4.4, +6.9] | +4.8 [+0.1, +9.4] |
| `random3` | `s2-mix` | Argmax | +6.6 [-5.5, +19.1] | +4.9 [-9.3, +19.9] | +6.4 [-7.8, +21.8] | +23.0 [+8.0, +39.2] | -6.2 [-19.7, +7.3] | +0.2 [-8.1, +7.6] |
| `random3` | `hsp-w1` | Sampled | +10.0 [-8.4, +31.9] | +7.2 [-11.7, +29.4] | +5.2 [-4.1, +17.0] | -43.6 [-73.1, -11.1] | +38.7 [+13.6, +64.3] | +43.9 [+24.5, +64.5] † |
| `random3` | `hsp-w1` | Argmax | +19.8 [+3.0, +44.9] | +25.0 [+7.9, +49.4] | +13.9 [-0.2, +32.2] | -38.1 [-67.9, -5.9] | +33.3 [+8.8, +58.1] | +47.2 [+26.1, +68.5] |

† = significant at 0.05 after Holm correction within its column (108 comparisons in 6 columns).

- **Learning fixed weights matters, and averaging the network's weights is a poor substitute.**
  CMA-ES beats uniform weights in 17 of 18 cells, with intervals above zero in 8, and beats the
  network's average weights by up to +30.1. So part of what the earlier tables credit to
  adaptation is favoring better members.
- **With sampled actions, the learned weights pick one member; with argmax they blend.** For
  sampled actions CMA-ES ends with 1.0-2.5 effective members (exp of the weights' entropy), and
  the seeds mostly agree on which. For `hsp-w1` on `unident_s` it finds the best single member,
  scoring exactly as it does (217.7). For argmax it keeps 5-7 of 10-12 members for `s2-mix` and
  `hsp-w1`, and 2-3 for `traj-full10`.
- **Specialists do adapt.** For `hsp-w1`, the adaptive ensemble still beats learned fixed weights
  by +48.6, +27.8 and +38.7 with sampled actions and +10.9, +9.6 and +33.3 with argmax; every
  interval but one (`unident_s`, argmax) is above zero. That is 62-79% of its gain over uniform
  weights with sampled actions, and 26-63% with argmax.
- **Generalists do not.** For `s2-mix`, adapting adds nothing measurable over learned fixed
  weights (-6.2 to +7.0). With argmax, the fixed weights are as far ahead of the best baseline
  as the adaptive ensemble is (+7.8, +19.8, +23.0, against +12.3, +21.2, +16.8). So `s2-mix`'s
  lead over the baselines comes from combining strong generalists, not from adapting to the
  partner.
- **The TrajeDi population adapts only where its members disagree.** On `random0_medium`, where
  its self-play/cross-play gap is largest, the adaptive ensemble gains +18.5 and +19.6 over
  learned fixed weights; elsewhere -1.0 to +5.7.

On the other partner groups, with argmax actions: `hsp-w1` gains from adapting with MEP,
self-play and TrajeDi partners on `unident_s` and `random3` (+24.6 to +95.4), less or not at all
on `random0_medium`, and is worse than its learned fixed weights with COLE partners on
`unident_s` (-35.4), as it is worse than uniform weights there. For `s2-mix` the two are within
±5 except with COLE partners on `unident_s` (-9.1) and E3T partners on `random3` (-18.2).

| Layout | Population | MEP | Self-play | TrajeDi | COLE | E3T |
|---|---|---:|---:|---:|---:|---:|
| `unident_s` | `traj-full10` | -1.8 [-4.6, -0.1] | -8.6 [-17.0, -0.8] | n/a | -0.7 [-5.7, +5.2] | +0.4 [-1.8, +2.7] |
| `unident_s` | `s2-mix` | +1.5 [-0.4, +3.7] | n/a | n/a | -9.1 [-10.9, -7.4] † | -0.2 [-2.8, +2.4] |
| `unident_s` | `hsp-w1` | +45.9 [+31.6, +59.5] † | +39.4 [+17.3, +64.5] † | +24.6 [-1.5, +54.9] | -35.4 [-50.4, -20.0] † | +7.5 [+0.9, +13.6] |
| `random0_medium` | `traj-full10` | +15.3 [+5.3, +25.4] | +11.8 [+0.9, +25.3] | n/a | +4.1 [+0.2, +8.2] | +10.0 [-1.2, +19.3] |
| `random0_medium` | `s2-mix` | +2.3 [+0.8, +3.9] | n/a | n/a | +4.5 [+2.3, +6.4] † | +4.7 [+2.4, +6.4] |
| `random0_medium` | `hsp-w1` | +19.2 [+8.2, +31.1] † | +6.1 [-9.5, +19.6] | -10.1 [-35.9, +9.0] | +2.6 [-2.9, +8.1] | +0.5 [-3.1, +4.2] |
| `random3` | `traj-full10` | +6.9 [+2.6, +11.1] | +15.8 [+10.2, +21.4] † | n/a | +18.1 [+9.1, +28.0] † | +10.1 [+6.0, +13.0] |
| `random3` | `s2-mix` | +1.4 [-5.1, +8.2] | n/a | n/a | -0.3 [-3.2, +2.6] | -18.2 [-28.5, -10.3] |
| `random3` | `hsp-w1` | +93.9 [+79.6, +106.1] † | +91.9 [+82.8, +99.6] † | +95.4 [+76.0, +114.9] † | +21.5 [+3.7, +36.4] | +5.1 [-7.2, +20.5] |

† = significant at 0.05 after Holm correction within its column (36 comparisons in 5 columns).

**Policy gradient against CMA-ES.** The constant vector learned by the network's own trainer
agrees with CMA-ES on the main points: against it too, `hsp-w1` gains a lot from adapting
(+26.5 to +53.3 with sampled actions), `traj-full10` gains only on `random0_medium`, and `s2-mix`
gains little with argmax actions (+0.2 to +5.7). Where the two learned fixed baselines differ,
CMA-ES is usually the stronger: it is ahead in 11 of 18 cells (intervals above zero in 5, at most
+29.3), and the policy gradient is clearly ahead only once (`traj-full10` on `random0_medium`,
sampled, -7.2). The largest gaps are with argmax actions for `hsp-w1` (+29.3 and +13.9), which
the policy gradient, trained by sampling, does not optimize for. Against the weaker policy-gradient
baseline, the adaptive ensemble's gain is larger in 8 of the 12 `hsp-w1` and `s2-mix` cells, so
CMA-ES is the stricter test, and the one quoted above.

## Status against the proposal

Done: the adapter is validated, and the method, its baselines and ablations run end to end
on real Overcooked on three layouts, with three populations and three mixtures of them.
All seven baselines (MAPPO, TrajeDi, HSP, FCP, MEP, COLE, E3T) are ZSC-Eval's own trained
agents, so they are at full fidelity. Two of the populations were also retrained here with
ZSC-Eval's trainers. Every method is evaluated on partners from six generators, the network
was trained with each generator of training partners held out, policy selection and the
REINFORCE estimator run at scale, and training has been tried with each evaluation's own
action rule, including Saurav's annealed temperature at several schedules and from a
trained network. The adaptive ensemble is compared with fixed weights learned directly (by
CMA-ES and by policy gradient), not only with uniform ones. The main runs, the generator
held-out runs, the mixtures and the CMA-ES runs have 5 training seeds. Differences are corrected for multiple comparisons.

Not done:

- **Retraining `s2-mix`.** Each stage-2 agent takes 100M steps, so only the stage-1
  populations were retrained.
- **More layouts, and more distinct partners.** Three layouts, three training seeds for the
  ablations and other variants, and one training run per new policy. With 10 distinct
  partner agents per group, the tests cannot resolve small differences after correction;
  more partners would help more than more seeds. The tests also treat training seeds as
  fixed, and some `hsp-w1` runs collapse on `unident_s`, so a test across seeds as well as
  partners would be more robust.
- **Training for the argmax rule.** Annealing the temperature helps `hsp-w1` a little, and
  significantly only when started from a trained network on one layout. Whether that comes
  from flatter weights or from the entropy bonus is untested (train without the bonus),
  and so is a lower-variance estimator for the argmax rule.
- **Human play** against the ensemble through the Overcooked UI (Section 4), which
  needs an agent wrapper for `ZSC-Eval/zsceval/human_exp/`.
