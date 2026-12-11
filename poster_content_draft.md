# Poster content draft

Status: Author review draft with completed 500-episode frozen-checkpoint evaluations.

## Author-approved brief

- Deliverable: one scientific research poster
- Course: CS 5180 - Reinforcement Learning and Sequential Decision Making
- Instructor: Robert Platt
- Semester: Fall 2026
- Author: Eric Chen
- Email: chen.zeyu@northeastern.edu
- Language: English
- Canvas: 1188 x 840 mm, landscape
- Print plan: 4 x 4 A4 landscape tiles, 16 sheets, tile-safe white layout
- Research framing: paper reproduction and algorithm comparison
- Comparison: IGM-based value factorization versus CTDE policy optimization without an IGM constraint
- Status: work in progress because the frozen local checkpoints have unequal environment-step budgets

## Proposed poster title

IGM Value Factorization vs. Policy Optimization in SMACv2: Reproducing Q+FIX-sum and Recurrent MAPPO

## Header copy

Eric Chen  
chen.zeyu@northeastern.edu

CS 5180 - Reinforcement Learning and Sequential Decision Making  
Fall 2026  
Instructor: Robert Platt

### Research question

Under the same SMACv2 environment and target environment-step budget, how do Q+FIX-sum and recurrent MAPPO differ in sample efficiency, training stability, and final greedy win rate?

### Status statement

Work in progress. The frozen local checkpoints have unequal training budgets, so the shared-budget question is only partially answered. Both 500-episode greedy evaluations are complete.

## Tile-safe wireframe

The A4 tile seams are:

- Vertical: x = 297, 594, and 891 mm
- Horizontal: y = 210, 420, and 630 mm
- Outer safe margin: 20 mm
- Text and scientific marks should remain at least 10 mm away from each seam

| Tile | Panel |
| --- | --- |
| R1C1 | Title module: IGM Value Factorization |
| R1C2 | Title module: vs. Policy Optimization |
| R1C3 | Title module: in SMACv2 |
| R1C4 | Title module: Reproducing Q+FIX-sum and Recurrent MAPPO; author, course, and work-in-progress label |
| R2C1 | SMACv2 benchmark and battle screenshot |
| R2C2 | What is being compared |
| R2C3 | Greedy win rate versus environment steps |
| R2C4 | Mean episode return versus environment steps |
| R3C1 | Q+FIX-sum principle |
| R3C2 | Three MAPPO implementation revisions |
| R3C3 | MAPPO stability across revisions |
| R3C4 | Frozen-checkpoint evaluation table |
| R4C1 | Recurrent MAPPO principle |
| R4C2 | Experimental setup and engineering effort |
| R4C3 | Why return and win rate can disagree |
| R4C4 | Limitations, future work, preliminary conclusion, and references |

## R2C1 - SMACv2 benchmark

### Cooperative control under partial observability

SMACv2 evaluates decentralized coordination in procedurally generated StarCraft II battles. Each agent acts from a local observation. Centralized state information is available during training but not during decentralized execution.

| Setting | Value |
| --- | --- |
| Scenario | Terran 5v5 |
| Map | 10gen_terran |
| Difficulty | 7 |
| Reward | Dense, positively scaled |
| Episode limit | 200 environment steps |
| Agents | 5 |
| Observation | 82 features per agent |
| Centralized state | 120 features |
| Action space | 11 discrete actions |
| Local training seed | 1 |

Screenshot caption:

A live SMACv2 episode captured during implementation and debugging. The overlay shows the environment's unit creation and matching process.

## R2C2 - Comparison framing

### Two CTDE routes to coordination

#### Q+FIX-sum

IGM-based value factorization

Q+FIX-sum learns decentralized action values and a joint action-value representation. The IGM property keeps the greedy joint action consistent with the agents' individual greedy actions.

#### Recurrent MAPPO

Policy optimization without an IGM constraint

Recurrent MAPPO learns decentralized recurrent policies with a centralized value function. PPO clipping and generalized advantage estimation drive the policy update.

Bottom comparison:

Q+FIX-sum encodes coordination through the structure of the joint value. MAPPO learns coordination through policy optimization and centralized value learning.

## R3C1 - Q+FIX-sum principle

### Q+FIX-sum: IGM-consistent value learning

IGM condition:

\[
\arg\max_{\mathbf{a}} Q_{\mathrm{tot}}(\mathbf{h}, \mathbf{a})
=
\left(
\arg\max_{a_i} Q_i(h_i,a_i)
\right)_{i=1}^{n}
\]

Q+FIX-sum is the additive Q+FIX variant:

\[
Q_{\mathrm{Q+FIX-sum}}
=
\sum_i Q_i
+
w(s,\mathbf{a})\sum_i A_i
+
b(s)
\]

The first term is an additive value decomposition. The learned fixing intervention expands its representation while preserving greedy action consistency.

Compact labels:

- Training: centralized joint-value learning
- Execution: decentralized greedy action selection
- Local implementation: recurrent per-agent utilities with state-action weight and state bias models

Technical qualifier for the footer:

The paper's state-only SMACv2 implementation satisfies stateful IGM. The paper does not establish full IGM-completeness for the state-only variant.

## R4C1 - Recurrent MAPPO principle

### Recurrent MAPPO: centralized value and decentralized policies

Clipped policy objective:

\[
L_{\mathrm{clip}}
=
\mathbb{E}
\left[
\min
\left(
r_t A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t
\right)
\right]
\]

Each agent executes a shared recurrent policy from its local trajectory and agent identity. During training, an agent-specific centralized critic estimates values used by generalized advantage estimation.

Stable learning depends on:

- Correct recurrent hidden-state handling
- Value normalization
- Conservative data reuse and policy clipping
- Correct treatment of agents that die before the episode ends

Mask distinction:

- Policy mask: excludes inactive policy entries from the actor objective
- Value mask: keeps valid critic targets, including post-death timesteps

## R3C2 - MAPPO implementation revisions

### Three revisions exposed different failure modes

#### v1 - Value instability

The first recurrent implementation reached useful policies, but critic loss later increased sharply and coordination collapsed. The saved log records a maximum critic loss of 33.694. The log does not contain literal NaN or Inf values.

Endpoint:

- 1,241,274 environment steps
- Rolling training win rate: 0%
- Rolling mean training return: 0.623

#### v2 - Stable value scale, incorrect death-value masking

Value scaling improved and training reached a rolling win rate of 54% at 1,645,629 steps. The same alive/death mask still removed post-death samples from critic learning. Performance later collapsed.

Endpoint:

- 2,169,704 environment steps
- Rolling training win rate: 1%
- Rolling mean training return: 4.651

#### v3 - Corrected training semantics

The current version separates policy and value masks. Dead agents receive zero state features plus agent identity. Their policy entries are masked while their critic targets remain trainable.

Additional changes:

- Debiased EMA ValueNorm
- At least 3,200 complete-episode environment transitions per update
- Protocol recovery for StarCraft II connection loss
- Independent latest and best checkpoints
- Resume support with optimizer and normalization state

Footer:

Revision labels were reconstructed from checkpoint versions, configuration chronology, code, and logs.

## R4C2 - Experimental setup and engineering effort

### Reproduction required algorithmic and systems work

| Item | Setting |
| --- | --- |
| Local training seeds | 1 |
| Final evaluation | 500 greedy episodes per frozen checkpoint |
| Primary metric | Greedy evaluation win rate |
| Secondary metric | Mean greedy episode return |
| Efficiency axis | Environment steps |
| Stability diagnostics | Rolling win rate and mean return over the latest 100 training episodes |
| Hardware | Intel Core i9-14900HX, 32 GB RAM, NVIDIA RTX 4060 Laptop GPU with 8 GB VRAM |
| Software | Windows 11, Python 3.11.9, PyTorch 2.14.1 with CUDA 13.2 |

#### Implemented and debugged

- Q+FIX-sum reproduction
- Recurrent MAPPO
- Separate policy and value masks
- Death-value training with zero state features and agent identity
- EMA value normalization
- StarCraft II protocol recovery
- Training resume and checkpoint persistence
- Separate latest and best checkpoint semantics
- Reproducible greedy evaluation scripts

## R2C3 - Planned win-rate figure

### Greedy win rate versus environment steps

The figure will use distinct evidence styles:

- Q+FIX-sum paper curve: five-seed mean with the paper's reported 95% interval
- Local Q+FIX-sum: one 500-episode greedy-evaluation point at the frozen checkpoint
- Local MAPPO v3: one 500-episode greedy-evaluation point at the noon frozen checkpoint
- Local points will not be connected by a line
- Unequal checkpoint budgets will be marked explicitly

Footnote:

The paper interval reflects variation across training seeds. Each local interval reflects evaluation episodes from one trained seed. These intervals measure different sources of uncertainty.

Frozen-checkpoint results:

- Q+FIX-sum: 367/500 wins, 73.4% win rate, Wilson 95% CI [69.36%, 77.08%]
- Recurrent MAPPO: 203/500 wins, 40.6% win rate, Wilson 95% CI [36.38%, 44.96%]
- Q+FIX-sum minus MAPPO: +32.8 percentage points, independent 95% CI [26.86, 38.40]
- The checkpoint comparison is unequal-budget and must not be interpreted as a matched-budget algorithm ranking

## R2C4 - Planned return figure

### Mean episode return versus environment steps

The figure will show:

- Digitized Q+FIX-sum paper curve with its original uncertainty
- Local Q+FIX-sum frozen-checkpoint evaluation point
- Local MAPPO frozen-checkpoint evaluation point
- No fabricated local QFIX line
- No interpolation across missing data

Caption:

Episode return measures accumulated shaped reward. It does not directly estimate the probability of winning a battle.

Frozen-checkpoint results:

- Q+FIX-sum: mean return 16.820, bootstrap 95% CI [16.420, 17.215]
- Recurrent MAPPO: mean return 14.313, bootstrap 95% CI [13.713, 14.899]
- The bootstrap intervals measure episode-level uncertainty for one trained seed

## R3C3 - MAPPO stability figure

### MAPPO stability changed across implementation revisions

Use two aligned plots:

1. Rolling training win rate versus environment steps
2. Rolling mean training return versus environment steps

Series:

- v1: gray
- v2: purple
- v3: vermillion

Required annotations:

- v1: critic and value-loss explosion
- v2: strong intermediate learning followed by collapse
- v3: corrected masks and EMA ValueNorm

The real missing v2 interval between update 1 and update 140 will remain blank.

Footnote:

Rolling training statistics diagnose optimization behavior. They do not replace greedy evaluation.

## R3C4 - Frozen-checkpoint evaluation

### Frozen-checkpoint greedy evaluation

| Model | Frozen environment steps | Wins / 500 | Win rate | Wilson 95% CI | Mean return | Budget status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q+FIX-sum | 8,796,203 | 367 | 73.4% | 69.36%-77.08% | 16.820 | Higher local budget |
| MAPPO v3 | 1,613,489 | 203 | 40.6% | 36.38%-44.96% | 14.313 | Lower local budget |

Method note:

The 500-episode evaluation provides a precise estimate for each frozen single-seed checkpoint. It does not measure variation across independent training seeds. Q+FIX-sum used about 5.45 times as many environment steps as MAPPO, so the 32.8-point win-rate gap is descriptive rather than a fair sample-efficiency estimate.

## R4C3 - Return and win-rate mismatch

### Higher return does not guarantee a higher win rate

Path 1:

Damage dealt, shield damage, and enemy eliminations increase dense episode return.

Path 2:

Positioning, focus fire, surviving agents, and the terminal battle outcome determine whether the team wins.

Interpretation:

A policy can collect more shaped combat reward while still losing the episode. It may damage or eliminate several enemies without completing the coordination required for a win. Return and win rate are related but non-equivalent measures.

Logged illustration:

- MAPPO v3 update 250: rolling return 8.848, rolling win rate 27%
- MAPPO v3 update 260: rolling return 11.522, rolling win rate 16%

Footnote:

The two rolling windows overlap and do not form independent samples. The example illustrates the metric mismatch but does not establish a causal relationship.

## R4C4 - Limitations, future work, and preliminary conclusion

### What the current evidence can and cannot show

#### Limitations

- Local training curves currently use one seed
- The complete local Q+FIX-sum metric history was not saved
- The local Q+FIX-sum and MAPPO checkpoints have unequal environment-step budgets
- Rolling training statistics and greedy evaluation answer different questions
- The v2 log contains a missing early interval that must remain visible
- The local reproduction does not yet match the paper's five-seed protocol

#### Future work

- Complete MAPPO to the shared target budget
- Repeat both algorithms with three to five training seeds
- Evaluate matched-step checkpoints with 500 greedy episodes
- Persist raw evaluation outputs and complete metric histories
- Extend the comparison to more SMACv2 unit compositions and difficulty levels

#### Preliminary conclusion

Both frozen checkpoints learned nontrivial coordination in Terran 5v5. At unequal budgets, Q+FIX-sum achieved a 73.4% greedy win rate at 8.80 million environment steps, while recurrent MAPPO achieved 40.6% at 1.61 million steps. This result does not establish a matched-budget ranking because Q+FIX-sum used about 5.45 times as many environment interactions. MAPPO also showed greater sensitivity to value scaling and death-mask semantics. A matched-budget, multi-seed evaluation remains necessary before claiming performance parity or a sample-efficiency advantage.

## References

1. Baisero, A., Bhati, R., Liu, S., Pillai, A., and Amato, C. (2025). Fixing Incomplete Value Function Decomposition for Multi-Agent Reinforcement Learning. arXiv:2505.10484. https://doi.org/10.48550/arXiv.2505.10484
2. Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., and Wu, Y. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. Advances in Neural Information Processing Systems, 35. https://doi.org/10.52202/068431-1787
3. Ellis, B., Cook, J., Moalla, S., Samvelyan, M., Sun, M., Mahajan, A., Foerster, J., and Whiteson, S. (2023). SMACv2: An Improved Benchmark for Cooperative Multi-Agent Reinforcement Learning. Advances in Neural Information Processing Systems, 36. https://doi.org/10.52202/075280-1634
4. Baisero, A. pymarl2-qfix, commit 4470a04775ab4b1aeb4339dcaae6429013b17bb8. https://github.com/abaisero/pymarl2-qfix/commit/4470a04775ab4b1aeb4339dcaae6429013b17bb8

## External and local evidence distinctions

- QFIX paper protocol: five independent training runs, greedy evaluation every 10,000 environment steps, 32 evaluation episodes per point, bootstrapped 95% confidence intervals, target budget 10,050,000 environment steps
- Local protocol: one training seed and 500 greedy evaluation episodes at each frozen checkpoint
- QFIX local history: no complete metrics file, so only frozen-checkpoint results and explicitly available trailing replay summaries can be shown
- MAPPO local history: complete v1 and v3 metrics at the saved cadence; v2 contains a real early gap

## Content approval checklist

- [ ] Title wording approved
- [ ] Research question approved
- [ ] Benchmark description approved
- [ ] Q+FIX-sum description and equation approved
- [ ] MAPPO description and equation approved
- [ ] v1, v2, and v3 reconstruction approved
- [ ] Engineering-effort list approved
- [ ] Preliminary conclusion approved
- [ ] Limitations approved
- [ ] Reference list approved
- [x] Final frozen MAPPO checkpoint inserted
- [x] Q+FIX-sum 500-episode evaluation inserted
- [x] MAPPO 500-episode evaluation inserted
- [ ] Final conclusion approved after evaluation
