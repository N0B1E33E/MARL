# MARL: MAPPO, recurrent MAPPO_new, and Q+FIX

This project contains the original shared-policy MAPPO baseline, an isolated
recurrent MAPPO_new implementation, and recurrent Q+FIX. All three paths can
train on the included coordination environment or on generated SMACv2
StarCraft II scenarios.

## Run tests

```powershell
python -m pytest -q
```

## Q+FIX implementation

The value-based implementation follows the SMAC path in
[Fixing Incomplete Value Function Decomposition for MARL](https://arxiv.org/html/2505.10484v1)
and the authors' fixed
[PyMARL2-QFIX commit](https://github.com/abaisero/pymarl2-qfix/tree/4470a04775ab4b1aeb4339dcaae6429013b17bb8).
The paper's practical experiments primarily use Q+FIX, so this repository
implements the additive **Q+FIX-sum** variant rather than the non-residual
theoretical QFIX form:

```text
Q_tot = sum_i Q_i
      + w(state, joint_action) * stopgrad(sum_i(Q_i - max_a Q_i))
      + b(state),                         where w > -1
```

The implementation includes:

- a parameter-shared `Linear -> ReLU -> GRUCell -> Linear` utility network;
- local observation, previous-action one-hot, and agent-ID one-hot inputs;
- complete-episode replay with padding masks;
- masked epsilon-greedy decentralized action selection;
- Double-Q action selection, target networks, and TD(lambda);
- paper-style defaults: hidden size 64, gamma 0.99, lambda 0.6, Adam learning
  rate 0.001, gradient clipping at 10, batch size 128, replay size 5000,
  eight episodes per learner update, target update every 200 completed episodes,
  and epsilon 1.0 to 0.05 over 100,000 accepted environment steps.

Use the smaller settings below only as a wiring smoke test; they are not
paper-comparable hyperparameters:

```powershell
python -m src.train_qfix `
  --env toy `
  --updates 2 `
  --batch-size 2 `
  --replay-capacity 8 `
  --episodes-per-update 1 `
  --device cpu
```

## Recurrent MAPPO_new implementation

`src/algo/MAPPO_new` is an isolated recurrent MAPPO implementation. The old
`src.algo.MAPPO` path remains available as the baseline and its checkpoints
are not reused by the new learner.

The new data path uses complete episodes with shape `[B,T,N,...]`: `B` is the
number of complete episodes needed to reach the rollout transition target,
`T` is the padded episode length, and `N` is the number of agents. The shared
actor receives each agent's observation, previous-action one-hot vector, and
agent-ID one-hot vector, then applies
`LayerNorm -> Linear -> ReLU -> GRUCell -> action logits`. The centralized
critic produces one value per agent from the global state, local observation,
available actions, and agent ID. The policy mask excludes padding and dead
agents. The value mask excludes only padding, so a dead agent's explicit
`zero features + agent ID` representation continues to train the critic.
GAE distinguishes natural termination from time-limit truncation, and the
official-style debiased EMA `ValueNorm` normalizes critic targets.

Run a ToyEnv wiring test with:

```powershell
python -m src.algo.MAPPO_new.train `
  --env toy `
  --updates 2 `
  --transitions-per-update 2 `
  --device cpu
```

For a full generated 5v5 Terran run, use an accepted-transition budget:

```powershell
python -m src.algo.MAPPO_new.train `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --max-environment-steps 10050000 `
  --device cuda
```

The default path is
`checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_transitions3200_adamrescale0_seed1\latest.pt`.
Each update collects at least 3,200 team-environment transitions and finishes
the final complete episode. `latest.pt` is atomically replaced every 10
learner updates, whenever the best training window improves, and at normal
completion. `best.pt` is updated only when the rolling training win rate
improves (return breaks ties); environments without `battle_won` use rolling
return. This is a stochastic training-rollout proxy, not greedy evaluation.
No periodic greedy evaluation is run during training. `metrics.jsonl` records
update, episode and step counters, rollout size, elapsed time, rolling training
return/win rate, best-training metadata, PPO losses, entropy, approximate KL,
clipping fractions, gradient norms, and explained variance. Resume from
`latest.pt` by repeating the exact training configuration and adding
`--resume`; the stopping target may be increased.

Evaluate the recurrent checkpoint with the same randomized balanced A/B
protocol used by the other algorithms:

```powershell
python -m src.algo.MAPPO_new.evaluate `
  --checkpoint-path checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_transitions3200_adamrescale0_seed1\best.pt `
  --episodes 200 `
  --evaluation-seed 10001 `
  --device cuda
```

For the Adam-state-rescaling A/B arm, add
`--rescale-critic-optimizer-state`. Both arms use the official debiased EMA
ValueNorm formula and update it in each PPO value-loss epoch, while retaining
this implementation's PopArt output-head rescaling. The default
`adamrescale0` arm leaves Adam moments unchanged; the opt-in `adamrescale1`
arm preserves the previous custom moment-rescaling behavior. They use separate
default checkpoint directories. This isolates the Adam-state choice; it is
not a claim that the combined ValueNorm-plus-PopArt path is identical to the
official repository's mutually exclusive ValueNorm/PopArt modes.

This mask and ValueNorm change uses MAPPO_new checkpoint version 3. Older
MAPPO_new checkpoints remain available for actor-only evaluation, but training
resume rejects them because their normalization state and critic training
semantics are incompatible with the corrected learner.

MAPPO_new retries only explicit `SMACv2ProtocolError` failures, discards the
incomplete episode, and rebuilds the environment up to the configured bounded
limit. Other errors remain visible.

## Train on the toy coordination environment

```powershell
python -m src.train --updates 200 --rollout-steps 256 --seed 1
```

Use `--device cuda` only when the installed PyTorch build supports CUDA.

## Install SMACv2

SMACv2 and its StarCraft II protocol dependencies are most reliable in a
separate Python 3.11 virtual environment. From this directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-smacv2.txt
```

Install StarCraft II and download the
[official SMACv2 maps archive](https://github.com/oxwhirl/smacv2/releases/download/maps/SMAC_Maps.zip).
Extract it, then put `32x32_flat.SC2Map` in:

```text
<StarCraft II>\Maps\SMAC_Maps\32x32_flat.SC2Map
```

If StarCraft II is outside its default location, set `SC2PATH` to the
StarCraft II installation directory before starting Python.

```powershell
$env:SC2PATH = "C:\path\to\StarCraft II"
Test-Path "$env:SC2PATH\Maps\SMAC_Maps\32x32_flat.SC2Map"
```

The `Test-Path` command must print `True` before the SMACv2 smoke run.

## Train on SMACv2

This smoke command creates a generated 5-versus-5 Terran scenario:

```powershell
python -m src.train `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --updates 1 `
  --rollout-steps 256 `
  --device cpu
```

The default SMACv2 behavior treats the episode limit as a terminal state, as
in the official example configuration. Add `--smac-bootstrap-time-limit` to
label time-limit endings as truncations and bootstrap GAE from the final
state. This changes the learning semantics, so use the same choice for all
runs being compared.

Useful options:

```text
--smac-race {terran,protoss,zerg}
--smac-map MAP_NAME
--smac-n-units N
--smac-n-enemies N
--smac-difficulty DIFFICULTY
--smac-reward-sparse
--smac-bootstrap-time-limit
```

Generated capability teams must use the matching race map:
`10gen_terran`, `10gen_protoss`, or `10gen_zerg`. The official SMACv2
capability distributions create their own random-number generators, so the
CLI seed does not guarantee an identical generated team sequence across runs.

## Train Q+FIX-sum on SMACv2

This command uses the paper-style Q+FIX defaults. The initial learner update
starts only after 128 complete episodes have entered replay, so no update log
during that warm-up is expected.

```powershell
python -m src.train_qfix `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --max-environment-steps 10050000 `
  --device cuda
```

Use `--device cpu` if CUDA is unavailable. `--updates` is the total number of
learner updates, including updates loaded from a checkpoint. The optional
`--max-environment-steps` instead supplies the accepted-transition budget used
by the authors' SMAC experiments; a complete eight-episode collection group
can overshoot that threshold before the final update. If both limits are
provided, training stops at the first one reached. Every log line reports
accepted environment steps, recent episode return, win rate, epsilon, TD
loss, absolute TD error, and gradient norm.

Q+FIX saves a run-specific `latest.pt` every 10 learner updates and at normal
completion. It stores the online and target networks, Adam state, complete
episode replay, replay sampling state, progress counters, and global random
states. Resume an interrupted step-budget run by repeating the same command
and adding `--resume`:

```powershell
python -m src.train_qfix `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --max-environment-steps 10050000 `
  --device cuda `
  --resume
```

StarCraft II process state and SMACv2's internal random stream are not stored,
so a real SMACv2 resume starts a newly reset episode. The learner, target
networks, optimizer, replay, and Python/NumPy/PyTorch random states resume from
the checkpoint. Recent-100 logging windows also restart; neither limitation
changes the restored training state.

The default 5v5 path is
`checkpoints\qfix\qfix_sum_smacv2_terran_5v5_d7_dense_terminal_seed1\latest.pt`.
Pass the same `--checkpoint-path` to both commands when using a custom path.

## Compare an untrained agent with a Q+FIX checkpoint

Use the standalone evaluator to test whether a checkpoint outperforms its
untrained initialization. Both policies are frozen, use `epsilon=0`, receive
the same number of episodes, and never write evaluation data to replay:

```powershell
python -m src.evaluate_qfix `
  --checkpoint-path checkpoints\qfix\qfix_sum_smacv2_terran_5v5_d7_dense_terminal_seed1\latest.pt `
  --episodes 200 `
  --evaluation-seed 10001 `
  --device cuda
```

The evaluator reconstructs the untrained network using the checkpoint's
original training seed and reads the environment and architecture settings
from the checkpoint. It reports wins, mean return, Wilson 95% confidence
intervals, and the checkpoint-minus-baseline win-rate difference. Use
`--device cpu` if CUDA is unavailable.

The two arms run in a randomly shuffled, balanced order using one shared
SMACv2 environment at a time. They sample the same environment distribution,
but they are not exact paired battles: upstream SMACv2 capability generators
do not guarantee identical generated teams and positions from a repeated CLI
seed. Evaluation retries only explicit StarCraft protocol disconnections,
using the bounded recovery limit stored in the checkpoint. A restart rebuilds
the capability stream; other failures remain visible.

## SMACv2 protocol recovery

The SMACv2 adapter recognizes the upstream `terminated=True, info={}` sentinel
as a lost StarCraft II protocol connection. MAPPO discards the incomplete
rollout; Q+FIX discards the entire incomplete episode. Training then closes the
old environment, creates a new one, verifies that `EnvInfo` is unchanged, and
retries the same unit of work. Failed data never reaches an optimizer update,
step counter, replay buffer, or checkpoint.

Only the explicit protocol-disconnection exception is retried. Ordinary
runtime and implementation errors still fail immediately. Recovery is bounded
to three environment rebuilds per MAPPO update or Q+FIX episode so a broken
StarCraft installation cannot cause an infinite retry loop. Q+FIX exposes this
limit as `--max-protocol-recoveries`.

## MAPPO checkpoints and resume

Training saves a run-specific `latest.pt` every 10 updates and once more at a
normal final update. For example, the default file for the 5v5 command below
is
`checkpoints\mappo\smacv2_terran_5v5_d7_dense_terminal_rollout256_seed1\latest.pt`.
Each save atomically replaces the previous file, so only one current
checkpoint is kept for that run. You can also choose an explicit path:

```powershell
python -m src.train `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --updates 2000 `
  --rollout-steps 256 `
  --checkpoint-path checkpoints\mappo\terran_5v5_seed1\latest.pt
```

Resume from the same file by adding `--resume`. `--updates` remains the total
target, not the number of additional updates. For example, a checkpoint at
update 600 with `--updates 2000` resumes at 601 and stops at 2000.

```powershell
python -m src.train `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --updates 2000 `
  --rollout-steps 256 `
  --checkpoint-path checkpoints\mappo\terran_5v5_seed1\latest.pt `
  --resume
```

Resume requires the same environment, rollout, model, and MAPPO settings.
SMACv2 resumes with a newly reset episode because a live StarCraft II battle
is not serialized into the checkpoint.

MAPPO and QFIX checkpoints also contain explicit algorithm identifiers, so an
explicit custom path cannot silently load the other algorithm's state. Older
version-1 MAPPO checkpoints remain readable through their exact old path. They
are not searched or copied automatically; for example:

```powershell
python -m src.train `
  --env smacv2 `
  --smac-race terran `
  --smac-n-units 5 `
  --smac-n-enemies 5 `
  --updates 3000 `
  --rollout-steps 256 `
  --checkpoint-path checkpoints\smacv2_terran_5v5_d7_dense_terminal_rollout256_seed1\latest.pt `
  --resume
```

## Compare an untrained actor with a MAPPO checkpoint

The standalone MAPPO evaluator follows the same randomized A/B protocol and
reports the same statistics as the Q+FIX evaluator. Both actors are frozen,
receive the same number of complete episodes, and select the highest-
probability available action at every step:

```powershell
python -m src.evaluate_mappo `
  --checkpoint-path checkpoints\mappo\smacv2_terran_5v5_d7_dense_terminal_rollout256_seed1\latest.pt `
  --episodes 200 `
  --evaluation-seed 10001 `
  --device cuda
```

Use the explicit legacy path instead if that is where the running MAPPO job
saves its checkpoint. The evaluator loads only the actor and checkpoint
metadata; it does not construct a critic or optimizer, restore checkpoint RNG
state, update parameters, or modify the checkpoint. It reports wins, mean
return, Wilson 95% confidence intervals, protocol restart counts, and the
checkpoint-minus-baseline win-rate difference.

The two arms use a randomly shuffled, balanced order with one shared SMACv2
environment at a time. They sample the same environment distribution but are
not exact paired battles. Only explicit SMACv2 protocol disconnections receive
a bounded three-rebuild recovery per episode; a restart rebuilds the
capability stream, and ordinary errors remain visible. Use `--device cpu` if
CUDA is unavailable.

## Project deliverables

| Material | Location |
| --- | --- |
| Main report, 6 pages | [CS5180_Report.pdf](output/report/CS5180_Report.pdf) |
| Report with reproducibility appendix, 8 pages | [CS5180_Report_with_Appendix.pdf](output/report/CS5180_Report_with_Appendix.pdf) |
| Report sources and Overleaf package | [output/report](output/report), [CS5180_report_Overleaf.zip](output/report/CS5180_report_Overleaf.zip), [build instructions](output/report/README.txt) |
| Latest editable poster | [Typography_Consistency_Revision.pptx](output/poster/Eric_Chen_CS5180_MARL_Poster_Typography_Consistency_Revision.pptx) |
| Full-size poster and tiled printing options | [A0 full-size PDF](output/pdf/Eric_Chen_CS5180_MARL_Poster_A0_full_size.pdf), [A4 and 11x17 tiles and assembly guides](output/pdf) |
| Frozen evaluation results | [evaluation_results](evaluation_results) |
| Poster source assets and figure data | [poster_assets](poster_assets), [tmp/poster_data](tmp/poster_data) |

Named poster revisions in `output/poster/` preserve the design history. The
initial `poster_release_manifest.json` and each version's audit files describe
their corresponding historical output; they are not a release certification
for every later revision. The latest editable version is
`Typography_Consistency_Revision`, and the matching scripted print exports are
in `output/pdf/`. `output/poster/Eric_Chen_CS5180_MARL_Poster.pdf` is a separate
WPS export of that revision's content.

## Rebuilding the report, figures, and poster

For Overleaf, upload `output/report/CS5180_report_Overleaf.zip`, select
**XeLaTeX**, and use `main.tex` as the main document. Select
`report_with_appendix.tex` instead to include the appendix. The package includes
the figure PDFs, bibliography, and evidence summaries; compiling it does not
require model checkpoints or the plotting tools. See the report's
[README.txt](output/report/README.txt) for the verified page counts and build
details. With a local LaTeX installation containing XeLaTeX, BibTeX, `acmart`,
and `latexmk`, compile from `output/report/` using:

```powershell
latexmk -xelatex main.tex
# Or include the reproducibility appendix:
latexmk -xelatex report_with_appendix.tex
```

Figure-generation scripts are in `.report-build/`. They read the frozen
evaluation JSON files, report evidence, and CSV inputs in `tmp/poster_data/`;
that directory contains permanent research inputs despite its name. Plotting
uses Matplotlib and NumPy. `build_revision_training_figure.py` and
`build_conditional_returns_figure.py` additionally import `figure_export`
(and, for the training figure, `style_presets`) from the author's local
`~/.codex/skills/scientific-visualization/` installation. These helper modules
are **not included in this repository**; provide that dependency or adapt the
scripts before regenerating those figures. Existing figure PDFs remain usable
without it. The report packaging script also requires PyMuPDF.

Poster-generation and export scripts are in `.poster-build/`. PowerPoint
generation requires Windows and installed Microsoft PowerPoint through COM;
PDF tiling uses PyMuPDF and Pillow. Source images are in `poster_assets/`, and
the scripts retain the three MAPPO `metrics.jsonl` input paths under
`checkpoints/mappo_new/`. The extraction script in `tmp/poster_data/` reads these
logs, the archived paper SVGs, and frozen evaluation JSON files.

## Files kept outside Git

Model weights and replay snapshots (`*.pt`, `*.pth`, `*.ckpt`,
`*.safetensors`, and `*.onnx`) stay local. The three training `metrics.jsonl`
files used by the report and poster are explicit exceptions within the
checkpoint directories. Frozen evaluation records and derived research data
are retained for provenance; rerunning checkpoint evaluation still requires
the corresponding local model files.

Temporary test directories, build caches, intermediate draft decks, PDF
inspection renders, and LaTeX compilation intermediates are excluded. Named
poster revisions and final report/printing documents are preserved as project
deliverables.
