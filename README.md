# Dialog2Brain

Code, configuration, per-run results, and supplementary material for
*From Passive Observation to Natural Conversation with a Multimodal fMRI
Foundation Model*.

The paper adapts TRIBE v2, a whole-brain encoding model pretrained on passive
movie watching, to unscripted participant–confederate conversation, with
separate audio streams for the two speakers. It asks:

1. Does passive pretraining transfer to live dialogue, against participant-specific
   ridge encoders and across conversational corpora?
2. Does the adapted model predict conversational fMRI beyond what turn structure
   alone explains, against speaker-state, clock, and motion-denoising controls?

**[SUPPLEMENT.md](SUPPLEMENT.md)** holds the methods the paper summarizes and the
supporting analyses it reports (Tables S1–S7, Figure S1).

---

## What is in this repository

```
configs/paper.yaml     Every experiment in the paper, declared in one file
dialog2brain/          The pipeline (see "Reading the code" below)
tribev2/model.py       The upstream TRIBE v2 encoder, vendored unmodified
splits/                The cross-validation folds, tracked so re-runs match
checkpoints/           Where the pretrained TRIBE v2 checkpoint goes (not tracked)
atlases/               Yeo-2011 17-network parcellation on fsaverage5
slurm/run_array.sbatch Cluster launcher (one array task per job)
run_manifest_row.py    Runs a single job; the entry point of every array task
build_pvalues.py       Every reported p-value, from the aggregated tables
configs/*.yaml         The control experiments (nested, frozen, held-out
                       participants, Marseille clock ladder, long-context ridge)
paper/                 One script per paper table or in-text number (see below)
results/               Every per-run score the paper uses, compact (52 MB)
unpack_results.py      Rebuilds outputs/<run>/metrics.csv from results/
figures/               Cortical gain maps (Figure 2 and Figure S1)
outputs/tables/        The aggregated result tables, as reported
```

## What is not in this repository

**Checkpoints.** `checkpoints/tribe_pretrained.ckpt` is the public TRIBE v2
checkpoint (Algonauts 2025 winner, `facebookresearch/tribev2`); download it from
upstream and place it at that path, or point
`paths.pretrained_tribe_checkpoint` elsewhere. At 677 MB it is too large to
track here, as are the fine-tuned checkpoints the fine-tuning runs write.

**Features.** The pre-extracted embeddings and fMRI targets are distributed as
separate archives; see "Data layout".

**Per-vertex outputs.** Prediction arrays and per-vertex correlation maps are not
tracked; the gain maps are shipped as images in `figures/`. Everything else the
paper reports is recomputable from `results/` (next section).

The pipeline starts from **pre-extracted embeddings**, not raw audio/video/fMRI.
Feature extraction (Llama text embeddings, wav2vec-style audio embeddings, video
embeddings, fMRI preprocessing to fsaverage5) is upstream of this repository;
its outputs are the parquet files described next.

## Recomputing the paper's numbers without re-running jobs

`results/` holds every per-run score the paper uses: whole-cortex and Yeo-17
network correlations for every condition, fold, seed, and target, and the
silent-scan scores of the nested models. Participants appear only as anonymized
`sub-XX` IDs; no BOLD data or features are included.

```bash
python unpack_results.py          # results/ -> outputs/<run>/metrics.csv, scan_scores.csv
./reproduce.sh --analyse          # aggregate tables and p-values (Table 1)
python paper/table2.py            # Table 2: every control margin, Holm over 52 tests
python paper/context_matched.py   # 41 s ridge vs. the TRIBE state model
```

| Paper | Script | Output |
| --- | --- | --- |
| Table 1 (accuracy, stars) | `paper/table1.py`, `build_pvalues.py` | `outputs/tables/` |
| Table 2 (control margins) | `paper/table2.py` | `results/table2.csv` (as published) |
| Table 3, Figure 2, Figure S1, Table S7 (gain maps) | `paper/maps_compare.py`, `dialog2brain.plot_encoding_figure` | `figures/` (needs per-vertex maps) |
| Speaker state vs. ridge, 9/41/101 s (Results; Table S5) | `paper/state_vs_ridge_all.py`, `paper/context_matched.py` | stdout / `outputs/paper/` |
| In-text numbers (dual audio, frozen, unseen participants, by state; Table S1) | `paper/paper_numbers.py` | `outputs/paper/PAPER_NUMBERS.md` |
| Nested models and silent scans (Table S2) | `cmp_silent.py`, `paper/table2.py` | stdout |
| Clock controls (Tables S3–S4) | `c2_floor.py`, `paper/c1_all.py` | `results/c1_clock.csv` |
| Linear replication of conversational controls (Table S6) | `zada_ridge.py`, `zada_summarize2.py` | stdout |
| Denoised targets | `build_c4.py`, `paper/pvalues_c4.py` | `outputs/tables/` |

`paper/run_all.sh` runs the whole chain.

## Data layout

Set `paths.dialog2brain_embeddings` and `paths.marseille_embeddings` in
`configs/paper.yaml` to the unpacked feature archives. Each is:

```
<root>/sub-XX/<modality>/<run-id>_<modality>.parquet
```

with one row per sample and one column per feature (plus an optional `time`
column). The `brain` target is 600 TRs x 20,484 fsaverage5 vertices, already
z-scored and shifted by 5 s to account for the haemodynamic delay; the modality
features are on a 2 Hz grid (1,200 rows) and are pooled or windowed to the TR
grid where needed. `speaker_state` is a 4-column one-hot over
`none / production / comprehension / overlap` and provides both the evaluation
state labels and, for one baseline, a model input.

Two corpora:

| Corpus | Config name | Participants | Runs | Role |
| --- | --- | --- | --- | --- |
| NeuroEngage | `dialog2brain` | 26 | 78 | Main experiments |
| Marseille | `marseille` | 25 | 297 | Cross-corpus transfer; nested and clock controls |

Check the data before running anything:

```bash
python -m dialog2brain.validate_data      # every required file present?
python -m dialog2brain.build_splits       # do the tracked folds regenerate?
```

The second command must report `matches_tracked: true`. The folds are committed
because a "reproduction" that reshuffles the train/test partitions is not one;
if this check fails, the available runs have changed and the numbers below are
not comparable.

## Reproducing the paper

Three families of jobs, expanded from the config into a manifest (one row per
job) and run as Slurm arrays:

```bash
# 1. Linear baselines            70 jobs  = 7 conditions x 10 folds
python -m dialog2brain.manifest --family linear_ridge --output outputs/linear_ridge_manifest.csv
sbatch --array=0-69 slurm/run_array.sbatch outputs/linear_ridge_manifest.csv

# 2. TRIBE fine-tuning          150 jobs  = 15 (condition, seed) x 10 folds
python -m dialog2brain.manifest --family tribe_finetune --output outputs/tribe_finetune_manifest.csv
sbatch --array=0-149%8 slurm/run_array.sbatch outputs/tribe_finetune_manifest.csv

# 3. Cross-corpus transfer       70 jobs  = 7 conditions x 10 folds
#    Depends on (2): three conditions start from the fine-tuned checkpoints.
python -m dialog2brain.manifest --family transfer --output outputs/transfer_manifest.csv
sbatch --array=0-69%8 --dependency=afterok:<JOB_ID_OF_2> slurm/run_array.sbatch outputs/transfer_manifest.csv
```

Then aggregate, test and plot:

```bash
python -m dialog2brain.aggregate --input-dir outputs/linear_ridge    --prefix linear
python -m dialog2brain.aggregate --input-dir outputs/tribe_finetune  --prefix tribe
python -m dialog2brain.aggregate --input-dir outputs/transfer        --prefix transfer

python build_pvalues.py                                    # all reported p-values

python -m dialog2brain.subject_vertex_maps --condition-dir outputs/tribe_finetune/dual_audio_tribe_init
python -m dialog2brain.plot_encoding_figure --condition-dir outputs/tribe_finetune/dual_audio_tribe_init
```

Any single job can be run directly, without Slurm:

```bash
python run_manifest_row.py outputs/tribe_finetune_manifest.csv --row 60
```

## The experiments

**Linear baselines** (`linear.paper_conditions`) — ridge with a per-vertex,
continuously-optimized regularization strength on FIR-delayed features
(-5 to +3 s), fit **per participant**. Conditions: text, confederate audio,
participant audio, video, both audio streams, and all four modalities together.

**TRIBE fine-tuning** (`tribe.finetune_conditions`) — a 2x2 over how the two
speakers' audio reaches the model (one mixed stream, as TRIBE was pretrained,
versus two separate streams linearly merged back into the pretrained audio slot)
crossed with initialization (pretrained versus random). Each cell is run with
**3 seeds**. Two further conditions restrict the training *loss* to
comprehension or production TRs only, and one feeds nothing but the speaker
state (see below). These run with 1 seed.

**Cross-corpus transfer** (`transfer.conditions`) — the pretrained checkpoint
and the fine-tuned weights, evaluated zero-shot and after Marseille training, in
both directions. 1 seed.

**Speaker-state subsection.** Two conditions -- `speaker_state_only` (TRIBE) and
the `speaker_state` linear baseline -- receive only a 4-way one-hot of who is
speaking. They are reported separately, as a floor: any model reading
conversational content should beat a model that knows only the turn-taking
timing. Note that TRIBE has no pretrained projector for such an input, so in
`speaker_state_only` the backbone is pretrained but that one input layer starts
random; `run_summary.json` records this explicitly for every run.

**Nested controls** (`configs/nested_fused.yaml`, `state_injection: text_fusion`) — the
speaker state gets its own projector and a learned linear layer merges it with the
text projection in TRIBE's text slot, so text, both audio streams, and video keep
their pretrained projectors. `fuse_state_only`, `fuse_state_text`, and
`fuse_state_all` differ only in which inputs are withheld (fed as zeros). The same
design is run on both corpora, 3 seeds each: NeuroEngage
(`outputs/nested_fused_manifest.csv`) and Marseille
(`outputs/nested_fused_marseille_manifest.csv`, built by `build_fused_marseille.py`).
The Marseille clock-only model (`slot_clock_only`, every input withheld) comes from
`configs/nested_marseille.yaml`; that file's other `slot_*` models are an earlier
ladder in which the state *replaced* text, reported only in Table S4.

Setting `D2B_CKPT_DIR` (for example to node-local scratch) makes runs whose
checkpoint is not kept write it there and delete it right after scoring, instead
of in the run's output directory. With many runs in parallel this keeps ~5 GB per
run off a shared disk; results are unchanged.

## How results are computed

**The participant is the unit of replication.** Every table and every test uses
one number per participant (`aggregate.subject_means`): the participant's
held-out vertex correlations, Fisher-z averaged over vertices, then over their
runs, folds, and — for multi-seed conditions — seeds. Fold-level tables are also
written (`*_fold_means.csv`) but nothing in the paper is reported from them: a
fold is a partition of this sample, and averaging over folds would license
conclusions about these runs rather than about people.

**Two tests**, both in `dialog2brain/compare_conditions.py`, with the reasoning
for each written at the top of that file:

- *Model vs model*: paired sign-flip permutation on per-participant differences.
- *Above chance*: one-sample t against zero.

Holm correction is applied within each family, and the families are drawn around
the questions the paper asks (main results / above-chance / speaker-state), not
around groupings chosen after seeing the results.

**The cortical map** (`vertex_stats.vertex_group_ttest`) is the same one-sample
test applied at every vertex, with Benjamini-Hochberg FDR across the vertices
actually tested — medial wall and all-NaN vertices are excluded rather than
counted, which would only make the correction needlessly conservative.

## Reading the code

Start with `configs/paper.yaml`: it declares every run. Then, roughly in
pipeline order:

| Module | What it does |
| --- | --- |
| `data.py` | Locating and loading parquet features; speaker-state labels |
| `splits.py` | Deterministic, participant-balanced run-level k-fold |
| `ridge.py` | The two-stage per-vertex kernel ridge, and only that |
| `linear_ridge.py` | One linear condition x fold: features, FIR, fit, score |
| `tribe_finetune.py` | One TRIBE condition x fold: architecture, training, score |
| `transfer.py` | Cross-corpus evaluation and the participant-head handling |
| `metrics.py` | Masking by conversational state; correlations; Yeo-17 rollups |
| `aggregate.py` | Per-run rows -> per-participant and per-fold tables |
| `compare_conditions.py` | The two significance tests |
| `vertex_stats.py` | The vertex-wise group test behind the cortical map |
| `plot_encoding_figure.py` | The main figure |

Each module's docstring explains the choices it makes and why, including the
ones that could reasonably have gone the other way.

## Notes and limitations

- **Checkpoints.** Model weights are ~677 MB per fold, so only the conditions in
  `tribe.save_checkpoint_conditions` keep theirs. Every condition is checkpointed
  *during* training regardless — the evaluated model is always the best-validation
  epoch, never the last — and non-retained files are deleted only after scoring.
- **Fusion and pretraining are not fully separable.** The dual-audio conditions
  merge the two audio streams into the pretrained audio slot precisely so the
  pretrained audio projector still loads. A four-modality model without that
  merge would have projector shapes the checkpoint cannot fill, so "dual audio"
  and "loads pretrained audio weights" cannot be varied completely independently.
  The random-init arm is what isolates the pretraining contribution.
- **Modality dropout** is disabled for single-modality conditions, where it would
  otherwise zero the entire input on 30% of training windows.
- **Temporal autocorrelation.** Each participant's correlation is estimated from
  autocorrelated BOLD, so its effective degrees of freedom are well below the TR
  count. This inflates the noise in each participant's estimate but does not bias
  the group tests, whose standard error comes from the spread *across*
  participants.

## License

The vendored `tribev2/model.py` and this repository are released under the
license in `LICENSE` (CC BY-NC 4.0), following upstream TRIBE v2.
