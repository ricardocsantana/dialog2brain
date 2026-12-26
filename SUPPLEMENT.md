# Supplementary material

Supplement to *From Passive Observation to Natural Conversation with a Multimodal fMRI Foundation Model*: the procedures the paper summarizes and the supporting analyses it reports. Table numbers refer to the paper.

Every number below is computed from the released per-run metric files. Unless stated otherwise, p-values in this appendix are two-sided sign-flip tests on participant-level Fisher-z values, uncorrected (*p<.05, **p<.01, ***p<.001).

## Features, Targets, and Labels

**Features.** Stimulus encoders are frozen, and embeddings are extracted once and shared by both model families. Activations are read at relative depths 0.5, 0.75, and 1.0 and averaged into two groups, which are concatenated: 2×3072 dimensions for text (Llama-3.2-3B), 2×1024 per speaker for audio (Wav2Vec-BERT 2.0), and 2×1408 for video (V-JEPA 2, `vitg-fpc64-256`). Speaker state enters at width 4. Text uses a rolling context of the 1024 most recent words, reset at run boundaries; sub-word activations are averaged within each word, and words are summed into the 0.5 s bin containing their offset. Audio is encoded in 60 s chunks, with a remainder under 30 s merged into the preceding chunk. Video at each step is encoded from the preceding 4 s (64 frames), so it is strictly causal. Features at 2 Hz are mean-pooled onto the 1 s target grid. BOLD is linearly resampled from its 1.2 s TR and shifted back by 5 s. Pooling and shifting never cross a run boundary.

**Targets.** The measured target is detrended and z-scored per run, with no confound regression. The denoised targets regress fMRIPrep confounds by ordinary least squares before detrending. *6P* uses the six rigid-body motion parameters and a discrete-cosine high-pass basis (0.008 Hz). *24P+CC* uses 24 motion regressors (the parameters, their derivatives, and the squares of both), the first five anatomical CompCor components, and the same cosine basis (38 regressors on NeuroEngage). Marseille confounds are regressed over whole runs before the runs are cut into blocks. In both denoised targets, TRs with framewise displacement above 0.5 mm are excluded from the loss and from every metric but still provide context to the model. The aCompCor components and cosine basis correlate with the speaking time course no more than the 6P regressors do (mean \|r\|≈0.09, maximum ≈0.25 for both).

**State labels.** On the 2 Hz grid, a bin is *production* if participant speech overlaps it, *comprehension* if confederate speech does, *overlap* if both do, and *silence* otherwise. No minimum utterance duration is imposed. A 1 s TR is labeled overlap if it contains an overlap bin or both production and comprehension; otherwise it takes the speaking state it contains, or silence. Labels are assigned at stimulus time, so a state-conditional score at TR t evaluates the BOLD response 5 s later.

## Models and Training

**TRIBE.** The trunk has 8 transformer layers of width 1152 with 8 heads and bidirectional attention over 100-TR windows. Text, video, and audio are each projected to 384 dimensions. The trunk output passes a 2048-dimensional low-rank bottleneck into the participant-conditional readout, of shape (S+1)×2048×20,484 for S participants, which holds 1.13 of the model's 1.27 billion trainable parameters on NeuroEngage. In dual audio, each speaker's embedding passes through its own copy of the pretrained audio projector (2048→384), and a new linear layer merges the two (768→384). The nested models enter speaker state the same way: through its own projector, merged with the text projection by a new linear layer, so the trunk keeps its pretrained input layout.

**Optimization.** All optimization settings are carried over from TRIBE v2 pretraining and are not tuned per condition; bf16 mixed precision is used throughout. Training windows are jittered by up to ±10 TRs, a final window is anchored to the run end, and overlapping test predictions are averaged. The only quantity selected from data is the checkpoint, by lowest validation loss over all TRs within the 30-epoch budget. Speaker state is never modality-dropped, and modality dropout is off in single-input models.

**Folds and seeds.** The ten participant-balanced folds over runs are fixed once and shared by every condition and both model families; for TRIBE, eight training runs per fold are held out for validation. All NeuroEngage TRIBE conditions use seeds 33–35, including the MLP state model, state-masked training, and the frozen, nested, and unseen-participant models, as does the Marseille ladder. Marseille fine-tuning and transfer, and the separately fitted Marseille state models use one seed; Marseille fine-tuning uses five folds.

**Unseen participants.** The 26 participants form five groups. Each model trains on all runs of the other groups, validates on held-out runs from them, and scores the held-out group through the generic readout row.

**Cross-corpus readouts.** Readout rows are positional, so whenever the evaluated participants are not those a row was fit on, every row is replaced by the source model's generic row. To evaluate a Marseille-fine-tuned model back on NeuroEngage, the Marseille-adapted backbone is combined at evaluation time with the original NeuroEngage readout, which Marseille training never updated.

## Linear Ridge

One kernel ridge model is fit per participant with `himalaya` on that participant's non-test runs, which makes the folds leave-one-run-out. Features are standardized on training data and an intercept is fit. FIR delays of -5 to +3 s (with the 5 s offset, 0–8 s of hemodynamic lag) are built within runs before any TR is masked. The penalty is chosen per vertex following Dupré la Tour et al. (2022): a grid of ten values from 10^-2 to 10^7 scored by inner cross-validation grouped by run (two folds on NeuroEngage), followed by ten gradient-refinement steps on the best-scoring 60% of vertices. Banded ridge, with one penalty per modality, slightly lowered held-out accuracy in every multi-band condition at this data scale, so we report single-penalty ridge. The long-context models use delays of ±20 s (41 s) and ±50 s (101 s, matching TRIBE's 100-TR window).

Audio is the strongest linear modality, and adding text and video to it does not help. Three accounts fit this and our experiments do not separate them: conversational audio indexes who is speaking, the participant's audio is coupled to their own head motion, and intermediate layers of self-supervised speech models encode word-level, phonetic, and paralinguistic content (Pasad et al., 2021; Wagner et al., 2023; Santana et al., 2025). We therefore draw no modality-contribution conclusion from the linear ablations.

## Statistics

Model comparisons use a two-sided paired sign-flip permutation test on participant-level Fisher-z values with 499,999 resamples. With 25 or 26 participants this is a Monte Carlo test whose p has a floor of 4×10^-6; over the largest family (52 tests) the smallest attainable Holm-adjusted p is 2.1×10^-4, so resampling never decides a significance tier. Above-chance claims use a one-sided one-sample t-test, and gain maps use the paired two-sided t-test per vertex with Benjamini–Hochberg FDR over tested vertices. A vertex is tested if it lies in the Yeo-17 cortical mask and is finite for every participant (18,715 vertices on the measured target, 18,034 on the denoised targets).

Holm families are defined by question. In Table 1 of the paper, the measured-target architecture and transfer comparisons form one family (23 tests), the two above-chance tests another, and each denoised target its own (10 tests). Table 2 of the paper is one family of 52 tests.

## Supplementary Results

**Scores by state.** Table S1 adds overlap and silence scores. At TRIBE initialization, dual audio's advantage over merged audio comes from comprehension on every target (Δz +0.010, +0.010, +0.009; p≤.005) and is absent in production (+0.000, +0.003, +0.002; p≥.13).

**Table S1.** Held-out r by evaluation state (mean across participants; SEMs 0.004–0.017).

|  | Model | All | Comp. | Prod. | Overl. | Silence |
|---|---|---|---|---|---|---|
| M | TRIBE, ours | .187 | .172 | .132 | .171 | .188 |
| M | TRIBE, state | .178 | .163 | .119 | .161 | .179 |
| M | Ridge, audio | .162 | .130 | .107 | .147 | .160 |
| M | Ridge, state | .156 | .124 | .096 | .139 | .154 |
| 6P | TRIBE, ours | .123 | .124 | .104 | .117 | .131 |
| 6P | TRIBE, state | .111 | .114 | .088 | .100 | .123 |
| 6P | Ridge, audio | .093 | .083 | .074 | .087 | .106 |
| 6P | Ridge, state | .087 | .076 | .067 | .078 | .097 |

**Nested models on silent scans.** Table S2 breaks the nested contrasts down by stimulus stream and region. Silent scans are TRs at least 2 s from the participant's speech; a run is scored only if it has at least 30 of them, and a ±3 s margin gives similar results. The contrasts were fixed before launch, and no seeds were added afterwards. On silent scans, text alone adds nothing beyond state; the gain comes from the audio and video streams. Confederate text alone reaches p<.05 in only two region–target cells, and participant text in none, so we make no speaker-specific lexical claim.

**Table S2.** Nested contrasts on silent scans (±2 s), as paired Fisher-z differences, by region (whole cortex; auditory, Yeo-17 network 4; language, networks 14 and 17) and target. Language cells marked † use networks 15 and 17 instead (see the correction below). Stars are *uncorrected*; Table 2 of the paper gives the Holm-corrected state+stimuli rows. On all timepoints every contrast
in this table is positive at p<.05 in every region and on every target.

|  | Whole cortex |  |  | Auditory |  |  | Language |  |  |
|---|---|---|---|---|---|---|---|---|---|
| Contrast | M | 6P | 24P+CC | M | 6P | 24P+CC | M | 6P | 24P+CC |
| State+text − state | +.001 | -.000 | +.000 | +.004 | +.002 | +.003 | +.005† | +.004† | +.004† |
| State+stimuli − state | +.005 | +.006 | +.008* | +.010** | +.017*** | +.016*** | +.014*** | +.017*** | +.020*** |
| State+stimuli − state+text | +.003 | +.006* | +.008* | +.006* | +.015*** | +.013*** | +.003† | +.005† | +.009*† |
| State+confederate text − state | +.001 | +.002 | +.001 | +.005* | +.004 | +.003 | +.003† | +.005**† | +.003† |
| State+confederate stream − state | +.002 | +.003 | +.001 | +.010** | +.010** | +.007 | +.003† | +.005† | +.005† |
| State+participant text − state | -.001 | +.002 | +.001 | +.002 | +.005 | +.004 | -.001† | +.003† | +.000† |

**Correction (26 December 2026).** The first release named seven of the 17 Yeo networks wrongly: ids 11–17 of `atlases/yeo17_fsaverage5.npy` are ContC, ContA, ContB, TempPar, DefaultC, DefaultA and DefaultB, not ContA, ContB, ContC, DefaultA, DefaultB, DefaultC and TempPar. As a result, "language" was scored on networks 15 and 17 (default mode C and B) instead of 14 and 17 (temporal-parietal and default mode B). We retrained the state and state+stimuli models on both corpora, which reproduced the released scores, and rescored language on networks 14 and 17. The other contrasts in Table S2 were not retrained; their language cells (†) still describe networks 15 and 17. Whole-cortex and auditory scores are unaffected.

**Clock.** On NeuroEngage we estimate the clock four ways (seed 33): (A) the fitted model with every input zeroed, (B) each run's prediction scored against another run of the same participant, (C) a run's BOLD against the mean of the participant's other runs, aligned by run TR or window position, and (D) ridge on a raised-cosine basis over window position. Equivalence to zero is tested by two one-sided tests at ±0.02 in z (Table S3). On Marseille, the ladder (Table S4) uses the nested design of the paper (state merged with the text projection, text kept). Text alone adds nothing beyond state (Δz −0.002, −0.005, −0.002); the gain comes with the audio and video streams. An earlier ladder in which the state replaced text (no text input; Table S4, lower rows) gives similar state and state+stimuli margins and two further checks: once stimuli are present, adding state changes little (Δz +0.002, +0.001, −0.002), consistent with the audio streams already indicating who is speaking, and the confederate stream adds nothing reliable beyond state (|Δz|≤0.011, all p≥.29, on all timepoints and on silent scans).

**Table S3.** Clock floors (participant-level r). TOST: equivalence to zero within ±0.02 in z. Marseille is the positive control.

| Corpus | Estimate | r | TOST p |
|---|---|---|---|
| NE | (A) empty input | 0.007 | <.001 |
| NE | (B) mismatched run | 0.019 | .44 |
| NE | (C) stereotypy, run TR | 0.013 | .004 |
| NE | (C) stereotypy, window pos. | -0.000 | <.001 |
| NE | (D) clock-only ridge | 0.011 | .001 |
| NE | full model | 0.187 | — |
| Mar. | (C) stereotypy, run TR | 0.122 | — |
| Mar. | (D) clock-only ridge | 0.122 | — |

**Table S4.** Marseille clock ladder: held-out r, all timepoints / silent scans, three seeds, n=25. Upper rows: the nested design of the paper (text kept). Lower rows: the earlier design in which the state replaced text.

| Model | M | 6P | 24P+CC |
|---|---|---|---|
| Clock only | .143 / .110 | .129 / .094 | .099 / .072 |
| State | .249 / .228 | .217 / .255 | .166 / .212 |
| State+text | .248 / .227 | .212 / .254 | .165 / .215 |
| State+stimuli | .271 / .273 | .235 / .285 | .178 / .232 |
| *State replaces text:* |  |  |  |
| State | .256 / .249 | .215 / .263 | .167 / .222 |
| Stimuli (audio, video), no state | .273 / .273 | .233 / .279 | .179 / .227 |
| State+audio+video | .275 / .284 | .234 / .283 | .178 / .222 |
| State+confederate | .259 / .259 | .216 / .253 | .165 / .212 |

**Long-context ridge.** Table S5 compares our model with ridge given 41 s and 101 s of context. A 41 s window improves ridge state and audio models (Δz +0.027 and +0.020 over 9 s, both p<.001). Going from 41 s to 101 s lowers ridge accuracy for every input; against 9 s, the 101 s state and audio models are not reliably better (+0.013, p=.19; +0.004, p=.65), and the model with all modalities is worse (-0.015, p=.04).

**Table S5.** TRIBE (full model) minus long-context ridge, Fisher-z; ridge r in parentheses.

| FIR | Ridge input | M | 6P | 24P+CC |
|---|---|---|---|---|
| 41 s | state | +.005* (.183) | +.018*** (.106) | +.017*** (.076) |
| 41 s | audio | +.006* (.182) | +.016*** (.108) | +.016*** (.076) |
| 41 s | all | +.017*** (.171) | — | — |
| 101 s | state | +.019*** (.169) | +.027*** (.097) | +.026*** (.066) |
| 101 s | audio | +.023*** (.166) | +.028*** (.096) | +.027*** (.065) |
| 101 s | all | +.044*** (.145) | — | — |

**Context-matched state baselines.** With a 41 s window, the ridge state model matches the TRIBE state model (TRIBE state − ridge state: Δz −0.004, 7/26 participants above, p=.06, measured; +0.006, p=.01, 6P; +0.003, p=.24, 24P+CC), and linear stimuli add nothing beyond state (ridge audio − ridge state: −0.001, +0.002, +0.001, all p≥.35; all modalities − state, measured: −0.012, p<.001). TRIBE's stimuli add beyond its own state model on every target (+0.009, +0.012, +0.014, all p<.001). Uncorrected; `paper/context_matched.py`.

**Neural versus linear margins.** The difference between TRIBE's and ridge's margins over their own state models is unresolved on the measured target (+0.0035 in z, 19/26 participants, p=.33) and positive on the denoised targets (+0.0063, 21/26, p=.029 on 6P; +0.0105, 20/26, p<.001 on 24P+CC).

**Frozen weights.** The frozen model falls below the TRIBE state model on every target (Δz -0.009, 5/26 participants above, p<.001, measured; -0.006, p=.006, 6P; -0.005, p=.015, 24P+CC).

**Linear replication of conversational controls.** We applied the controls of Zada et al. (2026) and Yamashita et al. (2025) to NeuroEngage, following their released code.

**Features and fitting.** Text is the Llama-3.2-3B embedding split by speaker: each TR carries the embedding of the participant's or the confederate's words, and zeros when that speaker has none. Unlike the main ridge, each stream is reduced to 128 dimensions by PCA fitted on training runs only, expanded with the standard 9 s FIR window, and given its own penalty (banded ridge). Ridge is fit per participant on two runs and scored on the third, over the ten folds of the main analysis.

**Analyses.** *Zada-style*: speaking, listening, and overlap boxcars convolved with a canonical HRF are regressed out of BOLD within each run, and text is fit to the residual. *Staged (Yamashita-style)*: a ridge state model is fit, its prediction is subtracted from training and test BOLD, the residuals are z-scored, and text is fit to them; the state model uses either their 2–7 s lag window or our 41 s window. *Joint*: state and text in one banded fit, compared with state alone, with a 9 s or 41 s state window. Besides all TRs, we score *pure* speaking and listening TRs, whose state is constant for 5 s on either side, analogous to the exclusive scoring of Zada et al. (2026).

**Approximations.** The Zada-style residualization omits their trial-type and button-press regressors, which have no counterpart in NeuroEngage, and the staged analysis replaces their random utterance embeddings with our four-way state indicator and their head-motion step with the 6P target. Both studies used GPT-family embeddings without dimensionality reduction; Yamashita et al. also trained on about seven times more data per participant. The numbers below therefore describe our data, not theirs.

**Table S6.** Linear speaker-split text against turn-timing controls on NeuroEngage (whole cortex, mean Fisher-z over 26 participants; participants above zero in parentheses). Pure TRs keep the same state for 5 s on either side (n=25 speaking, 22 listening). Joint rows give Δz of state+text over state alone.

|  | Measured |  |  | 6P |
|---|---|---|---|---|
|  |  | Pure TRs |  |  |
| Analysis | All | Speak | Listen | All |
| Zada-style, text on residual | .043 (26) | .044 (25) | .014 (13) | .026 (26) |
| 41 s state on same residual | .121 | .090 | .088 | .084 |
| Staged, 2–7 s state | .044 (26) | .042 (24) | .016 (13) | .024 (26) |
| Staged, 41 s state | .031 (26) | .037 (25) | .014 (15) | .019 (26) |
| Joint, vs. 9 s state | -.017 (0) | +.009 (19) | +.003 (13) | -.014 (0) |
| Joint, vs. 41 s state | -.021 (0) | -.001 (14) | -.011 (8) | -.016 (0) |

**Reading.** Both procedures find a text effect on our data, concentrated in speaking TRs (Table S6). After the Zada-style residualization, a 41 s state model still predicts the residual at z̄=0.121. In the staged analysis, lengthening the state window from 2–7 s to 41 s lowers the text effect by 0.013 on the measured target (26/26 participants, sign-flip p<.001) and by 0.006 on 6P (25/26), a quarter to a third of the effect, and by 0.005 within pure speaking TRs (20/25, p=.02). This reduction may reflect turn timing that a short window leaves in the residual, or turn-locked content absorbed by the more flexible long-window state model; these analyses do not separate the two. Most of the effect survives the long window, in every participant and in the auditory network (0.030) and in networks 15 and 17 alike (0.034; reported as language in the first release, see the correction under Table S2). In the joint fit text nonetheless lowers accuracy: a residual correlation of 0.03 over a state model at r≈0.18 adds about 0.001 explained variance, less than the variance cost of estimating the text weights from two runs. Linear content effects beyond turn timing are thus present on our data, as both studies report, though here largely confined to speaking TRs, and they do not improve a joint fit with our state model.

**Gain maps.** Per-vertex maps are Fisher-averaged within participant over runs, folds, and the three seeds. Because most significant vertices lie near the FDR threshold, the extent of a map varies widely across seeds while its location and network profile do not (Table S7; Figure S1). The network profile correlates at r=0.94 between the measured and 6P maps, 0.99 between 6P and 24P+CC, and 0.97 between the standard and MLP state models on 6P, and all 17 networks show a positive mean gain in every case. At the vertex level, the 6P gain correlates at r=0.69 with the measured map and r=0.91 with the 24P+CC map.

**Table S7.** Percentage of tested cortex where our model significantly exceeds the state model, per seed and pooled over three seeds. Vertices significantly favoring the state model never exceed 0.22%.

| Target | State model | s33 | s34 | s35 | Pooled |
|---|---|---|---|---|---|
| M | standard | 4.1 | 2.7 | 5.8 | 9.3 |
| M | MLP | 0.4 | 0.2 | 10.4 | 2.3 |
| 6P | standard | 30.4 | 9.1 | 19.7 | 29.2 |
| 6P | MLP | 6.3 | 3.0 | 17.3 | 14.8 |
| 24P+CC | standard | 47.9 | 20.3 | 22.0 | 38.6 |
| 24P+CC | MLP | 11.6 | 18.6 | 16.7 | 23.1 |

**Figure S1.** Counterparts to Figure 2 of the paper (6P, standard state model: `figures/gain_map_6P_standard.png`) (three seeds pooled, n=26, BH-FDR q<0.05, two-sided).

![(a) Measured target, standard state model: 9.3% of tested cortex.](figures/gain_map_measured_standard.png)

(a) Measured target, standard state model: 9.3% of tested cortex.

![(b) 6P target, MLP state model: 14.8%.](figures/gain_map_6P_mlp.png)

(b) 6P target, MLP state model: 14.8%.

![(c) 24P+CC target, standard state model: 38.6%.](figures/gain_map_24PCC_standard.png)

(c) 24P+CC target, standard state model: 38.6%.

## Computing

Models were trained on NVIDIA GH200 nodes, one GPU per job, with no run exceeding one day. The environment is Python 3.11 with PyTorch 2.6.0 (CUDA 12.6), Lightning 2.6.5, and `x-transformers` 1.27.20; `himalaya` 0.4.11 and scikit-learn 1.9.0 for ridge; NumPy 2.2.6 and SciPy 1.17.1; and nilearn 0.13.1 with nibabel 5.4.2 for figures. Versions are pinned in the released `pyproject.toml`. Preprocessing used fMRIPrep v21.0.1 (Esteban et al., 2019) and Neuralset (King et al., 2026).

