# Final design - FROZEN 31 Oct 2026 (step 5)

Written 31 Oct 2026. Sources are the numbered papers in references/LITERATURE_NOTES.md.
Fold 10 stays closed. Every test below uses folds 1-9 only.
From here on, this file changes only by adding a dated note that gives the reason.

## Decided

| Item | Decision | Source |
|---|---|---|
| Data | PTB-XL 1.0.3, 100 Hz, 12 leads, 10 s | 29 |
| Classes | NORM, MI, STTC, CD, HYP, multi-label | 29, 32 |
| Excluded | Records with no diagnostic statement, mainly pacemaker ECGs. Count from our own files. | 29 p.11 |
| Split | strat_fold: 1-8 train, 9 validation, 10 test | 29 p.13, 5, 19 |
| Model base | ResNet of Wang: 3 residual blocks, each 3 conv layers, filters 64, 128, 128, BN + ReLU | 22 Fig. 1(c) |
| Benchmark changes | Kernel size 5; concat pooling (average + max); head of 128 hidden units with BN, dropout .25 and .5 | 5 p.1521 |
| Output | 5 sigmoid units, binary cross-entropy | 5 p.1521, 20 p.7 |
| Optimizer | AdamW with 1-cycle learning rate | 5 p.1521 |
| Preprocessing | No filtering and no baseline removal | 5 p.1522 |
| Windows | Train on random 2.5 s segments; test on half-overlapping segments, element-wise maximum | 5 p.1521 |
| Lead sets (17) | 12 leads; 6 limb; I+II+V2; I+II+V1; I+II; each of the 12 leads alone | 7 Table 1, 12 |
| Runs | 5 seeds per lead set: 85 trainings | our design |
| Main metric | Macro-AUC | 29 p.13, 5 p.1522, 24 |
| Other metrics | Per-class AUC; F1 with a per-class threshold chosen on fold 9 | 32 p.1821 |
| Threshold rule | Fold 9 only. Never the test set. Strodthoff notes that tying threshold choice to the score is undesirable, so AUC stays the main metric. | 5 p.1522 |
| Uncertainty | 95% bootstrap CI, 10,000 iterations, resampling whole patients; redraw a sample with no positive for a class | 5 p.1522, 35 |
| Comparison | Bootstrap the difference against 12 leads; a CI that excludes zero counts as a difference. Non-overlap of two CIs is NOT the test. | 5 p.1522 |
| Leakage rules | Patient-separated folds; any scaling computed on folds 1-8 only; fold 10 opened once | 31 |
| Wording | Lead names only; never "anterior lead" or "inferior lead" | 25 p.1005 |

## External checks

1. 12-lead macro-AUC against Strodthoff .930(05) and Liu 2025 ResNet-50 .9231 (500 Hz, state this).
2. MI location: IMI should favour II, III, aVF; AMI should favour V1-V4 (25 p.1006; 11; 30 p.2253 for old MI). Limitation: few acute MI records (29 Table 11).
3. Einthoven: 6 limb about equal to I+II (12 p.2).
4. Shuffled-label control, without best-epoch selection.
5. Fold 10 is 100% human-validated.
6. Clinical expectations written BEFORE fold 10 opens: HYP loses most (1, 26); CD may hold up better on one lead (27).

## Settled on Colab, step 4, 31 Oct 2026 (fold 9 only, tuning figures, never thesis results)

Source: Drive ECG-Thesis-v2/step4/step4_epochs.csv and step4_log.txt. 17 runs, one seed per real setup. Fold 10 not loaded.

A. HYP puzzle, SETTLED: the shuffled HYP .739 is chance plus best-epoch selection on a signal strongly tied to height, not a leak.
- Height alone, no model: HYP AUC .794, the highest of the 5 classes (NORM .398, MI .507, STTC .565, CD .631).
- 8 shuffled pilot runs, last epoch, no selection: HYP .36 to .63, mean .509, both sides of 0.5. Within runs it swung from .28 to .73, so a best epoch can reach about the old .739.
- 3 shuffled final runs, last epoch: HYP .46, .49, .57, mean .506; swing .22 to .66.
- Across shuffled epochs, HYP AUC follows the correlation between predicted HYP and height: r = .90 (global scaling, 154 epochs).
- Open detail: with per-record scaling that r is still .70 (90 epochs), although per-lead height is removed from the input. Do not claim height is the only route; the spread between leads may still carry it. Untested.

B. Scaling, DECIDED: global scaling (one mean and spread from folds 1-8).
- Real runs, last epoch, 2.5 s windows: global macro-AUC .923, per-record .903. Per class, global against per-record: NORM .941/.932, MI .926/.919, STTC .920/.917, CD .928/.928, HYP .902/.820. HYP carries most of the loss.
- Shuffled controls at chance for both: macro-AUC mean .519 global, .504 per-record. Per-record narrows the HYP swing to .37-.57.
- Reason beyond the score: height is a real clinical sign for HYP (26), so it is kept, and the thesis says so openly.
- Correction kept: note 13 says "z-score removes amplitude"; that is only true per record, not for global scaling.

C. Input length, DECIDED: keep the benchmark's 2.5 s windows (5). Macro-AUC .923 against .919 for the pilot, so the fallback rule was not triggered; the full 10 s comparison gave .916 and took 5.71 minutes against 2.61. One seed each, so the gap between them is small evidence; the choice rests on the benchmark plus time.

D. Epochs, DECIDED: 30 for all 17 lead sets, weights from the last epoch, no best-epoch selection. On 12 leads macro-AUC is .919 at epoch 20, .923 at 25, .923 at 30 (highest .925 at epoch 28). The 1-cycle schedule ends at 30, so stopping earlier would cut the schedule.

## Frozen analysis rules (step 5), set before fold 10 is opened

1. Seeds: 1 to 5. No ensembling. Each trained model is scored alone.
2. Weights: last epoch (30). No model is picked or dropped because of its score.
3. Threshold: for each model and class, the value that gives the highest F1 on fold 9, then applied unchanged to fold 10.
4. Reported for each lead set on fold 10: mean and SD of macro-AUC over the 5 seeds; per-class AUC; F1.
5. CI: in each bootstrap sample, draw whole patients from fold 10, compute macro-AUC for each of the 5 seeds, and average them. The 2.5 and 97.5 percentiles give the 95% CI on the mean.
6. Comparison: the same patient draws are used for all lead sets, so each difference against 12 leads is paired. Bonferroni 99.69% CI. If the CI excludes zero, the difference is called a difference.
7. No equivalence claim. A CI that includes zero means no difference was shown, not that the two are the same. The thesis reports how large the CI is and lets that size carry the argument.
8. Any change after fold 10 is opened is reported as a change, with its reason. Fold 10 is never used to pick anything.

## Open

- Indonesian primary statistics for BAB 1 (step 10).
- Add papers at step 10 only. Current list: 38, see verified_refs.csv.

Closed: Ribeiro 2020 correction read (author name spelling only). Multiple comparisons: Bonferroni over 16 comparisons against 12 leads, alpha 0.05/16 = 0.0031, so 99.69% CI on each difference; conservative because comparisons share patients (35b).

## Time, estimate only

Measured on Colab L4: one 30-epoch run on 2.5 s windows takes 2.2 to 2.6 minutes on 12 leads. 85 trainings: about 3.5 hours at most, plus the data download (5 to 16 minutes). About 7 compute units.
