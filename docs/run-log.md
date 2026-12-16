# Run log: decisions, pre-registrations and corrections

A dated summary of the project's working log (kept privately, in Korean). Times are local (KST, UTC+9). Every prediction and verdict rule quoted here was written in the log before the runs it judges. Results reported without a quoted rule, including everything from 23–24 November, were exploratory: settings were compared with paired McNemar tests, but no verdict rule was written in advance. The original working repository stays private; this public repository starts from a single commit. Run names in `results/results.jsonl` (and `generality/results/results.jsonl` for Diffusion Policy) match the names used here; `_s42`, `_s43`, `_s44` are evaluation seeds, and "seed three" means the mean over those three seeds (150 episodes).

## 2026-11-23: setup and protocol

**Code and data.** stable-worldmodel 21446f1, le-wm 8edfeb3, the public LeWM checkpoints for TwoRoom, PushT and Reacher. Setup is `scripts/setup.sh`.

**Planning protocol.** 50 episodes per run, seed 42 first, then 43 and 44. Budget 50 steps, goal taken 25 steps ahead. CEM with 300 samples, top 30, variance 1.0, horizon 5, receding horizon 5, action block 5. Success on TwoRoom is a distance to the goal under 16 px at any point within the budget. CEM iterations: the code default is 30, while the paper's appendix D gives 10 for TwoRoom. FP TwoRoom gave 84.0 with 30 iterations (`fp_n30`) and 86.0 with 10 (`fp_n10`), the same as WM-Quant's 84.0 and 86.0, so TwoRoom runs use 10 iterations (2.75 times faster) and PushT and Reacher use 30.

**Quantization.** Fake quantization in `src/quant.py`, driven by `src/eval_q.py`. Weights symmetric per-channel; activations asymmetric, static per-tensor, min/max, as in WM-Quant §3.1. Activation ranges come from 4 planner episodes (seed 1234, starts different from the evaluation). The targets are the 109 Linear and Conv2d layers of the encoder, the predictor and the rest (action_encoder, projector, pred_proj). Attention matmul inputs were not quantized at first (see 24 November).

**Run rules.** One run at a time on an M1 MacBook (16 GB), enforced by `scripts/run.sh`; `scripts/guard.sh` stops a run when swap grows more than 1,536 MB over its starting value or the battery runs low.

## 2026-11-23: whole-model and per-component results (TwoRoom, exploratory)

**Seed 42, CEM 10.** FP 86.0; all W4A4 64.0 (weights 9.33 MB against 36.07 MB in FP16); all W3A3 28.0; encoder only W4A4 68.0; predictor only W4A4 82.0; the rest only W4A4 86.0; all W8A8 90.0.

**Against WM-Quant.** All W4A4 at CEM 30 gave 58.0 (`all_w4a4`), 20.7 points above WM-Quant's RTN W4A4 (37.3). It was marked as a reproduction mismatch (higher); the attention matmul inputs later explained it.

**Seed three.** FP 83.3, predictor only 84.0, encoder only 71.3, all W4A4 66.7, `mix0` (all W4, encoder A8) 72.7, `mixA` (encoder W6A8, predictor W3A4, rest W4A4, 9.34 MB) 84.7. McNemar: mixA vs mix0 p=0.0001, predictor only vs encoder only p=0.002. First reading: the encoder is sensitive and the predictor is not. Both halves of that reading were revised later (24 and 28 November).

## 2026-11-24: predictor realignment and the goal/observation split (TwoRoom)

**Realignment.** `src/realign.py` retrains predictor, action_encoder and pred_proj for 4,000 steps on embeddings from the W4A4 encoder (target q), with a control trained the same way on FP embeddings (target fp). With the encoder W4A4 range fixed, seed three: original predictor 74.7, control 80.0, realigned 91.3 (vs original p=7.0e-5, vs control p=0.0046). Training seeds 1 and 2 gave 92.0 and 91.3. Over three training seeds × three evaluation seeds (450 episodes each), realigned 91.6 vs control 77.8, p=1.0e-9 (computed on 28 November; an earlier mean of 91.5 was a rounding error and was corrected to 91.6).

**Goal and observation paths.** Encoding only the observation or only the goal with the W4A4 encoder, seed three: FP/FP 83.3, FP observation with W4A4 goal 72.0, W4A4 observation with FP goal 84.0, both W4A4 74.7. On TwoRoom the encoder loss comes through the goal path (goal only −11.3, p=0.0005).

**Explanations dropped.** A noise control (FP embeddings plus shuffled quantization residuals) gave 76.0 with the W4A4 encoder (`rn_enc_w4a4_*`), the same as the original 74.7 and below realigned 91.3 (p=0.0001), so "the quantized embeddings acted as noise regularization" was rejected. The QAT-style realignment (predictor trained under 4-bit fake quantization) reached 90.0 for the whole model at W4A4 (`re_qat_all_*`, vs uniform 66.7 p=6.9e-7, vs FP 83.3 p=0.11).

## 2026-11-24: PushT, reversals, attention matmul

**PushT FP.** Seed three 88.0 (88, 90, 86), 95% CI 81.7–92.7. The LeWM paper reports 96.0 and WM-Quant 98.0, both outside the interval: a reproduction mismatch (lower), recorded and carried on, since all comparisons are paired within one setting.

**Goal and observation on PushT.** Seed three: FP/FP 88.0, FP observation with W4A4 goal 72.0, W4A4 observation with FP goal 64.0, both 62.0. Unlike TwoRoom, both paths lose. Realignment does nothing here: 57.3 vs original 62.0 (p=0.40).

**Correction.** I first wrote "observation path dominates [fact]" for PushT. Observation only vs goal only is 64.0 vs 72.0 with p=0.12, so it was downgraded to a direction. The claim "the FP-goal cell is the ceiling for realignment" was withdrawn (TwoRoom realigned 91.3 exceeds the FP-goal cell 84.0). A linear probe (`src/probe.py`) then contradicted my reading that PushT quantization erases state information: PushT object position error is 13.8 px (FP), 14.0 px (quantized, retrained probe) and 17.0 px (quantized, FP probe), against 4.1 / 15.2 / 42.2 px for the TwoRoom agent.

**Reversal: the PushT predictor is not insensitive.** Predictor only W4A4 gave 88.0 at seed 42 (`pusht_pred_w4a4`) but 22 and 56 at seeds 43 and 44 (mean 55.3). Each seed re-runs calibration, and the planner's sampling changes the min/max. Fixing the seed-42 range: 90.0, 80.0, 72.0 (`pusht_pred_w4a4_ro_s42`, `pusht_pred_w4a4_ri_s43`, `pusht_pred_w4a4_ri_s44`), mean 80.7. "Predictor insensitive on PushT" was a lucky seed-42 result.

**Attention matmul.** Quantizing Q, K, softmax output and V at A4 as well: TwoRoom all W4A4 30.7 (`all_w4a4_attn*`, vs 66.7 without, p=7.4e-12), within WM-Quant's RTN 28.7/37.3. The earlier mismatch is consistent with WM-Quant quantizing these inputs (its tensor list is not published). The predictor alone with attention stays at 83.3.

**PushT encoder.** Seed 42, fixed range: weight-only W4 92.0, activation-only A4 70.0, W4A4 62.0 (seed three). The encoder loss is in the activations.

## 2026-11-27: FP-preserving encoder calibration and Reacher

**Encoder calibration.** `src/enc_cal.py` learns rounding offsets and activation ranges so the 4-bit encoder output matches FP (800 steps, 4-bit grid kept). Seed three: TwoRoom 84.7 (vs RTN 74.7 p=0.006, vs FP 83.3 p=0.73), PushT 80.0 (vs RTN 62.0 p=6.6e-5, vs FP 88.0 p=0.029). Stacking realignment on top added nothing (TwoRoom 80.0, PushT 81.3).

**Reacher.** FP seed three 76.0 (80, 86, 62) against the paper's 86: a reproduction mismatch, recorded. Predictor only W4A4 70.0, encoder only W4A4 44.0 (p=8e-9 vs FP), encoder calibration 76.0 (`reacher_ecal_enc_w4a4_*`, vs RTN p=5.9e-8). Encoder weight-only W4 82.0, activation-only A4 56.7. Realignment worked (74.0 vs control 48.7). An expectation written before these runs, "where quantizing only the observation hurts, realignment will not work", failed on Reacher, so it is not a diagnostic rule.

**Whole model.** `src/full_cal.py` extends calibration to all 109 layers. Uniform W4A4 / whole-model calibration / QAT-style realignment: TwoRoom 66.7 / 78.7 / 90.0 (FP 83.3), Reacher 46.7 / 76.7 / 74.0 (FP 76.0), PushT 48.7 / 58.7 / 50.0 (FP 88.0). On TwoRoom, calibration also lifts W4A4 with attention matmul inputs at A4 from 30.7 to 72.0, and W3A3 from 32.7 to 68.7.

## 2026-11-27: the adaLN finding

**Calibration draws.** PushT predictor only W4A4, evaluation seed 42, eight calibration draws (`calib_seed` 1–8). With 4 episodes: 86, 84, 88, 88, 82, 80, 30, 82 (`pusht_pcal4_c1`–`c8`). With 16 episodes: 26, 78, 78, 86, 84, 28, 28, 84 (`pusht_pcal16_*`). More calibration data made collapse more frequent, not less.

**The tensor.** Comparing the 16 range files, one input separates them: the adaLN modulation input, SiLU(action conditioning embedding), shared by all six predictor blocks. Its lower bound is always −0.28 (the SiLU minimum). Upper bound ≤ 7.33: 12 of 12 succeeded (78–88). Upper bound ≥ 8.31: 4 of 4 collapsed (26–30; bounds 8.31, 8.48, 11.13, 13.19). The seed-42 file has 7.12.

**Intervention (22:46).** On the four collapsed draws (28.0 combined), putting only that input at 8 bits gave 82, 82, 84, 80 (`pusht_pcalfix_a8_*`, 82.0, p=2.7e-26); clipping its upper bound to 7.12 gave 86, 84, 82, 88 (`pusht_pcalfix_clip_*`, 85.0). A8 on two safe draws: 86, 86 → 80, 76 (p=0.55, 0.23). Repeated at seeds 43 and 44 the next morning: `pusht_pcal4_c7` 26.0 → 77.3, `pusht_pcal16_c1` 24.7 → 80.0.

**Other tasks.** TwoRoom encoder W4A4 over eight draws: 66–78, no collapse (`tcal4_*`). Reacher predictor W4A4 over eight draws: 70–88, no collapse; its adaLN upper bound stays at 3.42–4.51.

## 2026-11-28: zero point and level spacing

**Arithmetic.** With lower bound −0.2785, Δ = (upper + 0.2785)/15 and the zero point flips from 1 to 0 at an upper bound of about 8.08. Above Δ = 2 × 0.2785 = 0.557 no SiLU value reaches −Δ, so every negative rounds to 0.

**Ranking proxy.** `src/zp_fidelity.py` ranks 128 CEM candidates at 64 PushT starts against the FP predictor. The 13 successful range files (zero point 1) and the 4 collapsed ones (zero point 0) separate with no overlap. Forcing zero point 0 on safe files reproduces the collapsed values; forcing zero point 1 on collapsed files changes nothing. 50.8% of the FP adaLN input is negative. Replacing negatives by their mean restores the ranking for the seed-42 file. **Correction:** I first called this "one evaluation seed"; the 64 starts were drawn once and do not depend on the planning seed. For `c4_7` the mean-constant variant rose substantially (elite overlap 0.70) but stayed below the successful range (0.75–0.78), so "recovers" was changed to "rises substantially".

**Clip sweep.** Clipping two collapsed files at 7.12 … 8.2: elite overlap 0.76 at 7.12, falling from about 7.6 to 0.52–0.54 at 8.2. The pre-written rule called this the "slope" case: 8.08 is where the last negative level disappears, not a cliff.

## 2026-11-28: why the whole PushT model fails (rules and verdicts)

**06:22 rule.** "QAT-style + adaLN input at A8 ≥ 70%: the adaLN range causes the QAT failure. Still in the 50s: it does not." Result (07:34): 46.0 (`pusht_reqata8_all_*`), so not the cause.

**06:25 rule.** WM-Quant keeps the control path (action embedder and adaLN modulation layers) in FP. "Control path FP ≥ 70%: control-path quantization is the main cause; still in the 50s: it is not." Result (08:42): uniform W4A4 + control path FP 52.7 (`pusht_allfcp_*`, vs 48.7 p=0.43), QAT + control path FP 47.3 (`pusht_reqatcp_all_*`). Not the main cause.

**Reversal.** A logic review of these notes found that the A8 runs changed only the bit width and kept the learned bounds, and the learned adaLN lower bounds in the PushT whole-model checkpoints were positive (+0.08 to +0.30) or the upper bound was 11.75: negatives were erased either way. The claim "the adaLN range is not the cause" did not hold. Rule (written before the runs): with the adaLN range reset to (−0.2785, 7.12), "≥ 75%: main cause; 60–75%: partial; < 60%: not the main cause". Result (12:29): 61.3 (`pusht_fcal_adareset_*`, 54, 64, 66) vs 58.7, p=0.68. It sits at the bottom edge of "partial" and is indistinguishable from the original, so I recorded it as not the main cause. The QAT version gave 48.7 vs 50.0.

**Component ladder.** Rule: "a step that drops ≥ 15 points with p < 0.05 marks the main cause; if none drops and the last step is ≥ 70%, the cause is the joint calibration." Encoder (calibrated) + predictor 80.0 → + projector 76.0 → + pred_proj 67.3 → + action_encoder 64.0 (`pusht_ladder_*`). Neither branch applied. The next day, putting those three small parts at A8 gave 68.0 and their weights in FP gave 72.7, both between the written bounds ("partial"). My note that pred_proj carried the largest share was withdrawn: the ladder used one order and only one step was near the threshold.

## 2026-11-28: negatives on the PushT predictor (rules written that day, before the runs)

**Negatives zeroed.** Rule: "safe range with only the adaLN negatives set to 0 below 40%: erasing negatives alone causes the collapse." Result: `pusht_pred_negzero` 23.3 (28, 20, 22) vs 80.7 with the same range, p=3.2e-22. The level spacing is unchanged, so the collapse comes from the negative side.

**Bias correction.** Rule: "collapsed `c4_7` range + per-channel bias correction ≥ 70%: mean bias is the main cause; < 40%: not; between: partial." Result: 64.7 (`pusht_pcal_c4_7_bc`, 70, 60, 64) vs 26.0, so partial. Applied to all 16 draws (rule: "all four collapsed ≥ 50% and the safe twelve drop ≤ 5 points"): collapsed 30, 26, 28, 28 → 70, 72, 72, 74; safe twelve 83.3 → 81.0. Passed. On `c16_1` at seeds 43 and 44 the rule "both ≥ 60%" missed by 2 points (62, 58): partial.

**TwoRoom.** Rule: "TwoRoom predictor with negatives zeroed ≥ 75%: insensitive." Result 84.0, with all 150 episodes identical to the run without the change; the TwoRoom upper bound most likely already exceeded 8.08 (that range was not saved).

**Elsewhere in the predictor.** Zeroing negatives after the MLP GELU instead: 52.7 (`pusht_pred_mlpneg`), the "partial" band. The adaLN input is the most sensitive tensor, but not the only one.

**Correction: planning history.** The protocol entry said history 3. Both `src/eval_q.py` and the official evaluation use `history_len=1`, because the config does not set it. Rule: "history 3 ≥ 94%: history explains the PushT reproduction gap; near 88%: it does not." Result 89.0 vs 89.0 (`pusht_fp_hist3_*`), so it does not.

**Block count, not the encoder.** TwoRoom encoder blocks 0–5 only at W4A4: 83.3 (`encblk_0to5_n10_*`), equal to FP and to predictor only (84.0), against 74.7 for the whole encoder (p=0.011). The rule placed this in "similar to predictor only": the encoder/predictor asymmetry of 23 November is largely the number of quantized blocks (12 vs 6). Blocks 6–11 gave 78.7, between the written bounds, so no verdict.

**TwoRoom paths at CEM 30.** Rule: "observation W4A4 vs FP: lower 95% CI bound above −5 points means harmless; point estimate ≤ −10 with p < 0.05 means harmful; otherwise deferred." Observation only 84.7 vs 86.0 (CI −6.3 to +3.7), so deferred; goal only 72.0 (−14.0). The CEM 10 pattern holds at CEM 30.

## 2026-11-29: sufficiency, CEM, dataset calibration and prescriptions

**Negatives restored at full precision.** Rule: "collapsed `c4_7` range with adaLN negatives kept in FP ≥ 75%: the negatives carry the loss; ≤ 65%: the positive-side spacing matters too." Result 74.0 (`pusht_pcal_c4_7_fpneg`, 82, 76, 64): between, one point short. Not different from A8 (77.3, p=0.50).

**Mean bias alone.** Rule: "adding only the measured per-channel mean quantization error to the FP model ≤ 40%: mean bias alone is sufficient." Result 17.3 (`pusht_fp_adashift_c4_7`). Passed.

**CEM iterations.** Rule: "TwoRoom at CEM 30 with the range clipped to 7.12: negatives zeroed within 5 points of unchanged means TwoRoom insensitivity is not a CEM 10 effect." Result 86.0 vs 87.3 (`pred_fixclip_n30`, `pred_fixclip_negzero_n30`, p=0.77). Passed. PushT at CEM 10: 74.7 vs 16.7 (`pusht_pred_fix_n10`, `pusht_pred_negzero_n10`). Passed: PushT collapses at either CEM setting.

**Dataset calibration.** Rule: "calibrating on real action windows from the training episodes gives an upper bound ≤ 7.5 and ≥ 75%: the collapse is tied to calibrating on planner candidates." Result: upper bound 9.23, 25.3 (`pusht_pred_dscal`). Failed: real actions also push the range past 8.08.

**Prescriptions on the four collapsed draws (seed 42).** Clip at 7.5: 78.0 (`pusht_pcalclip75_*`; rule "all four ≥ 75%" missed by one draw at 74). Control path in FP: 84.5 (`pusht_pcalcpfp_*`; rule "within 5 points of clip and A8" passed), at +1.98 MB of weights. Bias correction at seeds 43 and 44: collapsed cells 22.5 → 54.5, safe cells 73.25 → 75.0, rule passed.

**Encoder calibration across training seeds.** Rule: "within ±6 points of training seed 0 and above RTN". TwoRoom 84.7, 82.0, 86.0; PushT 80.0, 81.3, 80.0. Passed.

**Narrowed after review.** The representative prescription changed from clipping at 7.12 to A8: 7.12 is the safe default file's own bound, so clipping amounts to copying the safe value in. Bias correction, clipping and post-activation negative handling are likely known PTQ techniques, so the claim was narrowed to locating the tensor and the condition by intervention, then blocking it with known fixes. "Positive-side spacing" moved from the excluded list to the not-excluded list (fpneg 74.0 < 75). The modulation-size explanation for "only PushT collapses" (PushT 0.82 vs TwoRoom 0.31) was withdrawn to an open question: the TwoRoom ranking degrades just as much, yet planning holds.

## 2026-11-29: independent re-implementation

An independent re-implementation written without reading the original code (`reimplementation/`, layer replacement instead of hooks; 18 unit tests). Rule: "each success rate within ±6 points of the original, and a collapse-vs-safe gap above 40 points inside the re-implementation." Results (original → re-implementation): `fp_n10` 86.0 → 88.0; `rb_enc_w4a4` seeds 42/43/44 68, 78, 78 → 74, 74, 72; `pusht_fp` 88.0 → 92.0; `pusht_pred_w4a4_ro_s42` 90.0 → 92.0; `pusht_pcal4_c7_s42` 30.0 → 28.0; `pusht_pred_negzero_s42` 28.0 → 32.0. All eight within ±6 (largest 6.0, mean absolute 3.75). Inside the re-implementation: safe 92.0 vs collapsed range 28.0, and 92.0 vs negatives zeroed 32.0. Passed.

**Limits.** The re-implementation has no calibration step: it loaded the original's saved range files. It confirms the fake-quant arithmetic, layer replacement, planning evaluation and the negatives-zeroed intervention (coded independently), not the min/max collection. Repeating `fp_n10` gave 50/50 identical episodes, so the remaining differences are small numerical differences between the two implementations, not run-to-run noise.

**Corrections.** Episode agreement was first given as 386/450; that included the repeat run, and for the eight settings it is 339/400 (84.8%). The `c4_7` upper bound was written as "about 8.31"; it is 13.19 (8.31 is `c16_7`).

## 2026-11-29 to 12-02: from a diagnosis to a rule (pre-registered on 29 November, night)

**Calibration lottery.** Rule: with p the share of 1-episode draws whose upper bound exceeds 8.075, predicted collapse rate 1 − (1 − p)^n; Clopper–Pearson intervals of the observed rates must contain the predictions, rising with n. p̂ = 0.0350 from 400 draws. Result (`pusht_sw_*`): above 8.075, n=1 14/14, n=16 7/7, n=64 16/16 collapsed (20–42%); ≤ 7.5, 17/17 succeeded (80–92%); 7.93–8.04 gave 54, 42, 50, 48. Share of new draws with an upper bound above 8.075: n=4 0/8 (predicted 13.3%), n=16 7/8 (43.4%), n=64 16/16 (89.8%). The verdict (passed) pooled these with earlier draws; a check on 3 December found that some summaries had double-counted the draws, so the pooled rates are not repeated here. The n=16 draws (7/8) sit above prediction, so 1-episode draws may understate the per-episode risk.

**Δ law** (`pusht_dlaw_b{4,5,6,8}_d*`, safe range, only the adaLN input forced to bit width b and spacing Δ, seed three). Δ 0.35: 82.0 / 84.7 / 82.0 (b4 / b5 / b6); 0.45: 84.7 / 81.3 / 83.3; 0.49: 75.3 / 80.7 / 79.3 (b8 81.3); 0.52: 71.3 / 72.7 / 72.7; 0.55: 36.0 / 44.0 / 34.7; 0.58: 23.3 / 30.0 / 24.7; 0.62: 23.3 / 25.3 / 27.3 (b8 26.0); 0.70: 28.7 / 26.0 / 27.3; 0.85: 27.3 / 22.7 / 24.7 (b8 28.0); 1.00: 18.7 / 26.0 / 26.0. Negatives in FP: Δ 0.62 78.0 / 78.0, Δ 0.85 72.7 / 74.7. All four pre-written parts passed: no bit-width differences at Δ ≥ 0.45 after Holm correction (smallest adjusted p 0.54); all b below 50% at Δ ≥ 0.58 and at least 75.3% at Δ ≤ 0.49; 8 bits collapses too at large Δ, so A8 works only because the natural range (13.2 at most) stays below the 8-bit threshold (about 142); negatives in FP stay above 65 and 60. A prediction added before the results (≥ 70% at 0.52, intermediate at 0.55) also held.

**Range rules** (`pusht_sw_n64_*`, 16 draws that all collapse under min/max). p99.99, p99.9, MSE and per-channel ranges: 0/16 collapsed. Symmetric: 16/16 collapsed, and 8/8 on n=4 draws that were safe under min/max. Passed. **Correction:** the success ranges were first written as p99.9 84–92, per-channel 72–88, symmetric 18–30; they are 84–94, 72–92 and 18–36 (means 88.4, 83.0, 26.1 unchanged).

**Prescription generality** (12 collapsed 64-episode draws). A8 74–88 (mean 82.7); A8 − control path FP −1.58 points (95% bootstrap −3.78 to +0.56); bias correction 58–78 (mean 68.8). Passed.

**Bias direction.** Adding fixed vectors to the FP adaLN input: the measured error v 22.0, ×0.5 44.7, ×0.25 78.7, negative part alone 30.0, positive part alone 81.3, uniform 71.3, six random directions of the same norm 68–90. The rule required every random direction ≥ 70%; two fell just short (69.3, 68), so it did not pass.

**Why only PushT.** Independent cost noise in FP (σ 1): PushT 85.3, TwoRoom 88.7. Rule "PushT drops ≥ 25 points" failed. TwoRoom adaLN Δ 0.49 / 1.0 / 1.5 / 2.0: 84.0 / 88.0 / 82.7 / 68.0 (`tworoom_dlaw_b4_*`); rule "≥ 70% up to Δ 1.0" passed. At Δ 2.0 with negatives in FP: 82.7 (p = 3.1e-4 vs 68.0). Same mechanism, with a threshold 3–4 times higher than PushT's.

**Rules amended before their runs (12-02 09:30).** One rule could not have been met even by the reference prescription (A8 at seeds 43 and 44 falls below 70% on some draws), so it was replaced with a paired comparison against A8. A "partial" band was added to the whole-model rule, and one conclusion sentence was narrowed. None of those runs had started.

**Whole model.** `pusht_allrng_*` from one set of calibration statistics: min/max 53.3, p99.99 63.3, p99.9 66.0, MSE 66.0. Partial: +12.7 points, below 70%. On the 16-draw set at seeds 43 and 44: min/max 18.0, p99.9 83.8, MSE 81.0, A8 74.0. Passed. Forcing only the adaLN upper bound in the original whole-model setting: 7.12 → 7.77 → 9.40 gives 48.7 → 41.3 → 15.3 (`pusht_allf_*`).

## 2026-12-01 to 12-03: Diffusion Policy

**Setup.** `lerobot/diffusion_pusht` (lerobot 0.4.4), `generality/src/dp_eval.py`. FiLM conditioning is Mish → Linear in 12 UNet blocks; the conditioning input spans −0.288 to 1.97, zero point 2 at 4 bits. Seed 1000, 50 episodes.

**First runs.** FP 76.0, UNet W4A4 0.0, conditioning upper bound forced to 10 0.0, plus conditioning at A8 0.0. With a zero baseline the pre-written range test carries no information. Layer diagnosis: W4A8 52.0, W8A4 0.0, six widest layers at A8 0.0, final conv at A8 0.0. **Withdrawn:** "the W4A4 collapse is a different mechanism". `final_conv.1` takes Mish output with range −0.3088 to 9.04 (zero point 0, Δ 0.623), the only zero-point-0 layer in the UNet, and every W4A4 run left it at 4 bits.

**Conditioning test (rule 12-02 11:00).** On a W4A8 baseline B0, drop only the conditioning input to 4 bits. Validity: "L1 at the original range within ±15 points of B0". Result: B0 42.0, L1 2.0, upper bound 8.6 0.0, 10 0.0, 10 with negatives in FP 0.0. Deferred: L1 already fails at zero point 2.

**Tolerated spacing (rule 12-03 02:43, seed 2000 rule 05:33).** Seed 1000: 6-bit (Δ 0.036) 32.0, 5-bit (Δ 0.073) 18.0, 4-bit with negatives in FP 2.0. Combined with seed 2000 (100 episodes): B0 51.0, 6-bit 35.0, 5-bit 20.0 against a line of 36.0. Verdict "loss even at Δ 0.036, more than 6 bits needed", which replaced the seed-1000 verdict "tolerates Δ 0.036". The margin is one episode. Diffusion noise is not seeded, so repeated runs are independent samples (an earlier run of B0 gave 52.0).

**Output conv (rule 05:52).** Rule: "only `final_conv.1` at 4 bits ≤ 27.0: the LeWM mechanism appears in this layer; > 27.0: insensitive." Result 38.0, with negatives in FP 44.0 (B0 42.0). Insensitive. Diffusion Policy did not show the LeWM threshold: its loss comes from the conditioning input's 4-bit levels at zero point 2.

**Withdrawn.** A cross-model ratio of tolerated spacing (one-seventh to one-fourteenth of LeWM's) compared different input ranges, rules and success definitions. "Positive-resolution share" is only the name of a rule column; no run restored positives alone.

## 2026-12-16: demonstration videos (not evaluation)

Videos were recorded on new fixed starts (reset seed 42000) with a smaller CEM batch, so they are illustrations, not the evaluation; success rates in captions are from the 3 seeds × 50 episodes above. Recording on and off gave identical actions, states, images and metrics. 40 condition-episode candidates were recorded (PushT 25, TwoRoom 6, Reacher 9) and all are kept. Two shown cases (PushT position 16, Reacher position 33) were chosen after recording; the rest use position 0. Reacher frames come from a partial recovery of the official data (revision e70a080d0d04c6072123c9ebd343acf7fff28dbf), non-image columns plus selected image chunks only.
