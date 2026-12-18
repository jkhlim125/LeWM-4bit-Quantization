# Tracing a 4-bit failure in the LeWM world model

**Portfolio page:** https://jkhlim125.github.io/project-lewm.html

The same world model, quantized to 4 bits, plans well with one calibration range and fails with another. This traces the failure in LeWorldModel (LeWM) on PushT to small negative values in one input that carries the action, and tests the cause by removing and restoring them, with the verdict rules written before the runs.

**Links:** [Run log](docs/run-log.md) · [Release: videos](../../releases/tag/v1.0)

![Remove the negatives, restore them](docs/figures/intervention.gif)

*One start, two comparisons. Top: setting this input's negatives to zero breaks a working range. Bottom: keeping them at full precision repairs a collapsed one. Over 150 episodes: 80.7% → 23.3%, and 26.0% → 74.0%.*

## Highlights

- **Same bits, different outcomes.** With the predictor at 4 bits (W4A4), ranges from different calibration samples gave 20% to 92% success on PushT. One number, the largest value seen at the adaLN input, predicted which samples collapse in 72 of 74 cases.
- **The cause is the negatives at one input.** Removing only those negatives breaks a working range (80.7% → 23.3%); restoring only them repairs a collapsed range (26.0% → 74.0%).
- **Step size decides, not bit width.** At the same spacing between levels, 4-, 5- and 6-bit were indistinguishable, and even 8-bit collapsed at spacings of 0.62 and 0.85.
- **A zero-cost check.** On 16 calibration samples that all collapsed under min/max, 99.9th-percentile, MSE-optimal and per-channel ranges collapsed on none.

## Credit

- Personal project. I chose the questions, designed the experiments, wrote the predictions and verdict rules before the runs, and did the analysis.
- External: [LeWorldModel](https://arxiv.org/abs/2603.19312) and its released PushT, TwoRoom and Reacher models; [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (MIT) for the environments and planner. [WM-Quant](https://arxiv.org/abs/2611.21882) already quantized LeWM to 4 bits and kept the action path at full precision; negatives rounding to zero after GELU was shown by [Wu et al. 2020](https://arxiv.org/abs/2004.09602). This narrows LeWM's failure to one input and tests it by intervention; it is not a new quantization method.
- Code under the MIT License.

## Result

| PushT, predictor W4A4 | Success |
|---|---|
| Unquantized model | 88.0% |
| Working range | 80.7% |
| … with this input's negatives set to 0 | 23.3% |
| Collapsed range | 26.0% |
| … with the negatives kept at full precision | 74.0% |
| … with this input at 8 bits | 77.3% |
| … with bias correction | 64.7% |

*Mean over evaluation seeds 42, 43 and 44, 50 episodes each. Recompute every number here from the committed records with `python3 scripts/page_numbers.py`.*

![Success against step size at the adaLN input](docs/figures/delta.svg)

*Step size forced at the adaLN input only, rest of the predictor at W4A4; 150 episodes per point. Success starts to fall at 0.52–0.55, slightly before 0.557, where every negative becomes zero.*

Where it does not hold:

- **TwoRoom:** the same removal did no harm (86.0% with the negatives, 87.3% without).
- **Other models:** a Diffusion Policy model lost most of its success with its conditioning input alone at 4 bits, at a spacing below 0.52. The threshold belongs to this PushT model.
- **Whole model:** with every part at 4 bits, PushT reached at most 66.0% (99.9th percentile or MSE ranges; min/max 53.3%) against 88.0% unquantized.
- **Reacher (separate result):** quantizing the image encoder drops success from 76.0% to 44.0%; learning its rounding and ranges to match the original encoder brings it back to 76.0%.

## Method

![The action path into the predictor](docs/figures/conditioning.svg)

*The action reaches every predictor block through SiLU and adaLN. Only the rounding at the marked input was changed in the interventions.*

- **Model:** LeWM (18M parameters, JEPA). An encoder turns a camera frame into an embedding; a predictor takes the embedding and a candidate action and predicts the next one. A CEM planner keeps the actions whose predicted future lies closest to the goal image. The released weights were not retrained.
- **Quantization:** fake quantization in floating point. Weights symmetric per channel; activations asymmetric, static per tensor, with ranges from planner episodes (min/max unless stated). Zero is kept exact, so the spacing is (upper − lower) / 15 at 4 bits.
- **The input:** SiLU(action embedding) before adaLN. Its minimum is about −0.2785. With an upper bound of 7.12 the spacing is 0.49 and some negative levels remain; above 8.08 the spacing passes 0.557 and every negative rounds to zero.
- **Interventions:** set only this input's negatives to zero in a working range, or keep only them at full precision in a collapsed range. Everything else rounds as before.
- **Evaluation:** success rate over 50 episodes per seed, seeds 42, 43 and 44; comparisons pair the same episodes across conditions (sign test on the episodes that differ), Holm-corrected when several are tested at once.
- **Pre-registration:** every prediction and its pass rule is dated in the [run log](docs/run-log.md) before the runs it judges; each run's start time and arguments are in [`results/run_commands.log`](results/run_commands.log).
- **Check:** an independent re-implementation of the quantizer and evaluation ([`reimplementation/`](reimplementation)) reproduced eight key settings within 6 points. It loads the original's range files, so calibration itself was not re-implemented.

## Run

M1 MacBook, Python 3.11, PyTorch on MPS. One run at a time, with a memory guard.

```bash
# environments, models and the TwoRoom data (PushT data: scripts/dl_pusht.sh, 46 GB)
zsh scripts/setup.sh

# recompute the result tables from the committed records (no model, seconds)
python3 scripts/page_numbers.py

# one condition, e.g. restoring the negatives in the collapsed range (about 9 min on an M1)
zsh scripts/run.sh pusht_pcal_c4_7_fpneg_s42 seed=42 +quant.wbits=4 +quant.abits=4 \
  +quant.parts=[predictor] +quant.ranges_in=results/ranges/pcal/pusht_pred_c4_7.pt \
  +quant.neg_fp_names=[adaLN_modulation]
```

Every other run's arguments are in [`results/run_commands.log`](results/run_commands.log), under the same name as in `results/results.jsonl`.

## Layout

```
src/               quantizer, evaluation, calibration, measurements, video rendering
src/config/        planner and environment settings (Hydra)
scripts/           setup, run queue, memory guard, data download, result tables
results/           every evaluation (results.jsonl), measurements, run arguments, range files
generality/        Diffusion Policy check of the same mechanism
reimplementation/  independent quantizer and evaluation, with its results
docs/              run log, figures
```

## Limits

- Fake quantization only: no 4-bit kernels, so no speed or memory measurement.
- One released model per task, not retrained; the 0.52 threshold belongs to the PushT model.
- Protecting the adaLN input does not close the whole-model gap; the rest of the loss is unexplained.
- The per-sample activation statistics behind the calibration-sample study (115 MB) are not included, only the range files made from them; `src/eval_q.py` regenerates them with `+calib_sweep` (arguments in `results/run_commands.log`).
- Videos are new recordings on fixed starts, not replays of the scored episodes. The PushT precision and Reacher starts were picked after recording to show a difference.
