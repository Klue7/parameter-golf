# Results Ledger

## Current Decision
- Promoted mainline: Candidate A
- Candidate B: out
- Candidate C: secondary/reference

## Harness Presets
- `debug`
  - `MAX_STEPS=8`
  - `VAL_LOSS_EVERY=0`
  - small validation caps for final validation, roundtrip, and final TTT
- `screening_65536`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=65536`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=65536`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=65536`
- `highfid_262144`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=262144`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=262144`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=262144`
- `restored_1m`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=262144`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=1048576`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=1048576`
- `uncapped_restored`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=262144`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=0`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=0`

## Cloud Run Matrix
| Candidate | Harness | Run ID | Artifact Bytes | Roundtrip Exact BPB | Final TTT BPB | Wall Clock (s) | Status | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| A | `screening_65536` | `cloud_control_toprecord_screen1024` | 13,595,419 | 1.37737236 | 1.3741 | 510 | completed | Shared 1024-step screening harness |
| B | `screening_65536` | `cloud_raw_loss_selective_screen1024` | 14,057,276 | 1.37761381 | 1.3808 | 455 | completed | Raw-loss selective lost on restored metrics |
| C | `screening_65536` | `cloud_benefit_gate_screen1024` | 13,936,986 | 1.37166648 | 1.3743 | 476 | completed | Screening winner |
| C | `highfid_262144` | `cloud_benefit_gate_highfid1024` | 13,567,324 | 1.33731142 | 1.3385 | 535 | completed | Promoted higher-fidelity rerun |
| A | `highfid_262144` | `cloud_control_toprecord_highfid1024` | 13,861,161 | 1.33528246 | 1.3346 | 494 | completed | A retook lead under higher fidelity |
| A | `restored_1m` | `cloud_control_toprecord_promotedA_eval1m` | 13,657,783 | 1.35607097 | 1.3554 | 524 | completed | Restored metrics drifted upward materially |
| A | `uncapped_restored` | `cloud_control_toprecord_promotedA_uncappedrestored` | 13,317,805 | 1.34526098 | 1.3448 | n/a | completed | SSH footer was lost; run itself completed |
| C | `uncapped_restored` | `cloud_benefit_gate_uncappedrestored` | 13,775,805 | 1.34633013 | n/a | >4162 | aborted | Final TTT stalled and was aborted to save credits |

## Mainline Note
- Candidate A remains the mainline because it won the higher-fidelity comparison against C and remained better on uncapped-restored roundtrip.
- Candidate C stays archived as the current novelty reference lane.
- Candidate B is not worth more cloud budget in its current form.
