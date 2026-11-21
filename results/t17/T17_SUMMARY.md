# T17 ML models v1 (12 Nov 2026)

**Data:** the same 7 real sessions as T14 (19 Oct – 4 Nov), cut into 5,732 windows of 10 s each.
**Script:** `battery/t17_ml_models.py` (needs `battery/requirements-analysis.txt`). Full tables are in `T17_RESULTS.md`, figures are `fig1`–`fig3`.
**Validation:** leave-one-session-out. The model is tested on a whole day it never saw during training.

## What the models predict

The battery power in each 10-s window, from:
- what the robot is doing (share of lying, standing, turning and walking)
- speed and distance
- turning rate
- what runs on PC2
- SoC, voltage and temperature

Battery power itself is never an input. From this one prediction:
- **E_return** = add up the predicted energy along the way back
- **T_remaining** = usable energy ÷ predicted power

## Results

| Test | Best | Simple baseline | Outline target (O3) |
|---|---|---|---|
| E_return, 10 real walks (40–290 s) | **Random Forest: 0.72 Wh MAE = 0.08 % SoC** (median error 6 %) | T14 table 1.27 Wh; **0.10 Wh/m rule 3.01 Wh** (underestimates by 72 %) | ≤ 2 % SoC ✅ (but the walks were short, see limits) |
| T_remaining, 151 stretches of 20 min | **T14 table: 5.2 % mean error, 92 % within 10 %** | Persistence (last 10 min continues) 9.5 % | ≤ 10 % ✅ |
| Power while moving | Random Forest 20 W MAE | T14 table 35.5 W | |
| Inference speed | all < 0.11 s per prediction | | ≥ 1 Hz ✅ |

## What it means

1. **For walking, ML beats the simple table.** The Random Forest understands that power depends on distance and speed, not just "walking or not". Its walking-energy error is about half the T14 table's.
2. **For long stretches (mostly lying and standing), the simple table is best.** The ML models also use SoC, voltage and temperature. These differ from day to day, so the models learn day-specific patterns that don't carry over to a new day (overfitting).
3. **The existing 0.10 Wh/m rule is unsafe.** It underestimates the return energy by 72 % on typical slow or short walks, because it ignores the ~130 W fixed cost (see T14). A robot using it could leave too late.
4. **Distance is the most important input** (55 % of the Random Forest importance), then share of walking, then the LiDAR stack.

**Idea for v2:** a hybrid model: the T14 table for lying and standing, plus the Random Forest for moving. Also try the RF without the day-specific inputs (SoC, voltage, temperature).

## Version 2 (same day): removing the day clues

Two new models, same test:
- **M4 Random Forest without SoC, voltage or temperature** (these only acted as "which day" clues)
- **M5 Hybrid:** the T14 table when still, M4 Random Forest (trained on moving windows only) when moving

| Test | v1 best | **M4 RF no day clues** | **M5 Hybrid** |
|---|---|---|---|
| Window power, R² (all) | 0.809 (RF) | **0.847** | 0.835 |
| E_return MAE | 0.72 Wh (RF) | 0.72 Wh | **0.69 Wh** (median error 5 %) |
| T_remaining mean error | 5.2 % (table) | 5.3 % | 5.3 % |
| T_remaining within 10 % | 92 % (table) | 88 % | **93 %** (90th percentile 9.4 %) |

**Result:**
- Removing the day clues fixed the overfitting. The Random Forest's T_remaining error dropped from 6.3 % to 5.3 %, and it now has the best window-level fit.
- **The hybrid (M5) is the best all-round model.** It's best or joint-best on both O3 quantities, so it's the v1 choice for T25. It's saved as `model_v2_hybrid.joblib`.

**Be careful:** the differences between M4, M5 and the table are small, and the test has only 10 walks and 7 days. These results show the models "can work", not that one is definitely better. Confirm with the longer return walks from the gym session.

## Limits (say these in the report)

- Only **10 walks**, the longest **290 s and 16.6 Wh** (~1.8 % SoC). The ≤ 2 % SoC target is easy at this size. Real return paths of 50–100 m are needed (14 Nov gym session, T18).
- No data below 26 % SoC, so the low-battery behaviour is unknown.
- No uncertainty bound yet. The 95 % interval is planned for T21 (Gaussian process).
- No LSTM: far too little data for a neural network. This is in line with the outline ("if enough data are available").
- RF inference time was measured on the laptop. Re-check it on PC2 before T25.

## Saved models

`model_v2_hybrid.joblib` (the chosen model: T14 table + Random Forest for moving windows, with feature list and window length). The v1 models (`model_v1_rf.joblib`, 25 MB, and `model_v1_gbt.joblib`) are not in git: run the script to rebuild them.
