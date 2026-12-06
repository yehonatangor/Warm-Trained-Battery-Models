# Warm-Trained Battery Models

**Can Warm-Trained Battery Models Extrapolate to Canadian Winters? Physics-Based versus Neural Models on Six Cells**

Code and results for the CBE 4427 (AI in Chemical Engineering) project at Western University by Yehonatan Gor.

Battery management systems predict cell voltage from current, temperature, and state of charge, and are usually fitted on warm laboratory data (25–40 °C). This repository tests how four model families extrapolate from warm training temperatures to 0, −10, and −20 °C on six commercial lithium-ion cells and one simulated Doyle–Fuller–Newman (DFN) cell, and maps those errors onto ten winters of Canadian hourly air temperatures.

## Models

All models predict overpotential relative to a shared 25 °C pseudo-OCV curve and are scored on 20 min free-run windows and full drive cycles without measurement correction:

- **ARX**: 10-parameter linear autoregressive baseline with temperature-dependent current gains.
- **ECM**: 2-RC Thévenin circuit coupled to a lumped heat balance, with single-energy (`ECM-2T`, `ECM-3T`, `ECM (warm)`) and two-process (`ECM-2P`) Arrhenius resistance laws.
- **SINDy**: 23-term Arrhenius sparse regression (`SINDy-Full`, `SINDy-noBV` without Butler–Volmer terms) and piece-bootstrap `Ensemble-SINDy`.
- **LSTM**: Physics-informed recurrent network (5 seeds) with warm-up channels and an Arrhenius-scaled C-rate input.

## Summary of Results

Results are reported across 689 usable experimental files (5,315.2 h, screened from 1,347 raw logs), 18 simulated DFN runs (102.1 h), and 87,005 winter weather hours (Dec–Mar, 2015/16–2024/25).

| Cell | Model | −20 °C window RMSE (mV) | Notes |
| --- | --- | ---: | --- |
| B1 Samsung 30T | ECM-2T / ECM-3T / LSTM | 467.5 / 46.7 / 78.7 | Warm-only fit overestimates *E*<sub>1</sub> (114.1 kJ/mol) |
| B3 LG HG2 | ECM-2T / ECM-3T / ECM-2P / LSTM | 152.4 / 69.8 / 66.9 / 139.2 | Adding 10 °C halves ECM error |
| B5 Tesla 2170 | ECM-2T / ECM-3T / SINDy-noBV / LSTM | 59.1 / 54.1 / 63.9 / 165.6 | Warm ECM extrapolates well; LSTM error is about 3x higher |
| B6 Panasonic 18650PF | ECM (warm) / LSTM (median) | 182.4 / 284.5 | Held-out test (5/5 files); warming runs 58.8 vs. 112.4 mV |

- **Pre-registered hypotheses**: **H1** (SINDy-Full vs. ECM-2T), **H2** (Butler–Volmer terms), **H3** (ECM-2T vs. LSTM), and **H4** (ECM-2P vs. ECM-3T) are all unsupported under the multi-cell rule. Claim **P3** on the locked B6 cell (ECM fitted at 25 and 10 °C vs. LSTM) is supported (5/5 files).
- **Main mechanism**: Over a 15 K warm span (25–40 °C), Arrhenius activation energies are weakly identified. Adding one set of 10 °C tests (`ECM-3T`) stabilizes the slope and beats the LSTM on all three cold-tested cells (a comparison made after the pre-registered tests).
- **SINDy diagnostics**: At 25 °C, Butler–Volmer terms correlate with the ohmic term (r = 0.922–1.000), letting pruning swap them on B5 and S1 and hurting subzero extrapolation.
- **Canadian winter exposure**: Under a +0 K cold soak, `ECM-3T` exceeds 50 mV in at most 1.8 % of winter hours in London ON and Toronto (2.2 % worst case if hours below −20 °C are counted as failures). Edmonton has 13.25 % of winter hours below −20 °C (2.40 % with a +10 K pack offset), which remain outside the tested range.
- **Post-test diagnostics**: Standard 90 % split conformal intervals calibrated at 10 °C cover 21–65 % of −20 °C measurements; SHAP temperature attributions vary across cells (19.6–62.2 % at −20 °C).

## Repository Layout

```text
src/warmtrained/
  config.py          Paths, cell metadata, and temperature splits
  data/              Raw parsers, cleaning, resampling, SOC calculation
  models/            ARX, ECM, SINDy, LSTM, and shared pseudo-OCV
  evaluation/        Window/free-run scoring and moving-block bootstrap
  plotting.py        Shared figure styling
scripts/             Pipeline entry points (clean, fit, test, plot, diagnostics)
results/             Committed CSV summaries, SINDy equations, and timings
reproduce.ipynb      Notebook walkthrough of the committed results and tables
```

Raw data, cleaned parquet files, and model checkpoints are gitignored. The small summary tables under `results/` are the v1.0 tables from the final run. They are tracked so `reproduce.ipynb` can show the main tables without refitting. Figures are not tracked; the pipeline writes them to `results/figures/`.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras
```

Optional extras in `pyproject.toml` are `lstm` (PyTorch; configured for CUDA 12.6 wheels on Windows), `sim` (PyBaMM), and `explore` (SHAP). For core non-neural models only, run `uv sync`.

## Data

Download each public dataset into `data/raw/` using the folder layout defined in `src/warmtrained/config.py`:

| ID | Cell / Dataset | Target folder under `data/raw/` | Source |
| --- | --- | --- | --- |
| B1 | Samsung INR21700-30T (3.0 Ah) | `samsung30T/` | Kollmeyer & Skells, Mendeley Data ([10.17632/9xyvy2njj3.2](https://doi.org/10.17632/9xyvy2njj3.2)) |
| B2 | LG INR21700-M50 (5.0 Ah) | `brosaplanella_LGM50/` | Brosa Planella, Zenodo ([10.5281/zenodo.4864437](https://doi.org/10.5281/zenodo.4864437)) |
| B3 | LG 18650HG2 (3.0 Ah) | `lghg2/` | Kollmeyer et al., Mendeley Data ([10.17632/b5mj79w5w9.2](https://doi.org/10.17632/b5mj79w5w9.2)) |
| B4 | LG INR21700-M50LT (4.93 Ah) | `tuberlin_m50lt/` | Yao, TU Berlin DepositOnce ([10.14279/depositonce-21133](https://doi.org/10.14279/depositonce-21133)) |
| B5 | Tesla Model 3 2170 (4.5 Ah) | `tesla2170/` | Kollmeyer et al., Borealis ([10.5683/SP3/ZVTR4B](https://doi.org/10.5683/SP3/ZVTR4B)) |
| B6 | Panasonic 18650PF (2.9 Ah) | `panasonic18650pf/` | Kollmeyer, Mendeley Data ([10.17632/wykht8y7tg.1](https://doi.org/10.17632/wykht8y7tg.1)) |
| B7 | Turnigy Graphene 5000 mAh 65C | `turnigy/` | Kollmeyer & Skells, Mendeley Data ([10.17632/4fx8cjprxm.1](https://doi.org/10.17632/4fx8cjprxm.1)) |
| B8 | A123 26650 m1b (2.5 Ah, LFP) | `plett_a123_26650/` | de Souza, Mendeley Data ([10.17632/p8kf893yv3.1](https://doi.org/10.17632/p8kf893yv3.1)) |
| B9 | A123 18650 (1.1 Ah, LFP) | `calce_a123/` | CALCE, University of Maryland ([battery data](https://calce.umd.edu/battery-data)) |
| S1 | Simulated LG M50 (DFN) | Generated by `scripts/simulate_known_truth.py` | PyBaMM + O'Regan et al. (2022) |
| | Hourly winter weather (2015–2025) | Downloaded by `scripts/download_weather.py` | [Environment and Climate Change Canada](https://climate.weather.gc.ca/historical_data/search_historic_data_e.html) |

B7–B9 are cleaned and fitted by the pipeline but are not part of the reported results. B5 and B9 need an extra unpacking step, and `reproduce.ipynb` lists one file per dataset that must exist for the readers to find the rest. If you use any of these datasets, please cite them the way their pages request.

## Reproducing the Results

To check the results without the battery data, open `reproduce.ipynb` for the committed tables, and redraw the five main result figures from them in seconds:

```bash
uv run python scripts/plot_results.py
```

Adding `download_weather.py` and `winter_exposure.py` redraws the winter figures. The data-overview, example-trace and exploratory figures need the full pipeline.

To run the full pipeline from raw data:

```bash
uv run python scripts/run_all.py                # core pipeline (steps 1–9)
uv run python scripts/run_all.py --exploratory  # core + SHAP and conformal checks (step 10)
uv run python scripts/run_all.py --list         # print all steps
uv run python scripts/run_all.py --from 7       # resume from a specific step
```

Step timings are logged to `results/timings.csv`. Most models finish in seconds to minutes per cell; `Ensemble-SINDy` accounts for most of the total runtime (28.48 CPU h across 360 refits).

## License

MIT License (see [`LICENSE`](LICENSE)). Individual battery datasets and ECCC weather records keep their original licenses.
