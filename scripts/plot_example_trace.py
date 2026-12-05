"""
Example trace: measured voltage vs ECM-2T, ECM-3T and the median LSTM seed on one -20 degC
B1 drive cycle (875_UDDS), full free run over its longest continuous piece

No refitting and no score changes: saved models run once on an already scored test file, for the figure only
LSTM seed is the one with the median mean window RMSE on this file, as in the hypothesis tests
Voltage axis is clipped to 2.0-4.4 V so a diverging prediction leaves the plot instead of hiding the others
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warmtrained.plotting import COL2, MODEL_STYLE  # sets the backend, import before pyplot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from warmtrained.plotting import COL2, MODEL_STYLE, fig_legend

from warmtrained import config as cfg
from warmtrained.data import dataset
from warmtrained.models.ecm import ECMModel
from warmtrained.models.lstm import LSTMModel
from warmtrained.models.ocv import OCVCurve

CELL, T_TEST, FILE = "Samsung30T", -20, "875_UDDS.csv"
R = cfg.RESULTS
OUT = R / "figures"
V_LIM = (2.0, 4.4)  # [V]


def median_seed():
    rmse = [pd.read_parquet(R / "test" / CELL / f"lstm_s{s}_windows.parquet")
            .query("file == @FILE").rmse_V_mV.mean() for s in range(5)]
    return sorted(range(5), key=rmse.__getitem__)[2]


def load_models():
    ocv = OCVCurve.load(R / "arx" / CELL / "ocv.json")
    grid = pd.read_csv(R / "lstm" / CELL / "grid.csv")
    best = grid.loc[grid.stop_loss.idxmin()]
    models = {f"ECM-{k}": ECMModel.load(R / "ecm" / CELL / f"single_{k}" / "ecm_params.json", ocv)
              for k in ("2T", "3T")}
    lstm = R / "lstm" / CELL / f"h{int(best.hidden)}_l{int(best.layers)}_s{median_seed()}.json"
    models["LSTM"] = LSTMModel.load(lstm, ocv)
    return models


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models()

    d = dataset.load(CELL, ["test"], allow_test=True, temps=[T_TEST])
    d = d[d.file == FILE]
    g = d[d.piece == d.piece.value_counts().idxmax()].reset_index(drop=True)  # longest piece
    m = g.measured.values
    t = ((g.t - g.t.iloc[0]) / 60).values  # [min]
    Vm = g.V.values[m]

    fig, (ax_v, ax_t) = plt.subplots(2, 1, figsize=(COL2, 3.4), sharex=True,
                                     layout="constrained", height_ratios=[2, 1])
    ax_v.plot(t[m], Vm, color="black", lw=0.8, label="Measured")
    ax_t.plot(t[m], g["T"].values[m], color="black", lw=0.8)

    for name, model in models.items():
        V, T = model.free_run(g)
        rmse = 1e3 * np.sqrt(np.mean((V[m] - Vm) ** 2))
        look = {k: MODEL_STYLE[name][k] for k in ("color", "ls")}
        ax_v.plot(t, V, label=f"{name} (free-run RMSE {rmse:.0f} mV)", **look)
        ax_t.plot(t, T, **look)
        print(f"{name}: free-run RMSE {rmse:.1f} mV")

    ax_v.set(ylim=V_LIM, ylabel="Voltage (V)")
    ax_t.set(ylabel="Temperature (°C)", xlabel="Time (min)")
    fig_legend(fig, [ax_v], ncol=4)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"results_example_trace.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()