"""Render held-out diagnostics for the matched references and finalists."""
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DISPLAY = {"mlp_fixed_0":"MLP, real", "qnn_fixed_0":"QNN, real",
           "mlp_fixed_100":"MLP, +100%", "qnn_fixed_100":"QNN, +100%"}


def render(root, estimates, calibration, importance):
    folder = root / "figures"
    folder.mkdir(parents=True,exist_ok=True)
    for target, title in (("g","Tumor subtype"), ("m","Edema")):
        fig, ax = plt.subplots(figsize=(7,5),layout="constrained")
        for model in ("mlp","qnn"):
            data = [[row[f"LL_{target}"] for row in estimates if row["model"]==f"{model}_fixed_{r}"]
                    for r in (0,25,50,75,100,150,200)]
            ax.plot((0,25,50,75,100,150,200),[np.mean(v) for v in data],marker="o",label=model.upper())
        ax.set(xlabel="Synthetic rows (% of real training rows)",ylabel="Outer log loss",title=title)
        ax.legend()
        fig.savefig(folder/f"augmentation_{target}.png",dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6,5),layout="constrained")
        ax.plot([0,1],[0,1],color="0.7",linestyle="--")
        for model,label in DISPLAY.items():
            bins=defaultdict(list)
            for row in calibration:
                if row["model"]==model and row["target"]==target:
                    bins[row["bin"]].append(row)
            if bins:
                means=[(np.average([r["probability"] for r in b],weights=[r["n"] for r in b]),
                        np.average([r["observed"] for r in b],weights=[r["n"] for r in b]))
                       for _,b in sorted(bins.items())]
                x,y=zip(*means)
                ax.plot(x,y,marker="o",label=label)
        ax.set(xlabel="Mean predicted probability",ylabel="Observed frequency",
               xlim=(0,1),ylim=(0,1),title=title)
        ax.legend()
        fig.savefig(folder/f"calibration_{target}.png",dpi=160)
        plt.close(fig)
        groups=defaultdict(list)
        for row in importance:
            if row["model"] in DISPLAY and row["target"]==target:
                groups[row["model"],row["variable"]].append(row["mean_delta_LL"])
        if not groups:
            continue
        features=sorted({x for _,x in groups})
        fig,ax=plt.subplots(figsize=(11,7),layout="constrained")
        for i,(model,label) in enumerate(DISPLAY.items()):
            data=[groups[model,x] for x in features]
            if not all(data):
                continue
            ax.barh(np.arange(len(features))+(i-1.5)*.19,[np.mean(v) for v in data],height=.18,label=label)
        ax.set_yticks(np.arange(len(features)),features)
        ax.set(xlabel="Increase in held-out log loss after shuffling",title=title)
        ax.axvline(0,color="0.6",linewidth=1)
        ax.legend()
        fig.savefig(folder/f"feature_importance_{target}.png",dpi=160)
        plt.close(fig)
