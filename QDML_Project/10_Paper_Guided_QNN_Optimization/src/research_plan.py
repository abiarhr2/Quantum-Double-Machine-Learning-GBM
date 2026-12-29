"""Staged nested study of architecture, augmentation and interpretation."""
import argparse
import ast
from collections import defaultdict
from dataclasses import replace
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

from .augmentation import hashes
from .benchmark import ADAM_RATES
from .common import HOME, digest, read, source_hashes, table, write
from .experiment_planner import manifest_path, safe_run
from .qnn_architectures import Candidate
from .reuse import SOURCE09, exp09

RATIOS = (0, 25, 50, 75, 100, 150, 200)
RATES = (.0001, .001, .003, .005, .01, .02, .05, .1)
ALPHAS = (.1, 1., 10.)
SEEDS = (1, 42, 123)
TOPOLOGIES = ("strong_default", "linear_cnot", "ring", "pairwise", "full", "none")


def candidates():
    classical = [dict(width=w, activation=a, alpha=l2)
                 for w in (8, 16, 32) for a in ("relu", "tanh") for l2 in ALPHAS]
    base = Candidate(layers=4, encoding="IQP")
    circuits = [replace(base, encoding=e) for e in ("RY", "RX", "IQP_LINEAR_ZZ")]
    circuits += [replace(base, topology=t) for t in TOPOLOGIES]
    circuits += [replace(base, rotation=r) for r in ("ry", "ry_rz")]
    circuits += [replace(base, encoding=e, topology=t, rotation=r)
                 for e in ("IQP", "IQP_NO_ZZ") for t in ("strong_default", "linear_cnot")
                 for r in ("rot", "ry")]
    circuits += [replace(base, topology=t, rotation="ry") for t in ("ring", "pairwise")]
    quantum = {digest(c.as_dict()): c.as_dict() for c in circuits}
    return {"mlp": classical, "qnn": list(quantum.values())}


def approved_result(run, phase):
    path = HOME / "results" / run / phase / "summary.json"
    report = read(path)
    plan = read(manifest_path(run, phase))
    if (report["plan"] != digest(plan) or
            read(path.with_name("approval.json")) != {"summary": digest(report)}):
        raise ValueError(f"Review and approve the {phase} results first")
    return report, plan


def build(workbook, run, phase, full_rates=False):
    run = safe_run(run)
    workbook = workbook.resolve()
    options = dict(read(SOURCE09 / "configs/experiment09.json"), importance_repeats=5)
    modules = exp09()
    data = modules["data"].load(workbook)
    if not np.isfinite(data.X).all():
        raise ValueError("Expected complete real data")
    data_hash = data.identity()
    context = dict(workbook=str(workbook), source=str(SOURCE09))
    code = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (HOME / "src").glob("*.py")}
    versions = {n: version(n) for n in ("numpy", "scikit-learn", "scipy", "pennylane", "pennylane-lightning")}
    inputs = dict(data_hash=data_hash, training_options=options, generator=hashes(), code=code,
                  source_code=source_hashes(SOURCE09), versions=versions)
    rates = ADAM_RATES if full_rates else RATES
    prior = {}
    if phase != "screen":
        screen, screen_plan = approved_result(run, "screen")
        if any(screen_plan[k] != v for k, v in inputs.items()) or screen_plan["workbook"] != str(workbook):
            raise ValueError("Screening used a different dataset, code or environment")
        rates = screen_plan["research"]["rates"]
        prior["screen"] = digest(screen)
    if phase == "evaluate":
        ratios, ratio_plan = approved_result(run, "combine")
        if any(ratio_plan[k] != v for k, v in inputs.items()) or ratio_plan["research"]["prior"] != prior:
            raise ValueError("Ratio search did not use the approved screening results")
        prior["combine"] = digest(ratios)

    plan = dict(run=run, phase=phase, **context, **inputs, analysis_path=None, analysis=digest(context),
                seeds=list(SEEDS), research=dict(rates=list(rates), prior=prior), units=[])

    def add(outer, inner, parts, family, model, candidate, ratio, epochs, importance=False):
        split = modules["splits"].split_id(data, parts)
        for seed in SEEDS:
            for target in ("g", "m"):
                key = dict(outer=outer, inner=inner, family=family, model=model,
                           candidate=candidate, ratio=ratio, epochs=epochs[target], parts=split,
                           seed=seed, target=target, diagnostics=phase=="evaluate", importance=importance)
                plan["units"].append(dict(key=key, uid=digest(key),
                                          parts=[p.tolist() if p is not None else None for p in parts]))

    search_epochs = dict.fromkeys(("g", "m"), options["max_epochs"])
    if phase != "evaluate":
        grid = candidates()
        for outer, inner, parts in modules["splits"].nested(data, options):
            for family in grid:
                if phase == "screen":
                    base_models = grid[family]
                else:
                    winner = screen["winners"][str(outer)][family]["candidate"]
                    base_models = [dict(winner, alpha=a) for a in ALPHAS] if family=="mlp" else [winner]
                for base in base_models:
                    for rate in rates:
                        for ratio in ((0,) if phase=="screen" else RATIOS):
                            add(outer,inner,parts,family,family,dict(base,lr=rate),ratio,search_epochs)
    else:
        outer_folds = modules["splits"].crossfit(data, options["outer_folds"], options["split_seed"])
        for outer, (train, test) in enumerate(outer_folds):
            for family in ("mlp", "qnn"):
                fixed = screen["winners"][str(outer)][family]
                pool = screen["ranking"][str(outer)][family]
                architectures = {}
                for entry in pool:
                    c = entry["candidate"]
                    if family == "mlp":
                        key = f"mlp_w{c['width']}_{c['activation']}"
                    else:
                        key = f"qnn_{c['encoding'].lower()}_{c['topology']}_{c.get('rotation','rot')}"
                    architectures.setdefault(key, entry)
                for label, choice in sorted(architectures.items()):
                    add(outer,None,(train,None,test),family,f"architecture_{label}",
                        choice["candidate"],0,choice["epochs"])
                if family == "mlp":
                    references = {"mlp_reference": next(r for r in pool if
                                  r["candidate"]["width"] == 32 and r["candidate"]["activation"] == "relu"
                                  and r["candidate"]["alpha"] == 10.)}
                else:
                    references = {f"qnn_reference_{enc.lower()}": next(r for r in pool
                                  if r["candidate"]["encoding"] == enc
                                  and r["candidate"]["topology"] == "strong_default"
                                  and r["candidate"].get("rotation","rot") == "rot")
                                  for enc in ("RY","IQP")}
                for label, choice in {f"{family}_fixed":fixed, **references}.items():
                    for ratio in RATIOS:
                        add(outer,None,(train,None,test),family,f"{label}_{ratio}",
                            choice["candidate"],ratio,choice["epochs"],importance=ratio in (0,100))
                for condition in ("real", "aug"):
                    best = ratios["winners"][str(outer)][f"{family}_{condition}"]
                    add(outer,None,(train,None,test),family,f"{family}_retuned_{condition}",
                        best["candidate"],best["ratio"],best["epochs"],importance=True)
    path = manifest_path(run, phase)
    if path.exists() and read(path) != plan:
        raise ValueError("Immutable plan changed. Use a new run name.")
    write(path, plan)
    print(f"{path}: {len(plan['units'])} tasks")
    return plan


def finalize_search(root, plan, values):
    groups = defaultdict(list)
    for row, value in zip(plan["units"], values, strict=True):
        k = row["key"]
        groups[k["outer"],k["family"],k["ratio"],digest(k["candidate"]),
               k["seed"],k["target"]].append((k,value))
    configs = defaultdict(list)
    pooled = []
    for (outer,family,ratio,cid,seed,target), records in groups.items():
        if {k["inner"] for k,_ in records} != set(range(plan["training_options"]["inner_folds"])):
            raise ValueError("Incomplete inner evaluation")
        labels = [v for _,r in records for v in r["labels"]]
        predictions = [v for _,r in records for v in r["pred"]]
        indices = [v for _,r in records for v in r["indices"]]
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate inner held-out patient")
        loss = float(log_loss(labels,predictions,labels=[0,1]))
        epochs = [r["best_epoch"] for _,r in records]
        configs[outer,family,ratio,cid].append((seed,target,loss,epochs,records[0][0]["candidate"]))
        pooled.append(dict(outer=outer,family=family,ratio=ratio,candidate_id=cid,seed=seed,
                           target=target,LL=loss,candidate=records[0][0]["candidate"]))
    rankings = defaultdict(lambda: defaultdict(list))
    expected = {(s,t) for s in plan["seeds"] for t in ("g","m")}
    for (outer,family,ratio,cid), rows in configs.items():
        if {(s,t) for s,t,*_ in rows} != expected:
            raise ValueError("Missing target or seed")
        key = family if plan["phase"]=="screen" else f"{family}_{'aug' if ratio else 'real'}"
        rankings[str(outer)][key].append(dict(candidate=rows[0][-1],ratio=ratio,
            score=float(np.mean([loss for _,_,loss,_,_ in rows])),
            epochs={t:max(1,int(np.median([e for _,n,_,epochs,_ in rows if n==t for e in epochs])))
                    for t in ("g","m")}))
    ranked = {o:{m:sorted(rows,key=lambda r:(r["score"],r["ratio"],digest(r["candidate"])))
                 for m,rows in models.items()} for o,models in rankings.items()}
    summary = dict(status="COMPLETE",plan=digest(plan),ranking=ranked,
                   winners={o:{m:r[0] for m,r in models.items()} for o,models in ranked.items()})
    write(root/"summary.json",summary)
    table(root/"pooled_metrics.csv",pooled)
    timing_tables(root, plan, values)
    return summary


def timing_tables(root, plan, values):
    steps, patients = [], []
    for row,v in zip(plan["units"],values,strict=True):
        k = row["key"]
        base = {f:k[f] for f in ("model","outer","inner","seed","target","ratio")}
        base.update(fit_id=row["uid"],family=k["family"],candidate_id=digest(k["candidate"]),
                    slurm_job=v.get("slurm_job"),
                    n_real_train=v["n_real_train"],n_total_train=v["n_total_train"],
                    parameters=v["resources"]["parameters"])
        steps.extend(dict(base,step=step,seconds=value) for step,value in v["steps_seconds"].items())
        patients.extend(dict(base,patient_id=f"P{sample['index']+1:03d}",
                             preprocessing_s=sample["preprocessing_s"],
                             prediction_s=sample["prediction_s"]) for sample in v.get("patient_timing",[]))
    table(root/"timings"/"fit_steps.csv",steps)
    if patients:
        table(root/"timings"/"patient_inference.csv",patients)
    grouped = defaultdict(list)
    for row in steps:
        grouped[row["model"],row["step"]].append(row["seconds"])
    summary = [dict(model=m,step=s,measurements=len(v),total_s=sum(v),median_s=float(np.median(v)))
               for (m,s),v in sorted(grouped.items())]
    for stage in ("preprocessing_s","prediction_s"):
        by_model = defaultdict(list)
        for row in patients:
            by_model[row["model"]].append(row[stage])
        summary.extend(dict(model=m,step=f"patient_{stage}",measurements=len(v),total_s=sum(v),
                            median_s=float(np.median(v))) for m,v in sorted(by_model.items()))
    table(root/"timings"/"run_summary.csv",summary)


def finalize_evaluation(root, plan, values, data, predictions, estimates):
    calibration, importance, chosen = [], [], []
    samples = {}
    source = exp09()["data"].SOURCE
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    feature_names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                         and any(isinstance(x, ast.Name) and x.id == "SELECTED_RADIO" for x in n.targets))
    for (model,seed),p in predictions.items():
        for target,labels in (("g",data.y),("m",data.d)):
            prob = p[target]
            estimates[model,seed][f"Brier_{target}"] = float(brier_score_loss(labels,prob))
            bins = np.minimum((5*prob).astype(int),4)
            for b in np.unique(bins):
                mask = bins==b
                calibration.append(dict(model=model,seed=seed,target=target,bin=int(b),n=int(mask.sum()),
                    probability=float(prob[mask].mean()),observed=float(labels[mask].mean())))
    for row,v in zip(plan["units"],values,strict=True):
        k = row["key"]
        if k["ratio"]:
            sample = v["augmentation"]
            group = (k["outer"], k["seed"], k["ratio"])
            if samples.setdefault(group, sample) != sample:
                raise ValueError("Held-out comparisons did not share identical synthetic rows")
        chosen.append(dict(model=k["model"],outer=k["outer"],seed=k["seed"],target=k["target"],
                           ratio=k["ratio"],parameters=v["resources"]["parameters"],candidate=k["candidate"]))
        for col, deltas in enumerate(v.get("permutation_delta",[])):
            importance.append(dict(model=k["model"],outer=k["outer"],seed=k["seed"],target=k["target"],
                                   variable=feature_names[col],mean_delta_LL=float(np.mean(deltas)),
                                   repeats=len(deltas)))
    output = [dict(model=m,seed=s,**v) for (m,s),v in sorted(estimates.items())]
    pairs = [(f"{family}_fixed_{r}",f"{family}_fixed_0") for family in ("mlp","qnn") for r in RATIOS[1:]]
    pairs += [(f"qnn_fixed_{r}",f"mlp_fixed_{r}") for r in RATIOS]
    for ref in ("mlp_reference", "qnn_reference_ry", "qnn_reference_iqp"):
        pairs += [(f"{ref}_{r}",f"{ref}_0") for r in RATIOS[1:]]
    pairs += [(f"qnn_reference_{enc}_{r}",f"mlp_reference_{r}")
              for enc in ("ry","iqp") for r in RATIOS]
    pairs += [(f"{f}_retuned_aug",f"{f}_retuned_real") for f in ("qnn","mlp")]
    pairs += [("qnn_retuned_aug","mlp_retuned_aug"),("qnn_retuned_real","mlp_retuned_real")]
    contrasts = []
    for seed in plan["seeds"]:
        opts=plan["training_options"]
        rng=np.random.RandomState(opts["bootstrap_seed"])
        idx=rng.randint(len(data.d),size=(opts["n_bootstrap"],len(data.d)))
        effects={}
        for (model,s),p in predictions.items():
            if s!=seed:
                continue
            d=(data.d-np.clip(p["m"],.01,.99))[idx]
            y=(data.y-p["g"])[idx]
            effects[model]=(d*y).sum(axis=1)/(d*d).sum(axis=1)
        for model,ref in pairs:
            left,right=estimates[model,seed],estimates[ref,seed]
            lo,hi=np.quantile(effects[model]-effects[ref],[.025,.975])
            contrasts.append(dict(seed=seed,model=model,reference=ref,draws=len(idx),
                delta_theta=left["theta"]-right["theta"],ci_low=float(lo),ci_high=float(hi),
                delta_LL_g=left["LL_g"]-right["LL_g"],delta_LL_m=left["LL_m"]-right["LL_m"]))
    summary=dict(status="COMPLETE_EXPLORATORY",plan=digest(plan),estimates=output,
                 contrasts=contrasts,bootstrap="paired patients, conditional on fitted OOF predictions")
    table(root/"model_metrics.csv",output)
    table(root/"paired_differences.csv",contrasts)
    table(root/"selected_settings.csv",chosen)
    table(root/"calibration_bins.csv",calibration)
    table(root/"permutation_importance.csv",importance)
    table(root/"synthetic_samples.csv", [dict(outer=o,seed=s,ratio=r,**sample)
                                          for (o,s,r),sample in sorted(samples.items())])
    timing_tables(root, plan, values)
    from .research_plots import render
    render(root, output, calibration, importance)
    write(root/"summary.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook",type=Path,required=True)
    parser.add_argument("--run",required=True)
    parser.add_argument("--phase",choices=("screen","combine","evaluate"),required=True)
    parser.add_argument("--full-rates",action="store_true")
    args=parser.parse_args()
    build(args.workbook,args.run,args.phase,args.full_rates)


if __name__=="__main__":
    main()
