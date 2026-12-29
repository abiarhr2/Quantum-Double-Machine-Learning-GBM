"""Provisional research plan and explicitly reviewed, evidence-dependent workloads."""
import argparse
from dataclasses import replace
from pathlib import Path

from .common import HOME, read, write, text, digest, source_hashes
from .benchmark import candidates as matched_candidates
from .exp09_results_parser import SELECTION
from .qnn_architectures import Candidate
from .reuse import SOURCE09, exp09

PROVISIONAL = HOME / "configs" / "provisional_candidates.json"
PHASES = ("screen", "combine", "evaluate")


def safe_run(run):
    if not run or not run.isascii() or not run.replace("-","").replace("_","").isalnum():
        raise ValueError("Use an ASCII run name")
    return run


def manifest_path(run,phase):
    return HOME / "configs" / "runs" / safe_run(run) / (phase+".json")


def source_winners(report):
    winners = {}
    for outer in range(5):
        pool = [dict(row, source_phase=phase)
                for phase in ("phase_c","phase_d1","phase_d2")
                for row in report["phases"][phase]["review"]["ranking"][str(outer)]
                if row["config"].get("reupload", False) is False]
        if not pool:
            raise ValueError(f"No validated single-encoding baseline for outer fold {outer}")
        best = min(pool,key=lambda r:(r["combined"],digest(r["config"])))
        winners[outer] = best
    return winners


def variants(baseline,families):
    baseline.validate()
    result = [baseline]
    if "initialization" in families:
        # Centered beta with inherited SD matches baseline Gaussian population moments.
        result.append(replace(baseline,initialization="beta_standardized"))
    if "optimizer" in families:
        for name in ("cobyla","spsa"):
            candidate=replace(baseline,optimizer=name)
            candidate.validate()
            result.append(candidate)
    if "topology" in families:
        result.append(replace(baseline,topology="linear_cnot"))
    if "encoding" in families:
        result += [replace(baseline,encoding=name) for name in ("RX","IQP")]
    return list({digest(c.as_dict()):c for c in result}.values())


def validated_analysis(path):
    report=read(path)
    if report["status"]!="READY_FOR_REVIEW":
        raise ValueError("INSUFFICIENT_RESULTS")
    approval=read(path.with_name("approval.json"))
    if approval!=dict(analysis=digest(report)):
        raise ValueError("Stage A analysis requires explicit review approval")
    from .analysis import run_analysis
    fresh=run_analysis(Path(report["source"]),report["run"],Path(report["workbook"]))
    if fresh!=report:
        raise ValueError("Source results changed; review the refreshed Stage A analysis")
    return report


def research_plan(path):
    report=read(path)
    ready=report["status"]=="READY_FOR_REVIEW"
    provisional=read(PROVISIONAL)
    rows=[]
    for family,new_candidates in (("initialization",1),("optimizer",2),("topology",1),("encoding",2)):
        rows.append(dict(family=family,status="AWAITING_REVIEW" if ready else "INSUFFICIENT_RESULTS",
                         configurations_including_control=1+new_candidates,outer_folds=5,inner_folds=3,
                         seeds=3,nuisance_models=2,fits=90*(1+new_candidates),
                         seconds_per_fit=None,cpu_hours=None,wall_hours=None,
                         resources=provisional["resources"]))
    write(HOME / "reports" / "provisional_costs.json",rows)
    text(HOME / "reports" / "EXP10_RESEARCH_PLAN.md",
         "# Experiment 10 research plan\n\n"+("AWAITING_REVIEW" if ready else "INSUFFICIENT_RESULTS")+
         "\n\n| Optional screen | Unique candidates with baseline | Fits if isolated |\n"
         "|---|---:|---:|\n| Initialization shape | 2 | 180 |\n| Optimizer | 3 | 270 |"
         "\n| Topology | 2 | 180 |\n| Encoding | 3 | 270 |\n"
         "\nBaseline fits are shared when screens are in one approved manifest. No family is enabled by default."
         "\nAll Experiment 10 candidates use a single encoding stage. No re-uploading factor or additional fit multiplier exists."
         "\nThe inherited control is the best validated single-encoding Experiment 09 configuration within each outer training partition."
         "\nWith all optional screens explicitly approved together, there are at most seven unique candidates and 630 fits."
         "\nFor k unique candidates in every outer fold, fits = k × 5 × 3 × 3 × 2 = 90k."
         "\nFive seeds would give 150k fits and require a separately reviewed plan."
         "\nCombination fits depend on an explicit per-outer shortlist after screen review."
         "\nEvaluation uses three seeds and five outer folds for four methods, at most 120 fits."
         "\nMeasured fit timings will provide cumulative seconds. Four-core resource-hours are four times allocation-hours."
         "\nIdeal wall time divides summed fit time by actual concurrency, excluding queue and overhead."
         "\nProduction resources start at four CPUs and 16 GB with four-hour allocations. DICO measurements are pending."
         "\nTechnique prioritization, optimizer budgets and combinations await complete Experiment 09 and Stage A review."
         "\nThe Gaussian matched to the centered/scaled beta is the inherited Gaussian control, so it is not repeated."
         "\nIdentity blocks are deferred because adding explicit inverse blocks changes the ansatz."
         "\nHyperband remains off until comparable held-out budget traces and retention errors are reviewed.\n")
    print(HOME / "reports" / "EXP10_RESEARCH_PLAN.md")


def build(path,run,phase,families=(),shortlist=None,workbook=None):
    if workbook is not None:
        if phase == "combine" or (phase == "screen" and "benchmark" not in families):
            raise ValueError("A standalone workbook requires the matched benchmark")
        # Fixed reference from the documented Exp09 result; no outer scores
        # are read from this cohort to choose a reference within the new run.
        reference = dict(config=Candidate(layers=4, lr=.05).as_dict(),
                         epochs={"g": 300, "m": 300}, source_phase="fixed_exp09_reference")
        winners = {outer: reference for outer in range(5)}
        report = dict(source=str(SOURCE09), workbook=str(workbook.resolve()))
    else:
        report=validated_analysis(path)
        winners=source_winners(report)
    provisional=read(PROVISIONAL)
    modules=exp09(Path(report["source"]))
    data=modules["data"].load(Path(report["workbook"]))
    import numpy as np
    if not np.isfinite(data.X).all():
        raise ValueError("Complete data required. Inspect missingness before proposing imputation.")
    plan=dict(run=safe_run(run),phase=phase,analysis_path=str(path.resolve()) if path else None,
              analysis=digest(report),
              source=report["source"],workbook=report["workbook"],data_hash=data.identity(),
              seeds=provisional["seeds"],options=provisional,
              encoding_policy="single_stage",
              baseline_sources={str(outer): row for outer,row in winners.items()},
              units=[])
    # Use exactly the historical stopping, split and training controls.
    options=read(Path(report["source"]) / "configs" / "experiment09.json")
    plan["training_options"]=options
    plan["families"]=list(families)
    if phase=="screen":
        if not families or set(families)-{"initialization","optimizer","topology","encoding","benchmark"}:
            raise ValueError("Select reviewed individual technique families explicitly")
        for outer,inner,parts in modules["splits"].nested(data,options):
            baseline=Candidate.from_mapping(winners[outer]["config"])
            candidates = (matched_candidates(baseline, variants, families)
                          if "benchmark" in families else
                          [("candidate", c.as_dict(), False) for c in variants(baseline, families)])
            for model,candidate,primary in candidates:
                for seed in provisional["seeds"]:
                    for target in ("g","m"):
                        key=dict(phase=phase,outer=outer,inner=inner,parts=modules["splits"].split_id(data,parts),
                                 candidate=candidate,seed=seed,target=target,model=model,
                                 epochs=options["max_epochs"],data=data.identity())
                        if "benchmark" in families:
                            key["primary_adam"] = primary
                        plan["units"].append(dict(key=key,parts=[a.tolist() for a in parts]))
    elif phase=="combine":
        if "benchmark" in read(manifest_path(run,"screen"))["families"]:
            raise ValueError("The matched benchmark uses only the prespecified equal-budget screen")
        if shortlist is None:
            raise ValueError("Supply a reviewed per-outer candidate shortlist")
        screened=read(HOME / "results" / run / "screen" / "summary.json")
        if read(HOME / "results" / run / "screen" / "approval.json")!=dict(summary=digest(screened)):
            raise ValueError("Screen results require review")
        selected=read(shortlist)
        plan["shortlist"]=selected
        for outer,inner,parts in modules["splits"].nested(data,options):
            for config in selected[str(outer)]:
                candidate=Candidate.from_mapping(config)
                candidate.validate()
                for seed in provisional["seeds"]:
                    for target in ("g","m"):
                        key=dict(phase=phase,outer=outer,inner=inner,parts=modules["splits"].split_id(data,parts),
                                 candidate=candidate.as_dict(),seed=seed,target=target,model="candidate",
                                 epochs=options["max_epochs"],data=data.identity())
                        plan["units"].append(dict(key=key,parts=[a.tolist() for a in parts]))
    else:
        screened=read(HOME / "results" / run / "screen" / "summary.json")
        screen_plan=read(manifest_path(run,"screen"))
        if screened["plan"] != digest(screen_plan) or any(
                screen_plan[field] != plan[field] for field in
                ("analysis", "source", "workbook", "data_hash", "training_options", "seeds")):
            raise ValueError("Evaluation must use the same evidence, data and split options as screening")
        if read(HOME / "results" / run / "screen" / "approval.json")!=dict(summary=digest(screened)):
            raise ValueError("Screen results require review")
        # If a combination phase exists, require its completion and review too.
        chosen=screened
        combination=HOME / "results" / run / "combine" / "summary.json"
        if manifest_path(run,"combine").exists():
            combined=read(combination)
            if read(combination.with_name("approval.json"))!=dict(summary=digest(combined)):
                raise ValueError("Combination results require review")
            chosen = dict(ranking={
                str(outer): sorted(screened["ranking"][str(outer)] + combined["ranking"][str(outer)],
                                   key=lambda row: (row["score"], digest(row["candidate"])))
                for outer in range(5)})
        for outer,(tr,te) in enumerate(modules["splits"].crossfit(data,options["outer_folds"],
                                                               options["split_seed"])):
            configs={"optimized":(chosen["ranking"][str(outer)][0]["candidate"],
                                  chosen["ranking"][str(outer)][0]["epochs"]),
                     "pca07":(Candidate().as_dict(),{"g":120,"m":120}),
                     "mlp":(Candidate().as_dict(),{"g":500,"m":500})}
            if workbook is None:
                configs["exp09"] = (Candidate.from_mapping(winners[outer]["config"]).as_dict(),
                                    winners[outer]["epochs"])
            if "mlp_ranking" in screened:
                mlp = screened["mlp_ranking"][str(outer)][0]
                configs["mlp_pca"] = (mlp["candidate"], mlp["epochs"])
                for model, ranking in (("qnn_adam", "qnn_adam_ranking"),
                                       ("mlp_adam", "mlp_adam_ranking")):
                    primary = screened[ranking][str(outer)][0]
                    configs[model] = (primary["candidate"], primary["epochs"])
            for model,(candidate,budgets) in configs.items():
                for seed in provisional["seeds"]:
                    for target in ("g","m"):
                        parts=(tr,None,te)
                        key=dict(phase=phase,outer=outer,inner=None,parts=modules["splits"].split_id(data,parts),
                                 candidate=candidate,seed=seed,target=target,model=model,
                                 epochs=budgets[target],data=data.identity())
                        plan["units"].append(dict(key=key,parts=[tr.tolist(),None,te.tolist()]))
    from importlib.metadata import version
    import hashlib
    plan["code"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((HOME/"src").glob("*.py"))}
    plan["versions"]={name:version(name) for name in ("numpy","scikit-learn","scipy","pennylane","pennylane-lightning")}
    plan["source_code"] = source_hashes(Path(report["source"]))
    for row in plan["units"]:
        if row["key"]["model"] not in ("mlp_pca", "mlp_adam"):
            row["key"]["candidate"] = Candidate.from_mapping(row["key"]["candidate"]).as_dict()
        row["key"]["execution"]=digest(dict(code=plan["code"],source_code=plan["source_code"],
                                            versions=plan["versions"],
                                            analysis=plan["analysis"],options=plan["training_options"]))
        row["uid"]=digest(row["key"])
    destination=manifest_path(run,phase)
    if destination.exists() and read(destination)!=plan:
        raise ValueError("Immutable plan changed. Use a new run name.")
    write(destination,plan)
    print(destination)
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("research-plan","approve-analysis","build","approve-plan"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--analysis",type=Path)
    source.add_argument("--workbook",type=Path,help="Use the fixed reference for the matched benchmark")
    p.add_argument("--run",default="exp10")
    p.add_argument("--phase",choices=PHASES,default="screen")
    p.add_argument("--families",nargs="*",default=[])
    p.add_argument("--shortlist",type=Path)
    a=p.parse_args()
    if a.workbook is not None and a.action in ("research-plan", "approve-analysis"):
        p.error("This action requires --analysis")
    if a.action=="research-plan":
        research_plan(a.analysis)
    elif a.action=="approve-analysis":
        report=read(a.analysis)
        if report["status"]!="READY_FOR_REVIEW":
            raise ValueError("INSUFFICIENT_RESULTS")
        write(a.analysis.with_name("approval.json"),dict(analysis=digest(report)))
    elif a.action=="build":
        build(a.analysis,a.run,a.phase,a.families,a.shortlist,a.workbook)
    else:
        path=manifest_path(a.run,a.phase)
        write(path.with_name(a.phase+".approval.json"),dict(plan=digest(read(path))))


if __name__=="__main__":
    main()
