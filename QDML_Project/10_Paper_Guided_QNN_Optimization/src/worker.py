"""Manual-phase execution and resumable same-task SLURM continuation."""
import argparse
from collections import defaultdict
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import hashlib
import os
import signal
import subprocess
import time
import traceback

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .common import HOME, checked, digest, read, write, table, source_hashes
from .evaluation import fit, score
from .matched_mlp import fit as fit_matched_mlp
from .bootstrap import paired_oof
from . import augmentation, research_fit, research_plan
from .experiment_planner import PHASES, manifest_path, safe_run
from .preprocessing import preprocessing
from .qnn_architectures import Candidate
from .reuse import exp09
from .optimizers import Interrupted

WALL=75
STOPPED=76


def directory(run,phase):
    return HOME / "results" / safe_run(run) / phase


def state(run,phase):
    path=directory(run,phase)/"control.json"
    return read(path)["state"] if path.exists() else "active"


def allocation():
    return (os.environ.get("SLURM_ARRAY_JOB_ID","local")+"_"+os.environ.get("SLURM_ARRAY_TASK_ID","0"),
            int(os.environ.get("SLURM_RESTART_COUNT","0")))


class Checkpoint:
    def __init__(self,path,key):
        self.path,self.key=path,key

    def load(self):
        return checked(self.path,self.key) if self.path.exists() else None

    def save(self,value):
        write(self.path,dict(key=self.key,checksum=digest(value),value=value))


def validated_plan(run,phase):
    path=manifest_path(run,phase)
    plan=read(path)
    if read(path.with_name(phase+".approval.json"))!=dict(plan=digest(plan)):
        raise ValueError("This phase needs manual plan approval")
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((HOME/"src").glob("*.py"))}
    versions={name:version(name) for name in plan["versions"]}
    if plan["code"]!=code or plan["versions"]!=versions:
        raise ValueError("Code/dependencies differ from the immutable plan")
    if source_hashes(Path(plan["source"])) != plan["source_code"]:
        raise ValueError("Reused Experiment 09 source differs from the immutable plan")
    report=(read(Path(plan["analysis_path"])) if plan["analysis_path"] else
            dict(source=plan["source"], workbook=plan["workbook"]))
    if digest(report)!=plan["analysis"]:
        raise ValueError("Stage A analysis identity changed")
    if plan.get("augmentation") and plan["augmentation"]["generator"] != augmentation.hashes():
        raise ValueError("Augmentation generator differs from the immutable plan")
    if plan.get("research") and plan["generator"] != augmentation.hashes():
        raise ValueError("Research generator differs from the immutable plan")
    # Read/verify source09 results before new planning, not while resuming a committed phase.
    return plan


def work(run,phase,task,seconds=None):
    plan=validated_plan(run,phase)
    if not 0<=task<len(plan["units"]):
        raise ValueError("Invalid task")
    row=plan["units"][task]
    key=dict(plan=digest(plan),unit=row["key"])
    output=directory(run,phase)/"units"/f"{task:05d}.json"
    receipt=output.with_suffix(".state.json")
    lock=exp09()["storage"].lock
    with lock(output.with_suffix(".lock"),blocking=False):
        if output.exists():
            checked(output,key)
            return 0
        if state(run,phase)!="active":
            return STOPPED
        previous=read(receipt) if receipt.exists() else {}
        job,restart=allocation()
        deadline=time.monotonic()+(seconds if seconds is not None else 14100)
        terminated=False
        signalled=False
        def handler(signum,_):
            nonlocal terminated,signalled
            signalled=True
            terminated=signum!=getattr(signal,"SIGUSR1",None)
        for name in ("SIGTERM","SIGUSR1","SIGINT"):
            if hasattr(signal,name):
                signal.signal(getattr(signal,name),handler)
        def stop():
            return signalled or time.monotonic()>=deadline or state(run,phase)!="active"
        cp=Checkpoint(HOME/"checkpoints"/run/phase/row["uid"]/"state.json",key)
        before=cp.load() or {}
        initial_progress=(before.get("epoch",0),before.get("objective_calls",0))
        receipt_value=dict(state="running",job=job,restart=restart,
                           continuations=previous.get("continuations",0),
                           no_progress=previous.get("no_progress",0),timestamp=time.time())
        write(receipt,receipt_value)
        try:
            load_started=time.monotonic()
            modules=exp09(Path(plan["source"]))
            data=modules["data"].load(Path(plan["workbook"]))
            if data.identity()!=plan["data_hash"] or not np.isfinite(data.X).all():
                raise ValueError("Data hash mismatch or nonfinite values")
            k=row["key"]
            parts=tuple(None if p is None else np.asarray(p,dtype=int) for p in row["parts"])
            modules["splits"].validate(data,tuple(p for p in parts if p is not None))
            if modules["splits"].split_id(data,parts)!=k["parts"]:
                raise ValueError("Split identity mismatch")
            if phase!="evaluate":
                options = plan["training_options"]
                outside=modules["splits"].crossfit(data,options["outer_folds"],
                                                   options["split_seed"])[k["outer"]][1]
                if set(np.concatenate(parts)) & set(outside):
                    raise ValueError("Outer-test leakage")
            training = plan["training_options"]
            diagnostics = None
            if k.get("augmented"):
                training = dict(training, real_training_rows=len(parts[0]))
                data, parts, diagnostics = augmentation.augment(
                    data, parts, k, plan["augmentation"]["ratio"])
            target=replace(data,y=data.target(k["target"]))
            if plan.get("research"):
                load_seconds = time.monotonic() - load_started
                value = research_fit.fit(data, parts, k, training, cp, stop)
                value["steps_seconds"]["load_and_validate"] = load_seconds
                value["slurm_job"] = job
            elif k["model"]=="mlp":
                from sklearn.pipeline import make_pipeline
                from sklearn.neural_network import MLPClassifier
                if stop():
                    raise Interrupted
                model=make_pipeline(preprocessing("mlp"),MLPClassifier(
                    hidden_layer_sizes=(32,),alpha=10,activation="relu",max_iter=500,
                    early_stopping=False,random_state=k["seed"]))
                started=time.monotonic()
                model.fit(target.X[parts[0]],target.y[parts[0]])
                value=dict(pred=model.predict_proba(target.X[parts[-1]])[:,1].tolist(),
                           best_epoch=int(model[-1].n_iter_),seconds=time.monotonic()-started)
            elif k["model"] in ("mlp_pca", "mlp_adam", "mlp_adam_aug"):
                value=fit_matched_mlp(target,parts,k["candidate"],k["seed"],k["epochs"],
                                      training,cp,stop)
            else:
                value=fit(target,parts,Candidate.from_mapping(k["candidate"]),k["seed"],k["epochs"],
                          training,cp,stop)
            if diagnostics is not None:
                value["augmentation"] = diagnostics
            labels=target.y[parts[-1]]
            p=np.asarray(value["pred"])
            if p.shape!=labels.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise ValueError("Invalid predictions")
            value.update(LL=float(log_loss(labels,p,labels=[0,1])),
                         AUC=float(roc_auc_score(labels,p)),
                         labels=labels.tolist(),indices=parts[-1].tolist())
            write(output,dict(key=key,checksum=digest(value),value=value))
            write(receipt,dict(receipt_value,state="done"))
            return 0
        except Interrupted:
            last=cp.load() or {}
            progress=(last.get("epoch",0),last.get("objective_calls",0))
            count=0 if progress>initial_progress else receipt_value["no_progress"]+1
            reason="walltime" if not terminated and state(run,phase)=="active" else "stopped"
            write(receipt,dict(receipt_value,state=reason,no_progress=count))
            return WALL if reason=="walltime" else STOPPED
        except Exception:
            failure=dict(receipt_value,state="failed",error=traceback.format_exc())
            write(receipt,failure)
            write(output.with_name(f"{task:05d}.failure.{time.time_ns()}.json"),failure)
            raise


def continue_task(run,phase,task,invoke=subprocess.run):
    path=directory(run,phase)/"units"/f"{task:05d}.state.json"
    lock=exp09()["storage"].lock
    with lock(directory(run,phase)/"control.lock"),lock(path.with_suffix(".continue.lock"),blocking=False):
        if state(run,phase)!="active":
            return STOPPED
        receipt=read(path)
        job,restart=allocation()
        if receipt["state"]!="walltime" or (receipt["job"],receipt["restart"])!=(job,restart):
            return 73
        if receipt["continuations"]>=16 or receipt["no_progress"]>=2 or restart>=16:
            write(path,dict(receipt,state="retry_limit"))
            return 74
        if "SLURM_ARRAY_JOB_ID" not in os.environ:
            raise ValueError("Only the manually launched SLURM array can requeue itself")
        write(path,dict(receipt,state="requeue_requested",continuations=receipt["continuations"]+1))
        response=invoke(["scontrol","requeue",job],check=False)
        if response.returncode:
            write(path,dict(receipt,state="requeue_failed"))
        return response.returncode


def finalize(run,phase):
    plan=validated_plan(run,phase)
    plan_id=digest(plan)
    values=[]
    for task,row in enumerate(plan["units"]):
        path=directory(run,phase)/"units"/f"{task:05d}.json"
        values.append(checked(path,dict(plan=plan_id,unit=row["key"])))
    if phase=="evaluate":
        return final_evaluation(run,plan,values)
    if plan.get("research"):
        return research_plan.finalize_search(directory(run,phase),plan,values)
    groups=defaultdict(list)
    for row,value in zip(plan["units"],values,strict=True):
        k=row["key"]
        groups[k["model"],k["outer"],digest(k["candidate"]),k["seed"],k["target"]].append((row,value))
    pooled=[]
    for (model,outer,cid,seed,target),pairs in groups.items():
        if len(pairs)!=3:
            raise ValueError("Incomplete inner folds")
        y=sum([v["labels"] for _,v in pairs],[])
        p=sum([v["pred"] for _,v in pairs],[])
        indices=sum([v["indices"] for _,v in pairs],[])
        if len(set(indices))!=len(indices):
            raise ValueError("Duplicate held-out predictions")
        pooled.append(dict(model=model,outer=outer,configuration=cid,candidate=pairs[0][0]["key"]["candidate"],
                           primary_adam=pairs[0][0]["key"].get("primary_adam", False),
                           seed=seed,target=target,LL=float(log_loss(y,p,labels=[0,1])),
                           epochs=[v["best_epoch"] for _,v in pairs],
                           objective_evaluations=sum(v.get("objective_evaluations", 0) for _,v in pairs),
                           metric_sample_evaluations=sum(v.get("metric_sample_evaluations", 0) for _,v in pairs),
                           seconds=sum(v["seconds"] for _,v in pairs)))
    by_config=defaultdict(list)
    for row in pooled:
        by_config[row["model"],row["outer"],row["configuration"]].append(row)
    rankings=defaultdict(lambda: defaultdict(list))
    for (model,outer,cid),rows in by_config.items():
        seeds=plan["seeds"]
        if {(r["seed"],r["target"]) for r in rows}!={(s,t) for s in seeds for t in ("g","m")}:
            raise ValueError("Missing seed/target pair")
        scores=[np.mean([r["LL"] for r in rows if r["seed"]==seed]) for seed in seeds]
        candidate=rows[0]["candidate"]
        minimum=(candidate["layers"]-1)*plan["training_options"]["stage_epochs"]+1 if candidate.get("layerwise") else 1
        rankings[model][str(outer)].append(dict(candidate=candidate,score=float(np.mean(scores)),
                primary_adam=rows[0]["primary_adam"],
                sd=float(np.std(scores,ddof=1)),epochs={
                    t:max(minimum,int(np.median(sum([r["epochs"] for r in rows if r["target"]==t],[]))))
                    for t in ("g","m")}))
    def ranked(model, primary_only=False):
        return {o: sorted((row for row in r if not primary_only or row["primary_adam"]),
                          key=lambda x: (x["score"], digest(x["candidate"])))
                for o, r in rankings[model].items()}
    summary=dict(status="COMPLETE",ranking=ranked("candidate"),pooled=pooled,plan=plan_id)
    if "mlp_pca" in rankings:
        summary["mlp_ranking"] = ranked("mlp_pca")
        summary["qnn_adam_ranking"] = ranked("candidate", primary_only=True)
        summary["mlp_adam_ranking"] = ranked("mlp_pca", primary_only=True)
    write(directory(run,phase)/"summary.json",summary)
    table(directory(run,phase)/"pooled_metrics.csv",pooled)
    return summary


def final_evaluation(run,plan,values):
    data=exp09(Path(plan["source"]))["data"].load(Path(plan["workbook"]))
    predictions=defaultdict(lambda:{"g":np.full(len(data.d),np.nan),"m":np.full(len(data.d),np.nan)})
    for row,result in zip(plan["units"],values,strict=True):
        k=row["key"]
        dest=predictions[k["model"],k["seed"]][k["target"]]
        if np.isfinite(dest[result["indices"]]).any():
            raise ValueError("Duplicate outer predictions")
        dest[result["indices"]]=result["pred"]
    estimates={}
    influence={}
    for (model,seed),p in predictions.items():
        if not np.isfinite([p["g"],p["m"]]).all():
            raise ValueError("Incomplete external prediction")
        estimates[model,seed],influence[model,seed]=score(data.y,data.d,p["g"],p["m"])
        estimates[model,seed]["AUC_g"]=float(roc_auc_score(data.y,p["g"]))
        estimates[model,seed]["AUC_m"]=float(roc_auc_score(data.d,p["m"]))
    if plan.get("research"):
        return research_plan.finalize_evaluation(directory(run,"evaluate"),plan,values,data,predictions,estimates)
    if plan.get("augmentation"):
        return augmentation.report(directory(run, "evaluate"), plan, values, data, predictions, estimates)
    contrasts=[]
    for seed in plan["seeds"]:
        pairs = [("optimized", m) for m, s in sorted(estimates)
                 if s == seed and m not in ("optimized", "qnn_adam", "mlp_adam")]
        if ("qnn_adam", seed) in estimates:
            pairs.insert(0, ("qnn_adam", "mlp_adam"))
        for model, reference in pairs:
            left, right = estimates[model, seed], estimates[reference, seed]
            delta = left["theta"] - right["theta"]
            se = float(np.sqrt(np.mean((influence[model, seed] - influence[reference, seed])**2) / len(data.d)))
            contrasts.append(dict(seed=seed,model=model,reference=reference,delta_theta=delta,se=se,
                                  ci=[delta-1.96*se,delta+1.96*se],
                                  delta_LL_g=left["LL_g"]-right["LL_g"],
                                  delta_LL_m=left["LL_m"]-right["LL_m"],
                                  delta_combined=left["combined"]-right["combined"]))
    result=dict(status="COMPLETE_EXPLORATORY",
                exp09_comparator=("best_validated_single_encoding_within_each_outer_training_partition"
                                  if any(m == "exp09" for m, _ in estimates) else None),
                estimates=[dict(model=m,seed=s,**v) for (m,s),v in estimates.items()],
                contrasts=contrasts,caution="Domain was developed using this cohort's Experiment 09 results")
    if ("qnn_adam", plan["seeds"][0]) in predictions:
        result["paired_oof_bootstrap"] = paired_oof(data, predictions, plan["seeds"],
                                                    plan["training_options"],
                                                    models=("qnn_adam", "mlp_adam"))
    write(directory(run,"evaluate")/"summary.json",result)
    table(directory(run,"evaluate")/"model_metrics.csv",result["estimates"])
    table(directory(run,"evaluate")/"paired_differences.csv",contrasts)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("array","work","continue","finalize","approve-results","status","pause","resume","cancel"))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("run")
    p.add_argument("--task",type=int)
    a=p.parse_args()
    if a.action=="array":
        print("0-"+str(len(read(manifest_path(a.run,a.phase))["units"])-1))
    elif a.action in ("work","continue"):
        if a.task is None:
            p.error("--task required")
        return (work(a.run,a.phase,a.task) if a.action=="work" else continue_task(a.run,a.phase,a.task))
    elif a.action=="finalize":
        finalize(a.run,a.phase)
    elif a.action=="approve-results":
        path=directory(a.run,a.phase)/"summary.json"
        write(path.with_name("approval.json"),dict(summary=digest(read(path))))
    elif a.action=="status":
        root=directory(a.run,a.phase)/"units"
        receipts=[read(p) for p in root.glob("*.state.json")]
        from collections import Counter
        print(dict(recorded_states=dict(Counter(r["state"] for r in receipts)),
                   recorded_jobs=sorted({r["job"] for r in receipts}),
                   planned=len(read(manifest_path(a.run,a.phase))["units"]),
                   scheduler_status="Not queried"))
    else:
        path=directory(a.run,a.phase)/"control.json"
        with exp09()["storage"].lock(path.with_name("control.lock")):
            if state(a.run,a.phase)=="cancelled" and a.action!="cancel":
                raise ValueError("Cancelled runs require a new run name")
            write(path,dict(state={"pause":"paused","resume":"active","cancel":"cancelled"}[a.action]))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
