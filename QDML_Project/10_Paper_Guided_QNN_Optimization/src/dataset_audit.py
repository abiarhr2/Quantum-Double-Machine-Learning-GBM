"""Audit the local workbook before choosing any missing-value treatment."""
import hashlib
import numpy as np
import pandas as pd

from .reuse import exp09


def audit(path=None):
    modules=exp09()
    path=path or modules["data"].WORKBOOK
    data=modules["data"].load(path)
    raw=pd.read_excel(path,header=3,keep_default_na=False,na_filter=False).rename(columns=str.strip)
    standard=pd.read_excel(path,header=3).rename(columns=str.strip).dropna(subset=["name"])
    import ast
    tree=ast.parse(modules["data"].SOURCE.read_text(encoding="utf-8-sig"))
    columns=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=="SELECTED_RADIO" for t in n.targets))
    markers={"","na","n/a","nan","none","null","missing","<na>","?","--","-"}
    counts={}
    for column in [*columns,"name","Edema"]:
        s=raw.loc[standard.index,column]
        missing=s.isna()|s.map(lambda x:isinstance(x,str) and x.strip().casefold() in markers)
        bad=0
        if column in columns:
            bad=int((~np.isfinite(pd.to_numeric(s,errors="coerce").to_numpy(float))).sum())
        counts[column]=dict(missing=int(missing.sum()),nonfinite_or_nonnumeric=bad)
    complete=not any(v["missing"] or v["nonfinite_or_nonnumeric"] for v in counts.values())
    return dict(workbook=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=len(data.y),features=columns,shape=list(data.X.shape),columns=counts,
                complete=complete,imputation_selected=False,
                data_identity=data.identity(),patients_unique=len(set(data.patients)),
                g_positive=int(data.y.sum()),m_positive=int(data.d.sum()))
