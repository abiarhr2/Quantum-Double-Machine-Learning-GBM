# Experiment 10 — experimental flow

~~~mermaid
flowchart TD
    A[Saved Experiment 09 results] --> B[Stage A integrity and internal log-loss analysis]
    B --> D1[D1 paired comparison: re-uploading versus single encoding]
    B --> C{Complete validated evidence and manual review?}
    C -->|Pending| WAIT[INSUFFICIENT_RESULTS]
    C -->|Approved| BASE[Best eligible single-encoding baseline per outer training fold]
    BASE --> SCREEN[Explicitly approved initialization, optimizer, topology or encoding screens]
    SCREEN --> REVIEW[Internal pooled LL_g and LL_m; seed variability; manual review]
    REVIEW --> COMBO[Optional reviewed combination shortlist]
    REVIEW --> EVAL[Refit on outer training patients and predict held-out outer patients]
    COMBO --> EVAL
    EVAL --> FINAL[Exploratory model comparison and DML estimates]
~~~

~~~mermaid
flowchart LR
    X[12 radiomic features] --> PREP[Training-only scaling and PCA]
    PREP --> PC[4 PCA components]
    PC --> ENC[One initial RY encoding stage]
    ENC --> V[Trainable layers with no further data encoding]
    V --> Z[PauliZ measurement]
    Z --> P[Predicted probability for g or m]
~~~

RX or IQP-inspired encoding can replace the initial RY block as a separately approved control. Each still has one encoding stage. D1 observations remain historical Experiment 09 evidence and never generate a re-uploading candidate in Experiment 10.

This conservative decision is motivated by the small cohort and the aim to limit unnecessary model expressivity. It does not establish that re-uploading causes overfitting.
