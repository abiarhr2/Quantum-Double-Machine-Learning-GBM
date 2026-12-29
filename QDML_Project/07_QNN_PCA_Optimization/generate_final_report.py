"""Build the Experiment 07 report from saved artifacts, without importing training code."""
import csv
import hashlib
import io
import json
import math
import re
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PREFIX = "PCA_QNN_"
KEYS = ("components", "layers", "epochs", "lr")
METRICS = ("theta", "se", "ic_low", "ic_high", "g_logloss", "m_logloss",
           "g_brier", "m_brier", "training_s", "temps_s", "variance_explained")
EXPECTED = {"valid": 1000, "components": 4, "layers": 3, "epochs": 120, "lr": .05,
            "theta_mean": .1524, "se_mean": .0762, "theta_ci_low": -.0126,
            "theta_ci_high": .3164, "g_logloss_mean": .5480, "m_logloss_mean": .4664,
            "variance_explained_mean": .7644}


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_bytes(rows, fields=None):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def matches_hash(value, size):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", value)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def nonfinite(obj):
    if isinstance(obj, dict):
        return any(map(nonfinite, obj.values()))
    if isinstance(obj, list):
        return any(map(nonfinite, obj))
    return isinstance(obj, float) and not math.isfinite(obj)


def configuration(row):
    return tuple(float(row[k]) for k in KEYS)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def audit_selection(folder, selected, ident, errors):
    groups = defaultdict(list)
    sources = []
    keys_seen = set()
    for row in read_table(folder / "configurations.csv"):
        cfg = configuration(row)
        c, l, e = map(int, cfg[:3])
        seed = int(row["seed"])
        name = f"c{c}_l{l}_s{seed}.json"
        path = folder / name
        sources.append(path)
        if (cfg, seed) in keys_seen:
            errors.append(f"Sélection : doublon {name}.")
        keys_seen.add((cfg, seed))
        original = read_json(path)
        expected_identity = dict(ident, config=dict(zip(KEYS, cfg)))
        if original.get("identity") != expected_identity:
            errors.append(f"Sélection : identité ou empreinte incohérente dans {name}.")
        if nonfinite(original) or any(
            row[k] != original[k] if k == "fold_hash" else not close(row[k], original[k])
            for k in (*KEYS, "seed", "qubits", "parameters", *METRICS, "fold_hash")
        ):
            errors.append(f"Sélection : divergence entre le CSV et {name}.")
        groups[cfg].append({k: float(row[k]) for k in ("g_logloss", "m_logloss", "temps_s")})
    found = set(folder.glob("c*_l*_s*.json"))
    if found != set(sources):
        errors.append("Sélection : ensemble des JSON différent des lignes de configurations.csv.")
    ranking = []
    for cfg, runs in groups.items():
        losses = [(r["g_logloss"] + r["m_logloss"]) / 2 for r in runs]
        loss = stats.mean(losses)
        stability = stats.stdev(losses) if len(losses) > 1 else 0.0
        ranking.append(dict(zip(KEYS, (*map(int, cfg[:3]), cfg[3])), loss=loss,
                            stability=stability, temps_s=stats.mean(r["temps_s"] for r in runs),
                            score=loss + stability, n_seeds=len(runs),
                            **{k: stats.mean(r[k] for r in runs) for k in ("g_logloss", "m_logloss")}))
    ranking.sort(key=lambda r: (r["score"], r["temps_s"], r["components"], r["layers"]))
    saved = read_table(folder / "ranking.csv")
    if len(saved) != len(ranking) or any(
        not close(actual[k], reference[k]) for actual, reference in zip(ranking, saved)
        for k in (*KEYS, "loss", "stability", "temps_s", "score")
    ):
        errors.append("Sélection : classement recalculé différent de ranking.csv.")
    for i, row in enumerate(ranking, 1):
        row["rank"] = i
    if not ranking or selected != {k: ranking[0][k] for k in KEYS}:
        errors.append("Sélection : selected.json ne correspond pas au premier rang.")
    return ranking, sorted({seed for _, seed in keys_seen}), sources


def audit_bootstrap(folder, ident, selected, errors):
    paths = sorted(folder.glob("iteration_*.json"))
    expected_names = {f"iteration_{i:04d}.json" for i in range(1000)}
    missing = sorted(expected_names - {p.name for p in paths})
    rows = []
    counts = Counter()
    for p in paths:
        row = dict(file=p.name)
        issues = []
        try:
            obj = read_json(p)
            if not isinstance(obj, dict):
                raise ValueError("objet JSON attendu")
        except (ValueError, OSError) as exc:
            obj = {}
            issues.append(f"lecture : {exc}")
        b = obj.get("b")
        if type(b) is int:
            counts[b] += 1
        if type(b) is not int or not 0 <= b < 1000 or p.name != f"iteration_{b:04d}.json":
            issues.append("identifiant hors plage ou différent du nom de fichier")
        else:
            idx = np.random.RandomState(b).choice(ident["n"], ident["n"], replace=True)
            digest = hashlib.md5(idx.astype("<i8").tobytes()).hexdigest()[:12]
            if obj.get("idx_hash") != digest:
                issues.append("empreinte du tirage différente de celle recalculée")
        ri = obj.get("identity")
        if not isinstance(ri, dict) or ri.get("data_hash") != ident["data_hash"]:
            issues.append("empreinte des données différente ou absente")
        if ri != ident or ident["config"] != selected:
            issues.append("identité ou configuration incohérente")
        if type(obj.get("valid")) is not bool:
            issues.append("indicateur valid absent ou non booléen")
        if nonfinite(obj):
            issues.append("valeur non finie")
        if obj.get("valid") is True:
            if not all(finite(obj.get(k)) for k in METRICS):
                issues.append("métrique requise absente ou non numérique")
            if not matches_hash(obj.get("fold_hash"), 12):
                issues.append("empreinte des plis mal formée")
        row.update(b=b, recorded_valid=obj.get("valid"), idx_hash=obj.get("idx_hash"),
                   fold_hash=obj.get("fold_hash"),
                   data_hash=ri.get("data_hash") if isinstance(ri, dict) else None,
                   identity=json.dumps(ri, ensure_ascii=False, sort_keys=True) if ri else None)
        row.update({k: obj.get(k) for k in METRICS})
        rows.append((row, issues))
    duplicates = sorted(b for b, n in counts.items() if n > 1)
    for row, issues in rows:
        if row["b"] in duplicates:
            issues.append("identifiant dupliqué")
        row["status"] = "audit_error" if issues else ("valid" if row["recorded_valid"] else "invalid")
        row["validation_issues"] = "; ".join(issues)
        if issues:
            errors.append(f"{row['file']} : {row['validation_issues']}.")
    if missing:
        errors.append(f"{len(missing)} fichiers manquants : à télécharger depuis DICO (liste dans le JSON).")
    rows.sort(key=lambda pair: (type(pair[0]["b"]) is not int,
                               pair[0]["b"] if type(pair[0]["b"]) is int else 0, pair[0]["file"]))
    return [r for r, _ in rows], paths, missing, duplicates


def plot(title, subtitle, bars, xmax, ticks, xlabel, lines=()):
    """Draw both figures with Pillow so no training or GUI stack is required."""
    image = Image.new("RGB", (1280, 700), "#ffffff")
    draw = ImageDraw.Draw(image)
    def label(x, y, s, size=20, color="#293a51", anchor=None):
        draw.text((x, y), s, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)
    label(64, 35, title, 36)
    label(65, 84, subtitle, 21)
    x0, y0, w, h = 110, 565, 1090, 397
    ymax = max((r[2] for r in bars), default=1) or 1
    level = max(1, math.ceil(ymax / 5)) if lines else max(.1, math.ceil(ymax * 20 / 5) / 20)
    def xp(x):
        return x0 + x / xmax * w
    def yp(y):
        return y0 - y / (5 * level) * h
    for i in range(6):
        y = yp(i * level)
        draw.line((x0, y, x0 + w, y), fill="#dbe4ee", width=2)
        label(x0 - 13, y, f"{i * level:g}", anchor="rm")
    for left, right, height, color in bars:
        draw.rectangle((xp(left), yp(height), xp(right), y0), fill=color)
    draw.line((x0, y0, x0 + w, y0), fill="#293a51", width=2)
    for x, name in ticks:
        label(xp(x), y0 + 20, name, anchor="mt")
    for x, color in lines:
        for y in range(y0 - h, y0, 13):
            draw.line((xp(x), y, xp(x), y + 8), fill=color, width=4)
    label(x0 + w / 2, 650, xlabel, 23, anchor="mt")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_plots(thetas, ranking, summary):
    lo = min([0, *thetas])
    hi = max([0, *thetas])
    pad = max((hi - lo) * .06, .001)
    lo, hi = lo - pad, hi + pad
    heights, edges = np.histogram(thetas, bins=30, range=(lo, hi))
    interval = (summary["theta_ci_low"], summary["theta_ci_high"])
    distribution = plot("Distribution bootstrap de θ",
         f"n = {len(thetas)}  |  Noir : zéro  |  Rouge : bornes de l’IC percentile à 95 %",
         [(a - lo, b - lo, int(n), "#50a8b4") for a, b, n in zip(edges, edges[1:], heights) if n],
         hi - lo, [(x - lo, f"{x:.2f}") for x in np.linspace(lo, hi, 7)],
         "Estimation θ (axe vertical : nombre d’itérations)",
         [(0 - lo, "#15202e"), *((x - lo, "#bd3d38") for x in interval if x is not None)])
    colors = ("#3269a8", "#409d90", "#dc8046")
    comparison = plot("Pertes de sélection par configuration",
         "Bleu : diagnostic  |  Vert : œdème  |  Orange : moyenne des deux pertes",
         [(i + .18 + j * .22, i + .38 + j * .22, r[k], colors[j])
          for i, r in enumerate(ranking) for j, k in enumerate(("g_logloss", "m_logloss", "loss"))],
         max(len(ranking), 1), [(i + .5, f"{r['components']} comp. / {r['layers']} couches")
                               for i, r in enumerate(ranking)], "Configurations par rang (axe vertical : log-loss)")
    return distribution, comparison


def write_outputs(out, files):
    out.mkdir(exist_ok=True)
    for name, content in files.items():
        (out / (PREFIX + name)).write_bytes(content)


def main(writer=write_outputs):
    selection = ROOT / "results" / "selection"
    boot = ROOT / "results" / "bootstrap"
    out = ROOT / "results" / "final_report"
    required = [*map(selection.__truediv__, ("selected.json", "ranking.csv", "configurations.csv")),
                boot / "identity.json"]
    missing_required = [p for p in required if not p.is_file()]
    if missing_required:
        needed = missing_required + [
            p for i in range(1000) if not (p := boot / f"iteration_{i:04d}.json").is_file()
        ]
        for p in needed:
            print(f"À télécharger depuis DICO : {p.relative_to(ROOT).as_posix()}", file=sys.stderr)
        return 1
    selected, ident = read_json(required[0]), read_json(required[-1])
    if not matches_hash(ident.get("data_hash"), 64) or ident.get("config") != selected:
        raise ValueError("Manifeste bootstrap : empreinte invalide ou configuration différente de selected.json")
    errors = []
    ranking, seeds, selection_json = audit_selection(selection, selected, ident, errors)
    rows, paths, missing, duplicates = audit_bootstrap(boot, ident, selected, errors)
    valid = [r for r in rows if r["status"] == "valid"]
    theta = [r["theta"] for r in valid]
    locks = sorted(p.name for p in boot.glob("*.lock"))
    warnings = []
    if locks:
        paired = sum(name.startswith("iteration_") and
                     (boot / Path(name).with_suffix(".json")).is_file() for name in locks)
        warnings.append(f"{len(locks)} fichiers .lock ignorés ; {paired} sont associés à un JSON d’itération.")
    if not (boot / "original.json").is_file():
        warnings.append("original.json est absent ; cette estimation distincte n’est pas requise pour le résumé bootstrap.")
    warnings.append("Empreinte des données concordante dans les métadonnées ; non recalculée sur le classeur brut, hors du périmètre. Les empreintes des plis bootstrap sont contrôlées en format uniquement.")
    summary = dict(expected_iterations=1000, iterations_found=len(paths), missing=len(missing),
                   valid=len(valid), invalid=sum(r["status"] == "invalid" for r in rows),
                   audit_errors=sum(r["status"] == "audit_error" for r in rows),
                   duplicate_ids=len(duplicates), theta_positive=sum(x > 0 for x in theta),
                   theta_negative=sum(x < 0 for x in theta), theta_zero=theta.count(0),
                   theta_std_sample=stats.stdev(theta) if len(theta) > 1 else None)
    for k in ("theta", "se", "g_logloss", "m_logloss", "variance_explained"):
        values = [r[k] for r in valid]
        summary[f"{k}_mean"] = stats.mean(values) if values else None
        if k != "variance_explained":
            summary[f"{k}_median"] = stats.median(values) if values else None
    ci = list(map(float, np.quantile(theta, [.025, .975], method="linear"))) if theta else [None, None]
    summary.update(theta_ci_low=ci[0], theta_ci_high=ci[1],
                   theta_ci_contains_zero=ci[0] <= 0 <= ci[1] if theta else None, **selected)
    checks = {}
    for k, expected in EXPECTED.items():
        actual = summary[k]
        rounded = round(actual, 4) if type(expected) is float and actual is not None else actual
        checks[k] = dict(expected=expected, actual=actual, matches=rounded == expected)
    mismatches = [k for k, check in checks.items() if not check["matches"]]
    if mismatches:
        warnings.append("Écart avec les références : " + ", ".join(mismatches) + ".")
    if summary["invalid"]:
        warnings.append(f"{summary['invalid']} tirages déclarés invalides par le bootstrap, conservés dans le CSV.")
    data = dict(statistics=summary, selected_configuration=selected, ranking=ranking,
                reference_checks=checks, validation=dict(errors=errors, warnings=warnings,
                missing_files=missing, duplicate_ids=duplicates, lock_files=locks),
                provenance=dict(bootstrap_identity=ident, selection_seeds=seeds,
                                theta_std_ddof=1, percentile_method="linear",
                                input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                              for p in [*required, *selection_json, *paths]}))
    distribution, comparison = make_plots(theta, ranking, summary)
    writer(out, {
        "FINAL_SUMMARY.json": (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
        "FINAL_SUMMARY.csv": csv_bytes([dict(metric=k, value=v) for k, v in summary.items()]),
        "BOOTSTRAP_RESULTS.csv": csv_bytes(rows, [
            "file", "b", "recorded_valid", "idx_hash", "fold_hash", "data_hash", "identity",
            *METRICS, "status", "validation_issues"]),
        "THETA_DISTRIBUTION.png": distribution,
        "SELECTION_COMPARISON.png": comparison,
        "FINAL_REPORT.md": render_report(data).encode(),
    })
    for message in [*errors, *warnings]:
        print(message, file=sys.stderr)
    print(f"{len(valid)}/{len(paths)} résultats valides — {out}")
    return int(bool(errors))

def render_report(data):
    s = data["statistics"]
    ident = data["provenance"]["bootstrap_identity"]
    audit = data["validation"]
    seeds = ", ".join(map(str, data["provenance"]["selection_seeds"]))

    def fr(x, digits=4):
        return "non disponible" if x is None else f"{x:.{digits}f}".replace(".", ",")

    def f(key):
        return fr(s[key])

    contains = s["theta_ci_contains_zero"]
    interpretation = (
        "L’intervalle contient zéro : à ce niveau, l’analyse ne permet pas d’écarter "
        "une valeur nulle. La majorité éventuelle de valeurs positives ne constitue pas "
        "une preuve d’effet causal." if contains else
        "L’intervalle ne contient pas zéro ; ce constat ne suffit pas à établir la causalité."
        if contains is False else "Aucun intervalle n’est disponible pour interpréter le signe."
    )
    ranking = "\n".join(
        f"| {r['rank']} | {r['components']} | {r['layers']} | {r['n_seeds']} | "
        f"{fr(r['g_logloss'])} | {fr(r['m_logloss'])} | {fr(r['loss'])} | "
        f"{fr(r['stability'])} | {fr(r['score'])} |"
        for r in data["ranking"]
    )
    audit_text = "\n".join(f"- {msg}" for msg in [*audit["errors"][:10], *audit["warnings"]])
    if len(audit["errors"]) > 10:
        audit_text += "\n- Liste intégrale des anomalies dans le résumé JSON."
    status = ("**Rapport partiel :** l’audit a relevé des anomalies. Les statistiques portent sur "
              "les résultats exploitables et ne constituent pas un bilan intégral.\n\n"
              if audit["errors"] else "")
    variance = s["variance_explained_mean"]
    variance_text = fr(100 * variance, 2) + " %" if variance is not None else "non disponible"
    report = f"""# Expérience 07 — QNN, ACP et Double Machine Learning

{status}## Objectif et données

L’objectif est d’estimer, par Double Machine Learning (DML), l’effet de la présence
d’un œdème sur l’issue diagnostique GSM versus GBM, en ajustant pour les variables
radiomiques. Le manifeste indique **{ident['n']} patients** ; le protocole utilise
**12 variables radiomiques**. Le code code le diagnostic en 1 si le nom se termine
par `GSM` (0 sinon), et l’œdème en 1 si `Edema == 'Y'` (0 sinon).

## Méthode

- **Prétraitement et ACP.** Dans le calcul original, pour chaque pli, `common.py`
  ajuste sur l’entraînement une imputation médiane, une standardisation, une ACP
  à SVD complète, puis une mise à l’échelle sur [−π, π] avec écrêtage. Le pli
  tenu à l’écart utilise ces transformations déjà ajustées. Le générateur de ce
  rapport ne charge aucune donnée patient et n’applique aucun prétraitement.
- **QNN.** Un qubit par composante, rotations Y pour encoder les entrées,
  `StronglyEntanglingLayers`, mesure Pauli Z du qubit 0 et conversion en
  probabilité par (1 − ⟨Z₀⟩)/2. Le simulateur PennyLane `lightning.qubit`
  utilise la différentiation adjointe. Les poids sont initialisés par des tirages
  gaussiens centrés (écart-type 0,1) avec la graine de l’évaluation ; Adam minimise
  l’entropie croisée binaire par lot complet, avec écrêtage des probabilités
  à [10⁻⁶, 1 − 10⁻⁶] dans la fonction de coût. Configuration retenue :
  **{s['components']} qubits, {s['layers']} couches,
  {3*s['components']*s['layers']} paramètres par réseau,
  {s['epochs']} époques et taux d’apprentissage {fr(s['lr'], 2)}**.
- **Validation croisée DML.** Le diagnostic g(X) et la propension à l’œdème m(X)
  sont estimés par deux réseaux distincts, sur {ident['folds']} plis stratifiés
  sur l’œdème. Les prédictions hors pli donnent les résidus du diagnostic et
  de l’œdème ; le score DML est la pente de leur régression sans intercept.
  La propension est bornée à [0,01 ; 0,99] avant calcul du résidu. L’erreur
  standard enregistrée provient du score résiduel dans chaque tirage.
- **Bootstrap patient.** Chaque tirage de taille {ident['n']} rééchantillonne avec
  remise les indices patients, avec la graine égale à l’identifiant. Les variables,
  le diagnostic et l’œdème d’un patient sont tirés ensemble. Le rééchantillonnage
  utilise une stratification groupée des plis : toutes les copies d’un patient
  restent dans le même pli. Un tirage requiert au moins cinq patients distincts
  dans chaque classe d’œdème. Les hyperparamètres restent fixes. L’appariement
  des tirages et des plis avec d’autres expériences n’est pas établi ici ; aucun
  contraste apparié historique n’est rapporté.

## Sélection de la configuration

Sur les données d’origine, la sélection a comparé les dimensions ci-dessous, avec
une profondeur fixe et la graine enregistrée **{seeds}**. À chaque graine, la perte
est la moyenne des log-loss du diagnostic et de l’œdème. Le score ajoute à la
perte moyenne son écart-type entre graines ; pour une seule graine, le terme vaut
zéro par convention et ne renseigne pas sur la stabilité. Le rang départage
ensuite par temps moyen, nombre de composantes et profondeur.

| Rang | Composantes | Couches | Graines | Log-loss g | Log-loss m | Perte moyenne | Écart-type | Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{ranking}

![Pertes par configuration](PCA_QNN_SELECTION_COMPARISON.png)

## Résultats bootstrap

| Mesure | Valeur |
| :--- | ---: |
| Itérations attendues / fichiers lus | {s['expected_iterations']} / {s['iterations_found']} |
| Valides / invalides selon l’audit | {s['valid']} / {s['invalid']} |
| Fichiers manquants / lignes avec anomalie / identifiants dupliqués | {s['missing']} / {s['audit_errors']} / {s['duplicate_ids']} |
| θ moyen / médian | {f('theta_mean')} / {f('theta_median')} |
| Écart-type empirique de θ (n − 1) | {f('theta_std_sample')} |
| Erreur standard moyenne / médiane | {f('se_mean')} / {f('se_median')} |
| IC percentile 95 % de θ | [{f('theta_ci_low')} ; {f('theta_ci_high')}] |
| Log-loss diagnostic g : moyenne / médiane | {f('g_logloss_mean')} / {f('g_logloss_median')} |
| Log-loss œdème m : moyenne / médiane | {f('m_logloss_mean')} / {f('m_logloss_median')} |
| Variance expliquée moyenne par l’ACP | {variance_text} |
| θ positif / négatif / nul | {s['theta_positive']} / {s['theta_negative']} / {s['theta_zero']} |

L’intervalle repose sur les quantiles à 2,5 % et 97,5 % avec interpolation
linéaire. La variance expliquée provient de la somme des ratios des composantes
retenues, moyennée dans les plis puis entre les tirages valides. La moyenne des
erreurs standards enregistrées est une statistique distincte de l’écart-type
des θ bootstrap.

![Distribution de θ](PCA_QNN_THETA_DISTRIBUTION.png)

## Interprétation et limites

{interpretation}

L’effectif est faible et le déséquilibre de l’œdème peut limiter la précision
et le recouvrement des propensions. La sélection et le bootstrap partent de la
même cohorte ; l’intervalle est calculé avec la configuration fixée et ne
quantifie pas l’incertitude de sélection. Une interprétation causale suppose
notamment une temporalité et une définition de l’exposition compatibles avec
l’effet visé, l’absence de confusion non mesurée après ajustement, le
recouvrement des propensions et un modèle partiellement linéaire adapté.
Les résultats ne vérifient pas ces hypothèses et ne démontrent ni une
supériorité sur un QNN sans ACP ni un avantage quantique.

## Traçabilité

Sources locales : `common.py`, `select_qnn_pca.py`, `bootstrap_qnn_pca.py`,
`compare_qnn_pca.py` et les sorties enregistrées dans `results/selection/` et
`results/bootstrap/`. Le manifeste indique scikit-learn {ident['sklearn']}
et PennyLane {ident['pennylane']}. Le résumé JSON contient le classement,
les contrôles des valeurs de référence et les SHA-256 des fichiers lus.
Aucun réseau n’a été réentraîné ; aucun ajustement bootstrap n’a été relancé.

{audit_text}
"""
    return report


if __name__ == "__main__":
    sys.exit(main())

