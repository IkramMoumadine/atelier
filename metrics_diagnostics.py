"""
metrics_diagnostics.py
======================
Module complet de métriques et diagnostics pour la prédiction de trafic CNN1D.

Usage :
    from metrics_diagnostics import evaluate_all, plot_all_diagnostics
    results = evaluate_all(y_true, y_pred, y_true_denorm, y_pred_denorm)
    plot_all_diagnostics(y_true, y_pred, y_true_denorm, y_pred_denorm, save_dir="results/cnn1d")
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from scipy import stats
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)
from statsmodels.graphics.tsaplots import plot_acf
import warnings
import os

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# 1. MÉTRIQUES DE RÉGRESSION
# ─────────────────────────────────────────────────────────────

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       label: str = "") -> dict:
    """
    Calcule toutes les métriques de régression.
    y_true / y_pred : 1D arrays (valeurs normalisées OU dénormalisées)
    """
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    evs  = float(1 - np.var(y_true - y_pred) / np.var(y_true))  # explained variance
    med_ae = float(np.median(np.abs(y_true - y_pred)))
    max_err = float(np.max(np.abs(y_true - y_pred)))

    # MAPE (classique) — protégé contre /0
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() > 0 else np.nan

    # SMAPE — symétrique, moins sensible aux 0
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape_vals = np.where(denom == 0, 0, np.abs(y_true - y_pred) / denom)
    smape = float(np.mean(smape_vals) * 100)

    metrics = dict(
        label   = label,
        MSE     = mse,
        RMSE    = rmse,
        MAE     = mae,
        MedAE   = med_ae,
        MaxErr  = max_err,
        MAPE    = mape,
        SMAPE   = smape,
        R2      = r2,
        EVS     = evs,
    )
    return metrics


def print_regression_table(metrics_list: list):
    """Affiche un tableau comparatif de plusieurs jeux de métriques."""
    keys = ["RMSE", "MAE", "MedAE", "MaxErr", "SMAPE", "MAPE", "R2", "EVS"]
    labels = [m["label"] for m in metrics_list]

    col_w = max(14, max(len(l) for l in labels) + 2)
    header = f"{'Métrique':<12}" + "".join(f"{l:>{col_w}}" for l in labels)
    print("\n" + "═" * len(header))
    print("  MÉTRIQUES DE RÉGRESSION")
    print("═" * len(header))
    print(header)
    print("─" * len(header))

    fmt = {
        "RMSE": ".4f", "MAE": ".4f", "MedAE": ".4f",
        "MaxErr": ".4f", "SMAPE": ".2f", "MAPE": ".2f",
        "R2": ".4f", "EVS": ".4f"
    }
    units = {"SMAPE": "%", "MAPE": "%"}

    for k in keys:
        row = f"{k:<12}"
        for m in metrics_list:
            v = m.get(k, np.nan)
            u = units.get(k, "")
            row += f"{v:{fmt[k]}}{u:>{col_w - len(f'{v:{fmt[k]}}') - len(u)}}" if not np.isnan(v) else f"{'N/A':>{col_w}}"
        print(row)
    print("═" * len(header))


# ─────────────────────────────────────────────────────────────
# 2. MÉTRIQUES DE CLASSIFICATION (par seuils de congestion)
# ─────────────────────────────────────────────────────────────

def classify_traffic(values: np.ndarray,
                     thresholds: list = None,
                     labels: list = None) -> np.ndarray:
    """
    Convertit des valeurs continues en classes de trafic.
    Par défaut : 4 classes basées sur les quartiles.
    thresholds : liste de seuils (valeurs dénormalisées) ex: [200, 500, 900]
    labels     : noms des classes ex: ['Faible','Normal','Dense','Saturé']
    """
    values = values.ravel()
    if thresholds is None:
        thresholds = [
            float(np.percentile(values, 25)),
            float(np.percentile(values, 50)),
            float(np.percentile(values, 75)),
        ]
    if labels is None:
        labels = ["Faible", "Normal", "Dense", "Saturé"]

    classes = np.zeros(len(values), dtype=int)
    for i, t in enumerate(thresholds):
        classes[values > t] = i + 1
    return classes, thresholds, labels


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                            thresholds: list = None) -> dict:
    """Métriques de classification après seuillage."""
    y_true_cls, thr, lbl = classify_traffic(y_true, thresholds)
    y_pred_cls, _,   _   = classify_traffic(y_pred, thresholds)

    report = classification_report(
        y_true_cls, y_pred_cls,
        target_names=lbl,
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_true_cls, y_pred_cls)
    direction_acc = float(np.mean(np.sign(np.diff(y_true.ravel())) ==
                                  np.sign(np.diff(y_pred.ravel()))))

    return dict(
        report       = report,
        confusion    = cm,
        labels       = lbl,
        thresholds   = thr,
        direction_acc= direction_acc,
    )


def print_classification_results(cls_metrics: dict):
    """Affiche les résultats de classification."""
    r = cls_metrics["report"]
    thr = cls_metrics["thresholds"]
    labels = cls_metrics["labels"]

    print("\n" + "═" * 55)
    print("  MÉTRIQUES DE CLASSIFICATION (seuils trafic)")
    print(f"  Seuils : {[f'{t:.1f}' for t in thr]}")
    print("═" * 55)
    print(f"  {'Classe':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("─" * 55)
    for lbl in labels:
        if lbl in r:
            p = r[lbl]["precision"]
            rc = r[lbl]["recall"]
            f1 = r[lbl]["f1-score"]
            sup = int(r[lbl]["support"])
            print(f"  {lbl:<10} {p:>10.3f} {rc:>10.3f} {f1:>10.3f} {sup:>10}")
    print("─" * 55)
    print(f"  {'Accuracy':<10} {r['accuracy']:>10.3f}")
    print(f"  {'Macro F1':<10} {r['macro avg']['f1-score']:>10.3f}")
    print(f"  {'Weighted F1':<10} {r['weighted avg']['f1-score']:>10.3f}")
    print(f"\n  Direction accuracy (tendance ↑↓) : {cls_metrics['direction_acc']:.3f}")
    print("═" * 55)


# ─────────────────────────────────────────────────────────────
# 3. ÉVALUATION GLOBALE
# ─────────────────────────────────────────────────────────────

def evaluate_all(y_true_norm, y_pred_norm,
                 y_true_denorm, y_pred_denorm,
                 thresholds=None):
    """
    Lance toutes les métriques et retourne un dict complet.

    Paramètres
    ----------
    y_true_norm / y_pred_norm     : valeurs normalisées [0,1]
    y_true_denorm / y_pred_denorm : valeurs en unité d'origine
    thresholds                    : seuils de classe (unité d'origine)
    """
    # Baseline naïve = décalage d'un pas
    baseline_pred = np.roll(y_true_denorm.ravel(), 1)
    baseline_pred[0] = baseline_pred[1]

    m_norm    = regression_metrics(y_true_norm,    y_pred_norm,    label="CNN1D (norm)")
    m_denorm  = regression_metrics(y_true_denorm,  y_pred_denorm,  label="CNN1D (orig)")
    m_baseline= regression_metrics(y_true_denorm,  baseline_pred,  label="Baseline")

    print_regression_table([m_baseline, m_denorm])

    cls = classification_metrics(y_true_denorm, y_pred_denorm, thresholds)
    print_classification_results(cls)

    return dict(
        regression_norm    = m_norm,
        regression_denorm  = m_denorm,
        regression_baseline= m_baseline,
        classification     = cls,
    )


# ─────────────────────────────────────────────────────────────
# 4. VISUALISATIONS DIAGNOSTICS
# ─────────────────────────────────────────────────────────────

def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure sauvegardée → {path}")


# ── 4a. Scatter plot y_true vs y_pred ────────────────────────
def plot_scatter(y_true, y_pred, save_dir="results/cnn1d"):
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=4, color="#2196F3", label="Prédictions")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="Parfait (y=x)")

    # Régression linéaire
    slope, intercept, r, *_ = stats.linregress(y_true, y_pred)
    x_fit = np.linspace(*lims, 200)
    ax.plot(x_fit, slope * x_fit + intercept, "g-", lw=1.5,
            label=f"Régression (R={r:.3f})")

    ax.set_xlabel("Valeurs réelles")
    ax.set_ylabel("Valeurs prédites")
    ax.set_title("Scatter : réel vs prédit")
    ax.legend(fontsize=8)
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.93, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=10, color="#333")
    _save(fig, f"{save_dir}/scatter_true_vs_pred.png")


# ── 4b. Résidus dans le temps ─────────────────────────────────
def plot_residuals(y_true, y_pred, save_dir="results/cnn1d"):
    residuals = y_pred.ravel() - y_true.ravel()
    idx = np.arange(len(residuals))

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    # Série temporelle des résidus
    axes[0].plot(idx, residuals, lw=0.5, color="#E91E63", alpha=0.7)
    axes[0].axhline(0, color="black", lw=1, ls="--")
    axes[0].fill_between(idx, residuals, 0,
                         where=(residuals > 0), alpha=0.3, color="#F44336", label="Sur-estimation")
    axes[0].fill_between(idx, residuals, 0,
                         where=(residuals < 0), alpha=0.3, color="#2196F3", label="Sous-estimation")
    axes[0].set_title("Résidus dans le temps (y_pred − y_true)")
    axes[0].set_xlabel("Index")
    axes[0].set_ylabel("Résidu")
    axes[0].legend(fontsize=8)

    # Distribution des résidus
    axes[1].hist(residuals, bins=80, color="#9C27B0", edgecolor="none", alpha=0.7)
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 300)
    from scipy.stats import norm as _norm
    axes[1].plot(x, _norm.pdf(x, mu, sigma) * len(residuals) * (residuals.max()-residuals.min())/80,
                 "r-", lw=2, label=f"Gaussienne μ={mu:.3f}, σ={sigma:.3f}")
    axes[1].set_title("Distribution des résidus")
    axes[1].set_xlabel("Résidu")
    axes[1].set_ylabel("Fréquence")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    _save(fig, f"{save_dir}/residuals.png")


# ── 4c. ACF des résidus (autocorrélation) ────────────────────
def plot_residuals_acf(y_true, y_pred, lags=48, save_dir="results/cnn1d"):
    residuals = y_pred.ravel() - y_true.ravel()

    fig, ax = plt.subplots(figsize=(12, 4))
    plot_acf(residuals, lags=lags, ax=ax, color="#FF5722", alpha=0.05)
    ax.set_title(f"Autocorrélation des résidus (lags 0–{lags})\n"
                 "→ Les barres hors zone bleue = structure non capturée par le modèle")
    ax.set_xlabel("Lag (pas de temps)")
    ax.set_ylabel("ACF")
    plt.tight_layout()
    _save(fig, f"{save_dir}/residuals_acf.png")


# ── 4d. Zoom sur 200 points : réel vs prédit ─────────────────
def plot_prediction_zoom(y_true, y_pred, n=200, save_dir="results/cnn1d"):
    y_true = y_true.ravel()[:n]
    y_pred = y_pred.ravel()[:n]
    idx = np.arange(n)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(idx, y_true, label="Réel",    color="#1976D2", lw=1.5)
    ax.plot(idx, y_pred, label="Prédit",  color="#F44336", lw=1.5, ls="--")
    ax.fill_between(idx, y_true, y_pred, alpha=0.15, color="#FF9800")
    ax.set_title(f"Zoom sur les {n} premiers points du test — Réel vs Prédit")
    ax.set_xlabel("Pas de temps")
    ax.set_ylabel("Valeur")
    ax.legend()
    plt.tight_layout()
    _save(fig, f"{save_dir}/prediction_zoom.png")


# ── 4e. Erreur par heure de la journée ────────────────────────
def plot_error_by_hour(y_true, y_pred, timestamps=None, steps_per_hour=6,
                       save_dir="results/cnn1d"):
    """
    steps_per_hour : nombre de pas par heure (ex: 6 si pas = 10 min)
    timestamps     : array datetime64 optionnel ; sinon on reconstruit les heures
    """
    residuals = np.abs(y_pred.ravel() - y_true.ravel())

    if timestamps is not None:
        hours = np.array([t.astype("datetime64[h]").astype(int) % 24
                          for t in timestamps])
    else:
        n = len(residuals)
        hours = (np.arange(n) // steps_per_hour) % 24

    hourly_mae = [residuals[hours == h].mean() if (hours == h).sum() > 0 else np.nan
                  for h in range(24)]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#F44336" if e == max(hourly_mae) else "#42A5F5" for e in hourly_mae]
    bars = ax.bar(range(24), hourly_mae, color=colors, edgecolor="none")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], rotation=45, fontsize=8)
    ax.set_title("MAE moyenne par heure de la journée\n(rouge = heure la plus difficile)")
    ax.set_xlabel("Heure")
    ax.set_ylabel("MAE")
    plt.tight_layout()
    _save(fig, f"{save_dir}/error_by_hour.png")


# ── 4f. Matrice de confusion des classes trafic ───────────────
def plot_confusion_matrix(cls_metrics: dict, save_dir="results/cnn1d"):
    cm = cls_metrics["confusion"]
    labels = cls_metrics["labels"]

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title("Matrice de confusion — Classes trafic")
    plt.tight_layout()
    _save(fig, f"{save_dir}/confusion_matrix.png")


# ── 4g. Q-Q plot des résidus ──────────────────────────────────
def plot_qq(y_true, y_pred, save_dir="results/cnn1d"):
    residuals = y_pred.ravel() - y_true.ravel()

    fig, ax = plt.subplots(figsize=(6, 6))
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax.scatter(osm, osr, s=4, alpha=0.4, color="#3F51B5")
    x_line = np.array([osm.min(), osm.max()])
    ax.plot(x_line, slope * x_line + intercept, "r--", lw=1.5,
            label=f"Droite normale (R={r:.3f})")
    ax.set_title("Q-Q Plot des résidus\n(aligné = distribution normale)")
    ax.set_xlabel("Quantiles théoriques")
    ax.set_ylabel("Quantiles observés")
    ax.legend()
    plt.tight_layout()
    _save(fig, f"{save_dir}/qq_residuals.png")


# ─────────────────────────────────────────────────────────────
# 5. FONCTION PRINCIPALE
# ─────────────────────────────────────────────────────────────

def plot_all_diagnostics(y_true_norm, y_pred_norm,
                         y_true_denorm, y_pred_denorm,
                         timestamps=None,
                         steps_per_hour=6,
                         thresholds=None,
                         save_dir="results/cnn1d"):
    """
    Lance tous les graphiques de diagnostic.

    Paramètres
    ----------
    y_true_norm / y_pred_norm     : arrays normalisés [0,1]
    y_true_denorm / y_pred_denorm : arrays en unité d'origine
    timestamps   : optionnel, array datetime64 pour l'axe temporel
    steps_per_hour : pas de temps par heure (défaut 6 = données 10 min)
    thresholds   : seuils pour les classes trafic (unité d'origine)
    save_dir     : dossier de sauvegarde
    """
    print(f"\n{'─'*50}")
    print("  GÉNÉRATION DES DIAGNOSTICS")
    print(f"{'─'*50}")

    results = evaluate_all(y_true_norm, y_pred_norm,
                           y_true_denorm, y_pred_denorm,
                           thresholds=thresholds)

    plot_scatter(y_true_denorm, y_pred_denorm, save_dir)
    plot_residuals(y_true_denorm, y_pred_denorm, save_dir)
    plot_residuals_acf(y_true_denorm, y_pred_denorm, lags=48, save_dir=save_dir)
    plot_prediction_zoom(y_true_denorm, y_pred_denorm, n=200, save_dir=save_dir)
    plot_error_by_hour(y_true_denorm, y_pred_denorm,
                       timestamps=timestamps,
                       steps_per_hour=steps_per_hour,
                       save_dir=save_dir)
    plot_confusion_matrix(results["classification"], save_dir)
    plot_qq(y_true_denorm, y_pred_denorm, save_dir)

    print(f"\n✅ Tous les diagnostics sauvegardés dans '{save_dir}/'")
    return results


# ─────────────────────────────────────────────────────────────
# INTÉGRATION DANS main.py — EXEMPLE
# ─────────────────────────────────────────────────────────────
"""
Ajoute ces lignes à la fin de ton ÉTAPE 8 dans main.py :

    from metrics_diagnostics import plot_all_diagnostics

    # y_pred et y_true sont tes arrays de test (shape: [N] ou [N,1])
    # inverse de la normalisation MinMax :
    #   y_true_denorm = y_true_norm * (max_val - min_val) + min_val

    plot_all_diagnostics(
        y_true_norm    = y_true_test,          # normalisé
        y_pred_norm    = y_pred_test,          # normalisé
        y_true_denorm  = y_true_test_denorm,   # unité d'origine
        y_pred_denorm  = y_pred_test_denorm,   # unité d'origine
        steps_per_hour = 6,                    # adapter selon tes données
        save_dir       = "results/cnn1d",
    )
"""