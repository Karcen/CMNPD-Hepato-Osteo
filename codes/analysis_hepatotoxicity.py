import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns 
from pathlib import Path
from scipy import stats
from scipy.optimize import curve_fit
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp

warnings.filterwarnings("ignore")

# ────────────────────────────────────────────────────────────
# 0. Global Settings
# ────────────────────────────────────────────────────────────
ALPHA = 0.05
DATA_DIR = Path(".")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

COLORS = {
    "Ethanol": "#E74C3C",
    "Astaxanthin": "#2ECC71",
    "DMSO_ctrl": "#95A5A6",
    "Blank_ctrl": "#BDC3C7",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
})

# ────────────────────────────────────────────────────────────
# 1. Data Loading (ONLY morphology)
# ────────────────────────────────────────────────────────────
def load_data():
    morphology = pd.read_csv(DATA_DIR / "morphology_data.csv")

    def add_group(df):
        df = df.copy()
        df["group"] = df["compound"].astype(str) + "_" + df["concentration_label"].astype(str)
        return df

    morphology = add_group(morphology)
    return morphology

# ────────────────────────────────────────────────────────────
# 2. Survival & LC50 Analysis
# ────────────────────────────────────────────────────────────
def probit_func(x, a, b):
    from scipy.stats import norm
    return norm.cdf(a + b * np.log(x + 1e-9))

def calc_lc50_probit(df_compound, compound_name):
    df = df_compound.dropna(subset=["concentration_value", "survival_rate"])
    if df.empty or df["concentration_value"].nunique() < 3:
        print(f"  [{compound_name}] Insufficient data, skip LC50 calculation")
        return None

    conc = df["concentration_value"].values.astype(float)
    mort = 1 - df["survival_rate"].values / 100

    try:
        popt, pcov = curve_fit(probit_func, conc, mort, maxfev=5000)
        lc50 = np.exp(-popt[0] / popt[1])

        rng = np.random.default_rng(42)
        lc50_boot = []
        for _ in range(2000):
            idx = rng.choice(len(conc), len(conc), replace=True)
            try:
                po, _ = curve_fit(probit_func, conc[idx], mort[idx], maxfev=2000)
                lc50_boot.append(np.exp(-po[0] / po[1]))
            except Exception:
                pass
        ci_lo, ci_hi = np.percentile(lc50_boot, [2.5, 97.5])
        print(f"  [{compound_name}] LC50 = {lc50:.4f}  95%CI [{ci_lo:.4f}, {ci_hi:.4f}]")
        return {"lc50": lc50, "ci_lo": ci_lo, "ci_hi": ci_hi, "popt": popt}
    except Exception as e:
        print(f"  [{compound_name}] Probit fitting failed: {e}")
        return None

def plot_dose_response(df_morph, lc50_results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    compounds = ["Ethanol", "Astaxanthin"]

    for ax, cpd in zip(axes, compounds):
        df_c = df_morph[df_morph["compound"] == cpd].copy()
        if df_c.empty:
            continue
        grp = df_c.groupby("concentration_value")["survival_rate"].agg(["mean", "std"])
        mort_mean = 1 - grp["mean"] / 100
        mort_std  = grp["std"] / 100

        ax.errorbar(grp.index, mort_mean, yerr=mort_std,
                    fmt="o", color=COLORS.get(cpd, "gray"),
                    capsize=4, label="Observed")

        res = lc50_results.get(cpd)
        if res:
            x_fit = np.linspace(grp.index.min() * 0.5, grp.index.max() * 1.5, 300)
            y_fit = probit_func(x_fit, *res["popt"])
            ax.plot(x_fit, y_fit, "-", color=COLORS.get(cpd, "gray"), label="Probit fit")
            ax.axvline(res["lc50"], color="red", linestyle="--", linewidth=1,
                       label=f"LC50 = {res['lc50']:.3f}")
            ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)

        ax.set_xlabel("Concentration")
        ax.set_ylabel("Mortality Rate")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dose_response_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  [Plot] dose_response_curves.pdf saved")

# ────────────────────────────────────────────────────────────
# 3. Statistics Tools
# ────────────────────────────────────────────────────────────
def normality_test(values):
    if len(values) < 3:
        return False
    stat, p = stats.shapiro(values)
    return p > ALPHA

def compare_groups(df, value_col, group_col="group", control="DMSO_ctrl", compound=None):
    ctrl_vals = df[df[group_col] == control][value_col].dropna().values
    if compound:
        df_cpd = df[df["compound"] == compound]
    else:
        df_cpd = df

    treat_groups = [g for g in df_cpd[group_col].unique() if g != control]
    results = []

    use_param = normality_test(ctrl_vals)
    for grp in treat_groups:
        trt_vals = df_cpd[df_cpd[group_col] == grp][value_col].dropna().values
        if len(trt_vals) < 2:
            continue
        use_param_grp = normality_test(trt_vals)
        param = use_param and use_param_grp

        if param:
            stat, p = stats.ttest_ind(ctrl_vals, trt_vals)
            test_used = "t-test"
        else:
            stat, p = stats.mannwhitneyu(ctrl_vals, trt_vals, alternative="two-sided")
            test_used = "Mann-Whitney"

        results.append({
            "group": grp,
            "n": len(trt_vals),
            "median": np.median(trt_vals),
            "p_raw": p,
            "test": test_used,
        })

    if not results:
        return pd.DataFrame()

    res_df = pd.DataFrame(results)
    _, p_adj, _, _ = multipletests(res_df["p_raw"], method="bonferroni")
    res_df["p_adj"] = p_adj
    res_df["sig"] = res_df["p_adj"].apply(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    )
    return res_df

# ────────────────────────────────────────────────────────────
# 4. Morphology Score Analysis (ONLY)
# ────────────────────────────────────────────────────────────
def analyze_morphology(df_morph):
    print("\n========== Liver Morphology Score Analysis ==========")
    groups_data = {g: df_morph[df_morph["group"] == g]["liver_morphology_score"].dropna().values
                   for g in df_morph["group"].unique()}

    stat, p_kw = stats.kruskal(*groups_data.values())
    print(f"  Kruskal-Wallis H = {stat:.3f}, p = {p_kw:.4f}")

    df_dunn = sp.posthoc_dunn(df_morph, val_col="liver_morphology_score",
                               group_col="group", p_adjust="bonferroni")
    print("  Dunn test (corrected):")
    print(df_dunn.round(4).to_string())

    # 绘图
    fig, ax = plt.subplots(figsize=(7, 4))
    order = ["Blank_ctrl", "DMSO_ctrl"] + [g for g in df_morph["group"].unique()
                                           if g not in ("Blank_ctrl", "DMSO_ctrl")]

    palette = {g: COLORS.get(k, "#7F8C8D") for g in order for k in COLORS if k in g}
    sns.boxplot(data=df_morph, x="group", y="liver_morphology_score",
                order=order, ax=ax, palette=palette)

    ax.set_xlabel("Group")
    ax.set_ylabel("Liver Morphology Score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "morphology_score_boxplot.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  [Plot] morphology_score_boxplot.pdf saved")
    return df_dunn

# ────────────────────────────────────────────────────────────
# 5. Single-Endpoint Judgment & Model Validation
# ────────────────────────────────────────────────────────────
def single_endpoint_judgment(df_morph):
    results = []
    for cpd in ["Ethanol", "Astaxanthin"]:
        groups = [g for g in df_morph["group"].unique() if cpd in str(g)]
        for grp in groups:
            scores = df_morph[df_morph["group"] == grp]["liver_morphology_score"].dropna()
            pos = int(np.median(scores) >= 2) if len(scores) > 0 else 0
            results.append({
                "compound": cpd,
                "group": grp,
                "morphology": "+" if pos else "-",
                "judgment": "Positive" if pos else "Negative"
            })
    return pd.DataFrame(results)

def model_validation(comp_df):
    pred = {"Ethanol": True, "Astaxanthin": False}
    print("\n========== Model Validation ==========")
    match = 0
    for cpd in ["Ethanol", "Astaxanthin"]:
        exp = (comp_df[comp_df["compound"] == cpd]["judgment"] == "Positive").any()
        m = pred[cpd] == exp
        match += m
        print(f"  {cpd}: Model={'Toxic' if pred[cpd] else 'Non-toxic'}, Exp={'Toxic' if exp else 'Non-toxic'}, {'✓ Match' if m else '✗ Mismatch'}")
    acc = match / len(pred) * 100
    print(f"\nValidation Accuracy: {match}/{len(pred)} = {acc:.1f}%")
    return acc

# ────────────────────────────────────────────────────────────
# 6. Main
# ────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Zebrafish Hepatotoxicity — Morphology Only Analysis")
    print("=" * 60)

    try:
        df_morph = load_data()
        print("Data loaded: morphology_data.csv")
    except FileNotFoundError:
        print("[Error] morphology_data.csv not found!")
        return

    # Survival & LC50
    print("\n========== Survival & LC50 ==========")
    lc50_results = {}
    for cpd in ["Ethanol", "Astaxanthin"]:
        res = calc_lc50_probit(df_morph[df_morph["compound"] == cpd], cpd)
        if res:
            lc50_results[cpd] = res
    plot_dose_response(df_morph, lc50_results)

    # Morphology analysis
    analyze_morphology(df_morph)

    # Judgment & validation
    comp_df = single_endpoint_judgment(df_morph)
    print("\nSingle-endpoint judgment:")
    print(comp_df.to_string(index=False))
    model_validation(comp_df)

    # Save summary
    comp_df.to_excel("morphology_summary.xlsx", index=False)
    print("\nSummary saved: morphology_summary.xlsx")
    print("\nAll done! Figures saved to figures/")

if __name__ == "__main__":
    main()
