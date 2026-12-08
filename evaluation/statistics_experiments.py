"""Reproduce the statistical analyses in docs/statistics_plan_zh.md."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats

from recommendation.recommendation_common import ASPECTS, SCORE_COLS, WEIGHT_COLS, ndcg_at_k, write_json


SOURCE = Path("output/recommendation")
REPRO = Path("output/reproduction")
OUTPUT = Path("output/statistics")
SEED = 20261201
BOOTSTRAPS = 5000
PRIMARY = ["Cleanliness", "Location", "Service", "Facilities"]


def read(path):
    return pd.read_csv(path, dtype={"listing_id": "string", "case_id": "string"}, encoding="utf-8-sig")


def save(frame, folder, name):
    frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def save_plot(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=150)
    plt.close(fig)


def ranking_experiment(folder):
    original = read(REPRO / "drive_models" / "ndcg_by_case.csv")
    frozen = read(REPRO / "frozen_bert" / "ndcg_by_case.csv")
    keys = ["case_id", "k"]
    saved_bert = original[original.method == "bert"].set_index(keys).ndcg.sort_index()
    frozen_run_bert = frozen[frozen.method == "bert"].set_index(keys).ndcg.sort_index()
    pd.testing.assert_series_equal(saved_bert, frozen_run_bert, check_exact=False)
    combined = pd.concat([original, frozen[frozen.method == "bert_frozen"]], ignore_index=True)
    cases = combined.pivot(index=["case_id", "k"], columns="method", values="ndcg").reset_index()
    methods = ["rating", "tfidf", "bert_frozen", "bert"]
    if cases[methods].isna().any().any() or set(cases.groupby("k").size()) != {20}:
        raise ValueError("Expected four methods on the same 20 cases at each K")
    save(cases, folder, "by_case")
    save(combined.groupby(["k", "method"]).ndcg.agg(["mean", "std", "count"]).reset_index(), folder, "summary")
    primary = [("tfidf", "rating"), ("bert", "rating")]
    model_pairs = list(combinations(["bert", "bert_frozen", "tfidf"], 2))
    rows = []
    omnibus = []
    for k, group in cases.groupby("k"):
        result = stats.friedmanchisquare(group.tfidf, group.bert_frozen, group.bert)
        omnibus.append(dict(k=k, n=len(group), statistic=result.statistic, p=result.pvalue))
        indices = np.random.default_rng(SEED).integers(len(group), size=(BOOTSTRAPS, len(group)))
        for a, b in primary + model_pairs + [("bert_frozen", "rating")]:
            diff = (group[a] - group[b]).to_numpy()
            main = k == 5 and (a, b) in primary
            family = "planned_primary" if main else "three_models" if (a, b) in model_pairs else "rating_secondary"
            low, high = np.quantile(diff[indices].mean(axis=1), [.025, .975])
            nonzero = ~np.isclose(diff, 0, atol=1e-12, rtol=0)
            rows.append(dict(k=k, a=a, b=b, family=family, n=len(diff), mean_difference=diff.mean(),
                             wins=int(((diff > 0) & nonzero).sum()), ties=int((~nonzero).sum()),
                             losses=int(((diff < 0) & nonzero).sum()), ci_low=low, ci_high=high,
                             t_p=stats.ttest_1samp(diff, 0, alternative="greater" if main else "two-sided").pvalue,
                             wilcoxon_p=stats.wilcoxon(diff).pvalue if nonzero.any() else 1.0,
                             min_difference=diff.min(), max_difference=diff.max()))
    comparisons = pd.DataFrame(rows)
    comparisons["holm_p"] = comparisons.groupby(["k", "family"]).t_p.transform(holm)
    save(comparisons, folder, "paired_tests")
    save(pd.DataFrame(omnibus), folder, "friedman_three_models")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, (5, 10)):
        for rank in cases.loc[cases.k == k, methods].to_numpy():
            ax.plot(methods, rank, color="slategray", alpha=.18)
        ax.plot(methods, cases.loc[cases.k == k, methods].mean(), "o-", color="darkgreen")
        ax.set(ylabel="NDCG", title=f"Case scores and means at K={k}")
    save_plot(fig, folder, "ndcg_by_method")
    fig, ax = plt.subplots(figsize=(9, 4))
    sample = cases[cases.k == 5]
    for a, b in primary:
        ax.plot(sample.case_id, sample[a] - sample[b], "o-", label=f"{a} - {b}")
    ax.axhline(0, color="black", linewidth=.7)
    ax.tick_params(axis="x", labelrotation=60)
    ax.set_ylabel("Paired NDCG@5 difference")
    ax.legend()
    save_plot(fig, folder, "paired_differences")


def fit_stars(frame, aspects):
    columns = [SCORE_COLS[a] for a in aspects]
    scores = frame[columns]
    z = (scores - scores.mean()) / scores.std(ddof=1)
    x = np.column_stack([np.ones(len(frame)), z])
    y = frame.rating.to_numpy()
    n, p = x.shape
    if n <= p or np.linalg.matrix_rank(x) != p:
        raise ValueError("Insufficient independent observations for OLS")
    bread = np.linalg.inv(x.T @ x)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = x @ beta
    err = y - fitted
    sse = err @ err
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    weighted = x * (err / (1 - leverage))[:, None]
    covariance = bread @ weighted.T @ weighted @ bread
    se = np.sqrt(np.diag(covariance))
    p_values = 2 * stats.t.sf(np.abs(beta / se), n - p)
    critical = stats.t.ppf(.975, n - p)
    cooks = err**2 * leverage / (p * sse / (n - p) * (1 - leverage)**2)
    r2 = 1 - sse / np.sum((y - y.mean())**2)
    joint_f = beta[1:] @ np.linalg.solve(covariance[1:, 1:], beta[1:]) / len(aspects)
    rows = []
    for i, aspect in enumerate(aspects, 1):
        reduced = np.delete(x, i, axis=1)
        residual = y - reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
        reduced_sse = residual @ residual
        rows.append(dict(aspect=aspect, beta=beta[i], hc3_se=se[i], ci_low=beta[i] - critical * se[i],
                         ci_high=beta[i] + critical * se[i], p=p_values[i],
                         partial_r2=(reduced_sse - sse) / reduced_sse,
                         vif=bread[i, i] * (z.iloc[:, i - 1] ** 2).sum()))
    coefficients = pd.DataFrame(rows)
    coefficients["holm_p"] = holm(coefficients.p)
    diagnostics = frame[["listing_id", "rating"]].assign(fitted=fitted, residual=err, leverage=leverage, cooks=cooks)
    return coefficients, dict(n=n, r2=r2, adjusted_r2=1-(1-r2)*(n-1)/(n-p),
                              hc3_joint_f=joint_f, hc3_joint_p=stats.f.sf(joint_f, p-1, n-p)), diagnostics, z


def star_experiment(folder):
    listings = read(SOURCE / "selected_listings.csv")[["listing_id", "rating"]]
    profiles = {model: read(SOURCE / f"profiles_{model}.csv") for model in ("bert", "tfidf")}
    data = {model: listings.merge(profile, on="listing_id", validate="one_to_one") for model, profile in profiles.items()}

    def complete(model, aspects, minimum):
        subset = data[model]
        cols = [SCORE_COLS[a] for a in aspects]
        counts = [col.replace("_score", "_opinion_count") for col in cols]
        return subset[subset[counts].ge(minimum).all(axis=1)].dropna(subset=["rating", *cols])

    sample = complete("bert", PRIMARY, 1)
    coefficients, summary, diagnostics, z = fit_stars(sample, PRIMARY)
    save(data["bert"].merge(z.add_prefix("z_").assign(listing_id=sample.listing_id), on="listing_id", how="left")
         .assign(included=lambda df: df.listing_id.isin(sample.listing_id)), folder, "listing_analysis")
    save(coefficients, folder, "ols_hc3")
    save(diagnostics, folder, "diagnostics")
    write_json(folder / "ols_summary.json", summary)
    fields = ["rating"] + [SCORE_COLS[a] for a in ASPECTS]
    save(sample[fields].describe().T.rename_axis("field").reset_index(), folder, "descriptive")
    coverage = [{"aspect": a, "with_opinions": len(complete("bert", [a], 1)),
                 "without_opinions": len(listings) - len(complete("bert", [a], 1))} for a in ASPECTS]
    save(pd.DataFrame(coverage), folder, "aspect_coverage")
    columns = [SCORE_COLS[a] for a in PRIMARY]
    corr = sample[columns].corr(method="spearman")
    save(corr.rename_axis("aspect").reset_index(), folder, "aspect_correlations")

    draws = np.random.default_rng(SEED).integers(len(sample), size=(BOOTSTRAPS, len(sample)))
    correlations = []
    y = sample.rating.to_numpy()
    for a, col in zip(PRIMARY, columns):
        x = sample[col].to_numpy()
        result = stats.spearmanr(x, y)
        rx, ry = (stats.rankdata(array[draws], axis=1) for array in (x, y))
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        bootstrap = (rx * ry).sum(axis=1) / np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
        ci = np.nanquantile(bootstrap, [.025, .975])
        correlations.append(dict(aspect=a, n=len(sample), rho=result.statistic, p=result.pvalue, ci_low=ci[0], ci_high=ci[1]))
    correlation = pd.DataFrame(correlations)
    correlation["holm_p"] = holm(correlation.p)
    save(correlation, folder, "spearman")

    common = set(sample.listing_id) & set(complete("tfidf", PRIMARY, 1).listing_id)
    extended = PRIMARY + ["Quietness", "Value"]
    six = complete("bert", extended, 1)
    variants = [
        ("bert_common", sample[sample.listing_id.isin(common)], PRIMARY),
        ("tfidf_common", data["tfidf"][data["tfidf"].listing_id.isin(common)], PRIMARY),
        ("bert_minimum_three", complete("bert", PRIMARY, 3), PRIMARY),
        ("bert_four_on_six_sample", six, PRIMARY),
        ("bert_six", six, extended),
        ("bert_without_highest_cook", sample.drop(index=diagnostics.cooks.idxmax()), PRIMARY),
    ]
    sensitivity = []
    for label, frame, aspects in variants:
        coef, measures, _, _ = fit_stars(frame, aspects)
        sensitivity.append(coef.assign(variant=label, n=measures["n"], r2=measures["r2"], adjusted_r2=measures["adjusted_r2"]))
    save(pd.concat(sensitivity, ignore_index=True), folder, "sensitivity")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].hist(y, bins=14)
    axes[0, 0].set(title="Overall Airbnb stars", xlabel="Stars", ylabel="Listings")
    for ax, col, a in zip(axes.flat[1:5], columns, PRIMARY):
        ax.scatter(sample[col], y, alpha=.55)
        ax.set(xlabel=a, ylabel="Stars")
    heat = axes[1, 2].imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[1, 2].set_xticks(range(4), PRIMARY, rotation=30)
    axes[1, 2].set_yticks(range(4), PRIMARY)
    fig.colorbar(heat, ax=axes[1, 2])
    save_plot(fig, folder, "stars_and_aspects")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].scatter(diagnostics.fitted, diagnostics.residual, alpha=.6)
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set(xlabel="Fitted rating", ylabel="Residual")
    stats.probplot(diagnostics.residual, plot=axes[1])
    axes[2].stem(np.arange(len(diagnostics)), diagnostics.cooks)
    axes[2].axhline(4 / len(diagnostics), color="gray", linestyle="--")
    axes[2].set(xlabel="Listing row", ylabel="Cook's distance")
    save_plot(fig, folder, "ols_diagnostics")


def ranking_ablation(folder):
    cases = read(SOURCE / "preference_cases.csv").set_index("case_id")
    labels = read(REPRO / "drive_models" / "relevance_labels.csv")
    candidates = read(SOURCE / "evaluation_candidates.csv").merge(
        labels[["case_id", "listing_id", "relevance"]], on=["case_id", "listing_id"], how="outer",
        validate="one_to_one", indicator=True,
    )
    if (candidates._merge != "both").any() or candidates.relevance.isna().any():
        raise ValueError("Relevance must cover exactly the fixed candidate pool")
    paths = {"tfidf": SOURCE / "profiles_tfidf.csv", "bert": SOURCE / "profiles_bert.csv",
             "bert_frozen": REPRO / "frozen_bert" / "profiles_bert_frozen.csv"}
    archived = pd.concat([read(SOURCE / "recommendation_rankings.csv").query("method in ['tfidf', 'bert']"),
                          read(REPRO / "frozen_bert" / "recommendation_rankings.csv").query("method == 'bert_frozen'")])
    rows = []
    for model, path in paths.items():
        profiles = read(path).set_index("listing_id")
        for case, group in candidates.groupby("case_id"):
            ratings = group.set_index("listing_id").relevance
            columns = list(SCORE_COLS.values())
            scores = profiles.loc[ratings.index, columns]
            weights = cases.loc[case, list(WEIGHT_COLS.values())].set_axis(columns)

            def rank(weight):
                # Sum in the same aspect order used by the original ranker.
                weighted = sum(scores[col] * weight[col] for col in columns) / sum(weight)
                return weighted.sort_index().sort_values(ascending=False, kind="stable").index

            base = rank(weights)
            expected = archived[(archived.method == model) & (archived.case_id == case)].sort_values("rank")
            if list(base) != expected.listing_id.tolist():
                raise ValueError(f"Baseline ranking mismatch: {model}, {case}")
            gold = ratings.tolist()
            base_ndcg = ndcg_at_k(ratings.loc[base].tolist(), gold, 5)
            for aspect in ASPECTS:
                changed = weights.copy()
                changed[SCORE_COLS[aspect]] = 0
                alternative = rank(changed)
                positions = pd.Series(np.arange(len(base)), index=base)
                delta = ndcg_at_k(ratings.loc[alternative].tolist(), gold, 5) - base_ndcg
                rows.append(dict(model=model, case_id=case, aspect=aspect,
                                 mean_rank_shift=np.abs(positions.loc[alternative] - np.arange(len(base))).mean(),
                                 top5_replaced=5-len(set(base[:5]) & set(alternative[:5])),
                                 top1_changed=int(base[0] != alternative[0]), ndcg5_delta=delta))
    detailed = pd.DataFrame(rows)
    save(detailed, folder, "ablation_by_case")
    summary = detailed.groupby(["model", "aspect"], sort=False).agg(
        mean_rank_shift=("mean_rank_shift", "mean"), mean_top5_replaced=("top5_replaced", "mean"),
        top1_change_rate=("top1_changed", "mean"), mean_ndcg5_delta=("ndcg5_delta", "mean"),
    ).reset_index()
    save(summary, folder, "ablation_summary")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in zip(
            axes, ("mean_rank_shift", "mean_ndcg5_delta"),
            ("Average absolute rank movement", "Change in NDCG@5 after removal")):
        summary.pivot(index="aspect", columns="model", values=metric).reindex(ASPECTS).plot.bar(ax=ax, rot=30)
        ax.set(xlabel="", title=title)
        ax.axhline(0, color="black", linewidth=.7)
    save_plot(fig, folder, "ablation_effects")


def main():
    one, two = (OUTPUT / f"experiment_{i}" for i in (1, 2))
    for folder in (one, two):
        folder.mkdir(parents=True, exist_ok=True)
    ranking_experiment(one)
    star_experiment(two)
    ranking_ablation(two)
    inputs = [
        SOURCE / name for name in ("selected_listings.csv", "profiles_bert.csv", "profiles_tfidf.csv",
                                  "preference_cases.csv", "evaluation_candidates.csv", "recommendation_rankings.csv")
    ] + [
        REPRO / "drive_models" / name for name in ("ndcg_by_case.csv", "relevance_labels.csv")
    ] + [
        REPRO / "frozen_bert" / name for name in ("ndcg_by_case.csv", "profiles_bert_frozen.csv", "recommendation_rankings.csv")
    ]
    write_json(OUTPUT / "run_metadata.json", dict(seed=SEED, bootstrap=BOOTSTRAPS,
               python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
               scipy=scipy.__version__, matplotlib=matplotlib.__version__,
               sha256={str(path): sha256(path.read_bytes()).hexdigest() for path in inputs}))


if __name__ == "__main__":
    main()
