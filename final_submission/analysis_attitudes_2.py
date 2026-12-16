"""
Supporting analyses for the attitudes paper (run after analysis_attitudes.py).

    python3 analysis_attitudes_2.py   # -> output/attitudes/9_*.csv ... 15_*.csv, report_2.txt

Same data preparation and svy design as analysis_attitudes.py.
"""
import math
import warnings
import scf_survey
import numpy as np
import pandas as pd
import svy
from analysis_attitudes import prepare, gaps, holm, show, say, REPORT, OUT, ind, CONTROLS
from scf_survey import _sample

warnings.filterwarnings("ignore")


def by(s, d, y, g, where=None, mask=None):
    """Weighted % (SE) and unweighted n of indicator y within levels of g."""
    t = s.estimation.mean(y, by=g, where=where, drop_nulls=True).to_polars().to_pandas()
    m = d[y].notna() & d[g].notna() & (True if mask is None else mask)
    n = d[m].groupby(g).size()
    t["n"] = t[g].map(n).fillna(0).astype(int)
    return pd.DataFrame(dict(outcome=y, group=g, level=t[g], pct=100 * t.est, se=100 * t.se, n=t.n))


def dist(s, d, var, g, top=8, drop=()):
    """Distribution of a labelled variable within levels of g (svy means of indicators)."""
    levels = [v for v in d[var].value_counts().index if v not in drop][:top]
    out = []
    ok = ~d[var].isin(list(drop)) & d[var].notna()
    for lv in levels:
        d["_i"] = (d[var] == lv).astype(float).where(ok)
        t = by(_sample(d, "weight"), d, "_i", g)
        t["answer"] = lv
        out.append(t)
    r = pd.concat(out)
    return r.pivot(index="answer", columns="level", values="pct").loc[levels].round(1), int(ok.sum())


def odds(d, y, terms, controls, keep):
    """Odds ratios (95% range, p) for `keep` from a weighted logistic regression of y."""
    m = _sample(d, "weight").glm.fit(y, x=terms + [svy.Cat(c, ref=r) for c, r in controls], family="binomial", drop_nulls=True)
    t = m.to_polars().to_pandas().set_index("term")
    used = d.dropna(subset=[y] + terms + [c for c, _ in controls])
    return "; ".join(f"{k} OR {np.exp(t.est[k]):.2f} [{np.exp(t.est[k] - 1.96 * t.se[k]):.2f}, {np.exp(t.est[k] + 1.96 * t.se[k]):.2f}] p={t.p_value[k]:.4f}"
                     for k in keep) + f" ({len(t)} terms, {int(used[y].sum())} cases of the outcome in {len(used)} units)"


def main():
    d = prepare()
    rs = d["sex_respondent"].where(d["sex_respondent"].isin(["male", "female"]))
    d["speaker"] = np.select(
        [(d.sex2 == "male") & (rs == "male"), (d.sex2 == "male") & (rs == "female"), (d.sex2 == "female")],
        ["man answering, male-headed unit", "woman answering, male-headed unit", "woman heading her own unit"], default=None)
    d["speaker"] = d["speaker"].where(d["speaker"].notna(), None)
    d["middle_times_ahead"] = ind(d.times_next_12_months, ["middle position"])
    d["liq3"] = pd.cut(d.liquid_assets, [-1, 0, 499, 1e12], labels=["none", "$1-499", "$500 or more"]).astype(object)
    d["inc_up_25"] = (d.income_1949_vs_1948 == "much larger in 1949 (+25% or more)")
    d["price_exp"] = d.prices_expected_1950.where(d.prices_expected_1950.isin(
        ["prices will go down", "stay about the same", "prices will go up"]))
    s = _sample(d, "weight")
    say("SUPPORTING ANALYSES (svy, weights only)")

    say("", "9. OUTLOOK FOR THE NEXT 12 MONTHS BY WHO WAS SPEAKING (% of ascertained answers)")
    parts = [by(s, d, y, "speaker") for y in ["good_times_ahead", "middle_times_ahead", "bad_times_ahead", "dk_times_ahead"]]
    t = pd.concat(parts); t.to_csv(f"{OUT}/9_outlook_by_speaker.csv", index=False)
    for lv in t.level.unique():
        r = t[t.level == lv]
        say(f"  {lv:36s} n={r.n.iloc[0]:<5d} " + "  ".join(f"{o.split('_')[0]} {p:4.1f} ({e:.1f})" for o, p, e in zip(r.outcome, r.pct, r.se)))

    say("", "10. MALE-HEADED UNITS: HOW OFTEN A WOMAN ANSWERED, BY TYPE OF UNIT")
    mh = d.sex2 == "male"
    d["wa_mh"] = d.woman_answered.where(mh)
    s = _sample(d, "weight")
    parts = []
    for g in ["inc3", "age_head", "occupation_group", "place_size", "married"]:
        t = by(s, d, "wa_mh", g); parts.append(t)
        say(f"  by {g}: " + "; ".join(f"{l}: {p:.0f}% (n={n})" for l, p, n in zip(t.level, t.pct, t.n) if n >= 30))
    pd.concat(parts).to_csv(f"{OUT}/10_who_answered.csv", index=False)

    say("", "11. INSECURITY BY LIQUID ASSETS AND SEX OF HEAD")
    d["sex_liq"] = np.where(d.sex2.notna() & d.liq3.notna(), d.sex2.astype(str) + " head | " + d.liq3.astype(str), None)
    s = _sample(d, "weight")
    parts = []
    for y in ["insecure", "very_insecure", "good_times_ahead", "any_dk"]:
        t = by(s, d, y, "sex_liq"); parts.append(t)
        say(f"  {y}: " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))
    pd.concat(parts).to_csv(f"{OUT}/11_insecurity_by_liquid_assets.csv", index=False)
    for lq in ["none", "$1-499", "$500 or more"]:
        g = gaps(s, d, "sex2", "female", "male", ["very_insecure", "insecure"], where=svy.col("liq3") == lq, mask=d.liq3 == lq, label=lq)
        show(g, "female", "male", f"   liquid assets {lq}: female minus male head")
    t = by(s, d, "insecure", "liq3"); say("  all units, insecure by liquid assets: " + "; ".join(f"{l}: {p:.1f} ({e:.1f})" for l, p, e in zip(t.level, t.pct, t.se)))
    t = by(s, d, "very_insecure", "liq3"); say("  all units, very insecure by liquid assets: " + "; ".join(f"{l}: {p:.1f} ({e:.1f})" for l, p, e in zip(t.level, t.pct, t.se)))
    t = by(s, d, "insecure", "income_1949_class"); say("  all units, insecure by income class: " + "; ".join(f"{l}: {p:.0f}" for l, p in zip(t.level, t.pct)))

    say("", "12. REASONS GIVEN (first reason; % of those giving a codable reason), by sex of head")
    blanks = ("no reason / no second reason", "not ascertained", "none / no second reason", "no second frame of reference")
    for var, title in [("times_next_reason_1", "why times will be good or bad"), ("security_frame_1", "what security depends on"),
                       ("fin_change_reason_1", "why better or worse off")]:
        tab, n = dist(s, d, var, "sex2", drop=blanks)
        blank = 100 * np.average(d[var].isin(blanks)[d.sex2 == "female"], weights=d.weight[d.sex2 == "female"]), \
            100 * np.average(d[var].isin(blanks)[d.sex2 == "male"], weights=d.weight[d.sex2 == "male"])
        say(f"  {title} ({var}); no codable reason: female {blank[0]:.0f}%, male {blank[1]:.0f}%; n with reason = {n}")
        say(tab.to_string())
        tab.to_csv(f"{OUT}/12_reasons_{var}.csv")

    say("", "13. PROFILES (weighted)")
    rows = []
    for g in ["sex2"]:
        for lv in d[g].dropna().unique():
            w = svy.col(g) == lv
            sub = d[d[g] == lv]
            r = dict(group=lv, n=len(sub))
            r["median_income_1949"] = s.estimation.median("income_1949_neg0", where=w, drop_nulls=True).to_polars()["est"][0]
            r["mean_income_1949"] = s.estimation.mean("income_1949_neg0", where=w, drop_nulls=True).to_polars()["est"][0]
            r["median_liquid_assets"] = s.estimation.median("liquid_assets", where=w, drop_nulls=True).to_polars()["est"][0]
            for nm, cond in [("pct_no_liquid_assets", sub.liquid_assets == 0), ("pct_65_plus", sub.age_head == "65 or over"),
                             ("pct_under_35", sub.age_head.isin(["18-24", "25-34"])), ("pct_not_married", sub.married == "not married"),
                             ("pct_children", sub.children_under_18.astype(str).str.extract(r"(\d+)")[0].fillna("0").astype(int) > 0),
                             ("pct_metro", sub.place_size.isin(["metropolitan area", "metropolitan rural"])),
                             ("pct_secondary_unit", sub.is_primary_su == 0), ("pct_income_under_2000", sub.income_1949_neg0 < 2000),
                             ("pct_retired_or_not_working", sub.occupation_group.isin(["retired", "students, housewives, protective service", "unemployed"]))]:
                r[nm] = 100 * np.average(cond.fillna(False), weights=sub.weight)
            rows.append(r)
            say("  " + "; ".join(f"{k}={v:.0f}" if isinstance(v, (int, float, np.floating)) else f"{k}={v}" for k, v in r.items()))
    pd.DataFrame(rows).to_csv(f"{OUT}/13_profiles.csv", index=False)
    for g in ["sex2"]:
        tab, n = dist(s, d, "occupation_group", g, top=12); say(f"  occupation group by {g} (%)"); say(tab.to_string())

    say("", "14. TWO FINDINGS FOR THE WHOLE SAMPLE")
    t = by(s, d, "worse_off", "income_1949_vs_1948")
    say("  worse off, by change in annual income 1948-49: " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))
    t.to_csv(f"{OUT}/14_worse_off_by_income_change.csv", index=False)
    d["pe_inc"] = np.where(d.price_exp.notna() & d.inc3.notna(), d.inc3.astype(str) + " | " + d.price_exp.astype(str), None)
    s = _sample(d, "weight")
    t = by(s, d, "plans_durable", "price_exp"); t2 = by(s, d, "plans_durable", "pe_inc")
    say("  plans a durable purchase, by price expectation: " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))
    say("  same within income: " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t2.level, t2.pct, t2.se, t2.n)))
    pd.concat([t, t2]).to_csv(f"{OUT}/14_plans_by_price_expectation.csv", index=False)
    d["pe2"] = d.price_exp.where(d.price_exp != "stay about the same")
    s = _sample(d, "weight")
    g = gaps(s, d, "pe2", "prices will go down", "prices will go up", ["plans_durable", "good_times_ahead"])
    show(g, "prices will go down", "prices will go up", "   expecting lower prices minus expecting higher prices")
    t = by(s, d, "good_times_ahead", "plans_durable".replace("plans_durable", "price_exp"))
    for y, g_ in [("plans_durable", "fin_position_vs_year_ago"), ("plans_durable", "times_next_12_months"),
                  ("good_times_ahead", "fin_position_vs_year_ago")]:
        t = by(s, d, y, g_); say(f"  {y} by {g_}: " + "; ".join(f"{l}: {p:.1f} ({e:.1f})" for l, p, e in zip(t.level, t.pct, t.se)))

    say("", "15. DISTRIBUTIONS OF THE ATTITUDE QUESTIONS, ALL UNITS (weighted %, all answers incl. not ascertained)")
    for var in ["fin_position_vs_year_ago", "times_now", "times_vs_year_ago", "times_next_12_months", "income_expected_year_ahead",
                "financial_security", "prices_expected_1950", "durable_prices_expected", "job_chances"]:
        v = (d.groupby(var).weight.sum() / d.weight.sum() * 100).round(1).sort_values(ascending=False)
        say(f"  {var}: " + "; ".join(f"{k} {x}" for k, x in v.items()))
    say(f"  interview dates: " + "; ".join(f"{k} {x}" for k, x in d.interview_date.value_counts().items()))

    say("", "16. WOMEN HEADS BY OWN OCCUPATION; SPOUSES BY NUMBER OF INCOME RECEIVERS; MALE-HEADED SHARES")
    fh = d.sex2 == "female"
    d["fh_work"] = d.occupation_group.map({"students, housewives, protective service": "housewife or student",
        "white collar (clerical and sales)": "clerical or sales", "unskilled": "unskilled",
        "skilled or semi-skilled": "skilled or semi-skilled"}).where(fh)
    ok = (d.married == "married") & (d.sex2 == "male") & d.sex_respondent.isin(["male", "female"]) & (d.income_receivers != "not ascertained")
    d["earn"] = (d.sex_respondent.astype(str) + " answering, " + np.where(d.income_receivers == "one", "one receiver", "two or more")).where(ok & (d.income_receivers != "none"))
    s = _sample(d, "weight")
    for g in ["fh_work", "earn"]:
        for y in ["good_times_ahead", "dk_times_ahead", "very_insecure"]:
            t = by(s, d, y, g)
            say(f"  {y}: " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))
    for name, col in [("good times", d.good_times_ahead), ("plans durable", d.plans_durable), ("don't know", d.dk_times_ahead), ("very insecure", d.very_insecure)]:
        m = col.notna() & d.sex2.notna()
        share = np.average((d.sex2[m & (col == 1)] == "male"), weights=d.weight[m & (col == 1)])
        say(f"  male-headed share of those answering '{name}': {100 * share:.0f}%")
    say(f"  male-headed share of all units: {100 * np.average(d.sex2[d.sex2.notna()] == 'male', weights=d.weight[d.sex2.notna()]):.0f}%")

    say("", "17. LIQUID ASSET SHARES BY SEX OF HEAD; DURABLE PLANS BY OUTLOOK")
    for name, hit in [("no liquid assets", d.liquid_assets <= 0), ("$500 or more", d.liquid_assets >= 500)]:
        d["_i"] = hit.astype(float).where(d.liquid_assets.notna())
        t = by(_sample(d, "weight"), d, "_i", "sex2")
        say(f"  {name}: " + "; ".join(f"{l} head: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))
    t = by(_sample(d, "weight"), d, "plans_durable", "good_times_ahead")
    say("  plans a durable purchase, by expects good times (1 = yes): " + "; ".join(f"{l}: {p:.1f} ({e:.1f}) n={n}" for l, p, e, n in zip(t.level, t.pct, t.se, t.n)))

    say("", "18. CHECKS ON THE ASSUMPTIONS")
    keep = ["good_times_ahead", "dk_times_ahead", "very_insecure", "worse_off"]

    say("  a. 'not ascertained' on times ahead, weighted %, by sex of head and by who answered in male-headed units")
    d["na_times"] = (d.times_next_12_months == "not ascertained").astype(float)
    for g in ["sex2", "resp_in_male_headed"]:
        t = by(_sample(d, "weight"), d, "na_times", g)
        say(f"     {g}: " + "; ".join(f"{l}: {p:.1f} ({e:.1f})" for l, p, e in zip(t.level, t.pct, t.se)))

    say("  b. outlook among those who gave an opinion ('don't know' removed)")
    d["good_of_opinion"] = d.good_times_ahead.where(d.dk_times_ahead == 0)
    d["bad_of_opinion"] = d.bad_times_ahead.where(d.dk_times_ahead == 0)
    for g in ["sex2", "resp_in_male_headed"]:
        for r in gaps(_sample(d, "weight"), d, g, "female", "male", ["good_of_opinion", "bad_of_opinion"]).itertuples():
            say(f"     {g} {r.outcome}: {r.pct_female:.1f} vs {r.pct_male:.1f}, diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f}")

    say("  c. without survey weights (unweighted %, female head minus male head)")
    for y in keep:
        u = d[d.sex2.isin(["female", "male"])].groupby("sex2")[y].mean() * 100
        say(f"     {y}: {u['female']:.1f} vs {u['male']:.1f}, diff {u['female'] - u['male']:+.1f}")

    scf_survey.CLUSTERED = True
    sc = _sample(d, "weight")
    say("  d. sampling areas as clusters: woman minus man answering, male-headed units; liquid assets = none")
    for r in gaps(sc, d, "resp_in_male_headed", "female", "male", keep).itertuples():
        say(f"     answered {r.outcome}: diff {r.diff_pts:+.1f} SE {r.se_diff:.1f} p={r.p:.4f}")
    d["sex_noliq"] = d.sex2.where(d.liquid_assets <= 0)
    for r in gaps(_sample(d, "weight"), d, "sex_noliq", "female", "male", ["very_insecure"]).itertuples():
        say(f"     no liquid assets {r.outcome}: diff {r.diff_pts:+.1f} SE {r.se_diff:.1f} p={r.p:.4f}")
    scf_survey.CLUSTERED = False

    say("  e. Holm correction within each respondent comparison (four measures)")
    for col in ["resp_in_male_headed", "head_self_answered"]:
        g = gaps(_sample(d, "weight"), d, col, "female", "male", keep)
        say(f"     {col}: " + "; ".join(f"{o} adjusted p={p:.4f}" for o, p in zip(g.outcome, holm(g.p))))

    say("  f. small-group comparisons (design-based tests)")
    d["cl_hw"] = d.fh_work.where(d.fh_work.isin(["clerical or sales", "housewife or student"]))
    d["cl_un"] = d.fh_work.where(d.fh_work.isin(["clerical or sales", "unskilled"]))
    d["wife_earn"] = d.earn.map({"female answering, one receiver": "one", "female answering, two or more": "two or more"})
    for col, a, b in [("cl_hw", "housewife or student", "clerical or sales"), ("cl_un", "unskilled", "clerical or sales"),
                      ("wife_earn", "two or more", "one")]:
        for r in gaps(_sample(d, "weight"), d, col, a, b, ["dk_times_ahead", "very_insecure"]).itertuples():
            say(f"     {a} minus {b}, {r.outcome}: {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f}")

    say("  g. logistic models: rarest outcome count among the four modelled")
    for y in ["good_times_ahead", "any_dk", "very_insecure", "fed_optimist"]:
        v = d[y].dropna()
        say(f"     {y}: {int(min(v.sum(), len(v) - v.sum()))} of {len(v)}")

    say("", "19. LIVING ARRANGEMENTS: women heads against male heads, primary and secondary units")
    d["arr"] = np.where(d.su_composition.astype(str).str.startswith("secondary"), "secondary", "primary")
    for a in ["primary", "secondary"]:
        d["_sx"] = d.sex2.where(d.arr == a)
        for r in gaps(_sample(d, "weight"), d, "_sx", "female", "male", ["good_times_ahead"]).itertuples():
            say(f"  {a} units, expects good times: {r.pct_female:.1f} vs {r.pct_male:.1f}, diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f}")
    m = (d.good_times_ahead == 1) & d.sex_respondent.isin(["male", "female"])
    say(f"  share of 'good times' answers given by a man: {100 * np.average(d.sex_respondent[m] == 'male', weights=d.weight[m]):.0f}%")
    mm = d.sex_respondent.isin(["male", "female"])
    say(f"  share of all answers given by a man (baseline for the line above): {100 * np.average(d.sex_respondent[mm] == 'male', weights=d.weight[mm]):.0f}%")

    say("", "20. UNMARRIED HEADS: women heads against unmarried male heads")
    u = d.unmarried_sex.isin(["female", "male"])
    head = ["worse_off", "better_off", "very_insecure", "good_times_ahead", "dk_times_ahead"]
    g = gaps(_sample(d, "weight"), d, "unmarried_sex", "female", "male", head)
    for r, p_adj in zip(g.itertuples(), holm(g.p)):
        say(f"  {r.outcome}: {r.pct_female:.1f} vs {r.pct_male:.1f}, diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] Holm p={p_adj:.4f}")
    scf_survey.CLUSTERED = True
    for r in gaps(_sample(d, "weight"), d, "unmarried_sex", "female", "male", head).itertuples():
        say(f"  sampling areas as clusters, {r.outcome}: diff {r.diff_pts:+.1f} SE {r.se_diff:.1f} p={r.p:.4f}")
    scf_survey.CLUSTERED = False
    for band in ["under $2,000", "$2,000-3,999", "$4,000 and over"]:
        d["_ub"] = d.unmarried_sex.where(d.inc3 == band)
        for r in gaps(_sample(d, "weight"), d, "_ub", "female", "male", ["good_times_ahead", "very_insecure"]).itertuples():
            say(f"  income {band}, {r.outcome}: {r.pct_female:.1f} vs {r.pct_male:.1f}, diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f} n={r.n_female}/{r.n_male}")

    say("", "21. MARRIED COUPLES ONLY: wives answering against husbands answering, units headed by a married man")
    answered = d.sex_respondent.where(d.sex_respondent.isin(["male", "female"]))
    d["spouse_answered"] = answered.where((d.sex2 == "male") & (d.married == "married"))
    d["spouse_answered"] = d["spouse_answered"].where(d["spouse_answered"].notna(), None)
    o = d.spouse_answered.notna() & d.good_times_ahead.notna()
    say(f"  wife answered (units with an answer on times ahead): {100 * np.average(d.spouse_answered[o] == 'female', weights=d.weight[o]):.1f}% weighted, "
        f"{int((d.spouse_answered[o] == 'female').sum())} of {int(o.sum())}")
    wide = ["good_times_ahead", "bad_times_ahead", "dk_times_ahead", "any_dk", "dk_own_income", "fed_optimist",
            "very_insecure", "insecure", "worse_off", "good_of_opinion", "bad_of_opinion"]
    for r in gaps(_sample(d, "weight"), d, "spouse_answered", "female", "male", wide).itertuples():
        say(f"  {r.outcome}: {r.pct_female:.1f} vs {r.pct_male:.1f}, diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f} n={r.n_female}/{r.n_male}")
    g = gaps(_sample(d, "weight"), d, "spouse_answered", "female", "male", keep)
    say("  Holm correction (four measures): " + "; ".join(f"{q} adjusted p={p:.4f}" for q, p in zip(g.outcome, holm(g.p))))
    scf_survey.CLUSTERED = True
    for r in gaps(_sample(d, "weight"), d, "spouse_answered", "female", "male", keep + ["dk_own_income"]).itertuples():
        say(f"  sampling areas as clusters, {r.outcome}: diff {r.diff_pts:+.1f} SE {r.se_diff:.1f} p={r.p:.4f}")
    scf_survey.CLUSTERED = False
    for g in ["inc3", "occupation_group"]:
        d["_wife"] = (d.spouse_answered == "female").astype(float).where(d.spouse_answered.notna())
        t = by(_sample(d, "weight"), d, "_wife", g)
        say(f"  wife answered, by {g}: " + "; ".join(f"{l}: {p:.0f}% (n={n})" for l, p, n in zip(t.level, t.pct, t.n)))

    say("", "22. CHECKS BEHIND THE EXPLANATIONS")
    say("  a. feeling insecure, by whether the respondent could say what the unit would earn (married couples)")
    for who, lab in [("female", "wives"), ("male", "husbands")]:
        d["_dk"] = d.dk_own_income.map({1.0: "could not say", 0.0: "could say"}).where(d.spouse_answered == who)
        d["_dk"] = d["_dk"].where(d["_dk"].notna(), None)
        for r in gaps(_sample(d, "weight"), d, "_dk", "could not say", "could say", ["very_insecure", "insecure"]).to_dict("records"):
            say(f"     {lab}, {r['outcome']}: could not say {r['pct_could not say']:.1f} (n={r['n_could not say']}) vs could say {r['pct_could say']:.1f} (n={r['n_could say']}), "
                f"diff {r['diff_pts']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] p={r['p']:.4f}")
    say("  b. unmarried heads by age: women heads against unmarried men")
    d["age3"] = d.age_head.map({"18-24": "under 35", "25-34": "under 35", "35-44": "35-54", "45-54": "35-54",
                                "55-64": "55 and over", "65 or over": "55 and over"})
    for a in ["under 35", "35-54", "55 and over"]:
        d["_ua"] = d.unmarried_sex.where(d.age3 == a)
        sh = {x: 100 * np.average(d.age3[d.unmarried_sex == x] == a, weights=d.weight[d.unmarried_sex == x]) for x in ["female", "male"]}
        for r in gaps(_sample(d, "weight"), d, "_ua", "female", "male", ["good_times_ahead"]).itertuples():
            say(f"     {a} ({sh['female']:.0f}% of the women, {sh['male']:.0f}% of the men), good times: {r.pct_female:.1f} vs {r.pct_male:.1f}, "
                f"diff {r.diff_pts:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}] p={r.p:.4f} n={r.n_female}/{r.n_male}")

    say("", "23. CHECKS ON THE ASSUMPTIONS OF THE MODELS")
    couples = (d.sex2 == "male") & (d.married == "married")
    say(f"  a. thin cells: married women heads {int(((d.sex2 == 'female') & (d.married == 'married')).sum())}; "
        f"women heads' units where a man answered {int(((d.sex2 == 'female') & (answered == 'male')).sum())}")
    say("  b. regressions with sampling areas as clusters")
    scf_survey.CLUSTERED = True
    say(f"     sampling areas: {d.psu[d.psu != scf_survey.NO_AREA].nunique()}")
    for y in ["good_times_ahead", "any_dk", "very_insecure"]:
        say(f"     {y}, sex of head: " + odds(d, y, ["black", "female"], CONTROLS, ["female"]))
        say(f"     {y}, head and respondent: " + odds(d, y, ["black", "female", "woman_answered"], CONTROLS, ["female", "woman_answered"]))
    scf_survey.CLUSTERED = False
    say("  c. the same models inside one marital group")
    rest = [c for c in CONTROLS if c[0] != "married"]
    for y in ["good_times_ahead", "any_dk", "very_insecure"]:
        say(f"     {y}, unmarried heads only: " + odds(d[d.married == "not married"].copy(), y, ["black", "female"], rest, ["female"]))
        say(f"     {y}, married couples only: " + odds(d[couples].copy(), y, ["black", "woman_answered"], rest, ["woman_answered"]))
    say("  d. worst case for missing answers on times ahead (% expecting good times, all units in the denominator)")
    gone = d.times_next_12_months == "not ascertained"
    for lab, w, m in [("heads", d.sex2 == "female", d.sex2 == "male"),
                      ("couples", couples & (answered == "female"), couples & (answered == "male"))]:
        hi = 100 * np.average((d.good_times_ahead[w] == 1) | gone[w], weights=d.weight[w])
        lo = 100 * np.average(d.good_times_ahead[m] == 1, weights=d.weight[m])
        say(f"     {lab}: women if every missing answer were 'good times' {hi:.1f}; men if none were {lo:.1f}")
    say("  e. does the gap between women and men heads change with savings? (difference between gaps)")
    for clustered in (False, True):
        scf_survey.CLUSTERED = clustered
        for y in ["very_insecure", "good_times_ahead"]:
            g = {l: gaps(_sample(d, "weight"), d, "sex2", "female", "male", [y], where=svy.col("liq3") == l, mask=d.liq3 == l).iloc[0]
                 for l in ["none", "$1-499", "$500 or more"]}
            for l in ["$1-499", "$500 or more"]:
                dd, se = g["none"].diff_pts - g[l].diff_pts, math.hypot(g["none"].se_diff, g[l].se_diff)
                say(f"     {y}: gap with no savings minus gap with {l}: {dd:+.1f} SE {se:.1f} p={math.erfc(abs(dd / se) / math.sqrt(2)):.3f}" + (" (areas as clusters)" if clustered else ""))
    scf_survey.CLUSTERED = False
    both = d.respondent_is_head == "head and wife both responding"
    say(f"  f. couples without the {int((couples & both & answered.notna()).sum())} interviews where husband and wife answered together")
    d["_alone"] = d.spouse_answered.where(~both)
    for r in gaps(_sample(d, "weight"), d, "_alone", "female", "male", ["good_times_ahead", "dk_times_ahead"]).itertuples():
        say(f"     {r.outcome}: {r.pct_female:.1f} vs {r.pct_male:.1f} p={r.p:.4f}")
    open(f"{OUT}/report_2.txt", "w").write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
