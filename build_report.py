"""Build the final report (Word and PDF) from the results files. Tables read their numbers from results/."""
import json
import pandas as pd
from src.config import FIGURES, RESULTS, ROOT
from src.docbuild import Doc, to_docx, to_pdf

REPO = "https://github.com/Abdullahfayyaz21/DS-CCP"
csv = lambda n, **k: pd.read_csv(RESULTS / f"{n}.csv", **k)
js = lambda n: json.loads((RESULTS / f"{n}.json").read_text())
dec, log, meta, ts = js("final_decision"), js("cleaning_log"), js("meta_design"), js("test_summary")
CH, BASE, A4 = dec["chosen"], "Persistence baseline", "Ridge (Assignment 4 set-up)"
RID = dec["simpler_rival"]
cv, val, test = csv("cv_by_fold", index_col=0), csv("validation_metrics").set_index("model"), csv("test_metrics").set_index("model")
var = csv("design_variants").set_index("variant")["CV_MAE"]
city, level, alerts = csv("test_by_city").set_index("city"), csv("test_by_level"), csv("test_alerts")
thr = dec["alert_threshold"]
f1, f2 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}")
pct = lambda x: f"{100 * x:.0f} %"
fig = lambda n: FIGURES / "bw" / f"{n}.png"          # black-and-white versions
rep = csv("a4_reproduction").set_index("model")
d = Doc()

d.cover(logo=ROOT / "assets" / "nutech_logo_bw.png", lines=[
    ("National University of Technology", 18, None, 2), ("Department of Software Engineering", 12, None, 26),
    ("**Cross-City Air Pollution Analysis and 24-Hour PM2.5 Forecasting**", 22, None, 8),
    ("Final CCP Submission: Complete Solution", 14, None, 2), ("Data Science Semester Project, Week 3 of 3", 12, None, 28),
    ("**Submitted to:** Lec Hafsa Ali", 12, None, 14), ("**Submitted by (SE-24):**", 12, None, 4),
    ("Abdullah Fayyaz, F24608052", 12, None, 0), ("Manahil Malik, F24608055", 12, None, 0),
    ("Fajr Khalid, F24608009", 12, None, 0), ("Hassam Idrees, F24608053", 12, None, 0),
    ("Abu Bakar, F24608043", 12, None, 22), (f"**Project repository:** {REPO}", 12, None, 0)])
d.br()
_t = test.loc[CH]
_h = alerts[(alerts["unit"] == "hourly") & (alerts["model"] == CH) & (alerts["threshold"] == thr)].iloc[0]
d.h1("1. Abstract")
d.p(f"Air pollution is a serious problem in Pakistani cities, yet residents and agencies have few free forecasts. We compared five cities and built a model that predicts hourly PM2.5 "
    f"24 hours ahead from public Open-Meteo data. The final solution uses 27 months of hourly CAMS estimates and archived day-ahead weather forecasts. "
    f"We compared Ridge regression and gradient boosting with two simple baselines, using time-ordered cross-validation and a locked test set that was scored once. "
    f"The chosen gradient-boosting model reached a test MAE of **{f1(_t['MAE'])} µg/m³** (95 % interval {f1(_t['MAE_lo'])} to {f1(_t['MAE_hi'])}), **{_t['Skill_pct']:.0f} % lower** than assuming tomorrow "
    f"equals today. Its alerts caught {pct(_h['Recall'])} of hours above 35 µg/m³, with {pct(_h['Precision'])} precision. It under-predicts severe smog and serves Karachi less well. "
    f"All results describe modelled air quality, not station measurements.")

d.h1("2. Problem and Stakeholders")
d.p("Air pollution harms health and quality of life across urban Pakistan, and its level differs by city because of traffic, "
    "industry, population density and weather. This project compares Rawalpindi, Islamabad, Lahore, Karachi and Peshawar, and "
    "answers one forecasting question: **given what is known in a city at hour t, can we predict its PM2.5 at hour t+24 better "
    "than the rule “tomorrow looks like today”, and warn when it will exceed 35 µg/m³?** That value is Pakistan’s 24-hour "
    "limit for PM2.5 [1].")
d.p("The work is descriptive analysis (Assignment 3) plus supervised time-series regression (Assignment 4). Medical advice, "
    "physical sensors, causal claims, neighbourhood-level claims and forecasts beyond 24 hours are out of scope.")
d.table("Stakeholders, their needs and the design consequence", ["Stakeholder", "Interest", "Main concern", "What it means for the design"], [
    ["Residents", "Know whether tomorrow is unsafe", "Missed warnings", "Favour recall; show a range, not one number"],
    ["Environmental agencies", "Plan inspections and advisories", "Reliability; false alarms cost staff time", "Report precision and error by city"],
    ["Policymakers", "Compare cities", "Wrong conclusions", "Same units and window; state data limits"],
    ["Researchers and students", "Reproducible findings", "Hidden assumptions", "Open code, fixed seeds, locked test set"],
    ["Data providers", "Correct use and credit", "Misattribution", "CC BY 4.0 credit in report, README"]], [17, 22, 24, 30])
d.p("**Main conflict.** Residents want every bad hour flagged, while agencies with limited staff want few false alarms. "
    "Section 7 resolves this through the alert threshold. These needs come from our own analysis; we did not interview stakeholders.")

d.h1("3. Data and Requirements")
d.h2("3.1 Data")
d.p(f"Hourly PM2.5, PM10, NO₂, SO₂, CO and O₃ come from the Open-Meteo Air Quality API [2], which serves the Copernicus CAMS "
    f"global model on a grid of about 45 km. **These are model estimates, not station measurements.** The final version uses "
    f"1 September 2024 to 19 December 2026: 20,160 hours per city and {log['rows_in']:,} rows, compared with 92 days in "
    f"Assignment 4. This gives the model two earlier smog seasons to learn from.")
d.p("New this week are weather forecasts from the Open-Meteo Previous Runs API [3]. It archives what was predicted 24 hours "
    "before each hour. Using these archived forecasts, not the weather that later occurred, avoids giving the model "
    "information from the future.")
s = csv("city_summary").set_index("city")
a3 = {"Lahore": (120.31, 99.80, 72.58, 385.6), "Peshawar": (60.21, 58.55, 30.61, 149.9), "Islamabad": (56.66, 49.80, 29.81, 148.5),
      "Rawalpindi": (56.66, 49.80, 29.81, 148.5), "Karachi": (37.36, 33.95, 16.90, 111.8)}
d.table("PM2.5 by city (µg/m³): Assignment 3 window (13 Nov to 12 Dec 2026) and the full 27.6 months",
        ["City", "A3 mean", "A3 median", "A3 std", "A3 max", "Full mean", "Full median", "Full max"],
        [[c, *(f"{x:.1f}" for x in v), f1(s.loc[c, "mean"]), f1(s.loc[c, "50%"]), f1(s.loc[c, "max"])] for c, v in a3.items()],
        [18, 11, 12, 10, 11, 12, 13, 11], num=range(1, 8))
d.p("Lahore is the most polluted city in both windows and Karachi the least (H1 supported). PM2.5 and PM10 move together "
    "(r = 0.99, H2 supported in Assignment 3), and Figure 1 shows strong winter peaks that differ by city (H3 supported).")
d.fig("Weekly mean PM2.5 since September 2024. Lahore’s winter smog dominates; the dotted line is the 35 µg/m³ limit.", fig("fig_trend"), cm=15.2)
d.h2("3.2 Data quality")
d.p(f"The raw data has {log['missing_before']} missing values, {log['duplicates_removed']} duplicates and "
    f"{log['negative_values_set_missing']} negative values. The IQR rule flags {log['outliers_flagged_kept']:,} high values "
    "across all pollutants. We keep them, because they are the smog episodes that users need warnings about. Rawalpindi and Islamabad "
    "share one grid cell and return identical PM2.5, so only Islamabad is used for modelling. That leaves **four independent cities**.")
d.p("**A correction to Assignment 4.** While rebuilding the pipeline we found that the Assignment 3 statistics match the API exactly, "
    "but the dataset behind the Assignment 4 results does not. For example, Assignment 4 lists Lahore at 64.6 µg/m³ on "
    "24 November 21:00, where the API gives 158.3. We therefore treat the Assignment 4 scores as superseded and recomputed every number "
    "in this report from API data. Appendix A gives the details.")
d.h2("3.3 Requirements")
d.p("Six success criteria (SC1 to SC6) and nine requirements (R1 to R9) carry over from Assignments 3 and 4. Table 6 in Section 6.5 lists "
    "each one with its final status and evidence.")

d.h1("4. Solution Design")
d.fig("The pipeline. The design is frozen and committed before the test set is scored.", fig("fig_pipeline"), cm=14.6)
d.p("**Target.** PM2.5 at t+24 hours, for each hour and city. Models learn log(1 + PM2.5) so that extreme smog does not dominate. "
    "We tried two formulations: predicting the **level** directly, and predicting the **change** from the current value.")
d.table("Models compared", ["Model", "Idea", "Why it is included"], [
    ["Mean baseline", "The city’s average", "Shows how much is explained by city alone"],
    ["Persistence baseline", "Tomorrow equals today at the same hour", "The benchmark any useful model must beat [4]"],
    ["Ridge regression [5]", "Regularised linear model", "Interpretable, fast, stable with correlated inputs"],
    ["Gradient boosting [6, 7]", "Ensemble of small decision trees", "Captures interactions, such as low wind with high PM2.5"],
    ["Ridge (Assignment 4 set-up)", "Last week’s chosen design, refitted", "Shows what this week’s work added"]], [25, 32, 42])
d.p("**Splitting.** Splits are chronological with a 24-hour gap, so no training target overlaps a later period. Validation "
    "(22 Nov to 4 Dec 2026) and test (from 5 Dec 15:00) use the Assignment 4 boundaries. Design choices use six expanding-window "
    "folds covering December 2024 to November 2026, so every season is represented.")

abl = csv("feature_ablation")
kept = dec["specs"][CH]["groups"]
d.h1("5. Implementation")
d.p(f"The repository ({REPO}) runs end to end with one command, `python run_pipeline.py`, from raw CSV files to every table and "
    f"figure here. It includes a README, pinned core dependencies, fixed seeds (42), the raw data and five automated tests, one of which confirms that "
    f"changing future air-quality values never changes a feature. A Streamlit app (app.py) demonstrates the final model on the test period. Python {meta['python']}, scikit-learn {meta['sklearn']} [8].".replace("`", ""))
d.h2("5.1 Final feature set")
n_all = abl[(abl["model"] == "hgb") & (abl["step"] == 0)]["CV_MAE"].iloc[0]
d.p("Nine feature groups were tested by backward elimination on training folds: the least useful group is removed repeatedly while "
    "the error stays within 0.5 % of the best score seen. Gradient boosting **kept** past PM2.5 (8 lags), five other pollutants, hour of day, "
    "the day-ahead weather forecast (8 features) and the forecast weather change (4 features). It **dropped** season, rolling statistics, weekday and city. "
    "Season was the most harmful group, because the early folds had not yet seen a full year.")
d.p(f"Weather matters most among the optional groups: without it, cross-validated MAE rises from {f2(var['Chosen model'])} to "
    f"{f2(var['without any weather features'])} µg/m³. This supports the Assignment 4 hypothesis that missing weather data limited the model.")
d.h2("5.2 Hyperparameter search and final selection")
d.p(f"A grid search covered {dec['search_fits']} fits: 6 Ridge strengths and 18 boosting configurations, each for both target "
    f"formulations, over six folds. It took {dec['search_seconds']/60:.1f} minutes on one consumer PC. Appendix B lists the grid and the best settings.")
kwh = 30 * (meta["wall_seconds"] + js("meta_final")["wall_seconds"]) / 3.6e6
d.p(f"**Selection rule.** Models within one standard error of the best cross-validated score are contenders; a Ridge contender "
    f"wins for simplicity, otherwise validation MAE decides. The best Ridge was {f2(dec['rival_gap'])} µg/m³ worse, more than its standard error "
    f"of {f2(dec['rival_gap_se'])}, so it was ruled out. The two boosting versions tied ({f2(dec['cv_mae']['Gradient boosting (level)'])} and "
    f"{f2(dec['cv_mae'][CH])}), and validation favoured the **change** version ({f1(val.loc[CH,'MAE'])} against "
    f"{f1(val.loc['Gradient boosting (level)','MAE'])}). The tie-break step was added after we saw the validation scores, but before "
    f"the test set was scored. The commit history shows this order.")

d.h1("6. Evaluation")
d.h2("6.1 Protocol")
d.p(f"The frozen design was refitted on all data before the test window and scored **once** on {ts['n_test']:,} test rows (321 hours × 4 cities, "
    f"5 to 18 December 2026). MAE is the main metric because it is robust and in µg/m³. RMSE shows sensitivity to spikes; precision and recall "
    f"describe alerts. Hourly errors are strongly correlated, so 95 % intervals come from a block bootstrap that resamples three-day blocks "
    f"2,000 times [9], and differences are checked with a Diebold-Mariano test using autocorrelation-robust variance [10].")
d.h2("6.2 Cross-validation, validation and test results")
order = [CH, "Gradient boosting (level)", "Ridge (level)", "Ridge (change)", A4, BASE, "Mean baseline"]
rows = []
for n in order:
    t = test.loc[n]
    b = (lambda x: f"**{x}**") if n == CH else (lambda x: x)
    rows.append([b(n), b(f"{cv[n].mean():.1f} ± {cv[n].std():.1f}"), b(f1(val.loc[n, "MAE"])), b(f1(t["MAE"])),
                 f"{t['MAE_lo']:.1f} to {t['MAE_hi']:.1f}", f1(t["RMSE"]), f2(t["R2"]), "–" if n == BASE else f"{t['Skill_pct']:+.0f} %"])
d.table("All models: MAE in µg/m³ (CV is mean ± standard deviation over six folds; skill is relative to persistence on the test set)",
        ["Model", "CV MAE", "Validation MAE", "Test MAE", "Test 95 % interval", "Test RMSE", "Test R²", "Skill"], rows,
        [29, 13, 12, 9, 15, 9, 8, 9], num=range(1, 8))
t, riv = test.loc[CH], csv("test_vs_rivals").set_index("rival")
d.p(f"The final model’s test MAE is **{f1(t['MAE'])} µg/m³, {t['Skill_pct']:.0f} % below persistence** ({f1(test.loc[BASE,'MAE'])}).")
d.h2("6.3 Are the differences meaningful?")
rr = lambda n: f"{-riv.loc[n,'dMAE']:.1f} µg/m³ (95 % interval {-riv.loc[n,'hi']:.1f} to {-riv.loc[n,'lo']:.1f})"
d.ul(f"**Against persistence:** better by {rr(BASE)}, Diebold-Mariano p < 0.001. It also wins in all six CV folds (Figure 3).",
     f"**Against the Assignment 4 set-up:** better by {rr(A4)}.",
     f"**Against the best Ridge on the test set:** better by {rr('Ridge (level)')}. The gain is real but modest, and close to zero at the lower end.",
     "**Between the two boosting versions:** a tie; the interval includes zero. We do not claim that one is better.")
d.fig("Cross-validated MAE in each fold. The gain is largest in the smog season (December to April).", fig("fig_cv_folds"), cm=13.6)
d.fig("Difference from persistence on the test set. Every interval lies left of zero.", fig("fig_test_forest"), cm=13.6)
d.p(f"The validation window was different. It contained a severe smog episode in Lahore, and there every Ridge model was **worse** than persistence, "
    f"including the Assignment 4 set-up ({f1(val.loc[A4,'MAE'])} against {f1(val.loc[BASE,'MAE'])}). Only boosting stayed ahead.")
d.h2("6.4 Alerts and error analysis")
al = lambda u, m, x: alerts[(alerts["unit"] == u) & (alerts["model"] == m) & (alerts["threshold"] == x)].iloc[0]
rows = []
for u in ("hourly", "daily mean"):
    for m, x, lab in ((BASE, 35, "Persistence, alert above 35"), (CH, 35, "Final model, alert above 35"), (CH, thr, f"**Final model, alert above {thr:g}**")):
        r = al(u, m, x)
        rows.append([u.capitalize(), lab, f"{int(r['exceedances'])} of {int(r['n'])}", f2(r["Precision"]), f2(r["Recall"]), int(r["Missed"]), int(r["FalseAlarms"])])
d.table("Exceedance alerts on the test set (actual PM2.5 above 35 µg/m³)", ["Unit", "Rule", "Exceedances", "Precision", "Recall", "Missed", "False alarms"],
        rows, [13, 32, 15, 11, 9, 9, 13], num=range(2, 7))
h = al("hourly", CH, thr)
dd = al("daily mean", CH, thr)
d.p(f"The chosen threshold catches {pct(h['Recall'])} of exceedance hours. The legal limit applies to 24-hour means, so we also checked "
    f"daily means: {int(dd['exceedances'] - dd['Missed'])} of {int(dd['exceedances'])} exceedance days are caught. With only {int(dd['n'])} city-days and most of them "
    f"above the limit, the daily result is indicative only.")
d.fig("Forecasts against actual values on the test set, with 80 % intervals.", fig("fig_test_forecast"), cm=14.6)
lv = level.set_index("level")
d.p(f"**The main weakness is severe smog.** In the {int(lv.loc['>150','n'])} hours above 150 µg/m³, every forecast was too low, by {-lv.loc['>150','Bias']:.0f} µg/m³ "
    f"on average. Persistence was worse (MAE {lv.loc['>150','persistence_MAE']:.0f}), but users should read a high forecast as “at least this bad”. "
    f"The 80 % intervals contained {pct(ts['coverage80'])} of actual values, slightly fewer than intended.")
d.h2("6.5 Requirements check")
d.table("Requirements and success criteria", ["ID", "Requirement", "Status", "Evidence"], [
    ["R1 / SC1", "Hourly data, 6 pollutants, at least 4 of 5 cities, 80 % complete", "Met", f"5 cities, {log['completeness_pct']:.0f} % complete; 4 independent series"],
    ["R2 / SC3", "Document missing values, duplicates, invalid values, outliers, coverage", "Met", "Section 3.2; results/cleaning_log.json and outliers.csv"],
    ["R3 / SC4", "City summaries, same units and window", "Met", "Table 2"],
    ["R4 / SC2", "At least 3 labelled, explained visualisations", "Met", "Figures 1 and 3 to 6; Assignment 3 charts"],
    ["R5", "Repeatable preparation without leakage", "Met", "Purge gaps, archived forecasts, automated leakage test"],
    ["R6 / SC5", "Beat naive baselines on later, held-out data", "Met", f"{t['Skill_pct']:.0f} % lower MAE than persistence; interval excludes zero"],
    ["R7", "Low average error and good detection above 35 µg/m³", "Partly met", f"Recall {f2(h['Recall'])} overall, but {f2(city.loc['Karachi','Recall'])} in Karachi"],
    ["R8", "State that data are modelled; no health or causal claims", "Met", "Sections 3.1 and 8; notice in the demo app"],
    ["R9 / SC6", "Another person can clone and re-run", "Partly met", "Fresh clone reproduced all results on our PC; not yet tried by an outsider"]],
    [11, 36, 11, 42])
d.h2("6.6 Limitations of this evaluation")
d.ul("**Two weeks of test data.** One December window says little about other seasons; the CV folds are the better guide to those.",
     "**The target is a model, not a measurement.** We forecast CAMS estimates. A good score does not prove accuracy against real monitors. "
     "In Malaysia, CAMS forecasts did not capture local PM2.5 variation well [11].",
     "**No comparison with CAMS’s own forecast.** CAMS publishes forecasts itself, but we found no archive of past ones in Open-Meteo, so we could not test "
     "whether our model beats it. This is the most important open question.",
     "**Data timing.** We assume air-quality values for hour t are available at t. In live use they arrive later. Weather issued 48 instead of 24 hours ahead "
     f"raised CV MAE only from {f2(var['Chosen model'])} to {f2(var['with weather issued 48 h ahead'])}.",
     "**Partial preview.** Assignment 3’s charts covered data up to 12 December, so part of the test period had been seen in summary form, though never scored.")

d.h1("7. Trade-off Resolution")
pc = csv("pooled_vs_city").set_index("city")
tc = csv("threshold_costs").set_index("cost_ratio")
d.table("Trade-offs, evidence, decisions and costs", ["Trade-off and options", "Evidence", "Decision", "What we gave up"], [
    ["**Accuracy or interpretability:** Ridge or boosting", f"Boosting better by {f2(dec['rival_gap'])} in CV and by {-riv.loc['Ridge (level)','dMAE']:.1f} on test; Ridge lost to persistence in the smog episode",
     "Boosting", "Readable coefficients; replaced by group importance (Figure 6)"],
    ["**Missed warnings or false alarms:** threshold 35 or lower", f"CV: threshold 35 misses {int(tc.loc[1,'Missed']):,} hours; {thr:g} misses {int(tc.loc[3,'Missed']):,} but raises false alarms from {int(tc.loc[1,'FalseAlarms']):,} to {int(tc.loc[3,'FalseAlarms']):,}",
     f"Alert above {thr:g}, treating a miss as 3 times as costly", f"Precision falls from {f2(al('hourly', CH, 35)['Precision'])} to {f2(h['Precision'])} on test"],
    ["**Performance or compute cost**", f"Boosting fits in {ts['fit_seconds']:.0f} s, Ridge in under 1 s; full design run {meta['wall_seconds']/60:.0f} min", "Boosting; cost is negligible", "Instant retraining"],
    ["**One shared model or one per city**", f"CV MAE {f2(var['Chosen model'])} shared, {f2(var['one separate model per city'])} separate; Peshawar alone is better separate ({f2(pc.loc['Peshawar','separate'])} against {f2(pc.loc['Peshawar','pooled'])})",
     "Shared model", "About 3 % accuracy in Peshawar"],
    ["**Fresher or safer weather input:** 24 h or 48 h old", f"CV MAE {f2(var['Chosen model'])} or {f2(var['with weather issued 48 h ahead'])}", "24 h, with 48 h as a tested fallback", "Some margin for late data"],
    ["**More history or same data as Assignment 4**", "27 months include two full winters and allow checks in every season. On its own, more history did not help the Assignment 4 Ridge (validation MAE " + f"{f1(rep.loc['Ridge regression','MAE_reproduced'])}, then {f1(val.loc[A4,'MAE'])})", "Extended history", "Direct comparability with Assignment 4 scores"]],
    [25, 34, 20, 21])
d.fig("Left: precision and recall as the alert threshold changes (cross-validation). Right: how much test error grows when each feature group is shuffled.",
      fig("fig_pr_curve"), fig("fig_importance"), cm=13)
d.p("**Handling the stakeholder conflict.** Residents bear the harm of a missed warning, while a false alarm costs agencies some attention. We therefore "
    "weighted a miss at three times a false alarm. **This ratio is our assumption, not a measured preference.** Appendix B shows the threshold for "
    "ratios from 1 to 10, so an agency can choose its own. Showing an 80 % range with each forecast helps both sides judge borderline cases.")
d.h1("8. Impact Assessment")
d.h2("8.1 Privacy, data protection and licensing")
d.p("The data describes the atmosphere, not people. It has no names, devices or locations finer than a 45 km cell, so consent and anonymisation "
    "do not apply and re-identification risk is effectively nil. Pakistan still had no general data protection law in 2026 [12]. A future "
    "version that stored users’ locations or phone numbers for alerts would create personal data, and should collect the city only, with consent. "
    "The data is licensed CC BY 4.0, which requires attribution, and the free API is limited to non-commercial use. A commercial service would need a paid plan.")
d.h2("8.2 Bias and fairness")
o = ["Islamabad", "Karachi", "Lahore", "Peshawar"]
d.table("Final model by city on the test set (alert threshold " + f"{thr:g})", ["City", "Mean PM2.5", "MAE (95 % interval)", "MAE / mean", "Skill (95 % interval)", "Recall", "Precision", "80 % range coverage"],
        [[c, f1(city.loc[c, "mean_pm25"]), f"{city.loc[c,'MAE']:.1f} ({city.loc[c,'MAE_lo']:.1f} to {city.loc[c,'MAE_hi']:.1f})", pct(city.loc[c, "rel_MAE"]),
          f"{city.loc[c,'Skill_pct']:.0f} % ({city.loc[c,'Skill_lo']:.0f} to {city.loc[c,'Skill_hi']:.0f})", f2(city.loc[c, "Recall"]), f2(city.loc[c, "Precision"]), pct(city.loc[c, "coverage80"])] for c in o],
        [12, 10, 19, 9, 18, 9, 12, 13], num=range(1, 8))
k = city.loc["Karachi"]
d.p(f"The model beats persistence in every city, but **it does not serve them equally**. Karachi residents would miss {int(k['Missed'])} of the {round(k['exceed_share'] * ts['n_test'] / 4)} "
    f"exceedance hours, and about half of their alerts would be false. Its pollution stays close to the limit, so small errors flip the alert. "
    f"Lahore has the largest absolute error. We recommend a separate threshold for Karachi, tuned on new data and not on this test set. A wider bias is "
    f"in the data itself: a 45 km cell averages rich and poor, industrial and residential areas, so people beside roads and factories are likely to be under-warned. "
    f"Smaller cities are absent.")
d.h2("8.3 Transparency and explainability")
d.p("Figure 6 shows that recent PM2.5 drives most of the forecast, followed by the weather forecast. This is plausible: pollution persists, and wind and rain disperse it. "
    "It describes what the model uses, not what causes pollution. Code, data, decisions and failures are open. Appendix C is a short model card [13].")
d.h2("8.4 Security, misuse and unintended consequences")
d.ul("**Forecasts mistaken for measurements.** Someone could quote them as official readings. The app and this report carry a notice.",
     "**False reassurance.** “No alert” does not mean clean air: the alert uses the national limit of 35 µg/m³, while the WHO 24-hour guideline is 15 [14]. "
     "Severe episodes are also under-predicted.",
     "**Alarm fatigue.** Many winter days exceed the limit, so constant alerts may be ignored. Severity bands would help.",
     "**Selective use.** City rankings could be used to blame or excuse authorities. The data cannot show who caused the pollution.",
     "**Technical risks.** The pipeline depends on one free provider, and a changed or faulty feed would silently change forecasts. The saved model file should only be loaded "
     "from a trusted source, because Python model files can run code.")
d.h2("8.5 Societal and environmental impact")
d.p(f"The benefit is a free day-ahead signal for places with few monitors: schools, outdoor workers and people with asthma could plan ahead. The risk is that a cheap model becomes "
    f"an excuse not to install monitors. It should complement them. The compute cost is tiny. A full run takes about {(meta['wall_seconds'] + js('meta_final')['wall_seconds'])/60:.0f} minutes on a laptop. "
    f"Assuming 30 W of power and 0.4 kg CO₂ per kWh, that is about {1000*kwh:.0f} Wh and {400*kwh:.1f} g CO₂. This is an estimate, not a meter reading.")

d.h1("9. Conclusion, Limitations and Future Work")
d.p(f"A weather-aware gradient-boosting model forecasts PM2.5 a day ahead with an error of {f1(t['MAE'])} µg/m³, {t['Skill_pct']:.0f} % lower than assuming tomorrow equals today. The gain holds "
    f"in every cross-validation period and every city, and exceeds what we would expect from noise. The improvement came mainly from two changes: day-ahead weather forecasts and the move from Ridge to boosting.")
d.p("The model is a sound course prototype, not an operational warning system. It predicts modelled air quality, misses the height of severe smog, serves Karachi "
    "less well, and has been tested on one two-week window. The next steps, in order of value, are:")
d.ul("compare with ground monitors, such as OpenAQ stations, and with CAMS’s own forecast;",
     "improve severe episodes with boundary-layer height, fire counts and a loss that penalises under-prediction;",
     "test on a full new year, set thresholds by city, and ask residents and agencies what a missed warning is worth.")

d.h1("References")
d.refs([
    "Government of Pakistan (2010). National Environmental Quality Standards for Ambient Air, S.R.O. 1062(I)/2010. https://faolex.fao.org/docs/pdf/pak206474.pdf",
    "Open-Meteo. Air Quality API documentation. https://open-meteo.com/en/docs/air-quality-api (accessed December 2026).",
    "Open-Meteo. Previous Runs API documentation. https://open-meteo.com/en/docs/previous-runs-api (accessed December 2026).",
    "Hyndman, R. J. and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts. https://otexts.com/fpp3/",
    "Hoerl, A. E. and Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics, 12(1), 55–67.",
    "Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics, 29(5), 1189–1232.",
    "Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30.",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. Annals of Statistics, 17(3), 1217–1241.",
    "Diebold, F. X. and Mariano, R. S. (1995). Comparing Predictive Accuracy. Journal of Business & Economic Statistics, 13(3), 253–263.",
    "ASEAN Haze Portal. Assessment of Malaysia-wide PM2.5 Forecasts from a Global Model. https://hazeportal.asean.org/?p=14182 (accessed December 2026).",
    "The Express Tribune (2026). Pakistan can no longer wait for personal data protection law. https://tribune.com.pk/story/2625470/",
    "Mitchell, M. et al. (2019). Model Cards for Model Reporting. Proceedings of FAT* 2019. https://arxiv.org/abs/1810.03993",
    "World Health Organization (2021). WHO global air quality guidelines. Geneva."])
d.br()

d.h1("Appendix A: Change Log")
d.table("Changes after each assignment", ["Stage", "Change", "Reason"], [
    ["After Assignment 3", "Added a 24-hour forecasting task to the descriptive analysis; added SC5, SC6 and R1 to R9", "Assignment 4 required modelling traced to requirements"],
    ["After Assignment 3", "Treated Rawalpindi and Islamabad as one series; made leakage an active check", "Both cities fall in one grid cell; lag features create leakage risk"],
    ["After Assignment 4", "Replaced the modelling dataset with verified API data and recomputed all results", "Assignment 4 scores could not be reproduced (Table 10)"],
    ["After Assignment 4", "Extended history from 92 days to 27.6 months", "Learn from earlier smog seasons"],
    ["After Assignment 4", "Added archived day-ahead weather forecasts", "Assignment 4 named missing weather as the likely cause of its worst errors"],
    ["After Assignment 4", "Feature choice repeated by backward elimination over six seasonal folds", "Base the choice on all seasons, not one autumn"],
    ["After Assignment 4", "Added intervals, significance tests, daily-mean alerts and city-level checks", "Assignment 4 noted that small differences were within noise"],
    ["After Assignment 4", "Changed the final model from Ridge to gradient boosting", "Lower error in cross-validation, validation and test"],
    ["Instructor feedback", "[ADD: feedback received on Assignments 3 and 4, and the change made for each point]", "[ADD]"]], [21, 43, 36])
d.p("**Assignment 4 data check.** We re-ran the Assignment 4 set-up on API data for the same dates and split. The row counts match exactly (5,884, 1,184 and 1,284), but the scores do not. "
    "Persistence has no settings, so its different score shows that the data differs, not the code. Assignment 3 values match the API to two decimals for all five cities.")
d.table("Validation MAE published in Assignment 4 and recomputed on API data (92-day window)", ["Model", "Published", "Recomputed"],
        [[n, f1(r["MAE_published"]), f1(r["MAE_reproduced"])] for n, r in rep.iterrows()], [40, 20, 20], num=(1, 2))

hp = csv("hyperparameter_search")
best = lambda k, t: hp[(hp["learner"] == k) & (hp["target"] == t)].sort_values("CV_MAE").iloc[0]
pr = lambda s: ", ".join(f"{a.replace('_', ' ')} {b}" for a, b in json.loads(s).items())
d.h1("Appendix B: Search and Threshold Details")
d.p("Ridge grid: alpha 0.1, 1, 10, 100, 1000, 10000. Boosting grid: learning rate and iterations (0.03, 300), (0.03, 600), (0.1, 200); leaf nodes 8, 15, 31; "
    "minimum samples per leaf 50, 200; L2 penalty fixed at 1. Search fits used every third training hour to save time; the scores in Table 4 use every hour. "
    "All 288 results are in results/hyperparameter_search.csv.")
d.table("Best setting for each learner and target", ["Model", "Best parameters", "Search CV MAE"],
        [[n, pr(best(k, tt)["params"]), f2(best(k, tt)["CV_MAE"])] for n, k, tt in (("Ridge (level)", "ridge", "level"), ("Ridge (change)", "ridge", "change"),
         ("Gradient boosting (level)", "hgb", "level"), ("Gradient boosting (change)", "hgb", "change"))], [27, 55, 18], num=(2,))
last = abl[(abl["model"] == "hgb") & (abl["step"] == abl[abl["model"] == "hgb"]["step"].max())]
base_final = abl[(abl["model"] == "hgb") & (abl["decision"] == "DROPPED")]["CV_MAE"].iloc[-1]
gn = {"co_pollutants": "Other pollutants", "calendar_hour": "Hour of day", "weather_target": "Weather forecast for t+24", "weather_change": "Weather change to t+24"}
d.table(f"Final elimination step for gradient boosting (stride-3 search fits): CV MAE when each kept group is removed (all kept: {base_final:.2f})", ["Group removed", "CV MAE", "Increase"],
        [[gn[r["candidate"]], f2(r["CV_MAE"]), f"{100*(r['CV_MAE']/base_final-1):+.1f} %"] for _, r in last.iterrows()], [40, 20, 20], num=(1, 2))
d.table("Best alert threshold by assumed cost of a miss (cross-validation)", ["Cost of a miss, in false alarms", "Threshold", "Precision", "Recall", "False alarms", "Missed"],
        [[i, f"{r['threshold']:g}", f2(r["Precision"]), f2(r["Recall"]), f"{int(r['FalseAlarms']):,}", f"{int(r['Missed']):,}"] for i, r in tc.iterrows()],
        [30, 14, 14, 14, 14, 14], num=range(6))

d.h1("Appendix C: Model Card")
d.table("Model card", ["Item", "Description"], [
    ["Model", "HistGradientBoostingRegressor, 600 iterations, 15 leaves; 27 features; predicts the change in log PM2.5 over 24 hours"],
    ["Intended use", "Education and exploratory day-ahead outlook for Islamabad/Rawalpindi, Lahore, Karachi and Peshawar"],
    ["Not for", "Official warnings, medical decisions, legal compliance, neighbourhood claims, other cities"],
    ["Training data", "CAMS air quality and archived forecasts from Open-Meteo, 3 Sep 2024 to 4 Dec 2026"],
    ["Performance", f"Test MAE {f1(t['MAE'])} µg/m³; exceedance recall {f2(h['Recall'])}, precision {f2(h['Precision'])}"],
    ["Known failures", "Under-predicts above 150 µg/m³; weaker alerts in Karachi"],
    ["Maintenance", "Retrain at least each season; check inputs for missing or changed data before use"]], [20, 80])

if __name__ == "__main__":
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    to_docx(d, out / "Final_CCP_Report.docx")
    print("Word saved; PDF saved" if to_pdf(d, out / "Final_CCP_Report.pdf") else "Word saved; no browser found for PDF")
