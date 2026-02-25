# app.py
# Streamlit Training Site: Data Mining "Duplicates" + "Retro Concepts"
# Run:
#   pip install streamlit pandas numpy
#   streamlit run app.py

import json
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

APP_TITLE = "Data Mining Training Site — Duplicates & Retro Concepts"
DATA_DIR = ".training_data"
PROGRESS_FILE = os.path.join(DATA_DIR, "progress.json")

# -----------------------------
# Utilities
# -----------------------------
def ensure_data_dir():
   os.makedirs(DATA_DIR, exist_ok=True)

def load_progress() -> Dict:
   ensure_data_dir()
   if os.path.exists(PROGRESS_FILE):
       try:
           with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
               return json.load(f)
       except Exception:
           return {}
   return {}

def save_progress(progress: Dict):
   ensure_data_dir()
   with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
       json.dump(progress, f, indent=2)

def now_str():
   return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def pct(a, b):
   return 0 if b == 0 else round(100 * a / b, 1)

def safe_div(a, b):
   return 0.0 if b == 0 else a / b

# -----------------------------
# Synthetic training data
# -----------------------------
def gen_synthetic_claims(n_claims=3000, seed=7) -> pd.DataFrame:
   rng = np.random.default_rng(seed)
   random.seed(seed)

   payers = ["Commercial", "Medicare", "Medicaid", "MA"]
   states = ["TX", "FL", "CA", "NY", "IL", "GA", "AZ"]
   providers = [f"NPI{1000000000+i}" for i in range(60)]
   members = [f"MBR{100000+i}" for i in range(1200)]
   facilities = ["HOPD", "ASC", "PROF", "SNF", "HH", "IRF"]
   pos_codes = ["11", "19", "22", "23", "31", "12"]

   cpts = ["99213", "99214", "93000", "J1885", "20610", "71046", "97110", "62323", "64483", "G0151"]
   mods = ["", "25", "59", "76", "77", "RT", "LT", "XU", "XE"]

   start = datetime(2025, 1, 1)
   dates = [start + timedelta(days=int(x)) for x in rng.integers(0, 365, n_claims)]

   df = pd.DataFrame({
       "claim_id": [f"CLM{1000000+i}" for i in range(n_claims)],
       "member_id": rng.choice(members, n_claims),
       "provider_npi": rng.choice(providers, n_claims),
       "facility_type": rng.choice(facilities, n_claims, p=[0.25, 0.1, 0.35, 0.1, 0.1, 0.1]),
       "state": rng.choice(states, n_claims),
       "payer": rng.choice(payers, n_claims),
       "dos": pd.to_datetime(dates),
       "pos": rng.choice(pos_codes, n_claims),
       "cpt": rng.choice(cpts, n_claims),
       "mod1": rng.choice(mods, n_claims),
       "units": rng.integers(1, 5, n_claims),
       "billed_amt": np.round(rng.uniform(50, 3500, n_claims), 2),
   })
   # allowed and paid
   df["allowed_amt"] = np.round(df["billed_amt"] * rng.uniform(0.25, 0.85, n_claims), 2)
   df["paid_amt"] = np.round(df["allowed_amt"] * rng.uniform(0.5, 1.0, n_claims), 2)

   # payment date (with lag)
   lag_days = rng.integers(3, 60, n_claims)
   df["paid_date"] = df["dos"] + pd.to_timedelta(lag_days, unit="D")

   # claim_type (simplified)
   df["claim_type"] = np.where(df["facility_type"].isin(["HOPD", "ASC", "SNF", "HH", "IRF"]), "Institutional", "Professional")

   # Create controlled "duplicate" patterns
   # 1) Exact duplicates: same member/provider/dos/cpt/mod/units/paid_amt
   dup_idx = rng.choice(df.index, size=int(n_claims * 0.06), replace=False)
   dup_rows = df.loc[dup_idx].copy()
   dup_rows["claim_id"] = [f"CLM{2000000+i}" for i in range(len(dup_rows))]
   # Slightly different paid_date to mimic reprocessing
   dup_rows["paid_date"] = dup_rows["paid_date"] + pd.to_timedelta(rng.integers(0, 10, len(dup_rows)), unit="D")
   df = pd.concat([df, dup_rows], ignore_index=True)

   # 2) Line-like duplicates: same claim, different claim_id but same core fields except mod
   near_idx = rng.choice(df.index, size=int(n_claims * 0.04), replace=False)
   near_rows = df.loc[near_idx].copy()
   near_rows["claim_id"] = [f"CLM{3000000+i}" for i in range(len(near_rows))]
   # tweak modifier to create "potential duplicate"
   near_rows["mod1"] = rng.choice(["59", "XU", ""], len(near_rows))
   # small paid variance
   near_rows["paid_amt"] = np.round(near_rows["paid_amt"] * rng.uniform(0.9, 1.1, len(near_rows)), 2)
   df = pd.concat([df, near_rows], ignore_index=True)

   # Create "retro concept" signals
   # retro_flag is ground truth: cases where a rule changed, or a retro adjudication opportunity exists
   # We simulate some retro logic:
   # - Certain CPTs in certain POS/facility get new coverage or bundling logic
   # - Paid_date older than X, and allowed/paid pattern suggests misadjudication
   retro_cpts = {"62323", "64483", "G0151"}  # just examples for training
   df["retro_rule_bucket"] = np.where(df["cpt"].isin(list(retro_cpts)), "Policy/Payment Change", "None")

   # add an "adjudication_version" to mimic policy change timeline
   change_date = pd.to_datetime("2025-08-01")
   df["adjudication_version"] = np.where(df["paid_date"] < change_date, "v1_pre_change", "v2_post_change")

   # Ground truth retro: paid under v1 + in retro_cpts + certain facility_type or POS
   retro_truth = (
       (df["adjudication_version"] == "v1_pre_change")
       & (df["cpt"].isin(list(retro_cpts)))
       & (df["facility_type"].isin(["PROF", "HOPD"]))
       & (df["pos"].isin(["11", "22", "23"]))
   )
   # plus a financial signal
   retro_truth = retro_truth & (df["paid_amt"] > np.percentile(df["paid_amt"], 60))
   df["retro_truth"] = retro_truth.astype(int)

   # Label for duplicates truth
   # exact duplicate truth: same member/provider/dos/cpt/mod/units/paid_amt appears >1
   key_cols = ["member_id", "provider_npi", "dos", "cpt", "mod1", "units", "paid_amt"]
   df["dup_group_size"] = df.groupby(key_cols)["claim_id"].transform("count")
   df["dup_truth_exact"] = (df["dup_group_size"] > 1).astype(int)

   # near-duplicate truth: same member/provider/dos/cpt/units appears >1 (ignoring mod and paid_amt)
   near_key_cols = ["member_id", "provider_npi", "dos", "cpt", "units"]
   df["near_group_size"] = df.groupby(near_key_cols)["claim_id"].transform("count")
   df["dup_truth_near"] = (df["near_group_size"] > 1).astype(int)

   # tidy
   df = df.drop(columns=["dup_group_size", "near_group_size"])
   return df

@st.cache_data
def get_training_data(n_claims=3000, seed=7):
   return gen_synthetic_claims(n_claims=n_claims, seed=seed)

# -----------------------------
# Rule evaluation helpers
# -----------------------------
def build_duplicate_flag(df: pd.DataFrame, rule: Dict) -> pd.Series:
   """
   rule dict example:
     {
       "type": "exact"|"near",
       "within_days": 0|1|3|7,
       "match_mod": True|False,
       "match_paid_amt": True|False,
       "paid_amt_tolerance": 0.00..0.20,
     }
   """
   within_days = int(rule.get("within_days", 0))
   match_mod = bool(rule.get("match_mod", True))
   match_paid = bool(rule.get("match_paid_amt", True))
   tol = float(rule.get("paid_amt_tolerance", 0.0))

   base_keys = ["member_id", "provider_npi", "cpt", "units"]
   if match_mod:
       base_keys.append("mod1")

   # For date window, we bucket DOS into rolling windows. Simple approach:
   # Convert DOS to day number and floor-divide by window size if >0.
   if within_days <= 0:
       dos_bucket = df["dos"].dt.date.astype(str)
   else:
       # bucket by 'within_days' groups; not perfect but good for training
       day_num = (df["dos"] - df["dos"].min()).dt.days
       dos_bucket = (day_num // within_days).astype(str)

   keys = base_keys + ["_dos_bucket"]
   tmp = df.copy()
   tmp["_dos_bucket"] = dos_bucket

   if match_paid:
       # use tolerance bucket
       if tol <= 0:
           tmp["_paid_bucket"] = tmp["paid_amt"].round(2).astype(str)
       else:
           # bucket paid_amt by relative tolerance around paid_amt; approximate with binning
           bin_size = max(1.0, tmp["paid_amt"].median() * tol)
           tmp["_paid_bucket"] = (tmp["paid_amt"] / bin_size).round(0).astype(int).astype(str)
       keys = keys + ["_paid_bucket"]

   grp = tmp.groupby(keys)["claim_id"].transform("count")
   return (grp > 1).astype(int)

def confusion(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, int]:
   y_true = y_true.astype(int)
   y_pred = y_pred.astype(int)
   tp = int(((y_true == 1) & (y_pred == 1)).sum())
   tn = int(((y_true == 0) & (y_pred == 0)).sum())
   fp = int(((y_true == 0) & (y_pred == 1)).sum())
   fn = int(((y_true == 1) & (y_pred == 0)).sum())
   return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}

def metrics_from_cm(cm: Dict[str, int]) -> Dict[str, float]:
   tp, tn, fp, fn = cm["TP"], cm["TN"], cm["FP"], cm["FN"]
   total = tp + tn + fp + fn
   precision = safe_div(tp, tp + fp)
   recall = safe_div(tp, tp + fn)
   specificity = safe_div(tn, tn + fp)
   f1 = safe_div(2 * precision * recall, precision + recall)
   accuracy = safe_div(tp + tn, total)
   return {
       "Total": total,
       "Accuracy": accuracy,
       "Precision": precision,
       "Recall": recall,
       "Specificity": specificity,
       "F1": f1,
       "FPR": safe_div(fp, fp + tn),
       "FNR": safe_div(fn, fn + tp),
   }

# -----------------------------
# Content blocks (training)
# -----------------------------
DUPLICATES_CHEATSHEET = [
   ("Exact Duplicate (Paid)", "Same member + provider + DOS + code(s) + units + (often) modifier, paid twice."),
   ("Near Duplicate", "Same member + provider + DOS + code(s) + units, but small diffs (modifier, paid variance)."),
   ("Same-Day Repeat", "Legit repeats happen; look for time, laterality, distinct modifiers, separate sessions."),
   ("Common Root Causes", "Reprocessing, corrected claims, crossover, split claims, system load/replay."),
   ("Key Fields", "member_id, provider_npi, DOS, CPT/HCPCS, units, modifiers, paid_amt, claim_type, POS."),
   ("Guardrails", "Exclude zero-pay, negative adjustments, reversals, corrected claims, or enforce paid_date order."),
]

RETRO_CHEATSHEET = [
   ("Retro Concept", "A recoverable opportunity triggered by a rule/policy/payment logic change after payment."),
   ("Triggers", "Fee schedule updates, bundling edits, coverage/LCD/NCD, contract changes, modifier logic."),
   ("Build Pattern", "Define cohort + pre/post change window + expected payment delta + validation sampling."),
   ("Key Dates", "DOS vs paid_date vs policy effective date (retro often keyed to paid_date)."),
   ("Operational Note", "Retro success depends on lookback limits, client rules, and appeal posture."),
]

QUIZ_QUESTIONS = {
   "Duplicates Basics": [
       {
           "q": "Which is the best starting key for a paid duplicate search?",
           "choices": [
               "member_id + provider_npi + dos + cpt + units (+ modifier)",
               "member_id only",
               "provider_npi only",
               "paid_amt only"
           ],
           "a": 0,
           "why": "Duplicates usually require a tight match on member/provider/date/code/units; modifiers may refine."
       },
       {
           "q": "FP in duplicate detection most commonly means…",
           "choices": [
               "A true duplicate",
               "A clean claim incorrectly flagged as duplicate",
               "A missed duplicate",
               "A claim that was never paid"
           ],
           "a": 1,
           "why": "False Positive = predicted duplicate but not actually duplicate, leading to wasted review."
       },
   ],
   "Retro Concepts Basics": [
       {
           "q": "Retro concepts are usually anchored to which timeline?",
           "choices": [
               "Provider credentialing date",
               "Paid/adjudication date vs policy effective date",
               "Member birthdate",
               "Rendering provider specialty"
           ],
           "a": 1,
           "why": "Retro opportunities typically come from policy/payment logic changes affecting adjudication."
       },
       {
           "q": "A good retro concept definition includes…",
           "choices": [
               "Only a CPT list",
               "A cohort + date logic + expected delta + exclusions",
               "Only a provider list",
               "Only state"
           ],
           "a": 1,
           "why": "You need a testable definition: who, when, expected outcome, and guardrails."
       },
   ],
}

# -----------------------------
# UI Pages
# -----------------------------
def page_home(progress: Dict):
   st.title(APP_TITLE)
   st.write(
       "This app is a **hands-on training site** to teach data mining analysts how to detect **duplicates** "
       "and design **retro concepts** using clear definitions, rule logic, and practice labs."
   )

   col1, col2, col3 = st.columns(3)
   with col1:
       st.metric("Modules Completed", progress.get("modules_completed", 0))
   with col2:
       st.metric("Quizzes Taken", progress.get("quizzes_taken", 0))
   with col3:
       st.metric("Total Quiz Score", f"{progress.get('quiz_points', 0)} pts")

   st.divider()
   st.subheader("What you'll practice")
   st.markdown(
       "- Building **duplicate detection rules** and understanding TP/TN/FP/FN\n"
       "- Designing **retro concepts** with effective-date logic\n"
       "- Running **labs** on synthetic claims\n"
       "- Tracking progress locally (JSON file)"
   )

   st.info("Tip: Use the left sidebar to navigate. Everything is safe synthetic data.")

def page_cheatsheets():
   st.header("Cheat Sheets")

   st.subheader("Duplicates")
   for title, desc in DUPLICATES_CHEATSHEET:
       st.markdown(f"**{title}** — {desc}")

   st.subheader("Retro Concepts")
   for title, desc in RETRO_CHEATSHEET:
       st.markdown(f"**{title}** — {desc}")

def page_glossary():
   st.header("Glossary")
   terms = [
       ("TP", "True Positive — correctly flagged as positive."),
       ("FP", "False Positive — flagged but not actually positive (wasted effort)."),
       ("FN", "False Negative — missed positive (lost opportunity)."),
       ("TN", "True Negative — correctly ignored."),
       ("Precision", "Among flagged, how many are truly positive."),
       ("Recall", "Among true positives, how many you flagged."),
       ("Specificity", "Among true negatives, how many you correctly ignored."),
       ("Lookback", "Maximum time allowed to pursue overpayments (contract/regulatory dependent)."),
       ("Effective Date", "Date a policy/payment change becomes active (may be DOS-based or paid-date-based)."),
   ]
   df = pd.DataFrame(terms, columns=["Term", "Meaning"])
   st.dataframe(df, use_container_width=True)

def quiz_block(topic: str, progress: Dict):
   st.subheader(f"Quiz — {topic}")
   questions = QUIZ_QUESTIONS[topic]

   score = 0
   total = len(questions)

   with st.form(key=f"quiz_{topic}"):
       user_answers = []
       for i, item in enumerate(questions):
           ans = st.radio(item["q"], item["choices"], index=None, key=f"{topic}_{i}")
           user_answers.append(ans)
       submitted = st.form_submit_button("Submit Quiz")

   if submitted:
       for i, item in enumerate(questions):
           if user_answers[i] is None:
               st.warning("Please answer all questions.")
               return
       for i, item in enumerate(questions):
           correct_choice = item["choices"][item["a"]]
           if user_answers[i] == correct_choice:
               score += 1
           else:
               st.error(f"Q{i+1}: Incorrect. Correct: **{correct_choice}**")
               st.caption(item["why"])

       st.success(f"Score: **{score}/{total}** ({pct(score, total)}%)")

       progress["quizzes_taken"] = progress.get("quizzes_taken", 0) + 1
       progress["quiz_points"] = progress.get("quiz_points", 0) + score
       progress["last_activity"] = now_str()
       save_progress(progress)

def page_quizzes(progress: Dict):
   st.header("Quizzes")
   topic = st.selectbox("Select quiz", list(QUIZ_QUESTIONS.keys()))
   quiz_block(topic, progress)

def page_data_playground():
   st.header("Training Data Playground")

   n = st.slider("Base claims (more = slower)", 500, 8000, 3000, 500)
   seed = st.number_input("Seed", min_value=1, value=7, step=1)

   df = get_training_data(n_claims=int(n), seed=int(seed))

   st.caption(f"Rows (after synthetic dup injection): {len(df):,}")
   st.dataframe(df.head(50), use_container_width=True)

   st.subheader("Quick distributions")
   c1, c2, c3 = st.columns(3)
   with c1:
       st.write("**Payer**")
       st.dataframe(df["payer"].value_counts().head(10).to_frame("count"), use_container_width=True)
   with c2:
       st.write("**Facility Type**")
       st.dataframe(df["facility_type"].value_counts().to_frame("count"), use_container_width=True)
   with c3:
       st.write("**CPT**")
       st.dataframe(df["cpt"].value_counts().head(10).to_frame("count"), use_container_width=True)

def page_duplicates_lab(progress: Dict):
   st.header("Lab — Duplicates Rule Builder")
   st.write("Design a duplicate detection rule, run it on training data, and review TP/TN/FP/FN + examples.")

   n = st.slider("Base claims", 500, 8000, 3000, 500, key="dup_n")
   seed = st.number_input("Seed", min_value=1, value=7, step=1, key="dup_seed")
   df = get_training_data(n_claims=int(n), seed=int(seed))

   st.subheader("1) Choose your rule")
   rule_type = st.selectbox("Rule Type", ["exact", "near"], index=0)
   within_days = st.selectbox("Date window bucketing (training approximation)", [0, 1, 3, 7], index=0)
   match_mod = st.checkbox("Match modifier (mod1)", value=True)
   match_paid = st.checkbox("Match paid amount (bucketed)", value=True)
   paid_tol = st.slider("Paid amount tolerance (bucket bin size)", 0.0, 0.25, 0.0, 0.01)

   rule = {
       "type": rule_type,
       "within_days": within_days,
       "match_mod": match_mod,
       "match_paid_amt": match_paid,
       "paid_amt_tolerance": paid_tol,
   }

   # Ground truth
   y_true = df["dup_truth_exact"] if rule_type == "exact" else df["dup_truth_near"]

   st.subheader("2) Run rule")
   y_pred = build_duplicate_flag(df, rule)
   cm = confusion(y_true, y_pred)
   m = metrics_from_cm(cm)

   c1, c2, c3, c4 = st.columns(4)
   c1.metric("TP", f"{cm['TP']:,}")
   c2.metric("FP", f"{cm['FP']:,}")
   c3.metric("FN", f"{cm['FN']:,}")
   c4.metric("TN", f"{cm['TN']:,}")

   st.write(pd.DataFrame(
       {
           "Metric": ["Accuracy", "Precision", "Recall", "Specificity", "F1", "FPR", "FNR"],
           "Value": [round(m["Accuracy"], 4), round(m["Precision"], 4), round(m["Recall"], 4),
                     round(m["Specificity"], 4), round(m["F1"], 4), round(m["FPR"], 4), round(m["FNR"], 4)]
       }
   ))

   st.subheader("3) Review examples")
   tab1, tab2, tab3 = st.tabs(["True Positives", "False Positives", "False Negatives"])

   cols_show = ["claim_id","member_id","provider_npi","dos","paid_date","cpt","mod1","units","paid_amt","facility_type","pos","payer","state"]

   with tab1:
       ex = df[(y_true == 1) & (y_pred == 1)][cols_show].head(50)
       st.dataframe(ex, use_container_width=True)
   with tab2:
       ex = df[(y_true == 0) & (y_pred == 1)][cols_show].head(50)
       st.dataframe(ex, use_container_width=True)
       st.caption("Training tip: FP review usually drives exclusions (corrected claims, distinct modifiers, etc.).")
   with tab3:
       ex = df[(y_true == 1) & (y_pred == 0)][cols_show].head(50)
       st.dataframe(ex, use_container_width=True)
       st.caption("Training tip: FN review usually drives loosening keys or widening windows/tolerances.")

   st.divider()
   if st.button("Mark Duplicates Lab Completed ✅"):
       progress["modules_completed"] = progress.get("modules_completed", 0) + 1
       progress["last_activity"] = now_str()
       save_progress(progress)
       st.success("Saved progress.")

def page_retro_lab(progress: Dict):
   st.header("Lab — Retro Concept Builder")
   st.write("Create a retro concept definition, apply it to training data, and evaluate performance.")

   n = st.slider("Base claims", 500, 8000, 3000, 500, key="retro_n")
   seed = st.number_input("Seed", min_value=1, value=7, step=1, key="retro_seed")
   df = get_training_data(n_claims=int(n), seed=int(seed))

   st.subheader("1) Define the retro concept")
   st.caption("Training model: retro_truth is synthetic ground truth for a retro opportunity.")

   cpt_list = st.multiselect("CPT/HCPCS cohort", sorted(df["cpt"].unique().tolist()), default=["62323","64483","G0151"])
   facility = st.multiselect("Facility Type", sorted(df["facility_type"].unique().tolist()), default=["PROF","HOPD"])
   pos = st.multiselect("POS", sorted(df["pos"].unique().tolist()), default=["11","22","23"])

   paid_before = st.date_input("Paid before (simulate pre-change window end)", value=datetime(2025, 8, 1).date())
   min_paid = st.slider("Minimum paid amount", float(df["paid_amt"].min()), float(df["paid_amt"].quantile(0.95)), float(df["paid_amt"].quantile(0.6)))

   # Prediction rule for retro
   y_pred = (
       df["cpt"].isin(cpt_list)
       & df["facility_type"].isin(facility)
       & df["pos"].isin(pos)
       & (df["paid_date"].dt.date < paid_before)
       & (df["paid_amt"] >= min_paid)
   ).astype(int)

   y_true = df["retro_truth"].astype(int)

   st.subheader("2) Evaluate")
   cm = confusion(y_true, y_pred)
   m = metrics_from_cm(cm)

   c1, c2, c3, c4 = st.columns(4)
   c1.metric("TP", f"{cm['TP']:,}")
   c2.metric("FP", f"{cm['FP']:,}")
   c3.metric("FN", f"{cm['FN']:,}")
   c4.metric("TN", f"{cm['TN']:,}")

   st.write(pd.DataFrame(
       {
           "Metric": ["Accuracy", "Precision", "Recall", "Specificity", "F1"],
           "Value": [round(m["Accuracy"], 4), round(m["Precision"], 4), round(m["Recall"], 4),
                     round(m["Specificity"], 4), round(m["F1"], 4)]
       }
   ))

   st.subheader("3) Review candidates")
   cols_show = ["claim_id","member_id","provider_npi","dos","paid_date","cpt","mod1","units","paid_amt","facility_type","pos","payer","state","adjudication_version"]
   st.dataframe(df[y_pred == 1][cols_show].sort_values("paid_amt", ascending=False).head(100), use_container_width=True)

   st.divider()
   st.subheader("Retro concept write-up (auto-generated)")
   concept_name = st.text_input("Concept name", value="Retro: Pre-change CPT cohort reprice")
   writeup = f"""
**Concept:** {concept_name}

**Cohort:**
- CPT/HCPCS in {', '.join(cpt_list) if cpt_list else '[none]'}
- Facility Type in {', '.join(facility) if facility else '[none]'}
- POS in {', '.join(pos) if pos else '[none]'}

**Date Logic (Training):**
- Identify claims **paid before {paid_before.isoformat()}** (pre-change adjudication window)

**Financial Signal:**
- Paid amount >= {min_paid:,.2f}

**Outcome:**
- Flag as retro candidate for review / repricing / recovery per client rules.

**Suggested Exclusions (add in production):**
- Reversals/voids, corrected claims, coordination-of-benefits scenarios, contract carve-outs, lookback limit violations.
"""
   st.markdown(writeup)

   if st.button("Mark Retro Lab Completed ✅"):
       progress["modules_completed"] = progress.get("modules_completed", 0) + 1
       progress["last_activity"] = now_str()
       save_progress(progress)
       st.success("Saved progress.")

def page_flashcards():
   st.header("Flashcards")
   cards = [
       ("Duplicates: best starting join key?", "member_id + provider_npi + DOS + CPT/HCPCS + units (+ modifier)."),
       ("Duplicates: FP cost?", "Wasted chart pull / analyst time / provider abrasion."),
       ("Duplicates: FN cost?", "Missed savings opportunity."),
       ("Retro: needs what 4 parts?", "Cohort, date logic, expected delta, exclusions/guardrails."),
       ("Retro: anchor date?", "Often paid/adjudication date vs policy effective date (depends on rules)."),
   ]
   idx = st.number_input("Card #", min_value=1, max_value=len(cards), value=1, step=1)
   q, a = cards[idx - 1]
   st.markdown(f"**Q:** {q}")
   if st.button("Show answer"):
       st.success(a)

def page_admin(progress: Dict):
   st.header("Admin / Progress")
   st.json(progress)

   c1, c2 = st.columns(2)
   with c1:
       if st.button("Reset progress (local)"):
           save_progress({})
           st.success("Progress reset. Refresh the page.")
   with c2:
       if st.button("Create a sample completion"):
           progress["modules_completed"] = progress.get("modules_completed", 0) + 1
           progress["quizzes_taken"] = progress.get("quizzes_taken", 0) + 1
           progress["quiz_points"] = progress.get("quiz_points", 0) + 1
           progress["last_activity"] = now_str()
           save_progress(progress)
           st.success("Updated progress.")

# -----------------------------
# App Shell
# -----------------------------
def main():
   st.set_page_config(page_title=APP_TITLE, layout="wide")
   progress = load_progress()

   with st.sidebar:
       st.title("Navigation")
       page = st.radio(
           "Go to",
           [
               "Home",
               "Cheat Sheets",
               "Glossary",
               "Quizzes",
               "Training Data",
               "Lab: Duplicates",
               "Lab: Retro Concepts",
               "Flashcards",
               "Admin / Progress",
           ],
       )

       st.divider()
       st.caption("Progress (local)")
       st.write(f"Modules: **{progress.get('modules_completed', 0)}**")
       st.write(f"Quizzes: **{progress.get('quizzes_taken', 0)}**")
       st.write(f"Points: **{progress.get('quiz_points', 0)}**")
       if progress.get("last_activity"):
           st.caption(f"Last activity: {progress['last_activity']}")

   if page == "Home":
       page_home(progress)
   elif page == "Cheat Sheets":
       page_cheatsheets()
   elif page == "Glossary":
       page_glossary()
   elif page == "Quizzes":
       page_quizzes(progress)
   elif page == "Training Data":
       page_data_playground()
   elif page == "Lab: Duplicates":
       page_duplicates_lab(progress)
   elif page == "Lab: Retro Concepts":
       page_retro_lab(progress)
   elif page == "Flashcards":
       page_flashcards()
   elif page == "Admin / Progress":
       page_admin(progress)

if __name__ == "__main__":
   main()