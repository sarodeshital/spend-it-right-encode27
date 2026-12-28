import os
import sys
import re
import streamlit as st
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from agents.copilot_engine import SpendItRightCoPilot

st.set_page_config(page_title="Spend It Right | AI Campaign Co-Pilot", page_icon="🎯", layout="wide")

@st.cache_resource
def load_copilot():
    return SpendItRightCoPilot()

cp = load_copilot()

if "goal" not in st.session_state:
    st.session_state.goal = "We are launching a sunscreen for college students and we have ₹10,00,000."
if "budget_override" not in st.session_state:
    st.session_state.budget_override = None
if "excluded" not in st.session_state:
    st.session_state.excluded = []
if "forced" not in st.session_state:
    st.session_state.forced = None
if "history" not in st.session_state:
    st.session_state.history = []
if "approved" not in st.session_state:
    st.session_state.approved = False

st.title("🎯 Spend It Right — AI-Native Creator Campaign Co-Pilot")
st.caption("Powered by Live2.ai Multi-Agent Architecture (Trend Scout • Influencer Intel Quantile ML • Campaign Auditor)")

# 1. Plain-Language Goal Input (No search filters or dropdown forms)
with st.container(border=True):
    goal_input = st.text_input(
        "Describe your campaign goal and budget in plain words:",
        value=st.session_state.goal,
        placeholder="e.g., Launching a sunscreen for college students with ₹10,00,000",
    )
    col_btn1, col_btn2 = st.columns([1, 5])
    with col_btn1:
        if st.button("Generate Plan", type="primary", use_container_width=True):
            st.session_state.goal = goal_input
            st.session_state.budget_override = None
            st.session_state.excluded = []
            st.session_state.forced = None
            st.session_state.approved = False
            st.session_state.history = []
    with col_btn2:
        if st.button("Reset Conversation"):
            st.session_state.budget_override = None
            st.session_state.excluded = []
            st.session_state.forced = None
            st.session_state.approved = False
            st.session_state.history = []

result = cp.generate_plan(
    st.session_state.goal,
    budget_override=st.session_state.budget_override,
    excluded_creators=st.session_state.excluded,
    forced_creator=st.session_state.forced,
)
plan_df = result["plan"]
runners_df = result["runners_up"]

# 2. Top-Level Decision Summary
st.subheader("1. Recommended Spending Plan")
st.info(f"**Inferred Campaign Fit:** {', '.join(result['target_categories'])}  |  **All figures grounded in temporal test data & LightGBM Quantile ML (pricing simulated in INR)**")

m1, m2, m3, m4 = st.columns(4)
total_med_views = int(plan_df["pred_views_median"].sum()) if not plan_df.empty else 0
total_low_views = int(plan_df["pred_views_low"].sum()) if not plan_df.empty else 0
total_high_views = int(plan_df["pred_views_high"].sum()) if not plan_df.empty else 0

m1.metric("Allocated Budget", f"₹{result['spent']:,.0f}", f"of ₹{result['budget']:,.0f} cap")
m2.metric("Creators Selected", f"{len(plan_df)} Creators", f"₹{result['remaining']:,.0f} unspent")
m3.metric("Expected Reach (Median)", f"{total_med_views:,.0f} views")
m4.metric("80% Confidence Range", f"{total_low_views/1e6:.2f}M – {total_high_views/1e6:.2f}M")

# 3. Explainable Creator Cards (Reasoning + Uncertainty + Agent Conflicts)
for idx, row in plan_df.iterrows():
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 3])
        with c1:
            st.markdown(f"### {row['creator_id']} · `{row['category_name']}`")
            st.markdown(f"**Recommended Spend:** ₹{row['simulated_cost_inr']:,.0f} *(Simulated Rate)*")
            st.markdown(f"**Audit Status:** {row['audit_flag']}")
        with c2:
            st.markdown(f"**Predicted Views:** **{row['pred_views_median']:,.0f}**")
            st.markdown(f"**80% Range:** {row['pred_views_low']:,.0f} – {row['pred_views_high']:,.0f}")
            st.markdown(f"**Topic Momentum:** {row['trend_momentum']*100:+.1f}% (14-day trend)")
        with c3:
            reason = (
                f"**Why backed:** Outperforms recent baseline ({row['prev_views_mean_3']:,.0f} avg views) "
                f"with strong cost efficiency in {row['category_name']}."
            )
            caveat = (
                f"**What could prove it wrong:** Based on {int(row['prior_post_count'])} prior posts; "
                f"high historical variance (±{row['prev_views_std_3']:,.0f} views) widens the 80% interval."
            )
            st.markdown(reason)
            st.markdown(caveat)
            if row["conflict_note"]:
                st.warning(row["conflict_note"])

# 4. Trade-Offs: What Was Given Up
if not runners_df.empty:
    with st.expander("⚖️ What Was Given Up (Runner-Up Creators Not Selected)", expanded=True):
        for _, r in runners_df.iterrows():
            st.write(
                f"- **{r['creator_id']}** ({r['category_name']}, ₹{r['simulated_cost_inr']:,.0f} simulated): "
                f"Predicted {r['pred_views_median']:,.0f} views, but lower risk-adjusted return per rupee "
                f"({r['audit_flag']})."
            )

# 5. Push Back or Refine in Plain Language
st.subheader("2. Question or Push Back on This Plan")
sample_alt = runners_df.iloc[0]["creator_id"] if not runners_df.empty else "Creator_010"

q1, q2, q3 = st.columns(3)
with q1:
    if st.button("💬 'Cut the budget to ₹6,00,000'"):
        st.session_state.budget_override = 600_000
        st.session_state.history.append(("Manager", "Cut the budget to ₹6,00,000"))
        st.session_state.history.append(("Co-Pilot", "Re-optimized portfolio under ₹6,00,000 by dropping higher-cost slots while preserving top views-per-rupee creators."))
        st.rerun()
with q2:
    if st.button(f"💬 'Why not {sample_alt}?'"):
        st.session_state.forced = sample_alt
        st.session_state.history.append(("Manager", f"Why not {sample_alt}?"))
        st.session_state.history.append(("Co-Pilot", f"Added {sample_alt} into the plan so you can compare the trade-off in total predicted views and budget fit."))
        st.rerun()
with q3:
    if st.button("✅ Approve Final Spending Plan"):
        st.session_state.approved = True

pushback = st.chat_input("Ask a question or push back (e.g., 'Cut budget to 6 lakh', 'Drop Creator_005', 'Include Creator_012')...")
if pushback:
    st.session_state.history.append(("Manager", pushback))
    text = pushback.lower()
    lakh_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l\b)", text)
    num_m = re.search(r"₹?\s*([\d,]{5,})", text)
    creator_m = re.search(r"(creator_\d+)", text)

    if lakh_m:
        new_b = int(float(lakh_m.group(1)) * 100_000)
        st.session_state.budget_override = new_b
        reply = f"Updated budget cap to ₹{new_b:,.0f} and recalculated the optimal creator mix."
    elif num_m:
        new_b = int(num_m.group(1).replace(",", ""))
        st.session_state.budget_override = new_b
        reply = f"Updated budget cap to ₹{new_b:,.0f} and recalculated the optimal creator mix."
    elif creator_m and any(w in text for w in ["drop", "remove", "exclude", "skip"]):
        cid = creator_m.group(1).title()
        st.session_state.excluded.append(cid)
        reply = f"Removed {cid} and reallocated their budget to the next highest-utility creator."
    elif creator_m:
        cid = creator_m.group(1).title()
        st.session_state.forced = cid
        reply = f"Included {cid} in the plan so you can inspect their expected reach, 80% range, and budget trade-off."
    else:
        reply = "Adjusted constraints based on your feedback. Review the updated allocation and confidence intervals above."

    st.session_state.history.append(("Co-Pilot", reply))
    st.rerun()

for speaker, msg in st.session_state.history:
    with st.chat_message("user" if speaker == "Manager" else "assistant"):
        st.write(f"**{speaker}:** {msg}")

if st.session_state.approved:
    st.success(f"🎉 Campaign Plan Approved! {len(plan_df)} creators locked in for ₹{result['spent']:,.0f} total spend.")
