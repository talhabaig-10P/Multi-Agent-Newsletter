"""
Multi-Agent Newsletter Pipeline — Streamlit Web UI
Run: streamlit run newsletter_pipeline/app.py --server.port 5000
"""

import os
import sys
import threading
import time
from datetime import datetime
from io import StringIO
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from newsletter_pipeline import store
from newsletter_pipeline.agents.preference_agent import _fallback_parser, run_preference_agent
from newsletter_pipeline.config import LLM_PROVIDER, OLLAMA_MODEL, OLLAMA_BASE_URL
from newsletter_pipeline.evaluation import TEST_PROFILES, run_evaluation
from newsletter_pipeline.feedback import process_feedback

st.set_page_config(
    page_title="Newsletter Pipeline",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUTPUT_BASE = Path("newsletter_pipeline/outputs")
EVAL_DIR = Path("newsletter_pipeline/eval_results")

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _list_newsletters(profile_id: str = None):
    newsletters = []
    base = OUTPUT_BASE / profile_id if profile_id else OUTPUT_BASE
    if not base.exists():
        return newsletters
    for f in sorted(base.glob("**/*.md"), key=os.path.getmtime, reverse=True):
        if "sample_" not in f.name:
            newsletters.append(f)
    return newsletters


def _all_newsletters():
    all_files = []
    if not OUTPUT_BASE.exists():
        return all_files
    for f in sorted(OUTPUT_BASE.glob("**/*.md"), key=os.path.getmtime, reverse=True):
        if "sample_" not in f.name:
            all_files.append(f)
    return all_files


def _run_pipeline_thread(user_input, profile_id, result_container):
    """Run the full pipeline in a background thread."""
    try:
        from newsletter_pipeline.agents.fetcher_agent import run_fetcher_agent
        from newsletter_pipeline.agents.relevance_agent import run_relevance_agent
        from newsletter_pipeline.agents.summarizer_agent import run_summarizer_agent
        from newsletter_pipeline.agents.editor_agent import run_editor_agent
        from newsletter_pipeline.feedback import apply_weights_to_preferences

        result_container["status"] = "parsing"
        result_container["log"] = []

        profile = store.get_profile(profile_id) if profile_id else None

        base_prefs = run_preference_agent(user_input)
        prefs = apply_weights_to_preferences(profile, base_prefs) if profile else base_prefs

        result_container["prefs"] = base_prefs
        result_container["status"] = "fetching"

        articles = run_fetcher_agent()
        result_container["articles_count"] = len(articles)
        result_container["status"] = "scoring"

        scored = run_relevance_agent(articles, prefs)
        result_container["scored_count"] = len(scored)

        if not scored:
            result_container["status"] = "error"
            result_container["error"] = "No relevant articles found. Try broader preferences."
            return

        result_container["status"] = "summarizing"

        summarized = run_summarizer_agent(scored, base_prefs)
        result_container["summarized_count"] = len(summarized)
        result_container["status"] = "editing"

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if profile_id:
            out_dir = OUTPUT_BASE / profile_id
        else:
            out_dir = OUTPUT_BASE
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / f"newsletter_{timestamp}.md")

        newsletter = run_editor_agent(summarized, base_prefs, output_path=out_path)

        if profile_id:
            store.increment_newsletter_count(profile_id)

        result_container["newsletter"] = newsletter
        result_container["output_path"] = out_path
        result_container["newsletter_id"] = timestamp
        result_container["status"] = "done"

    except Exception as e:
        result_container["status"] = "error"
        result_container["error"] = str(e)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📰 Newsletter Pipeline")
    st.caption(f"LLM: **{LLM_PROVIDER.upper()}**" +
               (f" · {OLLAMA_MODEL}" if LLM_PROVIDER == "ollama" else ""))
    st.divider()

    NAV_OPTIONS = ["🏠 Dashboard", "👤 Profiles", "✉️ Generate", "📄 View Newsletters",
                   "⭐ Feedback", "📊 Evaluation", "⏰ Scheduler"]
    if "nav" not in st.session_state:
        st.session_state["nav"] = NAV_OPTIONS[0]
    if "nav_override" in st.session_state:
        st.session_state["nav"] = st.session_state.pop("nav_override")
    page = st.radio("Navigation", NAV_OPTIONS, key="nav", label_visibility="collapsed")

    st.divider()
    profiles = store.list_profiles()
    st.caption(f"{len(profiles)} profile(s) · {len(_all_newsletters())} newsletter(s)")


# ─── Dashboard ────────────────────────────────────────────────────────────────

if page == "🏠 Dashboard":
    st.title("🏠 Dashboard")

    profiles = store.list_profiles()
    all_nl = _all_newsletters()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Profiles", len(profiles))
    col2.metric("Newsletters generated", sum(p["newsletter_count"] for p in profiles))
    col3.metric("Feedback entries", sum(len(p["feedback_history"]) for p in profiles))
    col4.metric("LLM Provider", LLM_PROVIDER.upper())

    st.divider()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Recent Newsletters")
        if not all_nl:
            st.info("No newsletters generated yet. Head to **Generate** to create your first one.")
        else:
            for f in all_nl[:5]:
                profile_id = f.parent.name if f.parent.name != "outputs" else None
                profile_name = ""
                if profile_id:
                    p = store.get_profile(profile_id)
                    if p:
                        profile_name = f" · {p['name']}"

                ts = f.stem.replace("newsletter_", "")
                try:
                    dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
                    date_str = dt.strftime("%b %d, %Y %H:%M")
                except:
                    date_str = ts

                with st.expander(f"📄 {date_str}{profile_name}"):
                    content = f.read_text(encoding="utf-8")
                    st.markdown(content[:1500] + "\n\n*[... click View Newsletters to read in full]*")

    with col_right:
        st.subheader("Profiles")
        if not profiles:
            st.info("No profiles yet.")
            if st.button("➕ Create profile", use_container_width=True):
                st.session_state["nav_override"] = "👤 Profiles"
                st.rerun()
        else:
            for p in profiles:
                sched = p.get("schedule", {})
                sched_str = f"🕐 {sched['time']} UTC" if sched.get("enabled") else "⏸ No schedule"
                with st.container(border=True):
                    st.markdown(f"**{p['name']}** `{p['id']}`")
                    st.caption(", ".join(p["preferences"]["topics"][:2]))
                    st.caption(f"{p['newsletter_count']} newsletters · {sched_str}")

        st.divider()

        st.subheader("Quick Generate")
        quick_input = st.text_area(
            "Preferences",
            placeholder="AI news, nothing about crypto...",
            height=80,
            key="quick_input",
        )
        if st.button("▶ Generate", use_container_width=True, type="primary"):
            if quick_input.strip():
                st.session_state["generate_input"] = quick_input
                st.session_state["generate_profile"] = None
                st.session_state["nav_override"] = "✉️ Generate"
                st.rerun()
            else:
                st.warning("Enter your preferences above.")


# ─── Profiles ─────────────────────────────────────────────────────────────────

elif page == "👤 Profiles":
    st.title("👤 User Profiles")

    tab_list, tab_create = st.tabs(["All Profiles", "Create New"])

    with tab_list:
        profiles = store.list_profiles()
        if not profiles:
            st.info("No profiles yet. Create your first one in the **Create New** tab.")
        else:
            for p in profiles:
                sched = p.get("schedule", {})
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.markdown(f"### {p['name']}  `{p['id']}`")
                        st.caption(f"Created {p['created_at'][:10]} · Updated {p['updated_at'][:10]}")

                        col_a, col_b, col_c = st.columns(3)
                        col_a.markdown("**Topics**")
                        col_a.write(", ".join(p["preferences"]["topics"]))
                        col_b.markdown("**Keywords**")
                        col_b.write(", ".join(p["preferences"]["keywords"][:5]) or "—")
                        col_c.markdown("**Excluded**")
                        col_c.write(", ".join(p["preferences"]["exclusions"]) or "None")

                        if p.get("topic_weights"):
                            st.markdown("**Learned topic weights**")
                            wt_cols = st.columns(min(len(p["topic_weights"]), 4))
                            for i, (topic, weight) in enumerate(p["topic_weights"].items()):
                                delta = weight - 1.0
                                wt_cols[i % 4].metric(
                                    topic[:20],
                                    f"{weight:.2f}",
                                    delta=f"{delta:+.2f}",
                                )

                        sched_str = f"Daily at {sched['time']} {sched.get('timezone','UTC')}" if sched.get("enabled") else "Not scheduled"
                        st.caption(f"📅 {sched_str} · 📬 {p['newsletter_count']} newsletters · ⭐ {len(p['feedback_history'])} ratings")

                    with c2:
                        if st.button("▶ Generate", key=f"gen_{p['id']}", use_container_width=True):
                            st.session_state["generate_profile"] = p["id"]
                            st.session_state["generate_input"] = p["preferences"].get("summary", "")
                            st.session_state["nav_override"] = "✉️ Generate"
                            st.rerun()
                        if st.button("🗑 Delete", key=f"del_{p['id']}", use_container_width=True):
                            store.delete_profile(p["id"])
                            st.success(f"Deleted profile {p['name']}")
                            st.rerun()

                    if p["feedback_history"]:
                        with st.expander(f"Feedback history ({len(p['feedback_history'])} entries)"):
                            for fb in p["feedback_history"][-5:]:
                                stars = "⭐" * fb["rating"] + "☆" * (5 - fb["rating"])
                                st.markdown(f"{stars} `{fb['timestamp'][:10]}`"
                                            + (f" — {fb['comment']}" if fb["comment"] else ""))

    with tab_create:
        st.subheader("Create New Profile")

        with st.form("create_profile_form"):
            name = st.text_input("Profile name", placeholder="Alice")
            pref_input = st.text_area(
                "Preferences (natural language)",
                placeholder="I want AI news and open source tools, nothing about crypto or politics",
                height=100,
            )
            col1, col2 = st.columns(2)
            with col1:
                tone = st.selectbox("Tone", ["casual", "formal", "technical"])
                tech_depth = st.selectbox("Technical depth", ["low", "medium", "high"])
            with col2:
                enable_schedule = st.checkbox("Enable daily schedule")
                schedule_time = st.text_input("Schedule time (HH:MM UTC)", value="08:00")

            submitted = st.form_submit_button("Create Profile", type="primary")

        if submitted:
            if not name or not pref_input:
                st.error("Name and preferences are required.")
            else:
                with st.spinner("Parsing preferences..."):
                    try:
                        prefs = run_preference_agent(pref_input)
                    except Exception:
                        prefs = _fallback_parser(pref_input)

                profile = store.create_profile(name, {
                    "topics": prefs.topics,
                    "keywords": prefs.keywords,
                    "exclusions": prefs.exclusions,
                    "tone": tone,
                    "technical_depth": tech_depth,
                    "summary": prefs.summary,
                })
                store.update_profile(profile["id"], {
                    "schedule": {
                        "enabled": enable_schedule,
                        "time": schedule_time,
                        "timezone": "UTC",
                    }
                })

                st.success(f"✅ Profile **{name}** created! ID: `{profile['id']}`")
                st.json({
                    "topics": prefs.topics,
                    "keywords": prefs.keywords[:5],
                    "exclusions": prefs.exclusions,
                })


# ─── Generate ─────────────────────────────────────────────────────────────────

elif page == "✉️ Generate":
    st.title("✉️ Generate Newsletter")

    profiles = store.list_profiles()
    profile_options = {"— One-off (no profile) —": None}
    profile_options.update({f"{p['name']} ({p['id']})": p["id"] for p in profiles})

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_label = st.selectbox("Profile", list(profile_options.keys()))
        selected_profile_id = profile_options[selected_label]

        default_input = ""
        if selected_profile_id:
            p = store.get_profile(selected_profile_id)
            if p:
                default_input = p["preferences"].get("summary", "")

        override = st.session_state.pop("generate_input", None)
        user_input = st.text_area(
            "Preferences",
            value=override or default_input,
            placeholder="I want AI news and open source tools, nothing about crypto",
            height=100,
        )

    with col2:
        st.markdown("**Pipeline steps**")
        st.markdown("1. 🧠 Parse preferences")
        st.markdown("2. 📡 Fetch RSS feeds")
        st.markdown("3. 🎯 Score relevance")
        st.markdown("4. ✍️ Summarize articles")
        st.markdown("5. 📝 Assemble newsletter")

        if selected_profile_id:
            p = store.get_profile(selected_profile_id)
            if p and p.get("topic_weights"):
                st.markdown("**Learned weights**")
                for topic, w in list(p["topic_weights"].items())[:3]:
                    bar = "█" * int(w * 5) + "░" * (10 - int(w * 5))
                    st.caption(f"{topic[:18]}: {bar} {w:.2f}")

    if "pipeline_result" not in st.session_state:
        st.session_state.pipeline_result = {}
    if "pipeline_running" not in st.session_state:
        st.session_state.pipeline_running = False

    run_btn = st.button(
        "▶ Run Pipeline",
        type="primary",
        disabled=st.session_state.pipeline_running,
        use_container_width=False,
    )

    if run_btn:
        if not user_input.strip():
            st.error("Please enter your preferences.")
        else:
            st.session_state.pipeline_result = {}
            st.session_state.pipeline_running = True
            thread = threading.Thread(
                target=_run_pipeline_thread,
                args=(user_input.strip(), selected_profile_id, st.session_state.pipeline_result),
                daemon=True,
            )
            thread.start()
            st.rerun()

    if st.session_state.pipeline_running:
        result = st.session_state.pipeline_result
        status = result.get("status", "starting")

        steps = {
            "parsing":     (1, "Parsing preferences with LLM..."),
            "fetching":    (2, "Fetching articles from 5 RSS feeds..."),
            "scoring":     (3, "Scoring relevance with TF-IDF..."),
            "summarizing": (4, "Generating summaries with LLM..."),
            "editing":     (5, "Assembling newsletter..."),
            "done":        (5, "Complete!"),
            "error":       (0, "Error"),
        }

        step_num, step_label = steps.get(status, (0, status))

        if status == "error":
            st.session_state.pipeline_running = False
            st.error(f"❌ Pipeline failed: {result.get('error', 'Unknown error')}")
        elif status == "done":
            st.session_state.pipeline_running = False
            st.success("✅ Newsletter generated successfully!")

            prefs = result.get("prefs")
            if prefs:
                c1, c2, c3 = st.columns(3)
                c1.metric("Articles fetched", result.get("articles_count", 0))
                c2.metric("After filtering", result.get("scored_count", 0))
                c3.metric("Summaries written", result.get("summarized_count", 0))

            st.divider()
            st.subheader("Your Newsletter")
            newsletter = result.get("newsletter", "")
            st.markdown(newsletter)

            st.divider()
            col_dl, col_fb = st.columns(2)
            with col_dl:
                st.download_button(
                    "⬇ Download Markdown",
                    data=newsletter,
                    file_name=f"newsletter_{result.get('newsletter_id', 'latest')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with col_fb:
                if selected_profile_id and st.button("⭐ Rate this newsletter", use_container_width=True):
                    st.session_state["feedback_profile"] = selected_profile_id
                    st.session_state["feedback_nl_id"] = result.get("newsletter_id")
                    st.session_state["nav_override"] = "⭐ Feedback"
                    st.rerun()
        else:
            progress_val = step_num / 5
            st.progress(progress_val, text=f"Step {step_num}/5 — {step_label}")

            if status in ("fetching", "scoring", "summarizing", "editing"):
                info_parts = []
                if "articles_count" in result:
                    info_parts.append(f"{result['articles_count']} articles fetched")
                if "scored_count" in result:
                    info_parts.append(f"{result['scored_count']} passed scoring")
                if info_parts:
                    st.caption(" · ".join(info_parts))

            time.sleep(1.5)
            st.rerun()


# ─── View Newsletters ──────────────────────────────────────────────────────────

elif page == "📄 View Newsletters":
    st.title("📄 View Newsletters")

    profiles = store.list_profiles()
    profile_filter_options = {"All profiles": None}
    profile_filter_options.update({p["name"]: p["id"] for p in profiles})

    col1, col2 = st.columns([2, 1])
    with col1:
        filter_label = st.selectbox("Filter by profile", list(profile_filter_options.keys()))
        filter_profile_id = profile_filter_options[filter_label]

    filtered = _list_newsletters(filter_profile_id)

    if not filtered:
        st.info("No newsletters found. Generate one from the **Generate** page.")
    else:
        st.caption(f"{len(filtered)} newsletter(s) found")

        nl_options = {}
        for f in filtered:
            ts = f.stem.replace("newsletter_", "")
            try:
                dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
                label = dt.strftime("%b %d, %Y %H:%M")
            except:
                label = ts
            profile_id = f.parent.name if f.parent.name != "outputs" else None
            if profile_id:
                p = store.get_profile(profile_id)
                if p:
                    label += f" — {p['name']}"
            nl_options[label] = f

        selected_label = st.selectbox("Select newsletter", list(nl_options.keys()))
        selected_file = nl_options[selected_label]

        content = selected_file.read_text(encoding="utf-8")

        col_view, col_dl = st.columns([1, 4])
        with col_view:
            st.download_button(
                "⬇ Download",
                data=content,
                file_name=selected_file.name,
                mime="text/markdown",
            )

        st.divider()
        st.markdown(content)


# ─── Feedback ─────────────────────────────────────────────────────────────────

elif page == "⭐ Feedback":
    st.title("⭐ Rate a Newsletter")

    profiles = store.list_profiles()
    if not profiles:
        st.info("Create a profile first to track feedback.")
    else:
        profile_options = {f"{p['name']} ({p['id']})": p["id"] for p in profiles}
        default_profile = st.session_state.pop("feedback_profile", None)
        default_idx = 0
        if default_profile:
            keys = list(profile_options.keys())
            for i, k in enumerate(keys):
                if profile_options[k] == default_profile:
                    default_idx = i

        selected_label = st.selectbox("Profile", list(profile_options.keys()), index=default_idx)
        selected_profile_id = profile_options[selected_label]
        profile = store.get_profile(selected_profile_id)

        all_nl = _list_newsletters(selected_profile_id)

        if not all_nl:
            st.info(f"No newsletters for **{profile['name']}** yet. Generate one first.")
        else:
            nl_options = {}
            for f in all_nl:
                ts = f.stem.replace("newsletter_", "")
                try:
                    dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
                    label = dt.strftime("%b %d, %Y %H:%M")
                except:
                    label = ts
                nl_options[label] = ts

            default_nl = st.session_state.pop("feedback_nl_id", None)
            selected_nl_label = st.selectbox("Newsletter", list(nl_options.keys()))
            newsletter_id = nl_options[selected_nl_label]

            st.divider()

            with st.form("feedback_form"):
                st.markdown("**How was this newsletter?**")
                rating = st.slider("Rating", 1, 5, 3,
                                   help="1 = poor, 3 = neutral, 5 = excellent")

                stars = "⭐" * rating + "☆" * (5 - rating)
                labels = {1: "Poor", 2: "Below average", 3: "Neutral", 4: "Good", 5: "Excellent"}
                st.caption(f"{stars} — {labels[rating]}")

                comment = st.text_area(
                    "Comments (optional)",
                    placeholder="e.g. 'loved the AI section, more Python please, less startup news'",
                    height=80,
                )
                submitted = st.form_submit_button("Submit Feedback", type="primary")

            if submitted:
                result = process_feedback(
                    profile_id=selected_profile_id,
                    newsletter_id=newsletter_id,
                    rating=rating,
                    comment=comment,
                )
                st.success(f"✅ Feedback saved! Preferences updated for future newsletters.")

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Updated Topic Weights")
                    for topic, weight in result["topic_weights"].items():
                        delta = weight - 1.0
                        st.metric(topic[:25], f"{weight:.2f}", delta=f"{delta:+.2f}")
                with col2:
                    st.subheader("Updated Keyword Weights")
                    kw_items = list(result["keyword_weights"].items())[:6]
                    for kw, weight in kw_items:
                        delta = weight - 1.0
                        st.metric(kw[:25], f"{weight:.2f}", delta=f"{delta:+.2f}")

        st.divider()
        st.subheader("Feedback History")
        if profile["feedback_history"]:
            for fb in reversed(profile["feedback_history"]):
                stars = "⭐" * fb["rating"] + "☆" * (5 - fb["rating"])
                with st.container(border=True):
                    c1, c2 = st.columns([1, 3])
                    c1.markdown(f"### {stars}")
                    c2.markdown(f"`{fb['timestamp'][:16]}`")
                    if fb.get("comment"):
                        c2.caption(fb["comment"])
        else:
            st.caption("No feedback yet.")


# ─── Evaluation ───────────────────────────────────────────────────────────────

elif page == "📊 Evaluation":
    st.title("📊 Evaluation Harness")
    st.markdown(f"Tests the pipeline against **{len(TEST_PROFILES)} predefined user profiles** "
                "using live RSS articles. Checks relevance scores, topic coverage, and exclusion violations.")

    col1, col2 = st.columns(2)
    with col1:
        quick_mode = st.toggle("Quick mode (skip LLM summarization)", value=True)
    with col2:
        st.caption("Quick mode runs in ~5s. Full mode calls the LLM for each article.")

    if "eval_result" not in st.session_state:
        st.session_state.eval_result = None
    if "eval_error" not in st.session_state:
        st.session_state.eval_error = None

    col_run, col_info = st.columns([1, 3])
    with col_run:
        run_eval = st.button("▶ Run Evaluation", type="primary", use_container_width=True)

    if run_eval:
        st.session_state.eval_result = None
        st.session_state.eval_error = None
        EVAL_DIR.mkdir(parents=True, exist_ok=True)

        with st.spinner("Running evaluation against live RSS feeds..."):
            try:
                result = run_evaluation(quick=quick_mode, output_dir=str(EVAL_DIR))
                st.session_state.eval_result = result
            except Exception as e:
                import traceback
                st.session_state.eval_error = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"

    if st.session_state.get("eval_error"):
        st.error("Evaluation failed:")
        st.code(st.session_state.eval_error, language="text")

    st.divider()
    st.subheader("Test Profiles")
    cols = st.columns(2)
    for i, tp in enumerate(TEST_PROFILES):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{tp['name']}**")
                st.caption(tp["input"][:90] + "...")
                if tp.get("forbidden"):
                    st.caption(f"Excluded: {', '.join(tp['forbidden'][:3])}")

    result = st.session_state.eval_result
    if result:
        st.divider()
        st.subheader("Results")

        grade_colors = {"A": "🟢", "B": "🟡", "C": "🟠", "D": "🔴"}
        grade = result["grade"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Grade", f"{grade_colors.get(grade, '⚪')} {grade}")
        c2.metric("Passing", f"{result['passing']}/{result['total_profiles']}")
        c3.metric("Pass rate", f"{result['pass_rate']:.0%}")
        c4.metric("Avg relevance", f"{result['avg_relevance_score']:.4f}")
        c5.metric("Violations", result["total_exclusion_violations"])

        st.divider()
        for r in result["results"]:
            status_icon = "✅" if r["passes"] else "❌"
            with st.expander(f"{status_icon} {r['profile_name']} — score: {r['avg_relevance_score']:.3f}"):
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Articles", f"{r['articles_returned']} / {r['articles_required']} req")
                col_b.metric("Avg score", f"{r['avg_relevance_score']:.4f}")
                col_c.metric("Topic coverage", f"{r['topic_coverage']:.0%}")

                if r["exclusion_violations"]:
                    st.warning("Exclusion violations:")
                    for v in r["exclusion_violations"]:
                        st.caption(f"⚠ {v}")

                if r["top_articles"]:
                    st.markdown("**Top articles:**")
                    for a in r["top_articles"]:
                        st.caption(f"[{a['score']:.3f}] `{a['source']}` — {a['title']}")

        report_files = sorted(EVAL_DIR.glob("*.md"), reverse=True)
        if report_files:
            st.divider()
            latest = report_files[0]
            st.download_button(
                "⬇ Download Evaluation Report (Markdown)",
                data=latest.read_text(encoding="utf-8"),
                file_name=latest.name,
                mime="text/markdown",
            )


# ─── Scheduler ────────────────────────────────────────────────────────────────

elif page == "⏰ Scheduler":
    st.title("⏰ Daily Scheduler")
    st.markdown("Configure daily newsletter generation. Start the scheduler process separately.")

    with st.container(border=True):
        st.markdown("**How to run the scheduler**")
        st.code("python3 -m newsletter_pipeline.scheduler", language="bash")
        st.caption(
            "The scheduler runs as a persistent background process. "
            "It checks all profiles with scheduling enabled and generates newsletters at the configured time."
        )

    st.divider()

    profiles = store.list_profiles()
    if not profiles:
        st.info("Create profiles first to configure their schedules.")
    else:
        st.subheader("Profile Schedules")
        for p in profiles:
            sched = p.get("schedule", {})
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
                c1.markdown(f"**{p['name']}** `{p['id']}`")
                c1.caption(", ".join(p["preferences"]["topics"][:2]))

                enabled = c2.toggle(
                    "Enabled",
                    value=sched.get("enabled", False),
                    key=f"sched_enabled_{p['id']}",
                )
                time_val = c3.text_input(
                    "Time (HH:MM UTC)",
                    value=sched.get("time", "08:00"),
                    key=f"sched_time_{p['id']}",
                )

                if c4.button("Save", key=f"sched_save_{p['id']}"):
                    store.update_profile(p["id"], {
                        "schedule": {
                            "enabled": enabled,
                            "time": time_val,
                            "timezone": "UTC",
                        }
                    })
                    st.success(f"Schedule updated for **{p['name']}**")
                    st.rerun()

        st.divider()

        enabled_profiles = [p for p in profiles if p.get("schedule", {}).get("enabled")]
        if enabled_profiles:
            st.subheader(f"Enabled schedules ({len(enabled_profiles)})")
            for p in enabled_profiles:
                sched = p["schedule"]
                st.markdown(
                    f"- **{p['name']}** — daily at `{sched['time']} UTC` "
                    f"· last generated: {p['updated_at'][:10]}"
                )
        else:
            st.info("No schedules enabled yet. Toggle **Enabled** on any profile above.")

    st.divider()

    env_time = os.getenv("NEWSLETTER_DAILY_TIME", "08:00")
    st.subheader("Global Default Schedule")
    st.markdown(f"Default fallback time: **{env_time} UTC**")
    st.caption("Set `NEWSLETTER_DAILY_TIME=HH:MM` environment variable to change the global default.")
