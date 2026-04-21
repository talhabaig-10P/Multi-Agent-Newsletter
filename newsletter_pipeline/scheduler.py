"""
Daily Newsletter Scheduler
Uses APScheduler to generate newsletters on a configurable schedule.
Run this as a standalone process: python3 -m newsletter_pipeline.scheduler

Each profile with schedule.enabled=True gets a newsletter generated at its
configured time (HH:MM in the profile's timezone).
"""

import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from newsletter_pipeline import store
from newsletter_pipeline.agents.editor_agent import run_editor_agent
from newsletter_pipeline.agents.fetcher_agent import run_fetcher_agent
from newsletter_pipeline.agents.preference_agent import UserPreferences
from newsletter_pipeline.agents.relevance_agent import run_relevance_agent
from newsletter_pipeline.agents.summarizer_agent import run_summarizer_agent
from newsletter_pipeline.feedback import apply_weights_to_preferences

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("newsletter.scheduler")

OUTPUT_DIR = os.getenv("NEWSLETTER_OUTPUT_DIR", "newsletter_pipeline/outputs")


def generate_for_profile(profile_id: str) -> None:
    """Generate a newsletter for a single profile."""
    profile = store.get_profile(profile_id)
    if not profile:
        log.error(f"Profile {profile_id} not found — skipping")
        return

    log.info(f"Generating newsletter for profile '{profile['name']}' ({profile_id})")

    prefs_data = profile["preferences"]
    base_prefs = UserPreferences(
        topics=prefs_data["topics"],
        keywords=prefs_data["keywords"],
        exclusions=prefs_data["exclusions"],
        preferred_sources=prefs_data.get("preferred_sources", []),
        technical_depth=prefs_data.get("technical_depth", "medium"),
        summary=prefs_data.get("summary", ""),
    )

    prefs = apply_weights_to_preferences(profile, base_prefs)

    try:
        articles = run_fetcher_agent()
        scored = run_relevance_agent(articles, prefs)

        if not scored:
            log.warning(f"No relevant articles for profile {profile_id}")
            return

        summarized = run_summarizer_agent(scored, prefs)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(OUTPUT_DIR) / profile_id
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(output_dir / f"newsletter_{timestamp}.md")

        run_editor_agent(summarized, base_prefs, output_path=output_path)
        store.increment_newsletter_count(profile_id)

        log.info(f"Newsletter saved: {output_path}")

    except Exception as e:
        log.error(f"Failed to generate newsletter for {profile_id}: {e}", exc_info=True)


def run_scheduled_profiles() -> None:
    """Called by the scheduler — generate for all enabled profiles."""
    profiles = store.list_profiles()
    enabled = [p for p in profiles if p.get("schedule", {}).get("enabled", False)]

    if not enabled:
        log.info("No profiles with scheduling enabled")
        return

    log.info(f"Running scheduled generation for {len(enabled)} profile(s)")
    for profile in enabled:
        generate_for_profile(profile["id"])


def _build_scheduler() -> BlockingScheduler:
    """
    Build a scheduler with one job per enabled profile at its configured time.
    Falls back to a single daily job if no profiles are configured yet.
    """
    # Use local timezone by default so "12:36" in a profile means the user's wall-clock time.
    # Override by setting profile schedule.timezone to "UTC" or any IANA tz name.
    from datetime import datetime as _dt
    local_tz = _dt.now().astimezone().tzinfo
    scheduler = BlockingScheduler(timezone=local_tz)
    profiles = store.list_profiles()
    scheduled = 0

    for profile in profiles:
        sched = profile.get("schedule", {})
        if not sched.get("enabled", False):
            continue

        time_str = sched.get("time", "08:00")
        tz = sched.get("timezone") or local_tz

        try:
            hour, minute = [int(x) for x in time_str.split(":")]
        except ValueError:
            log.warning(f"Invalid time '{time_str}' for profile {profile['id']}, using 08:00")
            hour, minute = 8, 0

        profile_id = profile["id"]
        scheduler.add_job(
            generate_for_profile,
            trigger=CronTrigger(hour=hour, minute=minute, timezone=tz),
            args=[profile_id],
            id=f"newsletter_{profile_id}",
            name=f"Newsletter for '{profile['name']}'",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        log.info(f"  Scheduled '{profile['name']}' daily at {time_str} ({tz})")
        scheduled += 1

    if scheduled == 0:
        default_time = os.getenv("NEWSLETTER_DAILY_TIME", "08:00")
        try:
            hour, minute = [int(x) for x in default_time.split(":")]
        except ValueError:
            hour, minute = 8, 0

        scheduler.add_job(
            run_scheduled_profiles,
            trigger=CronTrigger(hour=hour, minute=minute, timezone=local_tz),
            id="newsletter_daily",
            name="Daily newsletter for all enabled profiles",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        log.info(f"  Default daily job scheduled at {default_time} ({local_tz})")

    return scheduler


def start() -> None:
    scheduler = _build_scheduler()

    def _shutdown(sig, frame):
        log.info("Shutting down scheduler...")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    log.info("Scheduler started. Press Ctrl+C to stop.")
    log.info(f"Store: {store.STORE_PATH}")
    log.info(f"Output dir: {OUTPUT_DIR}")

    next_jobs = scheduler.get_jobs()
    for job in next_jobs:
        next_run = getattr(job, "next_run_time", None)
        log.info(f"  Next run of '{job.name}': {next_run if next_run else '(scheduled)'}")

    scheduler.start()

    # APScheduler 4.x's start() is non-blocking. Keep the process alive.
    # In v3 BlockingScheduler.start() blocks, so this is unreachable.
    import time as _time
    try:
        while True:
            _time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        log.info("Shutting down scheduler...")
        try:
            scheduler.shutdown(wait=False)
        except Exception:
            pass


if __name__ == "__main__":
    start()
