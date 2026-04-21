"""
Multi-Agent Newsletter Pipeline — Orchestrator
Chains: Preference → Fetcher → Relevance Scoring → Summarizer → Editor

Supports:
  - Named user profiles (persistent across restarts)
  - Feedback loop (1-5 rating adjusts topic weights for future runs)
  - Scheduled daily generation via scheduler.py
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.rule import Rule
from rich.table import Table

from newsletter_pipeline import store
from newsletter_pipeline.agents.editor_agent import run_editor_agent
from newsletter_pipeline.agents.fetcher_agent import run_fetcher_agent
from newsletter_pipeline.agents.preference_agent import UserPreferences, run_preference_agent
from newsletter_pipeline.agents.relevance_agent import run_relevance_agent
from newsletter_pipeline.agents.summarizer_agent import run_summarizer_agent
from newsletter_pipeline.config import LLM_PROVIDER, OLLAMA_MODEL
from newsletter_pipeline.feedback import apply_weights_to_preferences, prompt_for_feedback

console = Console()


def _build_prefs_from_profile(profile: dict) -> UserPreferences:
    p = profile["preferences"]
    return UserPreferences(
        topics=p["topics"],
        keywords=p["keywords"],
        exclusions=p.get("exclusions", []),
        preferred_sources=p.get("preferred_sources", []),
        technical_depth=p.get("technical_depth", "medium"),
        summary=p.get("summary", ""),
    )


def run_pipeline(
    user_input: str,
    output_dir: str = "newsletter_pipeline/outputs",
    profile_id: str = None,
    skip_feedback: bool = False,
) -> str:
    start = time.time()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    console.print(Rule("[bold blue]Multi-Agent Newsletter Pipeline[/bold blue]"))
    console.print(f"[dim]LLM: {LLM_PROVIDER.upper()}"
                  + (f" ({OLLAMA_MODEL})" if LLM_PROVIDER == "ollama" else "")
                  + "[/dim]")
    console.print()

    profile = None
    if profile_id:
        profile = store.get_profile(profile_id)
        if profile:
            console.print(f"[dim]Profile: [bold]{profile['name']}[/bold] ({profile_id}) "
                          f"— {profile['newsletter_count']} newsletters generated[/dim]")
            console.print()

    console.print(Panel(f'[italic]"{user_input}"[/italic]', title="[bold]User Input[/bold]", border_style="cyan"))
    console.print()

    console.print("[bold cyan]→ Agent 1: Preference Parser[/bold cyan]")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), transient=True) as p:
        p.add_task("Parsing preferences...", total=None)
        base_prefs = run_preference_agent(user_input)

    if profile:
        prefs = apply_weights_to_preferences(profile, base_prefs)
        console.print(f"  [dim]Applied learned weights from {len(profile['feedback_history'])} past feedback entries[/dim]")
    else:
        prefs = base_prefs

    console.print(f"  Topics: [green]{', '.join(base_prefs.topics)}[/green]")
    console.print(f"  Keywords: [green]{', '.join(base_prefs.keywords[:5])}[/green]")
    if base_prefs.exclusions:
        console.print(f"  Excluded: [red]{', '.join(base_prefs.exclusions)}[/red]")
    console.print(f"  Summary: [italic]{base_prefs.summary}[/italic]")
    console.print()

    console.print("[bold cyan]→ Agent 2: RSS Fetcher[/bold cyan]")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), transient=True) as p:
        p.add_task("Fetching feeds in parallel...", total=None)
        articles = run_fetcher_agent()
    console.print(f"  Fetched [green]{len(articles)}[/green] articles from 5 feeds")
    console.print()

    if not articles:
        console.print("[red]No articles fetched. Check your internet connection.[/red]")
        sys.exit(1)

    console.print("[bold cyan]→ Agent 3: Relevance Scorer[/bold cyan]")
    scored = run_relevance_agent(articles, prefs)
    console.print(f"  Kept [green]{len(scored)}[/green] relevant articles after filtering")
    console.print()

    if not scored:
        console.print("[yellow]No articles met the relevance threshold. Try broader preferences.[/yellow]")
        sys.exit(1)

    console.print("[bold cyan]→ Agent 4: Summarizer[/bold cyan]")
    console.print(f"  Summarizing {len(scored)} articles with {LLM_PROVIDER.upper()}...")
    summarized = run_summarizer_agent(scored, base_prefs)
    console.print(f"  [green]Done![/green] {len(summarized)} summaries generated")
    console.print()

    console.print("[bold cyan]→ Agent 5: Editor[/bold cyan]")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    newsletter_id = timestamp

    if profile_id:
        out_subdir = Path(output_dir) / profile_id
        out_subdir.mkdir(parents=True, exist_ok=True)
        output_file = str(out_subdir / f"newsletter_{timestamp}.md")
    else:
        output_file = os.path.join(output_dir, f"newsletter_{timestamp}.md")

    newsletter = run_editor_agent(summarized, base_prefs, output_path=output_file)

    if profile_id:
        store.increment_newsletter_count(profile_id)

    elapsed = time.time() - start
    console.print()
    console.print(Rule())
    console.print(f"[bold green]✓ Newsletter generated in {elapsed:.1f}s[/bold green]")
    console.print(f"[bold]Output:[/bold] {output_file}")

    console.print(Rule("[bold]Newsletter Preview[/bold]"))
    preview_lines = newsletter.split("\n")[:40]
    console.print("\n".join(preview_lines))
    if len(newsletter.split("\n")) > 40:
        console.print(f"\n[dim]... and {len(newsletter.split(chr(10))) - 40} more lines in the file[/dim]")

    if profile_id and not skip_feedback:
        prompt_for_feedback(profile_id, newsletter_id)

    return output_file


def cmd_new_profile(args):
    """Create a new persistent profile from command line."""
    console.print("[bold]Create a new user profile[/bold]")
    name = input("Profile name: ").strip() or "My Profile"
    pref_input = input("Preferences (natural language): ").strip()

    if not pref_input:
        console.print("[red]No preferences provided.[/red]")
        return

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), transient=True) as p:
        p.add_task("Parsing preferences...", total=None)
        prefs = run_preference_agent(pref_input)

    raw_time = input("Schedule time (HH:MM, press Enter for 08:00): ").strip() or "08:00"
    enable_schedule_raw = input("Enable daily schedule? [y/N]: ").strip().lower()
    enable_schedule = enable_schedule_raw == "y"

    profile = store.create_profile(name, {
        "topics": prefs.topics,
        "keywords": prefs.keywords,
        "exclusions": prefs.exclusions,
        "preferred_sources": prefs.preferred_sources,
        "technical_depth": prefs.technical_depth,
        "summary": prefs.summary,
    })

    store.update_profile(profile["id"], {
        "schedule": {
            "enabled": enable_schedule,
            "time": raw_time,
            "timezone": "UTC",
        }
    })

    console.print(f"\n[bold green]✓ Profile created![/bold green]")
    console.print(f"  ID: [bold]{profile['id']}[/bold]")
    console.print(f"  Name: {profile['name']}")
    console.print(f"  Topics: {', '.join(prefs.topics)}")
    if enable_schedule:
        console.print(f"  Schedule: daily at {raw_time} UTC")
    console.print(f"\nRun newsletter: [bold]python3 -m newsletter_pipeline.main --profile {profile['id']}[/bold]")


def cmd_list_profiles():
    profiles = store.list_profiles()
    if not profiles:
        console.print("No profiles yet. Create one with: [bold]python3 -m newsletter_pipeline.main --new-profile[/bold]")
        return

    table = Table(title="User Profiles")
    table.add_column("ID", style="bold cyan")
    table.add_column("Name")
    table.add_column("Topics")
    table.add_column("Schedule")
    table.add_column("Newsletters")
    table.add_column("Feedback")

    for p in profiles:
        sched = p.get("schedule", {})
        sched_str = f"{sched['time']} UTC" if sched.get("enabled") else "—"
        table.add_row(
            p["id"],
            p["name"],
            ", ".join(p["preferences"]["topics"][:2]),
            sched_str,
            str(p["newsletter_count"]),
            str(len(p["feedback_history"])),
        )

    console.print(table)


def cmd_show_profile(profile_id: str):
    profile = store.get_profile(profile_id)
    if not profile:
        console.print(f"[red]Profile '{profile_id}' not found.[/red]")
        return

    console.print(Panel(json.dumps(profile, indent=2, default=str), title=f"Profile: {profile['name']}"))


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Newsletter Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # One-off run (no profile):
  python3 -m newsletter_pipeline.main "I want AI news, nothing about crypto"

  # Create a persistent profile:
  python3 -m newsletter_pipeline.main --new-profile

  # Generate using a saved profile:
  python3 -m newsletter_pipeline.main --profile <profile-id>

  # List all profiles:
  python3 -m newsletter_pipeline.main --list-profiles

  # Run without feedback prompt:
  python3 -m newsletter_pipeline.main --profile <id> --no-feedback

LLM Provider (env var):
  LLM_PROVIDER=ollama    (default, local — needs Ollama running)
  LLM_PROVIDER=anthropic (needs ANTHROPIC_API_KEY)
  LLM_PROVIDER=openai    (needs OPENAI_API_KEY)
        """,
    )
    parser.add_argument("preferences", nargs="?", default=None,
                        help="Natural language preferences (for one-off runs)")
    parser.add_argument("--profile", "-p", default=None,
                        help="Use a saved profile by ID")
    parser.add_argument("--new-profile", action="store_true",
                        help="Create a new persistent user profile")
    parser.add_argument("--list-profiles", action="store_true",
                        help="List all saved profiles")
    parser.add_argument("--show-profile", metavar="ID",
                        help="Show full details of a profile")
    parser.add_argument("--no-feedback", action="store_true",
                        help="Skip the post-newsletter feedback prompt")
    parser.add_argument("--output-dir", default="newsletter_pipeline/outputs",
                        help="Directory for generated newsletters")
    args = parser.parse_args()

    if args.list_profiles:
        cmd_list_profiles()
        return

    if args.show_profile:
        cmd_show_profile(args.show_profile)
        return

    if args.new_profile:
        cmd_new_profile(args)
        return

    if args.profile:
        profile = store.get_profile(args.profile)
        if not profile:
            console.print(f"[red]Profile '{args.profile}' not found. "
                          f"Use --list-profiles to see available profiles.[/red]")
            sys.exit(1)
        user_input = args.preferences or profile["preferences"].get("summary", "")
        if not user_input:
            prefs_data = profile["preferences"]
            user_input = f"{', '.join(prefs_data['topics'])} news"
    else:
        if args.preferences:
            user_input = args.preferences
        else:
            console.print("[bold]Multi-Agent Newsletter Pipeline[/bold]")
            console.print("Enter your preferences (e.g. 'AI news and open source tools, no crypto'):")
            user_input = input("> ").strip()
            if not user_input:
                console.print("[red]No input provided. Exiting.[/red]")
                sys.exit(1)

    run_pipeline(
        user_input=user_input,
        output_dir=args.output_dir,
        profile_id=args.profile,
        skip_feedback=args.no_feedback,
    )


if __name__ == "__main__":
    main()
