#!/usr/bin/env python3
"""GUI front-end for the Steam review pipeline."""

import asyncio
import json
import queue
import threading
import time
from pathlib import Path
from PIL import Image

import customtkinter as ctk

from steam_genres import fetch_genres, fetch_tags  # only used when cache is missing
from steam_pipeline import (
    DATA_DIR,
    OUTPUT_DIR,
    RAW_PATH,
    SENTIMENT_DISPLAY,
    SENTIMENT_ORDER,
    raw_data_is_fresh,
    run_fetch_games,
    run_fetch_reviews,
    run_normalizer,
    run_wordclouds,
)

# ---------------------------------------------------------------------------
# App appearance
# ---------------------------------------------------------------------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

GENRES_CACHE_PATH = DATA_DIR / "genres.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_genres_and_tags() -> list[str]:
    """Return sorted genre/tag names. Reads from cache if available; fetches from Steam otherwise."""
    if GENRES_CACHE_PATH.exists():
        data = json.loads(GENRES_CACHE_PATH.read_text(encoding="utf-8"))
        genres = [g["name"] for g in data.get("genres", [])]
        tags = [t["name"] for t in data.get("tags", [])]
        combined = sorted(set(genres + tags))
        if combined:
            return combined

    genres = fetch_genres()
    tags = fetch_tags()
    combined = sorted({g["name"] for g in genres} | {t["name"] for t in tags})

    GENRES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    GENRES_CACHE_PATH.write_text(
        json.dumps({"genres": genres, "tags": tags}, indent=2),
        encoding="utf-8",
    )
    return combined


def list_runs() -> list[dict]:
    """
    Scan output/ for timestamped run directories.
    Returns list of run dicts sorted newest-first:
      {timestamp, label, genres, game_names, review_count, dir}
    """
    if not OUTPUT_DIR.exists():
        return []
    runs = []
    for d in sorted(OUTPUT_DIR.iterdir(), reverse=True):
        meta_path = d / "meta.json"
        if not d.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        ts = meta.get("timestamp", d.name)
        genres = meta.get("genres", [])
        label = f"{_fmt_timestamp(ts)}  —  {', '.join(genres) if genres else 'unknown'}"
        runs.append({
            "timestamp": ts,
            "label": label,
            "genres": genres,
            "game_names": meta.get("game_names", []),
            "review_count": meta.get("review_count", 0),
            "dir": d,
        })
    return runs


def load_run_paths(run_dir: Path) -> dict[str, Path]:
    """Return {key: path} for all word cloud PNGs in a run directory."""
    paths: dict[str, Path] = {}
    all_path = run_dir / "wordcloud_all.png"
    if all_path.exists():
        paths["all"] = all_path
    for sentiment in SENTIMENT_ORDER:
        p = run_dir / f"wordcloud_{sentiment}.png"
        if p.exists():
            paths[sentiment] = p
    return paths


def _fmt_timestamp(ts: str) -> str:
    """Convert YYYYMMDD_HHMMSS to a readable string."""
    try:
        return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}  {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
    except Exception:
        return ts


def _section_label(parent, text: str) -> ctk.CTkLabel:
    lbl = ctk.CTkLabel(
        parent, text=text,
        font=ctk.CTkFont(size=11, weight="bold"),
        text_color=("gray50", "gray60"),
        anchor="w",
    )
    return lbl


# ---------------------------------------------------------------------------
# Main app window
# ---------------------------------------------------------------------------

class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        self.title("ScrapeCloud")
        self.geometry("1200x820")
        self.minsize(900, 640)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._selected_genres: list[str] = []
        self._all_genres: list[str] = []
        self._genre_btns: dict[str, ctk.CTkButton] = {}
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._pipeline_running = False
        self._current_wc_key: str = "all"
        self._search_debounce_id: str | None = None
        self._runs: list[dict] = []
        self._current_run: dict | None = None
        self._game_check_vars: dict[str, ctk.BooleanVar] = {}
        self._game_count_label: ctk.CTkLabel | None = None
        self._regen_btn: ctk.CTkButton | None = None
        self._regen_running = False
        self._wc_image_cache: dict[str, ctk.CTkImage] = {}

        # Step state
        self._fetched_games: list[dict] = []   # result of Fetch Games step
        self._fetched_raw: list[dict] = []     # result of Fetch Reviews step
        self._fetched_game_names: list[str] = []

        self._build_sidebar()
        self._build_main()
        self._start_log_poll()

        if GENRES_CACHE_PATH.exists():
            self._load_genres()
        else:
            threading.Thread(target=self._load_genres, daemon=True).start()

        self._refresh_runs()

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        # Outer fixed-width column — no propagation so width stays at 280
        outer = ctk.CTkFrame(self, width=280, corner_radius=0)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.grid_propagate(False)
        outer.grid_rowconfigure(1, weight=1)  # scrollable area takes all space
        outer.grid_columnconfigure(0, weight=1)

        # --- Title bar (fixed, not scrolled) ---
        title_row = ctk.CTkFrame(outer, fg_color="transparent")
        title_row.grid(row=0, column=0, padx=16, pady=(14, 6), sticky="ew")
        title_row.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            title_row, text="ScrapeCloud", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            title_row, text="✕", width=28, height=28,
            fg_color="transparent", hover_color=("gray70", "gray35"),
            font=ctk.CTkFont(size=13),
            command=self.destroy,
        ).grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            outer, text="Steam Review Word Clouds",
            font=ctk.CTkFont(size=12), text_color="gray"
        ).grid(row=0, column=0, padx=20, pady=(42, 0), sticky="w")  # sits below title_row

        # --- Scrollable body ---
        scroll = ctk.CTkScrollableFrame(outer, corner_radius=0, fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)

        self._build_filters_section(scroll)
        self._build_execute_section(scroll)

    def _build_filters_section(self, parent) -> None:
        # ── FILTERS ──────────────────────────────────────────────────────
        sep = ctk.CTkFrame(parent, height=1, fg_color=("gray80", "gray30"))
        sep.grid(row=0, column=0, padx=12, pady=(12, 4), sticky="ew")

        _section_label(parent, "FILTERS").grid(row=1, column=0, padx=16, pady=(0, 6), sticky="w")

        # Genre / Tag label + search
        ctk.CTkLabel(parent, text="Genre / Tag", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, padx=20, pady=(0, 4), sticky="w"
        )

        self._search_var = ctk.StringVar()
        self._search_entry = ctk.CTkEntry(
            parent,
            textvariable=self._search_var,
            placeholder_text="Search…",
            state="disabled",
        )
        self._search_entry.grid(row=3, column=0, padx=16, pady=(0, 4), sticky="ew")
        self._search_var.trace_add("write", self._on_genre_search)

        self._genre_list_frame = ctk.CTkScrollableFrame(parent, height=180, label_text="")
        self._genre_list_frame.grid(row=4, column=0, padx=16, pady=(0, 8), sticky="ew")

        # Selected chips
        ctk.CTkLabel(parent, text="Selected", font=ctk.CTkFont(weight="bold")).grid(
            row=5, column=0, padx=20, pady=(4, 2), sticky="w"
        )
        self._chips_frame = ctk.CTkScrollableFrame(parent, height=70, label_text="")
        self._chips_frame.grid(row=6, column=0, padx=16, pady=(0, 10), sticky="ew")

        # Settings
        settings_frame = ctk.CTkFrame(parent)
        settings_frame.grid(row=7, column=0, padx=16, pady=(0, 10), sticky="ew")
        settings_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(settings_frame, text="Max games").grid(
            row=0, column=0, padx=12, pady=(10, 4), sticky="w"
        )
        self._max_games_var = ctk.StringVar(value="10")
        ctk.CTkEntry(settings_frame, textvariable=self._max_games_var, width=60).grid(
            row=0, column=1, padx=12, pady=(10, 4), sticky="e"
        )

        ctk.CTkLabel(settings_frame, text="Reviews / game").grid(
            row=1, column=0, padx=12, pady=(0, 10), sticky="w"
        )
        self._reviews_var = ctk.StringVar(value="200")
        ctk.CTkEntry(settings_frame, textvariable=self._reviews_var, width=60).grid(
            row=1, column=1, padx=12, pady=(0, 10), sticky="e"
        )

        # Force re-scrape
        self._force_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            parent, text="Force re-scrape", variable=self._force_var
        ).grid(row=8, column=0, padx=20, pady=(0, 10), sticky="w")

    def _build_execute_section(self, parent) -> None:
        # ── EXECUTE ───────────────────────────────────────────────────────
        sep = ctk.CTkFrame(parent, height=1, fg_color=("gray80", "gray30"))
        sep.grid(row=9, column=0, padx=12, pady=(4, 4), sticky="ew")

        _section_label(parent, "EXECUTE").grid(row=10, column=0, padx=16, pady=(0, 8), sticky="w")

        # Step 1: Fetch Games
        self._fetch_games_btn = ctk.CTkButton(
            parent, text="1. Fetch Games",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_fetch_games,
            state="disabled",
        )
        self._fetch_games_btn.grid(row=11, column=0, padx=16, pady=(0, 6), sticky="ew")

        # Step 2: Fetch Reviews
        self._fetch_reviews_btn = ctk.CTkButton(
            parent, text="2. Fetch Reviews",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_fetch_reviews,
            state="disabled",
        )
        self._fetch_reviews_btn.grid(row=12, column=0, padx=16, pady=(0, 6), sticky="ew")

        # Step 3: Generate Word Clouds
        self._generate_btn = ctk.CTkButton(
            parent, text="3. Generate Word Clouds",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_generate,
            state="disabled",
        )
        self._generate_btn.grid(row=13, column=0, padx=16, pady=(0, 10), sticky="ew")

        # Progress + status
        self._progress = ctk.CTkProgressBar(parent, mode="indeterminate")
        self._progress.grid(row=14, column=0, padx=16, pady=(0, 4), sticky="ew")
        self._progress.set(0)

        self._status_label = ctk.CTkLabel(
            parent, text="", font=ctk.CTkFont(size=11), text_color="gray",
            wraplength=240, justify="left"
        )
        self._status_label.grid(row=15, column=0, padx=16, pady=(0, 10), sticky="w")

        # ── Game filter ───────────────────────────────────────────────────
        sep2 = ctk.CTkFrame(parent, height=1, fg_color=("gray80", "gray30"))
        sep2.grid(row=16, column=0, padx=12, pady=(0, 4), sticky="ew")

        self._game_count_label = ctk.CTkLabel(
            parent, text="Games", font=ctk.CTkFont(weight="bold")
        )
        self._game_count_label.grid(row=17, column=0, padx=20, pady=(4, 2), sticky="w")

        self._game_list_frame = ctk.CTkScrollableFrame(parent, height=160, label_text="")
        self._game_list_frame.grid(row=18, column=0, padx=16, pady=(0, 4), sticky="ew")

        self._regen_btn = ctk.CTkButton(
            parent, text="Regenerate",
            height=32,
            state="disabled",
            command=self._run_regenerate,
        )
        self._regen_btn.grid(row=19, column=0, padx=16, pady=(0, 10), sticky="ew")

        # ── Log ───────────────────────────────────────────────────────────
        sep3 = ctk.CTkFrame(parent, height=1, fg_color=("gray80", "gray30"))
        sep3.grid(row=20, column=0, padx=12, pady=(0, 4), sticky="ew")

        ctk.CTkLabel(parent, text="Log", font=ctk.CTkFont(weight="bold")).grid(
            row=21, column=0, padx=20, pady=(4, 2), sticky="w"
        )
        self._log_box = ctk.CTkTextbox(parent, height=100, font=ctk.CTkFont(size=10, family="Courier"))
        self._log_box.grid(row=22, column=0, padx=16, pady=(0, 16), sticky="ew")
        self._log_box.configure(state="disabled")

    def _build_main(self) -> None:
        main = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        main.grid_rowconfigure(3, weight=1)
        main.grid_columnconfigure(0, weight=1)

        # Row 0: Run selector
        run_row = ctk.CTkFrame(main, fg_color="transparent")
        run_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 4))
        run_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(run_row, text="Run:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=(0, 8), sticky="w"
        )
        self._run_selector_var = ctk.StringVar(value="No runs yet")
        self._run_selector = ctk.CTkComboBox(
            run_row,
            variable=self._run_selector_var,
            values=["No runs yet"],
            state="disabled",
            command=self._on_run_selected,
        )
        self._run_selector.grid(row=0, column=1, sticky="ew")

        # Row 1: Run info label
        self._run_info_label = ctk.CTkLabel(
            main, text="", font=ctk.CTkFont(size=11), text_color="gray",
            wraplength=800, justify="left",
        )
        self._run_info_label.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 2))

        # Row 2: Tab bar
        self._tab_frame = ctk.CTkFrame(main, fg_color="transparent")
        self._tab_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 6))

        self._tab_buttons: dict[str, ctk.CTkButton] = {}
        self._rebuild_tabs(available_keys=[])

        # Row 3: Word cloud display
        self._wc_container = ctk.CTkFrame(main)
        self._wc_container.grid(row=3, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self._wc_container.grid_rowconfigure(0, weight=1)
        self._wc_container.grid_columnconfigure(0, weight=1)
        self._wc_container.bind("<Configure>", self._on_wc_resize)

        self._wc_label = ctk.CTkLabel(
            self._wc_container,
            text="Run the pipeline to generate word clouds.",
            font=ctk.CTkFont(size=14),
            text_color="gray",
        )
        self._wc_label.grid(row=0, column=0, sticky="nsew")

    # ------------------------------------------------------------------
    # Genre list management
    # ------------------------------------------------------------------

    def _load_genres(self) -> None:
        self._log("Loading genres and tags…")
        try:
            genres = load_genres_and_tags()
        except Exception as exc:
            self._log(f"[error] Failed to load genres: {exc}")
            genres = []

        self._all_genres = genres
        self.after(0, self._on_genres_loaded, genres)

    def _on_genres_loaded(self, genres: list[str]) -> None:
        if genres:
            self._search_entry.configure(state="normal")
            self._fetch_games_btn.configure(state="normal")
            self._build_genre_buttons(genres)
            self._apply_genre_filter()
            self._log(f"Loaded {len(genres)} genres/tags.")
        else:
            self._log("[warning] No genres loaded.")

    def _build_genre_buttons(self, genres: list[str]) -> None:
        for genre in genres:
            btn = ctk.CTkButton(
                self._genre_list_frame,
                text=genre,
                anchor="w",
                height=26,
                corner_radius=4,
                fg_color="transparent",
                hover_color=("gray75", "gray35"),
                font=ctk.CTkFont(size=12),
                command=lambda g=genre: self._add_genre(g),
            )
            self._genre_btns[genre] = btn

    def _on_genre_search(self, *_) -> None:
        if self._search_debounce_id is not None:
            self.after_cancel(self._search_debounce_id)
        self._search_debounce_id = self.after(500, self._apply_genre_filter)

    def _apply_genre_filter(self) -> None:
        self._search_debounce_id = None
        query = self._search_var.get().lower()
        selected_set = set(self._selected_genres)

        for genre, btn in self._genre_btns.items():
            visible = not query or query in genre.lower()
            highlighted = genre in selected_set
            if visible:
                btn.configure(fg_color=("gray70", "gray30") if highlighted else "transparent")
                btn.pack(fill="x", pady=1)
            else:
                btn.pack_forget()

    def _add_genre(self, genre: str) -> None:
        if genre in self._selected_genres:
            return
        if len(self._selected_genres) >= 5:
            self._set_status("Maximum 5 genres allowed.")
            return
        self._selected_genres.append(genre)
        self._render_chips()
        if genre in self._genre_btns:
            self._genre_btns[genre].configure(fg_color=("gray70", "gray30"))

    def _remove_genre(self, genre: str) -> None:
        self._selected_genres = [g for g in self._selected_genres if g != genre]
        self._render_chips()
        if genre in self._genre_btns:
            self._genre_btns[genre].configure(fg_color="transparent")

    def _render_chips(self) -> None:
        for widget in self._chips_frame.winfo_children():
            widget.destroy()

        for genre in self._selected_genres:
            row = ctk.CTkFrame(self._chips_frame, fg_color=("gray80", "gray25"), corner_radius=6)
            row.pack(fill="x", pady=2, padx=2)
            ctk.CTkLabel(row, text=genre, font=ctk.CTkFont(size=12)).pack(
                side="left", padx=(8, 0), pady=3
            )
            ctk.CTkButton(
                row, text="×", width=24, height=24,
                fg_color="transparent", hover_color=("gray70", "gray35"),
                font=ctk.CTkFont(size=12),
                command=lambda g=genre: self._remove_genre(g),
            ).pack(side="right", padx=(0, 4))

    # ------------------------------------------------------------------
    # Game filter panel
    # ------------------------------------------------------------------

    def _populate_game_filter(self, game_names: list[str]) -> None:
        for widget in self._game_list_frame.winfo_children():
            widget.destroy()
        self._game_check_vars.clear()

        for name in sorted(game_names):
            var = ctk.BooleanVar(value=True)
            self._game_check_vars[name] = var
            ctk.CTkCheckBox(
                self._game_list_frame,
                text=name,
                variable=var,
                font=ctk.CTkFont(size=12),
                command=self._update_game_count_label,
            ).pack(anchor="w", padx=4, pady=1)

        self._update_game_count_label()
        if self._regen_btn:
            self._regen_btn.configure(state="normal" if game_names else "disabled")

    def _update_game_count_label(self) -> None:
        total = len(self._game_check_vars)
        included = sum(1 for v in self._game_check_vars.values() if v.get())
        if self._game_count_label:
            self._game_count_label.configure(text=f"Games ({included} of {total} included)")

    # ------------------------------------------------------------------
    # Run selector
    # ------------------------------------------------------------------

    def _refresh_runs(self) -> None:
        self._runs = list_runs()
        if not self._runs:
            self._run_selector.configure(values=["No runs yet"], state="disabled")
            self._run_selector_var.set("No runs yet")
            return

        labels = [r["label"] for r in self._runs]
        self._run_selector.configure(values=labels, state="normal")
        self._run_selector_var.set(labels[0])
        self._load_run(self._runs[0])

    def _on_run_selected(self, label: str) -> None:
        run = next((r for r in self._runs if r["label"] == label), None)
        if run:
            self._load_run(run)

    def _load_run(self, run: dict) -> None:
        self._current_run = run
        self._wc_image_cache.clear()
        paths = load_run_paths(run["dir"])
        self._rebuild_tabs(list(paths.keys()))
        self._populate_game_filter(run.get("game_names", []))

        genres_str = ", ".join(run["genres"]) if run["genres"] else "—"
        games = run["game_names"]
        shown = games[:8]
        games_str = ", ".join(shown) + (f"  +{len(games) - len(shown)} more" if len(games) > len(shown) else "")
        info = f"Genres: {genres_str}     Games: {games_str or '—'}     Reviews: {run['review_count']:,}"
        self._run_info_label.configure(text=info)

        if paths:
            first = "all" if "all" in paths else next(iter(paths))
            self._show_wordcloud(first, paths)
        else:
            self._wc_label.configure(image=None, text="No word clouds found for this run.")

    # ------------------------------------------------------------------
    # Step 1 — Fetch Games
    # ------------------------------------------------------------------

    def _run_fetch_games(self) -> None:
        if self._pipeline_running:
            return
        if not self._selected_genres:
            self._set_status("Select at least one genre first.")
            return
        try:
            max_games = int(self._max_games_var.get())
        except ValueError:
            self._set_status("Max games must be an integer.")
            return

        self._pipeline_running = True
        self._set_step_buttons_state("disabled")
        self._progress.start()
        self._set_status("Fetching games…")

        threading.Thread(
            target=self._fetch_games_thread,
            args=(list(self._selected_genres), max_games),
            daemon=True,
        ).start()

    def _fetch_games_thread(self, genres: list[str], max_games: int) -> None:
        try:
            games = asyncio.run(run_fetch_games(genres, max_games))
            self._fetched_games = games
            self._log(f"Found {len(games)} games.")
            self.after(0, self._on_fetch_games_done, games)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _on_fetch_games_done(self, games: list[dict]) -> None:
        self._pipeline_running = False
        self._progress.stop()
        self._progress.set(1)
        self._set_status(f"Found {len(games)} games. Ready to fetch reviews.")
        # Show found games in the game filter panel (no reviews yet, just names)
        self._populate_game_filter([g["name"] for g in games])
        self._fetch_games_btn.configure(state="normal")
        self._fetch_reviews_btn.configure(state="normal")
        self._generate_btn.configure(state="disabled")

    # ------------------------------------------------------------------
    # Step 2 — Fetch Reviews
    # ------------------------------------------------------------------

    def _run_fetch_reviews(self) -> None:
        if self._pipeline_running:
            return

        # Allow re-using cached data even if fetch games wasn't run this session
        if not self._fetched_games and not (not self._force_var.get() and raw_data_is_fresh()):
            self._set_status("Run 'Fetch Games' first.")
            return

        try:
            reviews_per_game = int(self._reviews_var.get())
        except ValueError:
            self._set_status("Reviews / game must be an integer.")
            return

        self._pipeline_running = True
        self._set_step_buttons_state("disabled")
        self._progress.start()

        if not self._force_var.get() and raw_data_is_fresh():
            threading.Thread(target=self._load_cached_reviews_thread, daemon=True).start()
        else:
            threading.Thread(
                target=self._fetch_reviews_thread,
                args=(list(self._fetched_games), reviews_per_game),
                daemon=True,
            ).start()

    def _load_cached_reviews_thread(self) -> None:
        try:
            age_hours = (time.time() - RAW_PATH.stat().st_mtime) / 3600
            self._log(f"Using cached reviews ({age_hours:.1f}h old).")
            raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
            game_names = sorted({r.get("game_name", "") for r in raw if r.get("game_name")})
            self._fetched_raw = raw
            self._fetched_game_names = game_names
            self.after(0, self._on_fetch_reviews_done, raw, game_names)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _fetch_reviews_thread(self, games: list[dict], reviews_per_game: int) -> None:
        try:
            self._set_status("Fetching reviews…")
            raw, game_names = asyncio.run(run_fetch_reviews(games, reviews_per_game))
            self._fetched_raw = raw
            self._fetched_game_names = game_names
            self._log(f"Fetched {len(raw)} reviews across {len(game_names)} games.")
            self.after(0, self._on_fetch_reviews_done, raw, game_names)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _on_fetch_reviews_done(self, raw: list[dict], game_names: list[str]) -> None:
        self._pipeline_running = False
        self._progress.stop()
        self._progress.set(1)
        self._set_status(f"{len(raw)} reviews across {len(game_names)} games. Ready to generate.")
        self._populate_game_filter(game_names)
        self._fetch_games_btn.configure(state="normal")
        self._fetch_reviews_btn.configure(state="normal")
        self._generate_btn.configure(state="normal")

    # ------------------------------------------------------------------
    # Step 3 — Generate Word Clouds
    # ------------------------------------------------------------------

    def _run_generate(self) -> None:
        if self._pipeline_running:
            return
        if not self._fetched_raw and not RAW_PATH.exists():
            self._set_status("Fetch reviews first.")
            return

        self._pipeline_running = True
        self._set_step_buttons_state("disabled")
        if self._regen_btn:
            self._regen_btn.configure(state="disabled")
        self._progress.start()
        self._set_status("Generating word clouds…")

        genres = list(self._selected_genres)
        game_names = self._fetched_game_names or self._current_run_game_names()

        threading.Thread(
            target=self._generate_thread,
            args=(genres, game_names),
            daemon=True,
        ).start()

    def _generate_thread(self, genres: list[str], game_names: list[str]) -> None:
        def status(msg: str) -> None:
            self._log(msg)
            self.after(0, self._set_status, msg)

        try:
            raw = self._fetched_raw or json.loads(RAW_PATH.read_text(encoding="utf-8"))
            status("Normalizing reviews…")
            reviews = run_normalizer(raw)
            status(f"Normalized: {len(reviews)} reviews kept.")
            run_wordclouds(reviews, genres=genres, game_names=game_names)
            self.after(0, self._on_generate_done)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _on_generate_done(self) -> None:
        self._pipeline_running = False
        self._progress.stop()
        self._progress.set(1)
        self._set_step_buttons_state("normal")
        self._set_status("Complete.")
        self._refresh_runs()

    # ------------------------------------------------------------------
    # Shared step helpers
    # ------------------------------------------------------------------

    def _set_step_buttons_state(self, state: str) -> None:
        self._fetch_games_btn.configure(state=state)
        self._fetch_reviews_btn.configure(state=state)
        self._generate_btn.configure(state=state)

    def _on_step_error(self, msg: str) -> None:
        self._pipeline_running = False
        self._progress.stop()
        self._progress.set(0)
        self._set_step_buttons_state("normal")
        self._set_status(f"Error: {msg}")

    def _current_run_game_names(self) -> list[str]:
        if self._current_run:
            return self._current_run.get("game_names", [])
        return []

    # ------------------------------------------------------------------
    # Regenerate (game-filtered wordcloud)
    # ------------------------------------------------------------------

    def _run_regenerate(self) -> None:
        if self._regen_running or self._pipeline_running:
            return
        checked_games = {name for name, var in self._game_check_vars.items() if var.get()}
        if not checked_games:
            self._set_status("Select at least one game.")
            return

        self._regen_running = True
        self._regen_btn.configure(state="disabled", text="Regenerating…")
        self._progress.start()
        self._set_status("Regenerating…")

        threading.Thread(
            target=self._regenerate_thread,
            args=(checked_games, self._current_run.get("genres", [])),
            daemon=True,
        ).start()

    def _regenerate_thread(self, checked_games: set[str], genres: list[str]) -> None:
        def status(msg: str) -> None:
            self._log(msg)
            self.after(0, self._set_status, msg)

        try:
            if not RAW_PATH.exists():
                raise FileNotFoundError(f"Raw data not found: {RAW_PATH}")

            status("Loading raw reviews…")
            raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))

            status("Normalizing…")
            reviews = run_normalizer(raw)

            filtered = [r for r in reviews if r.get("game_name") in checked_games]
            if not filtered:
                raise ValueError("No reviews after filtering — adjust game selection.")

            status(f"Filtered to {len(filtered)} reviews across {len(checked_games)} games.")
            run_wordclouds(filtered, genres=genres, game_names=sorted(checked_games))

            self.after(0, self._on_regenerate_done)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_regenerate_error, str(exc))

    def _on_regenerate_done(self) -> None:
        self._regen_running = False
        self._progress.stop()
        self._progress.set(1)
        self._regen_btn.configure(state="normal", text="Regenerate")
        self._set_status("Regeneration complete.")
        self._refresh_runs()

    def _on_regenerate_error(self, msg: str) -> None:
        self._regen_running = False
        self._progress.stop()
        self._progress.set(0)
        self._regen_btn.configure(state="normal", text="Regenerate")
        self._set_status(f"Error: {msg}")

    # ------------------------------------------------------------------
    # Word cloud display
    # ------------------------------------------------------------------

    def _rebuild_tabs(self, available_keys: list[str]) -> None:
        for widget in self._tab_frame.winfo_children():
            widget.destroy()
        self._tab_buttons.clear()

        if not available_keys:
            ctk.CTkLabel(
                self._tab_frame, text="No word clouds yet.",
                font=ctk.CTkFont(size=12), text_color="gray"
            ).pack(side="left")
            return

        tab_defs = [("all", "All Reviews")] + [
            (s, SENTIMENT_DISPLAY[s]) for s in SENTIMENT_ORDER if s in available_keys
        ]

        for key, label in tab_defs:
            btn = ctk.CTkButton(
                self._tab_frame,
                text=label,
                height=30,
                corner_radius=6,
                fg_color="transparent",
                border_width=1,
                command=lambda k=key: self._show_wordcloud(k),
            )
            btn.pack(side="left", padx=(0, 6))
            self._tab_buttons[key] = btn

    def _show_wordcloud(self, key: str, paths: dict[str, Path] | None = None) -> None:
        self._current_wc_key = key

        for k, btn in self._tab_buttons.items():
            btn.configure(fg_color=("gray75", "gray30") if k == key else "transparent")

        if key not in self._wc_image_cache:
            if paths is None and self._current_run:
                paths = load_run_paths(self._current_run["dir"])
            if not paths or key not in paths:
                return
            img = Image.open(paths[key])
            size = self._wc_display_size()
            self._wc_image_cache[key] = ctk.CTkImage(light_image=img, dark_image=img, size=size)

        self._wc_label.configure(image=self._wc_image_cache[key], text="")

    def _wc_display_size(self) -> tuple[int, int]:
        w = self._wc_container.winfo_width()
        h = self._wc_container.winfo_height()
        if w < 50 or h < 50:
            return (900, 506)
        pad = 8
        w -= pad
        h -= pad
        if w / h > 16 / 9:
            w = int(h * 16 / 9)
        else:
            h = int(w * 9 / 16)
        return (max(w, 100), max(h, 56))

    def _on_wc_resize(self, *_) -> None:
        if not self._current_run or not self._current_wc_key:
            return
        key = self._current_wc_key
        self._wc_image_cache.pop(key, None)
        self._show_wordcloud(key)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, message: str) -> None:
        self._log_queue.put(message)

    def _start_log_poll(self) -> None:
        self._flush_log()

    def _flush_log(self) -> None:
        try:
            while True:
                msg = self._log_queue.get_nowait()
                self._log_box.configure(state="normal")
                self._log_box.insert("end", msg + "\n")
                self._log_box.see("end")
                self._log_box.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(100, self._flush_log)

    def _set_status(self, text: str) -> None:
        self._status_label.configure(text=text)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = App()
    app.mainloop()
