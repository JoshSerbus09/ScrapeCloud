#!/usr/bin/env python3
"""GUI front-end for the Steam review pipeline."""

import asyncio
import json
import queue
import shutil
import threading
from pathlib import Path
from PIL import Image

import customtkinter as ctk

from steam_genres import fetch_genres, fetch_tags  # only used when cache is missing
from steam_pipeline import (
    DATA_DIR,
    OUTPUT_DIR,
    SENTIMENT_DISPLAY,
    SENTIMENT_ORDER,
    run_fetch_games,
    run_fetch_reviews,
    run_wordclouds,
)
from steam_analysis import AnalysisResult, run_analysis, format_analysis_text

# ---------------------------------------------------------------------------
# App appearance
# ---------------------------------------------------------------------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

GENRES_CACHE_PATH = DATA_DIR / "genres.json"
EXCLUDE_TERMS_PATH = DATA_DIR / "exclude_terms.json"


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
        self.geometry("1500x820")
        self.minsize(1100, 640)

        # root grid: navbar row (fixed) + 4-column content row (flex)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=0)
        self.grid_columnconfigure(2, weight=1)
        self.grid_columnconfigure(3, weight=0)
        self.grid_rowconfigure(0, weight=0)  # navbar
        self.grid_rowconfigure(1, weight=1)  # columns

        self._selected_genres: list[str] = []
        self._all_genres: list[str] = []
        self._genre_btns: dict[str, ctk.CTkButton] = {}
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._pipeline_running = False
        self._current_wc_key: str = "all"
        self._search_debounce_id: str | None = None
        self._exclude_debounce_id: str | None = None
        self._game_check_vars: dict[str, ctk.BooleanVar] = {}
        self._game_count_label: ctk.CTkLabel | None = None
        self._wc_image_cache: dict[str, ctk.CTkImage] = {}
        self._current_run_dir: Path | None = None
        self._analysis_result: AnalysisResult | None = None

        # Progress state — written by worker thread, read by 1s poll on UI thread.
        # int assignment is GIL-atomic in CPython; no lock needed.
        self._prog_games_done: int = 0
        self._prog_games_total: int = 0
        self._prog_reviews_done: int = 0
        self._prog_reviews_total: int = 0

        # Details panel widgets
        self._details_games_frame: ctk.CTkScrollableFrame | None = None
        self._details_total_label: ctk.CTkLabel | None = None
        self._details_genres_label: ctk.CTkLabel | None = None
        self._details_ts_label: ctk.CTkLabel | None = None

        # Step state
        self._fetched_games: list[dict] = []
        # Cached review data — set after "Fetch Reviews", cleared when game selection changes
        self._cached_review_data: tuple | None = None  # (game_review_counts, game_buckets, game_bigrams, game_names)
        self._cached_review_games: frozenset[str] = frozenset()  # game names when cache was built

        self._build_navbar()
        self._build_tag_filter_col()
        self._build_game_col()
        self._build_wordcloud_col()
        self._build_details_col()
        self._start_log_poll()
        self._load_exclude_terms()
        self._exclude_box.bind("<<Modified>>", self._on_exclude_modified)

        if GENRES_CACHE_PATH.exists():
            self._load_genres()
        else:
            threading.Thread(target=self._load_genres, daemon=True).start()

    def destroy(self) -> None:
        self._wipe_output_dir()
        super().destroy()

    # ------------------------------------------------------------------
    # Navbar (spans all columns, row 0)
    # ------------------------------------------------------------------

    def _build_navbar(self) -> None:
        nav = ctk.CTkFrame(self, corner_radius=0, fg_color=("gray90", "gray15"))
        nav.grid(row=0, column=0, columnspan=4, sticky="ew")
        nav.grid_columnconfigure(2, weight=1)  # progress area expands

        ctk.CTkLabel(
            nav, text="ScrapeCloud", font=ctk.CTkFont(size=16, weight="bold")
        ).grid(row=0, column=0, padx=(16, 8), pady=8, sticky="w")

        ctk.CTkLabel(
            nav, text="Steam Review Word Clouds",
            font=ctk.CTkFont(size=11), text_color="gray",
        ).grid(row=0, column=1, padx=(0, 24), pady=8, sticky="w")

        # Progress area — two bars with labels, hidden until pipeline runs
        prog_frame = ctk.CTkFrame(nav, fg_color="transparent")
        prog_frame.grid(row=0, column=2, sticky="ew", padx=(0, 16), pady=4)
        prog_frame.grid_columnconfigure(1, weight=1)

        self._nav_prog_games_label = ctk.CTkLabel(
            prog_frame, text="", font=ctk.CTkFont(size=10), text_color="gray",
            width=120, anchor="e",
        )
        self._nav_prog_games_label.grid(row=0, column=0, padx=(0, 8), sticky="e")
        self._nav_prog_games = ctk.CTkProgressBar(prog_frame, height=10)
        self._nav_prog_games.grid(row=0, column=1, sticky="ew")
        self._nav_prog_games.set(0)

        self._nav_prog_reviews_label = ctk.CTkLabel(
            prog_frame, text="", font=ctk.CTkFont(size=10), text_color="gray",
            width=120, anchor="e",
        )
        self._nav_prog_reviews_label.grid(row=1, column=0, padx=(0, 8), sticky="e")
        self._nav_prog_reviews = ctk.CTkProgressBar(prog_frame, height=10)
        self._nav_prog_reviews.grid(row=1, column=1, sticky="ew")
        self._nav_prog_reviews.set(0)

        ctk.CTkButton(
            nav, text="✕", width=28, height=28,
            fg_color="transparent", hover_color=("gray70", "gray35"),
            font=ctk.CTkFont(size=13),
            command=self.destroy,
        ).grid(row=0, column=3, padx=(8, 12), pady=8, sticky="e")

    # ------------------------------------------------------------------
    # Col 0 — Tag Filter
    # ------------------------------------------------------------------

    def _build_tag_filter_col(self) -> None:
        outer = ctk.CTkFrame(self, width=220, corner_radius=0)
        outer.grid(row=1, column=0, sticky="nsew")
        outer.grid_propagate(False)
        outer.grid_columnconfigure(0, weight=1)

        self._build_execute_section(outer)
        self._build_filters_section(outer)

    def _build_filters_section(self, parent) -> None:
        sep = ctk.CTkFrame(parent, height=1, fg_color=("gray80", "gray30"))
        sep.grid(row=2, column=0, padx=12, pady=(12, 4), sticky="ew")

        ctk.CTkLabel(parent, text="Genre / Tag", font=ctk.CTkFont(weight="bold")).grid(
            row=3, column=0, padx=20, pady=(0, 4), sticky="w"
        )

        self._search_var = ctk.StringVar()
        self._search_entry = ctk.CTkEntry(
            parent,
            textvariable=self._search_var,
            placeholder_text="Search…",
            state="disabled",
        )
        self._search_entry.grid(row=4, column=0, padx=16, pady=(0, 4), sticky="ew")
        self._search_var.trace_add("write", self._on_genre_search)

        self._genre_list_frame = ctk.CTkScrollableFrame(parent, height=120, label_text="")
        self._genre_list_frame.grid(row=5, column=0, padx=16, pady=(0, 8), sticky="ew")

        ctk.CTkLabel(parent, text="Selected", font=ctk.CTkFont(weight="bold")).grid(
            row=6, column=0, padx=20, pady=(4, 2), sticky="w"
        )
        self._chips_frame = ctk.CTkScrollableFrame(parent, height=60, label_text="")
        self._chips_frame.grid(row=7, column=0, padx=16, pady=(0, 10), sticky="ew")

        settings_frame = ctk.CTkFrame(parent)
        settings_frame.grid(row=8, column=0, padx=16, pady=(0, 10), sticky="ew")
        settings_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(settings_frame, text="Max games").grid(
            row=0, column=0, padx=12, pady=(10, 4), sticky="w"
        )
        self._max_games_var = ctk.StringVar(value="10")
        ctk.CTkEntry(settings_frame, textvariable=self._max_games_var, width=60).grid(
            row=0, column=1, padx=12, pady=(10, 4), sticky="e"
        )

        ctk.CTkLabel(settings_frame, text="Min reviews").grid(
            row=1, column=0, padx=12, pady=(0, 10), sticky="w"
        )
        self._min_reviews_var = ctk.StringVar(value="50")
        ctk.CTkEntry(settings_frame, textvariable=self._min_reviews_var, width=60).grid(
            row=1, column=1, padx=12, pady=(0, 10), sticky="e"
        )


    def _build_execute_section(self, parent) -> None:
        self._fetch_games_btn = ctk.CTkButton(
            parent, text="1. Fetch Games",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_fetch_games,
            state="disabled",
        )
        self._fetch_games_btn.grid(row=0, column=0, padx=16, pady=(12, 4), sticky="ew")

        self._status_label = ctk.CTkLabel(
            parent, text="", font=ctk.CTkFont(size=11), text_color="gray",
            wraplength=190, justify="left"
        )
        self._status_label.grid(row=1, column=0, padx=16, pady=(0, 4), sticky="w")


    # ------------------------------------------------------------------
    # Col 1 — Game Selection
    # ------------------------------------------------------------------

    def _build_game_col(self) -> None:
        outer = ctk.CTkFrame(self, width=240, corner_radius=0)
        outer.grid(row=1, column=1, sticky="nsew")
        outer.grid_propagate(False)
        # row 0: fetch reviews btn, row 1: games label, row 2: game list (flex),
        # row 3: exclude terms (fixed), row 4: generate btn
        outer.grid_rowconfigure(2, weight=1)
        outer.grid_columnconfigure(0, weight=1)

        # Fetch Reviews button at the top
        self._fetch_reviews_btn = ctk.CTkButton(
            outer, text="2. Fetch Reviews",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_fetch_reviews_step,
            state="disabled",
        )
        self._fetch_reviews_btn.grid(row=0, column=0, padx=16, pady=(12, 4), sticky="ew")

        # Games count header
        self._game_count_label = ctk.CTkLabel(
            outer, text="Games", font=ctk.CTkFont(weight="bold")
        )
        self._game_count_label.grid(row=1, column=0, padx=16, pady=(4, 2), sticky="w")

        # Scrollable game checklist
        self._game_list_frame = ctk.CTkScrollableFrame(
            outer, corner_radius=0, fg_color="transparent"
        )
        self._game_list_frame.grid(row=2, column=0, sticky="nsew")
        self._game_list_frame.grid_columnconfigure(0, weight=1)

        # Exclude terms section (fixed height)
        exclude_header = ctk.CTkFrame(outer, fg_color="transparent")
        exclude_header.grid(row=3, column=0, sticky="ew", padx=12, pady=(8, 0))
        exclude_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            exclude_header, text="Exclude terms", font=ctk.CTkFont(weight="bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 2))
        ctk.CTkLabel(
            exclude_header, text="comma-separated", font=ctk.CTkFont(size=10),
            text_color="gray",
        ).grid(row=0, column=1, sticky="e", pady=(0, 2))

        self._exclude_box = ctk.CTkTextbox(
            exclude_header,
            height=60,
            font=ctk.CTkFont(size=11, family="Courier"),
            fg_color=("gray95", "gray10"),
            corner_radius=6,
            wrap="word",
        )
        self._exclude_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        # Generate button at the bottom
        self._generate_btn = ctk.CTkButton(
            outer, text="3. Generate",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._run_generate,
            state="disabled",
        )
        self._generate_btn.grid(row=4, column=0, padx=16, pady=(0, 12), sticky="ew")

    # ------------------------------------------------------------------
    # Col 2 — Word Cloud + Log terminal
    # ------------------------------------------------------------------

    def _build_wordcloud_col(self) -> None:
        wc_col = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        wc_col.grid(row=1, column=2, sticky="nsew")
        wc_col.grid_columnconfigure(0, weight=1)
        wc_col.grid_rowconfigure(0, weight=0)   # tab bar — fixed
        wc_col.grid_rowconfigure(1, weight=3)   # word cloud — ~60% of height
        wc_col.grid_rowconfigure(2, weight=2)   # spacer — absorbs vertical space
        wc_col.grid_rowconfigure(3, weight=0)   # log terminal — fixed at bottom

        # Tab bar
        self._tab_frame = ctk.CTkFrame(wc_col, fg_color="transparent")
        self._tab_frame.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))

        self._tab_buttons: dict[str, ctk.CTkButton] = {}
        self._rebuild_tabs(available_keys=[])

        # Word cloud container — hosts either image label or analysis panel
        self._wc_container = ctk.CTkFrame(wc_col)
        self._wc_container.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 8))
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

        # Analysis panel — hidden until analysis tab is active
        self._analysis_panel = ctk.CTkScrollableFrame(
            self._wc_container, fg_color="transparent",
        )
        self._analysis_panel.grid_columnconfigure(0, weight=1)
        # Not gridded yet; shown via _show_analysis()

        # Spacer frame (absorbs remaining vertical space)
        ctk.CTkFrame(wc_col, fg_color="transparent").grid(row=2, column=0, sticky="nsew")

        # Log terminal — snapped to bottom
        log_frame = ctk.CTkFrame(wc_col, fg_color="transparent")
        log_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 12))
        log_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkFrame(log_frame, height=1, fg_color=("gray80", "gray30")).grid(
            row=0, column=0, sticky="ew", pady=(0, 6)
        )
        self._log_box = ctk.CTkTextbox(
            log_frame,
            height=130,
            font=ctk.CTkFont(size=11, family="Courier"),
            fg_color=("gray95", "gray10"),
            corner_radius=6,
        )
        self._log_box.grid(row=1, column=0, sticky="ew")
        self._log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Col 3 — Details Panel
    # ------------------------------------------------------------------

    def _build_details_col(self) -> None:
        outer = ctk.CTkFrame(self, width=220, corner_radius=0)
        outer.grid(row=1, column=3, sticky="nsew")
        outer.grid_propagate(False)
        outer.grid_rowconfigure(1, weight=1)
        outer.grid_columnconfigure(0, weight=1)

        _section_label(outer, "RUN DETAILS").grid(
            row=0, column=0, padx=16, pady=(16, 4), sticky="w"
        )

        # Scrollable per-game list
        self._details_games_frame = ctk.CTkScrollableFrame(
            outer, corner_radius=0, fg_color="transparent"
        )
        self._details_games_frame.grid(row=1, column=0, sticky="nsew")
        self._details_games_frame.grid_columnconfigure(0, weight=1)

        # Summary stats block
        stats_frame = ctk.CTkFrame(outer, fg_color="transparent")
        stats_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))

        ctk.CTkFrame(stats_frame, height=1, fg_color=("gray80", "gray30")).pack(
            fill="x", pady=(0, 8)
        )

        self._details_total_label = ctk.CTkLabel(
            stats_frame, text="Total: —",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        )
        self._details_total_label.pack(anchor="w")

        self._details_genres_label = ctk.CTkLabel(
            stats_frame, text="Genres: —",
            font=ctk.CTkFont(size=11), text_color="gray",
            anchor="w", wraplength=190, justify="left",
        )
        self._details_genres_label.pack(anchor="w", pady=(4, 0))

        self._details_ts_label = ctk.CTkLabel(
            stats_frame, text="Run: —",
            font=ctk.CTkFont(size=11), text_color="gray",
            anchor="w",
        )
        self._details_ts_label.pack(anchor="w", pady=(4, 0))

    def _populate_details_panel(
        self,
        game_review_counts: dict[str, int],
        genres: list[str],
        timestamp: str,
    ) -> None:
        for w in self._details_games_frame.winfo_children():
            w.destroy()

        total = 0
        for name in sorted(game_review_counts):
            count = game_review_counts[name]
            total += count
            row = ctk.CTkFrame(self._details_games_frame, fg_color="transparent")
            row.columnconfigure(0, weight=1)
            row.pack(fill="x", pady=1, padx=6)

            ctk.CTkLabel(
                row, text=name,
                font=ctk.CTkFont(size=11), anchor="w",
                wraplength=130,
            ).grid(row=0, column=0, sticky="w")
            ctk.CTkLabel(
                row,
                text=f"{count:,}",
                font=ctk.CTkFont(size=11), text_color="gray",
                anchor="e",
            ).grid(row=0, column=1, sticky="e", padx=(4, 0))

        self._details_total_label.configure(text=f"Total reviews: {total:,}")
        self._details_genres_label.configure(
            text=f"Genres: {', '.join(genres) if genres else '—'}"
        )
        self._details_ts_label.configure(text=f"Run: {_fmt_timestamp(timestamp)}")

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
        tokens = self._search_var.get().strip().lower().split()
        selected_set = set(self._selected_genres)

        for genre in self._all_genres:
            btn = self._genre_btns.get(genre)
            if btn is None:
                continue
            genre_lower = genre.lower()
            visible = not tokens or all(t in genre_lower for t in tokens)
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

    def _checked_games(self) -> list[dict]:
        """Return fetched games that are currently checked."""
        checked_names = {name for name, var in self._game_check_vars.items() if var.get()}
        return [g for g in self._fetched_games if g["name"] in checked_names]

    def _update_game_count_label(self) -> None:
        total = len(self._game_check_vars)
        included = sum(1 for v in self._game_check_vars.values() if v.get())
        if self._game_count_label:
            self._game_count_label.configure(text=f"Games ({included} of {total} included)")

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
        try:
            min_reviews = int(self._min_reviews_var.get())
        except ValueError:
            self._set_status("Min reviews must be an integer.")
            return

        self._pipeline_running = True
        self._fetch_games_btn.configure(state="disabled")
        self._fetch_reviews_btn.configure(state="disabled")
        self._generate_btn.configure(state="disabled")
        self._nav_prog_games.configure(mode="indeterminate")
        self._nav_prog_games.start()
        self._nav_prog_games_label.configure(text="Fetching games…")
        self._nav_prog_reviews.set(0)
        self._nav_prog_reviews_label.configure(text="")
        self._set_status("Fetching games…")

        threading.Thread(
            target=self._fetch_games_thread,
            args=(list(self._selected_genres), max_games, min_reviews),
            daemon=True,
        ).start()

    def _fetch_games_thread(self, genres: list[str], max_games: int, min_reviews: int) -> None:
        try:
            self._log(f"Searching {len(genres)} genre(s): {', '.join(genres)}")
            games = asyncio.run(run_fetch_games(genres, max_games, min_reviews=min_reviews))
            self._fetched_games = games
            self._log(f"Found {len(games)} unique games.")
            self.after(0, self._on_fetch_games_done, games)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _on_fetch_games_done(self, games: list[dict]) -> None:
        self._pipeline_running = False
        self._nav_prog_games.stop()
        self._nav_prog_games.configure(mode="determinate")
        self._nav_prog_games.set(1)
        self._nav_prog_games_label.configure(text=f"Games: {len(games)} found")
        self._set_status(f"Found {len(games)} games. Check games to include, then fetch reviews.")
        self._populate_game_filter([g["name"] for g in games])
        self._cached_review_data = None
        self._cached_review_games = frozenset()
        self._fetch_games_btn.configure(state="normal")
        self._fetch_reviews_btn.configure(state="normal")

    # ------------------------------------------------------------------
    # Step 2 — Fetch Reviews
    # ------------------------------------------------------------------

    def _run_fetch_reviews_step(self) -> None:
        if self._pipeline_running:
            return

        games = self._checked_games()
        if not games:
            self._set_status("Check at least one game.")
            return

        self._pipeline_running = True
        self._set_step_buttons_state("disabled")
        self._prog_games_done = 0
        self._prog_games_total = len(games)
        self._prog_reviews_done = 0
        self._prog_reviews_total = 0
        self._nav_prog_games.configure(mode="determinate")
        self._nav_prog_games.set(0)
        self._nav_prog_games_label.configure(text=f"Games  0 / {len(games)}")
        self._nav_prog_reviews.configure(mode="indeterminate")
        self._nav_prog_reviews.start()
        self._nav_prog_reviews_label.configure(text="Reviews  …")
        self._start_progress_poll()
        self._set_status("Fetching reviews…")

        threading.Thread(
            target=self._fetch_reviews_thread,
            args=(games,),
            daemon=True,
        ).start()

    def _fetch_reviews_thread(self, games: list[dict]) -> None:
        def on_game_done(game_name: str, count: int) -> None:
            self._log(f"  {game_name}: {count:,} reviews")
            self._prog_games_done += 1

        def on_review_count(n: int) -> None:
            self._prog_reviews_done += n

        try:
            self._log(f"Fetching reviews for {len(games)} games…")
            game_review_counts, game_buckets, game_bigrams, game_names = asyncio.run(
                run_fetch_reviews(
                    games,
                    on_game_done=on_game_done,
                    on_review_count=on_review_count,
                )
            )
            total = sum(game_review_counts.values())
            self._log(f"Done. {total:,} reviews across {len(game_names)} games.")
            self.after(0, self._on_fetch_reviews_done, game_review_counts, game_buckets, game_bigrams, game_names)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _on_fetch_reviews_done(
        self,
        game_review_counts: dict[str, int],
        game_buckets: dict,
        game_bigrams: dict,
        game_names: list[str],
    ) -> None:
        self._pipeline_running = False
        self._nav_prog_games.set(1)
        self._nav_prog_reviews.stop()
        self._nav_prog_reviews.configure(mode="determinate")
        self._nav_prog_reviews.set(1)
        self._nav_prog_reviews_label.configure(text=f"Reviews  {sum(game_review_counts.values()):,}")
        self._cached_review_data = (game_review_counts, game_buckets, game_bigrams, game_names)
        self._cached_review_games = frozenset(game_names)
        self._set_step_buttons_state("normal")
        self._set_status("Reviews fetched. Ready to generate.")

    # ------------------------------------------------------------------
    # Step 3 — Generate Word Clouds
    # ------------------------------------------------------------------

    def _run_generate(self) -> None:
        if self._pipeline_running:
            return

        games = self._checked_games()
        if not games:
            self._set_status("Check at least one game.")
            return

        # Use cached reviews if the game selection hasn't changed
        checked_names = frozenset(g["name"] for g in games)
        if self._cached_review_data is not None and checked_names == self._cached_review_games:
            self._log("Using cached reviews.")
            game_review_counts, game_buckets, game_bigrams, game_names = self._cached_review_data
            self._wipe_output_dir()
            self._pipeline_running = True
            self._set_step_buttons_state("disabled")
            self._nav_prog_games.configure(mode="indeterminate")
            self._nav_prog_games.start()
            self._nav_prog_games_label.configure(text="Generating…")
            self._set_status("Generating word clouds…")
            threading.Thread(
                target=self._generate_from_cache_thread,
                args=(game_review_counts, game_buckets, game_bigrams, game_names,
                      list(self._selected_genres), self._get_exclude_terms()),
                daemon=True,
            ).start()
            return

        # Cache miss — need to re-fetch reviews first
        self._wipe_output_dir()
        self._pipeline_running = True
        self._set_step_buttons_state("disabled")
        self._prog_games_done = 0
        self._prog_games_total = len(games)
        self._prog_reviews_done = 0
        self._prog_reviews_total = 0
        self._nav_prog_games.configure(mode="determinate")
        self._nav_prog_games.set(0)
        self._nav_prog_games_label.configure(text=f"Games  0 / {len(games)}")
        self._nav_prog_reviews.configure(mode="indeterminate")
        self._nav_prog_reviews.start()
        self._nav_prog_reviews_label.configure(text="Reviews  …")
        self._start_progress_poll()
        self._set_status("Fetching reviews…")

        threading.Thread(
            target=self._generate_thread,
            args=(games, list(self._selected_genres), self._get_exclude_terms()),
            daemon=True,
        ).start()

    def _get_exclude_terms(self) -> set[str]:
        """Return sanitized exclude terms from the textbox as a set of lowercase strings."""
        raw = self._exclude_box.get("1.0", "end")
        terms: set[str] = set()
        for token in raw.split(","):
            cleaned = token.strip().lower()
            if cleaned:
                terms.add(cleaned)
        return terms

    def _load_exclude_terms(self) -> None:
        if EXCLUDE_TERMS_PATH.exists():
            try:
                terms = json.loads(EXCLUDE_TERMS_PATH.read_text(encoding="utf-8"))
                if isinstance(terms, list):
                    self._exclude_box.delete("1.0", "end")
                    self._exclude_box.insert("1.0", ", ".join(str(t) for t in terms))
            except (json.JSONDecodeError, OSError):
                pass

    def _save_exclude_terms(self) -> None:
        terms = sorted(self._get_exclude_terms())
        EXCLUDE_TERMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXCLUDE_TERMS_PATH.write_text(json.dumps(terms, indent=2), encoding="utf-8")

    def _on_exclude_modified(self, _event=None) -> None:
        self._exclude_box.edit_modified(False)
        if self._exclude_debounce_id:
            self.after_cancel(self._exclude_debounce_id)
        self._exclude_debounce_id = self.after(800, self._save_exclude_terms)

    def _wipe_output_dir(self) -> None:
        if OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        self._current_run_dir = None
        self._wc_image_cache.clear()

    def _generate_thread(
        self, games: list[dict], genres: list[str], exclude_terms: set[str]
    ) -> None:
        def status(msg: str) -> None:
            self._log(msg)
            self.after(0, self._set_status, msg)

        def on_game_done(game_name: str, count: int) -> None:
            self._log(f"  {game_name}: {count:,} reviews")
            self._prog_games_done += 1

        def on_review_count(n: int) -> None:
            self._prog_reviews_done += n

        try:
            self._log(f"Fetching reviews for {len(games)} games…")
            game_review_counts, game_buckets, game_bigrams, game_names = asyncio.run(
                run_fetch_reviews(
                    games,
                    on_game_done=on_game_done,
                    on_review_count=on_review_count,
                )
            )
            total = sum(game_review_counts.values())
            self._log(f"Done. {total:,} reviews across {len(game_names)} games.")
            self._cached_review_data = (game_review_counts, game_buckets, game_bigrams, game_names)
            self._cached_review_games = frozenset(game_names)

            self._run_analysis_and_wordclouds(game_review_counts, game_buckets, game_bigrams, game_names, genres, exclude_terms, status)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _generate_from_cache_thread(
        self,
        game_review_counts: dict[str, int],
        game_buckets: dict,
        game_bigrams: dict,
        game_names: list[str],
        genres: list[str],
        exclude_terms: set[str],
    ) -> None:
        def status(msg: str) -> None:
            self._log(msg)
            self.after(0, self._set_status, msg)

        try:
            self._run_analysis_and_wordclouds(game_review_counts, game_buckets, game_bigrams, game_names, genres, exclude_terms, status)
        except Exception as exc:
            self._log(f"[error] {exc}")
            self.after(0, self._on_step_error, str(exc))

    def _run_analysis_and_wordclouds(
        self,
        game_review_counts: dict[str, int],
        game_buckets: dict,
        game_bigrams: dict,
        game_names: list[str],
        genres: list[str],
        exclude_terms: set[str],
        status,
    ) -> None:
        status("Analysing elements…")
        analysis = run_analysis(game_review_counts, game_buckets, game_bigrams, extra_stopwords=exclude_terms)
        self._log(
            f"Analysis: {len(analysis.liked)} liked, {len(analysis.disliked)} disliked elements found."
        )

        status("Generating word clouds…")
        run_dir = run_wordclouds(game_review_counts, game_buckets, genres=genres, game_names=game_names, user_stopwords=exclude_terms)
        self._current_run_dir = run_dir

        timestamp = run_dir.name
        self.after(0, self._on_generate_done, game_review_counts, genres, timestamp, analysis)

    def _on_generate_done(
        self,
        game_review_counts: dict[str, int],
        genres: list[str],
        timestamp: str,
        analysis: AnalysisResult,
    ) -> None:
        self._pipeline_running = False
        self._nav_prog_games.stop()
        self._nav_prog_games.configure(mode="determinate")
        self._nav_prog_games.set(1)
        self._nav_prog_reviews.stop()
        self._nav_prog_reviews.configure(mode="determinate")
        self._nav_prog_reviews.set(1)
        self._nav_prog_reviews_label.configure(text=f"Reviews  {sum(game_review_counts.values()):,}")
        self._set_step_buttons_state("normal")
        self._set_status("Complete.")

        self._analysis_result = analysis
        self._populate_analysis_panel(analysis)
        self._populate_details_panel(game_review_counts, genres, timestamp)

        if self._current_run_dir:
            self._wc_image_cache.clear()
            paths = load_run_paths(self._current_run_dir)
            self._rebuild_tabs(list(paths.keys()))
            if paths:
                first = "all" if "all" in paths else next(iter(paths))
                self._show_tab(first, paths)

    # ------------------------------------------------------------------
    # Shared step helpers
    # ------------------------------------------------------------------

    def _set_step_buttons_state(self, state: str) -> None:
        self._fetch_games_btn.configure(state=state)
        self._fetch_reviews_btn.configure(state=state)
        self._generate_btn.configure(state=state)

    def _on_step_error(self, msg: str) -> None:
        self._pipeline_running = False
        self._nav_prog_games.stop()
        self._nav_prog_games.configure(mode="determinate")
        self._nav_prog_games.set(0)
        self._nav_prog_reviews.stop()
        self._nav_prog_reviews.configure(mode="determinate")
        self._nav_prog_reviews.set(0)
        self._fetch_games_btn.configure(state="normal")
        if self._fetched_games:
            self._fetch_reviews_btn.configure(state="normal")
        if self._cached_review_data is not None:
            self._generate_btn.configure(state="normal")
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

        _TAB_LABELS = {
            "all": "All",
            "overwhelmingly_positive": "Overwhelm +",
            "very_positive": "Very +",
            "mostly_positive": "Mostly +",
            "mixed": "Mixed",
            "mostly_negative": "Mostly -",
            "very_negative": "Very -",
            "overwhelmingly_negative": "Overwhelm -",
            "analysis": "Analysis",
        }
        tab_defs = [("all", _TAB_LABELS["all"])] + [
            (s, _TAB_LABELS.get(s, SENTIMENT_DISPLAY[s])) for s in SENTIMENT_ORDER if s in available_keys
        ]
        if self._analysis_result is not None:
            tab_defs.append(("analysis", _TAB_LABELS["analysis"]))

        for col, (key, label) in enumerate(tab_defs):
            btn = ctk.CTkButton(
                self._tab_frame,
                text=label,
                height=28,
                corner_radius=6,
                fg_color="transparent",
                border_width=1,
                command=lambda k=key: self._show_tab(k),
            )
            btn.grid(row=0, column=col, padx=(0, 4), sticky="w")
            self._tab_buttons[key] = btn

    def _show_tab(self, key: str, paths: dict[str, Path] | None = None) -> None:
        self._current_wc_key = key
        for k, btn in self._tab_buttons.items():
            btn.configure(fg_color=("gray75", "gray30") if k == key else "transparent")

        if key == "analysis":
            self._wc_label.grid_remove()
            self._analysis_panel.grid(row=0, column=0, sticky="nsew")
        else:
            self._analysis_panel.grid_remove()
            self._show_wordcloud(key, paths)

    def _show_wordcloud(self, key: str, paths: dict[str, Path] | None = None) -> None:
        self._wc_label.grid(row=0, column=0, sticky="nsew")

        if key not in self._wc_image_cache:
            if paths is None and self._current_run_dir:
                paths = load_run_paths(self._current_run_dir)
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
        if not self._current_run_dir or not self._current_wc_key:
            return
        key = self._current_wc_key
        if key == "analysis":
            return
        self._wc_image_cache.pop(key, None)
        self._show_wordcloud(key)

    # ------------------------------------------------------------------
    # Analysis panel
    # ------------------------------------------------------------------

    def _populate_analysis_panel(self, result: AnalysisResult) -> None:
        """Rebuild the scrollable analysis panel with liked/disliked element tables."""
        for w in self._analysis_panel.winfo_children():
            w.destroy()

        def section(title: str, items, lift_label: str) -> None:
            ctk.CTkLabel(
                self._analysis_panel, text=title,
                font=ctk.CTkFont(size=12, weight="bold"),
                anchor="w",
            ).pack(fill="x", padx=12, pady=(14, 2))
            ctk.CTkFrame(
                self._analysis_panel, height=1, fg_color=("gray75", "gray35")
            ).pack(fill="x", padx=12, pady=(0, 6))

            for score in items:
                row = ctk.CTkFrame(self._analysis_panel, fg_color="transparent")
                row.pack(fill="x", padx=12, pady=1)
                row.grid_columnconfigure(0, weight=1)

                term_color = ("gray10", "gray90")
                ctk.CTkLabel(
                    row, text=score.term,
                    font=ctk.CTkFont(size=12, weight="bold" if score.is_bigram else "normal"),
                    text_color=term_color, anchor="w",
                ).grid(row=0, column=0, sticky="w")

                ctk.CTkLabel(
                    row,
                    text=f"+{score.positive_count:,}  −{score.negative_count:,}  {lift_label} {score.lift:+.2f}",
                    font=ctk.CTkFont(size=11),
                    text_color="gray", anchor="e",
                ).grid(row=0, column=1, sticky="e", padx=(8, 0))

        section(
            "What players LIKE  (positive-dominant)",
            result.liked, "lift",
        )
        section(
            "What players DISLIKE  (negative-dominant)",
            result.disliked, "lift",
        )
        section(
            "Most DISTINCTIVE positive elements",
            result.distinctive_positive, "lift",
        )
        section(
            "Most DISTINCTIVE negative elements",
            result.distinctive_negative, "lift",
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, message: str) -> None:
        self._log_queue.put(message)

    def _start_log_poll(self) -> None:
        self._flush_log()

    def _start_progress_poll(self) -> None:
        self._poll_progress()

    def _poll_progress(self) -> None:
        if not self._pipeline_running:
            return
        g_done = self._prog_games_done
        g_total = self._prog_games_total
        r_done = self._prog_reviews_done
        r_total = self._prog_reviews_total
        g_frac = g_done / g_total if g_total else 0.0
        self._nav_prog_games.set(g_frac)
        self._nav_prog_games_label.configure(text=f"Games  {g_done} / {g_total}")
        # Reviews bar is indeterminate during fetch (total unknown); only update label
        self._nav_prog_reviews_label.configure(text=f"Reviews  {r_done:,}")
        self.after(5000, self._poll_progress)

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
