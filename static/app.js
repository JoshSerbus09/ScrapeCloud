function scrapeApp() {
  return {
    // Genres
    genres: [],
    tags: [],
    genreSearch: '',
    selectedGenres: [],
    showTagSearch: false,
    pinnedTags: [
      'RPG', 'Action RPG', 'Roguelike', 'Roguelite', 'Strategy', 'Turn-Based Strategy',
      'Puzzle', 'Platformer', 'Metroidvania', 'Souls-like', 'Simulation', 'City Builder',
      'Survival', 'Horror', 'Visual Novel', 'Indie', 'Shooter', 'FPS', 'Adventure', 'JRPG',
    ],

    // Settings
    maxGames: 10,
    minReviews: 0,
    stopwords: [],
    stopwordsText: '',
    stopwordsDirty: false,

    // Games
    games: [],
    checkedGames: {},

    // Run state
    runId: null,
    runStatus: 'idle', // idle | fetching_games | running | done | error
    log: [],
    progress: { games_done: 0, games_total: 0, reviews_done: 0 },
    ws: null,

    // Results
    runs: [],
    currentResult: null,
    activeTab: 'overview',

    // ----------------------------------------------------------------
    // Lifecycle
    // ----------------------------------------------------------------
    async init() {
      await Promise.allSettled([this.loadGenres(), this.loadRuns(), this.loadStopwords()]);
    },

    // ----------------------------------------------------------------
    // Genres
    // ----------------------------------------------------------------
    async loadGenres() {
      const res = await fetch('/api/genres');
      const data = await res.json();
      this.genres = data.genres || [];
      this.tags = data.tags || [];
    },

    get filteredTags() {
      const q = this.genreSearch.toLowerCase().trim();
      if (!q) return this.tags.slice(0, 60);
      return this.tags.filter(t => t.name.toLowerCase().includes(q)).slice(0, 60);
    },

    toggleGenre(name) {
      const idx = this.selectedGenres.indexOf(name);
      if (idx === -1) this.selectedGenres.push(name);
      else this.selectedGenres.splice(idx, 1);
    },

    isGenreSelected(name) {
      return this.selectedGenres.includes(name);
    },

    // ----------------------------------------------------------------
    // Games
    // ----------------------------------------------------------------
    async fetchGames() {
      if (!this.selectedGenres.length) return;
      this.runStatus = 'fetching_games';
      this.games = [];
      this.checkedGames = {};
      try {
        const res = await fetch('/api/games', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            genres: this.selectedGenres,
            max_games: this.maxGames,
            min_reviews: this.minReviews,
          }),
        });
        if (!res.ok) throw new Error(await res.text());
        this.games = await res.json();
        this.checkedGames = Object.fromEntries(this.games.map(g => [g.name, true]));
      } catch (e) {
        this.logLine(`[error] ${e.message}`, true);
      }
      this.runStatus = 'idle';
    },

    get checkedGamesList() {
      return this.games.filter(g => this.checkedGames[g.name]);
    },

    toggleAllGames() {
      const allChecked = this.games.every(g => this.checkedGames[g.name]);
      this.games.forEach(g => { this.checkedGames[g.name] = !allChecked; });
    },

    // ----------------------------------------------------------------
    // Run
    // ----------------------------------------------------------------
    async startRun() {
      const selected = this.checkedGamesList;
      if (!selected.length) return;
      this.runStatus = 'running';
      this.log = [];
      this.progress = { games_done: 0, games_total: selected.length, reviews_done: 0 };
      this.currentResult = null;

      try {
        const res = await fetch('/api/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            games: selected,
            genres: this.selectedGenres,
            min_reviews: this.minReviews,
            user_stopwords: this.stopwords,
          }),
        });
        if (!res.ok) throw new Error(await res.text());
        const { run_id } = await res.json();
        this.runId = run_id;
        this.connectWs(run_id);
      } catch (e) {
        this.runStatus = 'error';
        this.logLine(`[error] ${e.message}`, true);
      }
    },

    connectWs(runId) {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      this.ws = new WebSocket(`${proto}://${location.host}/ws/run/${runId}`);

      this.ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === 'log') {
          this.logLine(msg.message);
        } else if (msg.type === 'progress') {
          this.progress = {
            games_done: msg.games_done,
            games_total: msg.games_total,
            reviews_done: msg.reviews_done,
          };
        } else if (msg.type === 'done') {
          this.runStatus = 'done';
          this.loadResult(msg.run_id);
        } else if (msg.type === 'error') {
          this.runStatus = 'error';
          this.logLine(`[error] ${msg.message}`, true);
        }
      };

      this.ws.onerror = () => {
        this.runStatus = 'error';
        this.logLine('[error] WebSocket connection lost', true);
      };
    },

    // ----------------------------------------------------------------
    // Results
    // ----------------------------------------------------------------
    async loadResult(runId) {
      try {
        const res = await fetch(`/api/results/${runId}`);
        if (!res.ok) return;
        this.currentResult = await res.json();
        this.activeTab = 'overview';
        await this.loadRuns();
      } catch {}
    },

    async loadRuns() {
      try {
        const res = await fetch('/api/runs');
        this.runs = await res.json();
      } catch {}
    },

    async selectRun(runId) {
      await this.loadResult(runId);
    },

    imageUrl(runId, filename) {
      return `/api/results/${runId}/${filename}`;
    },

    get activeImageUrl() {
      if (!this.currentResult) return null;
      const map = {
        overview: 'panel_overview.png',
        positive: 'panel_positive.png',
        mixed:    'panel_mixed.png',
        negative: 'panel_negative.png',
      };
      const file = map[this.activeTab];
      return file ? this.imageUrl(this.currentResult.run_id, file) : null;
    },

    get tabs() {
      if (!this.currentResult) return [];
      const base = [
        { key: 'overview', label: 'Overview' },
        { key: 'positive', label: 'Positive' },
        { key: 'mixed',    label: 'Mixed' },
        { key: 'negative', label: 'Negative' },
      ];
      if (this.currentResult.analysis) base.push({ key: 'analysis', label: 'Analysis' });
      return base;
    },

    // Analysis helpers
    get analysisLiked() { return this.currentResult?.analysis?.liked ?? []; },
    get analysisDisliked() { return this.currentResult?.analysis?.disliked ?? []; },
    get analysisDistinctivePos() { return this.currentResult?.analysis?.distinctive_positive ?? []; },
    get analysisDistinctiveNeg() { return this.currentResult?.analysis?.distinctive_negative ?? []; },
    get analysisConcepts() { return this.currentResult?.analysis?.concepts ?? []; },

    // ----------------------------------------------------------------
    // Stopwords
    // ----------------------------------------------------------------
    async loadStopwords() {
      const res = await fetch('/api/stopwords');
      const data = await res.json();
      this.stopwords = data.terms || [];
      this.stopwordsText = this.stopwords.join('\n');
      this.stopwordsDirty = false;
    },

    onStopwordsInput() {
      this.stopwordsDirty = true;
    },

    async saveStopwords() {
      this.stopwords = this.stopwordsText
        .split('\n')
        .map(s => s.trim())
        .filter(Boolean);
      await fetch('/api/stopwords', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ terms: this.stopwords }),
      });
      this.stopwordsDirty = false;
    },

    // ----------------------------------------------------------------
    // Progress helpers
    // ----------------------------------------------------------------
    get gamesProgressPct() {
      if (!this.progress.games_total) return 0;
      return Math.min(100, (this.progress.games_done / this.progress.games_total) * 100);
    },

    // ----------------------------------------------------------------
    // Misc
    // ----------------------------------------------------------------
    logLine(msg, isError = false) {
      this.log.push({ text: msg, error: isError });
      this.$nextTick(() => {
        const el = this.$refs.logEl;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    formatTs(ts) {
      if (!ts || ts.length !== 15) return ts;
      return `${ts.slice(0,4)}-${ts.slice(4,6)}-${ts.slice(6,8)} ${ts.slice(9,11)}:${ts.slice(11,13)}:${ts.slice(13)}`;
    },

    fmtNum(n) {
      return Number(n).toLocaleString();
    },

    get isRunning() {
      return this.runStatus === 'running' || this.runStatus === 'fetching_games';
    },
  };
}
