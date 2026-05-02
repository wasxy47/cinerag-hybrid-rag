/**
 * CineRAG — Frontend Application Logic
 * Connects to the FastAPI backend at localhost:8000
 */

const API_BASE = 'http://localhost:8000';
let currentMode = 'hybrid';

// ── State ─────────────────────────────────────────────────────────────────

const state = {
  loading: false,
  lastQuery: '',
  lastResults: null,
};

// ── DOM Helpers ───────────────────────────────────────────────────────────

const $  = (id) => document.getElementById(id);
const show = (id) => { const el = $(id); if(el) el.style.display = ''; };
const hide = (id) => { const el = $(id); if(el) el.style.display = 'none'; };
const showBlock = (id) => { const el = $(id); if(el) el.style.display = 'block'; };
const showFlex  = (id) => { const el = $(id); if(el) el.style.display = 'flex'; };

// ── Health Check ──────────────────────────────────────────────────────────

async function checkHealth() {
  const pill = document.querySelector('.status-pill');
  const dot  = document.querySelector('.status-dot');
  const text = $('health-text');
  try {
    const res  = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) });
    const data = await res.json();
    if (data.status === 'ok') {
      text.textContent = `Online · ${(data.film_count || 0).toLocaleString()} films`;
      dot.classList.remove('offline');
    } else {
      text.textContent = 'Degraded';
      dot.classList.add('offline');
    }
  } catch {
    text.textContent = 'Offline';
    dot.classList.add('offline');
  }
}

// ── Mode Selection ────────────────────────────────────────────────────────

function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll('.mode-tab').forEach(tab => {
    tab.classList.toggle('active', tab.dataset.mode === mode);
  });
}

// ── Query Prefill ─────────────────────────────────────────────────────────

function fillQuery(text) {
  const input = $('search-input');
  input.value = text;
  input.focus();
}

// ── Search Loading Steps Animation ───────────────────────────────────────

const STEPS = ['semantic', 'bm25', 'fusion', 'rerank', 'llm'];
let stepInterval = null;

function startLoadingAnimation(mode) {
  let i = 0;
  STEPS.forEach(s => {
    const el = $(`step-${s}`);
    if (el) { el.classList.remove('active', 'done'); }
  });

  // Hide BM25/fusion/rerank steps for non-hybrid modes
  const hybridOnly = ['bm25', 'fusion', 'rerank'];
  hybridOnly.forEach(s => {
    const el = $(`step-${s}`);
    if (el) el.style.display = (mode === 'hybrid') ? '' : 'none';
  });

  const visibleSteps = mode === 'hybrid' ? STEPS : ['semantic', 'llm'];

  stepInterval = setInterval(() => {
    if (i > 0 && visibleSteps[i-1]) {
      const prev = $(`step-${visibleSteps[i-1]}`);
      if (prev) { prev.classList.remove('active'); prev.classList.add('done'); }
    }
    if (i < visibleSteps.length) {
      const cur = $(`step-${visibleSteps[i]}`);
      if (cur) cur.classList.add('active');
      i++;
    } else {
      clearInterval(stepInterval);
    }
  }, 600);
}

function stopLoadingAnimation() {
  if (stepInterval) { clearInterval(stepInterval); stepInterval = null; }
}

// ── Main Search ───────────────────────────────────────────────────────────

async function handleSearch() {
  const query = $('search-input').value.trim();
  if (!query || state.loading) return;

  const topK = parseInt($('top-k-select').value) || 5;
  state.loading = true;
  state.lastQuery = query;

  // UI: show results section, loading state
  const resultsSection = $('results-section');
  resultsSection.style.display = '';
  showFlex('loading-state');
  hide('error-state');
  hide('results-content');
  startLoadingAnimation(currentMode);

  // Scroll to results
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  // Disable search btn
  const btn = $('search-btn');
  btn.disabled = true;
  btn.querySelector('.btn-text').textContent = 'Searching...';

  try {
    const res = await fetch(`${API_BASE}/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: topK, mode: currentMode }),
      signal: AbortSignal.timeout(60_000),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    state.lastResults = data;
    renderResults(data);

  } catch (err) {
    showBlock('error-state');
    $('error-msg').textContent = err.message || 'Network error — is the API running?';
    hide('loading-state');
  } finally {
    stopLoadingAnimation();
    state.loading = false;
    btn.disabled = false;
    btn.querySelector('.btn-text').textContent = 'Search';
  }
}

// ── Render Results ────────────────────────────────────────────────────────

function renderResults(data) {
  hide('loading-state');
  showBlock('results-content');

  // Query header
  $('result-query').textContent = `"${data.query}"`;
  const modeBadge = $('result-mode');
  modeBadge.textContent = data.mode.toUpperCase();
  modeBadge.className = `mode-badge ${data.mode}`;

  // Latency chips
  const latency = data.latency_ms || {};
  const latencyEl = $('latency-chips');
  const chips = [
    data.mode === 'hybrid' ? ['🔍 Semantic', latency.semantic] : null,
    data.mode === 'hybrid' ? ['📝 BM25',     latency.bm25] : null,
    data.mode === 'hybrid' ? ['⚡ Fusion',   latency.fusion] : null,
    data.mode === 'hybrid' ? ['🎯 Rerank',   latency.rerank] : null,
    ['🤖 LLM',    latency.llm],
    ['⏱ Total',  latency.total],
  ].filter(Boolean);

  latencyEl.innerHTML = chips.map(([label, ms]) =>
    ms != null ? `<div class="latency-chip">${label}: <strong>${Math.round(ms)}ms</strong></div>` : ''
  ).join('');

  // Answer
  $('answer-text').textContent = data.answer || 'No answer generated.';

  // Films
  const sources = data.sources || [];
  $('films-count').textContent = `${sources.length} film${sources.length !== 1 ? 's' : ''}`;
  $('films-grid').innerHTML = sources.map((film, i) => renderFilmCard(film, i)).join('');
}

function renderFilmCard(film, index) {
  const delay = index * 0.07;
  const genres = (film.genres || []).slice(0, 3)
    .map(g => `<span class="genre-tag">${g}</span>`).join('');
  const rating = film.vote_average ? `⭐ ${film.vote_average.toFixed(1)}` : '';
  const poster = film.poster_url
    ? `<img class="film-poster" src="${film.poster_url}" alt="${film.title}" loading="lazy" onerror="this.replaceWith(makePlaceholder())">`
    : `<div class="film-poster-placeholder">🎬</div>`;
  const overview = film.overview
    ? `<div class="film-overview">${escapeHtml(film.overview)}</div>`
    : '';

  return `
    <div class="film-card" style="animation-delay:${delay}s">
      <div class="film-card-inner">
        ${poster}
        <div class="film-info">
          <div class="film-title" title="${escapeHtml(film.title)}">${escapeHtml(film.title)}</div>
          <div class="film-meta">
            <span class="film-year">${film.year || 'N/A'}</span>
            ${rating ? `<span class="film-rating">${rating}</span>` : ''}
          </div>
          ${film.director ? `<div class="film-director">🎬 ${escapeHtml(film.director)}</div>` : ''}
          <div class="film-genres">${genres}</div>
          ${overview}
        </div>
      </div>
    </div>
  `;
}

function makePlaceholder() {
  const div = document.createElement('div');
  div.className = 'film-poster-placeholder';
  div.textContent = '🎬';
  return div;
}

function escapeHtml(str) {
  if (!str) return '';
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── Benchmark ─────────────────────────────────────────────────────────────

async function loadBenchmark() {
  $('load-benchmark-btn').textContent = 'Loading...';
  $('load-benchmark-btn').disabled = true;

  try {
    const res  = await fetch(`${API_BASE}/benchmark`);
    if (!res.ok) throw new Error('Benchmark not available. Run evaluate.py first.');
    const data = await res.json();
    renderBenchmark(data);
    showBlock('benchmark-content');
    hide('load-benchmark-btn');
  } catch (err) {
    $('load-benchmark-btn').textContent = err.message || 'Failed to load';
    $('load-benchmark-btn').disabled = false;
  }
}

function renderBenchmark(data) {
  const results = data.results || [];
  // Find best hybrid
  const best = results.find(r => r.mode === 'hybrid') || results[0];

  const COLORS = { hybrid: '#f5a623', semantic: '#4f8ef7', naive: '#9b6dff' };

  $('benchmark-tbody').innerHTML = results.map(r => {
    const isBest = r.mode === best?.mode;
    const col    = COLORS[r.mode] || '#888';

    const bar = (val) => `
      <div class="score-bar">
        <span class="score-val">${(val * 100).toFixed(1)}%</span>
        <div class="score-track">
          <div class="score-fill" style="width:${val*100}%;background:${col}"></div>
        </div>
      </div>
    `;

    return `
      <tr class="${isBest ? 'best-row' : ''}">
        <td><span class="mode-cell ${r.mode}">${r.mode.toUpperCase()}${isBest ? ' 🏆' : ''}</span></td>
        <td>${bar(r.faithfulness)}</td>
        <td>${bar(r.answer_relevancy)}</td>
        <td>${bar(r.context_precision)}</td>
        <td>${bar(r.context_recall)}</td>
        <td><strong>${Math.round(r.avg_latency_ms)}ms</strong></td>
      </tr>
    `;
  }).join('');
}

// ── Keyboard Shortcut ─────────────────────────────────────────────────────

$('search-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') handleSearch();
});

// ── Init ──────────────────────────────────────────────────────────────────

checkHealth();
setInterval(checkHealth, 30_000);  // Refresh health every 30s
