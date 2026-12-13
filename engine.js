/* Recommendation engine: content model (TMDB metadata TF-IDF + TMDB score) with per-person ridge regression.
   Mirrors the Python model tested on MovieLens (lambda 0.1, overview weight 0.5, score weight 0.6). */
const Engine = (() => {
  let M = null;
  const tok = x => String(x).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');

  // Normalise a raw TMDB detail response (with keywords, credits, watch/providers, release_dates/content_ratings appended)
  function record(d, media) {
    const kw = d.keywords ? (d.keywords.keywords || d.keywords.results || []) : [];
    const cr = d.credits || d.aggregate_credits || {};
    const crew = cr.crew || [];
    let makers, cert = '', theat = null;   // theat: latest US theatrical (incl. limited) release date, for the In theaters badge
    if (media === 'movie') {
      makers = crew.filter(c => c.job === 'Director').map(c => c.name);
      for (const c of (d.release_dates && d.release_dates.results) || []) {
        if (c.iso_3166_1 !== 'US') continue;
        for (const x of c.release_dates) if ((x.type === 2 || x.type === 3) && x.release_date) { const dd = x.release_date.slice(0, 10); if (!theat || dd > theat) theat = dd; }
        const x = c.release_dates.find(x => x.certification); if (x) cert = x.certification;
      }
    } else {
      makers = (d.created_by || []).map(c => c.name);
      if (!makers.length) makers = crew.filter(c => (c.jobs || []).some(j => j.job === 'Executive Producer')).map(c => c.name).slice(0, 3);
      const c = ((d.content_ratings && d.content_ratings.results) || []).find(c => c.iso_3166_1 === 'US'); if (c) cert = c.rating;
    }
    const us = (d['watch/providers'] && d['watch/providers'].results && d['watch/providers'].results.US) || {};
    const pv = k => (us[k] || []).map(p => ({ id: p.provider_id, name: p.provider_name, logo: p.logo_path }));
    const date = d.release_date || d.first_air_date || '';
    return {
      key: media + '-' + d.id, id: d.id, media, title: d.title || d.name || '', year: date.slice(0, 4), date,
      genres: (d.genres || []).map(g => g.name), keywords: kw.map(k => k.name), cast: (cr.cast || []).slice(0, 8).map(c => c.name),
      makers, cert, theat, networks: (d.networks || []).map(n => n.name), lang: d.original_language,
      runtime: d.runtime || (d.episode_run_time || [])[0] || null, vote_avg: d.vote_average || 0, vote_count: d.vote_count || 0,
      popularity: d.popularity || 0, overview: d.overview || '', poster: d.poster_path || null, backdrop: d.backdrop_path || null,
      seasons: d.number_of_seasons || null, status: d.status || '', link: us.link || null,
      stream: [...pv('flatrate'), ...pv('free'), ...pv('ads')], rent: pv('rent'), buy: pv('buy'),
    };
  }

  function metaTokens(r) {
    const t = ['media_' + r.media, 'lang_' + (r.lang == null ? 'none' : r.lang)];
    if (r.year) t.push('decade_' + r.year.slice(0, 3) + '0s');
    for (const g of r.genres) { t.push('genre_' + tok(g)); t.push('genre_' + tok(g)); }
    for (const k of r.keywords) t.push('kw_' + tok(k));
    for (const c of r.cast.slice(0, 6)) t.push('cast_' + tok(c));
    for (const m of r.makers) t.push('maker_' + tok(m));
    for (const n of r.networks) t.push('net_' + tok(n));
    if (r.cert) t.push('cert_' + tok(r.cert));
    if (r.runtime) t.push('len_' + (r.runtime < 35 ? 'short' : r.runtime < 100 ? 'mid' : r.runtime < 140 ? 'long' : 'epic'));
    return t.map(s => s.toLowerCase());
  }

  function tfidf(tokens, vocab, prefix, scale, out) {
    const cnt = new Map();
    for (const t of tokens) if (vocab[t] !== undefined) cnt.set(t, (cnt.get(t) || 0) + 1);
    let n2 = 0; const w = [];
    for (const [t, c] of cnt) { const v = (1 + Math.log(c)) * vocab[t]; w.push([t, v]); n2 += v * v; }
    const n = Math.sqrt(n2) || 1;
    for (const [t, v] of w) out.set(prefix + t, scale * v / n);
  }

  const tmdbScore = r => r.vote_count > 0 ? (r.vote_avg * r.vote_count + M.prior * M.prior_votes) / (r.vote_count + M.prior_votes) : M.prior;

  function vector(r) {
    const v = new Map();
    tfidf(metaTokens(r), M.vocab_meta, 'm:', 1, v);
    const words = (r.overview || '').toLowerCase().match(/\b\w\w+\b/gu) || [];
    tfidf(words, M.vocab_overview, 'o:', M.overview_w, v);
    v.set('score', (tmdbScore(r) - M.prior) * M.score_w);
    return v;
  }

  const dot = (a, b) => { if (a.size > b.size) [a, b] = [b, a]; let s = 0; for (const [k, x] of a) { const y = b.get(k); if (y !== undefined) s += x * y; } return s; };
  const cos = (a, b) => { const d = dot(a, b), n = Math.sqrt(dot(a, a) * dot(b, b)); return n ? d / n : 0; };
  const metaUnit = v => { if (!v._u) { const m = new Map(); let n2 = 0; for (const [k, x] of v) if (k.startsWith('m:')) { m.set(k, x); n2 += x * x; } const n = Math.sqrt(n2) || 1; for (const [k, x] of m) m.set(k, x / n); v._u = m; } return v._u; };
  const simMeta = (a, b) => dot(metaUnit(a), metaUnit(b));

  function solve(A, b) { // Cholesky; A symmetric positive definite
    const n = b.length, L = A.map(r => r.slice());
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < j; k++) L[j][j] -= L[j][k] * L[j][k];
      L[j][j] = Math.sqrt(Math.max(L[j][j], 1e-12));
      for (let i = j + 1; i < n; i++) { for (let k = 0; k < j; k++) L[i][j] -= L[i][k] * L[j][k]; L[i][j] /= L[j][j]; }
    }
    const z = new Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * z[k]; z[i] = s / L[i][i]; }
    const x = new Array(n);
    for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
    return x;
  }

  // ratings: [{vec, score}] -> person model
  // rated: [{vec, score, tmdb}] explicit 1-10 ratings.
  // implicit: [{vec, off, w}] swipes, each worth `off` points relative to the person's average, at weight w (< 1 = softer than a rating).
  function fit(rated, implicit, kfn) {
    implicit = implicit || []; const n = rated.length; if (!n) return null;
    const ys = rated.map(r => r.score), pm = ys.reduce((a, b) => a + b, 0) / n;
    const sd = Math.max(0.8, Math.sqrt(ys.reduce((a, y) => a + (y - pm) ** 2, 0) / n));
    const all = rated.concat(implicit), N = all.length, kd = kfn || ((a, b) => dot(a.vec, b.vec));
    const K = all.map((a, i) => all.map((b, j) => j < i ? 0 : kd(a, b)));
    for (let i = 0; i < N; i++) { for (let j = 0; j < i; j++) K[i][j] = K[j][i]; K[i][i] += i < n ? M.lam : M.lam / all[i].w; }
    const alpha = solve(K, all.map((x, i) => i < n ? x.score - pm : x.off));
    // popularity baseline for proof 4: person's linear fit on TMDB score
    const xs = rated.map(r => r.tmdb), mx = xs.reduce((a, b) => a + b, 0) / n;
    let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - pm); sxx += (xs[i] - mx) ** 2; }
    const slope = sxx ? sxy / sxx : 0;
    const w = new Map();   // the fitted weights folded into one vector, so a prediction is a single dot product
    all.forEach((r, i) => { for (const [k, x] of r.vec) w.set(k, (w.get(k) || 0) + alpha[i] * x); });
    return { pm, sd, alpha, w, vecs: all.map(r => r.vec), base: s => pm + slope * (s - mx), n };
  }
  const clip = x => Math.max(1, Math.min(10, x));
  const predict = (pmod, v) => clip(pmod.pm + dot(pmod.w, v));

  return { load: m => { M = m; }, record, vector, fit, predict, dot, cos, simMeta, tmdbScore: r => tmdbScore(r), clip };
})();
if (typeof module !== 'undefined') module.exports = Engine;
