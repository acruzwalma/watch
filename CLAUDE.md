# Watch — project brief for Claude Code

Personal movie and TV suggestion app, live at https://acruzwalma.github.io/watch (GitHub Pages, served from the `main` branch of `acruzwalma/watch`). Owner: Alex. A second profile, Sam, runs the same app on her own phone with her own data. Alex's brothers also use it with Alex's TMDB key.

## Ground rules

- **Free only.** TMDB API (non-commercial), JustWatch data via TMDB, no paid APIs, no logins to streaming services, nothing that calls Claude or any LLM per use.
- **Public repo.** Never commit the TMDB token, anyone's ratings, Netflix or Letterboxd exports, or exported backups. All personal data lives only in each phone's browser storage.
- **Don't change the UI unless asked.** When the request is about recommendations or a bug, keep layout, buttons and wording as they are.
- **Themes:** Alex = midnight blue with olive accents ("midnight"); Sam = rose gold/pink with beige and white ("rose"). Large posters, swipe gestures, full screen by default with a home screen that shows the tabs.
- Changes go live when they reach `main`. Pages usually updates within a few minutes. Bump the cache name in `sw.js` only if you change the list of cached files (the worker is network-first for same-origin files).

## Files

- `index.html`: the whole app (HTML, CSS and JS in one file, about 95 KB).
- `engine.js`: the recommender: `record()` turns a TMDB detail response into a record (genres, keywords, cast, makers, networks, providers, `theat` = latest US theatrical date, `coll` = franchise, `recs` = TMDB's "viewers also liked" list), `vector()` makes its feature vector (the trained features plus two optional blocks, `c:` franchise and `r:` viewers-also-liked), `fit(rated, implicit, kfn, scale)` fits the model and also returns `loo` (leave-one-out forecast for every training title) and `looErr`, `predict` = clip(pm + w·v). Also `dot`, `dot3` (the product split by block), `cos`, `simMeta`.
- `model.json` (1.6 MB): vocabulary and IDF weights for the content model.
- `onboarding.json`: popular titles shown in Quick rate for new users.
- `sw.js`, `manifest.json`, `manifest-rose.json`, `icon-*.png`: PWA bits. `?icon=rose` on the link picks the rose icon and manifest before setup.

## How suggestions work (proven before the UI was built)

- **Content model only in the app:** TF-IDF on TMDB metadata tokens plus overview (weight 0.5), plus a TMDB-score feature (×0.6, shrunk toward 6.5 with a 20-vote prior), dual-form ridge regression (λ = 0.1), fitted on the phone to that person's 1–10 ratings. On Alex's 65 ratings it beat a popularity baseline (RMSE 1.60 vs 1.83, won 96% of 200 random splits). A MovieLens matrix-factorization model was tested offline but is **not** shipped; adding it would be a separate project.
- **Swipes as implicit feedback:** pass −1.9, maybe +0.4, must +1.9 relative to the person's average, weight 0.5, up to 250 passes. The offsets are then shifted so the person's own swipes average out to zero (`SWIPE.centre`, eased in over the first ~10 swipes, capped at ±1.5); otherwise a pass-heavy history drags every score down.
- **Optional blocks, chosen per person (`BLOCKS`, `fitPerson`):** franchise and viewers-also-liked each count 0 or 0.5. With 20+ ratings the phone fits all four settings and keeps the one with the lowest leave-one-out error on that person's own ratings and swipes (re-judged when the training set changes by 8+ titles; a new setting must win by 0.5%). The result is kept in `S.check` (`{i, n, err, t}`) and included in the exported backup.
- **Honest scores (`scoreOf`, `m.out`):** for a title already rated or swiped, the score shown is the leave-one-out forecast, not the fitted value (which just hands the swipe back: every must watch a 7, every maybe a 6). Used on the Watchlist, the detail page and Together.
- **Measured on Alex's backup of 26 Dec 2026** (136 ratings, 128 passes, 77 saves, leave-one-out): rating RMSE 1.64 → 1.55 and correlation 0.40 → 0.52 (always guessing his average: 1.78); saves vs passes AUC 0.70 → 0.71. Centring, franchise and viewers-also-liked each helped; studio features made it worse and were dropped; the model cannot tell a must from a maybe (AUC about 0.5). The variety penalty was tested on the real pool and left alone (it costs almost nothing and keeps sequels apart).
- **Candidate pool (`buildPool`, `refreshPool`):** two parts. Standard (`stdLists`): popular, new and well rated on the person's services, trending, in theaters, upcoming. Taste-led (`tasteLists`, `tasteSeeds`): TMDB "recommendations" for up to 30 titles rated at least a point above the person's average plus 10 must-watches, and discover searches in their three strongest genres. On Alex's data the standard part had 48 showable titles left (3 at or above his average); the taste-led part added 364 (278 at or above). The app starts from the lists and details saved on the phone and refreshes behind the cards (lists over 6 hours old, details over 3 days). `DEEP` (0–2) widens both parts; `widen()` raises it when fewer than 8 good cards remain.
- **Held-back cards (`TUNE.floor`, `HELD`, `SHOWLOW`):** cards scored more than 0.3 under the person's average are not shown (Alex passed on 85% of those, against 58% of the rest). When the rest run out the deck says "You're caught up" and offers "Show N weaker matches".
- **What the score reads as:** cards, the ranked list, Watchlist tiles and the detail page all show the predicted rating ("6.4 for you"). A "Top N%" label was tried in Dec 2026 and removed at Alex's request.
- **Category avoidance (`findAvoid`):** binomial test, p < 0.1, at least 4 negative signals (for example anime is dropped after 3 no's with no yes).
- **Variety:** MMR re-rank with metadata-only cosine similarity, penalty 2.2.
- **Blind baseline:** every 4th card in the queue is a popularity-baseline pick; the log records predicted score, baseline score, source, action and the later rating, so the model can be checked against the baseline. In practice the deck re-ranks 1.5 s after each swipe, which pushes the baseline card back, so it is only reached when swiping quickly (10 of Alex's first 301 cards).
- **Together tab:** each person's score becomes z relative to their own mean/sd; rank by `min(za, zb) + 0.2·|za − zb|`. Excluded: anything either passed on, categories either avoids, titles with < 200 TMDB votes unless one saved it, titles both have seen, titles the one who saw it didn't like (below their average + 0.5). If one has seen it, their real rating replaces the prediction and the card says "<Name> has seen it (rated N)". The partner's data comes from a pasted taste code (base64 JSON `{n, r: ratings, p: passes, w: saved {m|y}}`), copied and pasted in the Together tab itself (`codeSetup`, `copyTaste`, `setPartner`); Settings only points there.
- **"Because you rated…" line (`why`)** only cites shared `m:(genre|kw|cast|maker|net)_` tokens with overlap ≥ 0.06; failing that, a pick that came from a liked title's recommendations list says "Liked by viewers of X, which you rated N" (`REC`); otherwise it says the pick is highly rated or a wider pick. Never credit the TMDB-score feature to a rating.

## Data on the phone

- `localStorage`: `watch_state` (profile, ratings, watchlist with `level` must/maybe, together, dismissed, seen, log, partner, queue, filters, check) and `watch_token` (TMDB token).
- IndexedDB `watch`, store `kv`: detail cache `d:<key>` (a record without `recs` is from before Dec 2026 and is fetched again once), trailer cache `v:<key>`, candidate `pool` (`{t, keys, more, deep, th, so, rc}`: standard keys, taste-led keys, depth, in theaters, coming soon, and which liked titles recommended each key).
- Keys look like `movie-27205` or `tv-95396`.
- TMDB calls use `api_key` derived from the JWT's `aud`, so there's no CORS preflight.

## Features (where to look in index.html)

- Tabs: For you (swipe cards), Watchlist (sorted by predicted score; an All / Must watch / Maybe switch at the top, `WLL`, that shows one part at a time), Search (the Rate & search view: search plus Quick rate), Together, Watched (rating badge on each poster; "+ Rate more" in the header). Settings opens from the gear in the header.
- Watchlist and Watched narrow the same way (`narrowRow`, `fPass`, `genreCounts`): one chip row with a Filters chip and two quick Movies / TV chips that toggle. The chip opens the shared filter sheet (`filterSheet`): Genre, Language, Mood and Length on both, plus My services and New on the Watchlist (`WLF`) and Sort on Watched (`LIBF`, chip reads "Sort & filter"). Language is the one filter where several can be picked at once (`f.langs`, an array of TMDB language codes, empty = any; `fitsLang`, `langCounts`); it is also in the For you sheet and kept with the other For you filters in `S.filters`, and the home-screen chip row has a Language chip that opens the sheet. These filters start off and are kept only until the app is closed.
- Full-screen deck: Home, Undo, Filters (`filterSheet`, same options as the chip row on the home screen, with a count of active filters) and Search pills over the poster; the "for you" score sits at the bottom right of the poster and a TMDB badge is in the tags. A title not made in English gets a small sticker with its language next to its name on every screen (`langOf`, `langTag`, `.lang`: deck, ranked list, Watchlist, Watched, Together, Search, Quick rate, rating sheet, detail). The language is TMDB's original language; it says nothing about dubs or subtitles. The swipe hint shows only until five cards have been acted on.
- Search (`search`, `personCredits`): titles plus actors/actresses/directors; tapping a person lists their work.
- Detail page (`openDetail`), opened from any poster including Watched: TMDB rating tile next to the predicted score (or your own rating), "+ Together" toggle on the picture, and an action bar pinned to the bottom (`#dBar`: Pass on the deck or Remove on a list title, Seen it / Change rating, Maybe, Must watch). Also where to stream, In theaters badge (within 75 days), Watch trailer (`trailer()`, best official YouTube trailer, plays in place of the backdrop, plus Open in YouTube). The page has its own look (added Dec 2026, detail page only): ambient light, a blurred copy of the backdrop behind the whole sheet that stays put while the page scrolls (`.amb`, last element in the sheet, sticky to the bottom edge), and glass panels over it (rating tiles, the ✕ and Together buttons, and the action bar, which floats in `.dwrap` with a fade under it). Tints are set per theme on `.sheet .in.det` (`--gl`, `--glb`, `--glh`, `--bar`, `--smoke`, `--ambo`).
- Settings → Your data: Export my data (JSON backup) and Import a file, which detects a backup JSON, a Netflix viewing-history CSV (`importNetflix`, titles go to Quick rate) or a Letterboxd ZIP/CSVs (`importLetterboxd`: stars ×2 become ratings, unrated logs become `seen`, watchlist becomes Maybe; existing app ratings are kept).

## Testing

To test the model on real data, replay a backup: fetch each title's TMDB detail, build records with `Engine.record`, fit as `fitPerson` does and compare `loo` with the real ratings and swipes. Never commit the backup or the fetched data.

There is no build step. Serve the folder locally (`python3 -m http.server 8000`) and test in a browser at a phone-sized viewport (390×844), ideally with Playwright and service workers blocked. Live TMDB data needs a token: ask Alex for it and pass it through an environment variable; never write it into a file in this repo. After any change, check: cards load and swipe, rating taps register once, Watchlist/Watched sorting and filters, Together, search (title and actor), the detail page, Export/Import, both themes, and no console errors.

## Future ideas the owner has mentioned

- More than two people on the Together list.
