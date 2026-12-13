// App shell cache: the app opens instantly and works offline for lists you've already loaded.
const C = 'watch-v3', SHELL = ['./', 'index.html', 'engine.js', 'model.json', 'onboarding.json', 'manifest.json', 'icon-192.png', 'icon-rose-192.png', 'manifest-rose.json'];
self.addEventListener('install', e => e.waitUntil(caches.open(C).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (u.origin !== location.origin || e.request.method !== 'GET') return;   // TMDB and posters always go live to the network
  // newest version first (checked against the server every time); the cached copy only when offline
  e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(r => { if (r.ok) { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); } return r; }).catch(() => caches.match(e.request)));
});
