const CACHE_NAME = 'btc-puzzle-v133';
const ASSETS = [
  './',
  './index.html',
  './safe_sweep.html',
  './kangaroo_engine.js',
  './webgpu_engine.js',
  './alt_engines.js',
  './feistel_bayesian_engine.js',
  './all_160_puzzles.json',
  './solved_puzzles_data.json',
  './manifest.json',
  './icon-192.png',
  './icon-512.png',
  './favicon.ico'
];

self.addEventListener('install', (e) => {
  self.skipWaiting();
  e.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.all(
        ASSETS.map((url) =>
          cache.add(url).catch((err) => console.warn('[SW] Önbelleğe alınamadı:', url, err))
        )
      )
    )
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Ağ öncelikli: çevrimiçiyken hep en güncel dosya gelir ve önbelleğe yazılır;
// çevrimdışıyken önbellekten servis edilir.
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  // Sadece kendi origin'imiz: blockchain/mempool API çağrıları ve CDN'lere dokunma
  if (url.origin !== self.location.origin) return;

  e.respondWith(
    fetch(req, { cache: 'no-store' })
      .then((res) => {
        if (res && res.status === 200 && res.type === 'basic') {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
        }
        return res;
      })
      .catch(() =>
        caches.match(req, { ignoreSearch: true }).then(
          (hit) => hit || (req.mode === 'navigate' ? caches.match('./index.html') : Response.error())
        )
      )
  );
});
