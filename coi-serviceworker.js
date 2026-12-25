// Adds COOP/COEP headers on GitHub Pages so WASM threads can use SharedArrayBuffer.
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (event) => {
    const request = event.request;
    if (request.method !== 'GET') return;
    if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return;
    if (new URL(request.url).origin !== self.location.origin) return;
    event.respondWith(
      fetch(request).then((response) => {
        if (response.status === 0) return response;
        const headers = new Headers(response.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      }).catch(() => fetch(request))
    );
  });
} else {
  (async () => {
    if (window.crossOriginIsolated) {
      try { sessionStorage.removeItem('coi-reload'); } catch {}
      return;
    }
    if (!('serviceWorker' in navigator)) return;
    let alreadyTried = false;
    try { alreadyTried = sessionStorage.getItem('coi-reload') === '1'; } catch {}
    if (alreadyTried) return;
    const reloadOnce = () => {
      try {
        if (sessionStorage.getItem('coi-reload') === '1') return;
        sessionStorage.setItem('coi-reload', '1');
      } catch {}
      window.location.reload();
    };
    try {
      await navigator.serviceWorker.register('./coi-serviceworker.js', { scope: './' });
      if (navigator.serviceWorker.controller) {
        reloadOnce();
      } else {
        navigator.serviceWorker.addEventListener('controllerchange', reloadOnce, { once: true });
      }
    } catch {}
  })();
}
