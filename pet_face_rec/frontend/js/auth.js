/**
 * Shared auth module for all frontend pages.
 * Include via: <script type="module">import { authMixin } from './js/auth.js'; ...</script>
 * Or via: <script src="./js/auth.js"></script> (sets window.petfaceAuth)
 */

(function() {
  const TOKEN_KEY = 'petface_token';
  const USER_KEY = 'petface_user';

  window.petfaceAuth = {
    getToken() {
      return localStorage.getItem(TOKEN_KEY);
    },

    getUser() {
      try {
        return JSON.parse(localStorage.getItem(USER_KEY));
      } catch {
        return null;
      }
    },

    isLoggedIn() {
      return !!this.getToken();
    },

    isAdmin() {
      const u = this.getUser();
      return u && u.role === 'admin';
    },

    logout() {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
      window.location.href = '/login.html';
    },

    /**
     * Make an authenticated API call.
     * Automatically includes Authorization header.
     */
    async fetch(url, options = {}) {
      const token = this.getToken();
      if (!options.headers) options.headers = {};
      if (token) {
        options.headers['Authorization'] = 'Bearer ' + token;
      }
      const resp = await fetch(url, options);
      if (resp.status === 401) {
        this.logout();
        throw new Error('Session expired');
      }
      return resp;
    },

    /**
     * Inject auth navbar into the page.
     * Call this from any page's Alpine.js init or directly.
     */
    renderNav() {
      const user = this.getUser();
      const navEl = document.getElementById('auth-nav');
      if (!navEl) return;

      if (user) {
        navEl.innerHTML = `
          <div class="flex items-center gap-3">
            <div class="flex items-center gap-2">
              <div class="w-8 h-8 rounded-full bg-brand-500/20 flex items-center justify-center text-brand-400 text-sm font-bold">
                ${(user.nickname || user.username || '?')[0].toUpperCase()}
              </div>
              <span class="text-sm text-dark-100 hidden sm:inline">${user.nickname || user.username}</span>
              ${user.role === 'admin' ? '<a href="/admin.html" class="text-xs bg-brand-500/15 text-brand-400 px-2 py-0.5 rounded-full hover:bg-brand-500/25 transition">管理后台</a>' : ''}
            </div>
            <button onclick="petfaceAuth.logout()" class="text-xs text-dark-300 hover:text-red-400 transition" title="退出登录">
              <i class="fas fa-sign-out-alt"></i>
            </button>
          </div>
        `;
      } else {
        navEl.innerHTML = `
          <a href="/login.html" class="flex items-center gap-2 text-sm text-dark-200 hover:text-brand-400 transition">
            <i class="fas fa-sign-in-alt"></i>
            <span>登录</span>
          </a>
        `;
      }
    },
  };

  // Auto-render nav on DOM ready
  document.addEventListener('DOMContentLoaded', () => {
    window.petfaceAuth.renderNav();
  });
})();
