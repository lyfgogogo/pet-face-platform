/**
 * ui.js - Shared UI utilities for 寻宠平台
 * Vanilla JS, no frameworks. All functions globally available.
 */

(function () {
  "use strict";

  const OWNER_KEY = "pet_face_owner_id";

  /* ── Toast notification ─────────────────────────────────────────── */

  /**
   * Show a toast notification (top-right, auto-dismiss 4s, stacks).
   * @param {string} message
   * @param {'success'|'error'|'warning'|'info'} [type='info']
   */
  function showToast(message, type = "info") {
    let container = document.getElementById("toast-container");
    if (!container) {
      container = document.createElement("div");
      container.id = "toast-container";
      Object.assign(container.style, {
        position: "fixed", top: "20px", right: "20px", zIndex: "10000",
        display: "flex", flexDirection: "column", gap: "10px",
      });
      document.body.appendChild(container);
    }
    const colors = { success: "#4caf50", error: "#f44336", warning: "#ff9800", info: "#2196f3" };
    const icons  = { success: "✓", error: "✕", warning: "⚠", info: "ℹ" };
    const toast = document.createElement("div");
    Object.assign(toast.style, {
      padding: "12px 20px", borderRadius: "8px", color: "#fff",
      background: colors[type] || colors.info, fontSize: "14px",
      boxShadow: "0 4px 12px rgba(0,0,0,.15)", minWidth: "220px",
      transform: "translateX(120%)", transition: "transform .3s ease",
      display: "flex", alignItems: "center", gap: "8px", cursor: "pointer",
    });
    toast.innerHTML = `<span style="font-weight:700">${icons[type] || icons.info}</span> ${message}`;
    toast.onclick = () => dismiss();
    container.appendChild(toast);
    requestAnimationFrame(() => (toast.style.transform = "translateX(0)"));
    const timer = setTimeout(dismiss, 4000);
    function dismiss() {
      clearTimeout(timer);
      toast.style.transform = "translateX(120%)";
      setTimeout(() => toast.remove(), 300);
    }
  }

  /* ── Loading overlay ────────────────────────────────────────────── */

  /**
   * Show or hide a full-screen loading overlay with spinner.
   * @param {boolean} [hide=false] - Pass true to hide.
   */
  function showLoading(hide = false) {
    let overlay = document.getElementById("loading-overlay");
    if (hide) { if (overlay) overlay.style.display = "none"; return; }
    if (!overlay) {
      overlay = document.createElement("div");
      overlay.id = "loading-overlay";
      Object.assign(overlay.style, {
        position: "fixed", inset: "0", background: "rgba(255,255,255,.75)",
        display: "flex", alignItems: "center", justifyContent: "center",
        flexDirection: "column", zIndex: "9999",
      });
      overlay.innerHTML =
        '<div class="spinner" style="width:40px;height:40px;border:4px solid #eee;' +
        'border-top-color:#f59e0b;border-radius:50%;animation:spin .8s linear infinite"></div>' +
        '<p style="margin-top:12px;color:#555;font-size:14px">加载中…</p>';
      document.body.appendChild(overlay);
      if (!document.getElementById("ui-keyframes")) {
        const s = document.createElement("style");
        s.id = "ui-keyframes";
        s.textContent = "@keyframes spin{to{transform:rotate(360deg)}}";
        document.head.appendChild(s);
      }
    }
    overlay.style.display = "flex";
  }

  /* ── Date formatting ────────────────────────────────────────────── */

  /**
   * Format an ISO date string to Chinese-friendly format (YYYY年MM月DD日 HH:mm).
   * @param {string} dateStr
   * @returns {string}
   */
  function formatDate(dateStr) {
    if (!dateStr) return "—";
    const d = new Date(dateStr);
    if (isNaN(d)) return dateStr;
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}年${pad(d.getMonth() + 1)}月${pad(d.getDate())}日 ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  /* ── Badges ─────────────────────────────────────────────────────── */

  const STATUS_MAP = {
    lost:      { label: "丢失", bg: "#fde8e8", fg: "#dc2626" },
    normal:    { label: "正常", bg: "#dcfce7", fg: "#16a34a" },
    searching: { label: "寻找中", bg: "#dbeafe", fg: "#2563eb" },
    matched:   { label: "已匹配", bg: "#ede9fe", fg: "#7c3aed" },
    pending:   { label: "处理中", bg: "#fef9c3", fg: "#ca8a04" },
    done:      { label: "已完成", bg: "#dcfce7", fg: "#16a34a" },
    failed:    { label: "失败", bg: "#fde8e8", fg: "#dc2626" },
  };

  /**
   * Return HTML for a status badge.
   * @param {string} status
   * @returns {string}
   */
  function statusBadge(status) {
    const s = STATUS_MAP[status];
    if (!s) return `<span class="badge">${status}</span>`;
    return `<span class="badge" style="background:${s.bg};color:${s.fg};padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600">${s.label}</span>`;
  }

  /**
   * Return HTML for a confidence badge.
   * @param {'high'|'medium'|'low'} confidence
   * @returns {string}
   */
  function confidenceBadge(confidence) {
    const map = {
      high:   { label: "高置信", bg: "#dcfce7", fg: "#16a34a" },
      medium: { label: "中置信", bg: "#fef9c3", fg: "#ca8a04" },
      low:    { label: "低置信", bg: "#fde8e8", fg: "#dc2626" },
    };
    const c = map[confidence] || map.low;
    return `<span class="badge" style="background:${c.bg};color:${c.fg};padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600">${c.label}</span>`;
  }

  /**
   * Return HTML for a visual similarity score bar.
   * @param {number} value - 0 to 1
   * @returns {string}
   */
  function similarityBar(value) {
    const pct = Math.round((value || 0) * 100);
    const color = value >= 0.7 ? "#16a34a" : value >= 0.5 ? "#ca8a04" : "#dc2626";
    return (
      `<div style="display:flex;align-items:center;gap:8px">` +
      `<div style="flex:1;height:8px;background:#e5e7eb;border-radius:4px;overflow:hidden">` +
      `<div style="width:${pct}%;height:100%;background:${color};border-radius:4px;transition:width .4s"></div></div>` +
      `<span style="font-size:12px;font-weight:600;color:${color}">${pct}%</span></div>`
    );
  }

  /* ── Pet card ───────────────────────────────────────────────────── */

  /**
   * Return HTML for a pet card component.
   * @param {{id:string,name:string,species?:string,breed?:string,status?:string,photos?:string[]}} pet
   * @returns {string}
   */
  function petCard(pet) {
    const photo = (pet.photos && pet.photos.length) ? pet.photos[0] : "/static/img/default_pet.png";
    return (
      `<a href="pet_detail.html?id=${pet.id}" style="text-decoration:none;color:inherit">` +
      `<div class="pet-card" style="border:1px solid #e5e7eb;border-radius:12px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.06);transition:transform .2s;cursor:pointer" ` +
      `onmouseover="this.style.transform='translateY(-4px)'" onmouseout="this.style.transform='none'">` +
      `<img src="${photo}" alt="${pet.name}" style="width:100%;height:160px;object-fit:cover">` +
      `<div style="padding:12px">` +
      `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">` +
      `<strong style="font-size:15px">${pet.name || "未命名"}</strong>${statusBadge(pet.status)}</div>` +
      `<div style="font-size:13px;color:#666">${[pet.species, pet.breed].filter(Boolean).join(" · ") || "—"}</div>` +
      `</div></div></a>`
    );
  }

  /* ── Owner ID helpers ───────────────────────────────────────────── */

  /**
   * Generate a UUID v4.
   * @returns {string}
   */
  function generateId() {
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
      const r = (Math.random() * 16) | 0;
      return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
    });
  }

  /**
   * Get the stored owner_id, creating one if absent.
   * @returns {string}
   */
  function getOwnerId() {
    let id = localStorage.getItem(OWNER_KEY);
    if (!id) { id = generateId(); localStorage.setItem(OWNER_KEY, id); }
    return id;
  }

  /**
   * Explicitly set the owner_id.
   * @param {string} id
   */
  function setOwnerId(id) {
    localStorage.setItem(OWNER_KEY, id);
  }

  /* ── Expose globally ────────────────────────────────────────────── */

  window.showToast      = showToast;
  window.showLoading    = showLoading;
  window.formatDate     = formatDate;
  window.statusBadge    = statusBadge;
  window.confidenceBadge = confidenceBadge;
  window.similarityBar  = similarityBar;
  window.petCard        = petCard;
  window.generateId     = generateId;
  window.getOwnerId     = getOwnerId;
  window.setOwnerId     = setOwnerId;
})();
