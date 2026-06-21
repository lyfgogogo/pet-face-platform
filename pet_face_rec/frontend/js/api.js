/**
 * Pet Finding Platform - API Client Module
 * All endpoints use relative paths (same-origin via nginx proxy).
 * Uses fetch API. FormData endpoints skip Content-Type header (browser sets it).
 */

const BASE_URL = '';

// ─── Helpers ────────────────────────────────────────────────────────────────

/**
 * Build full URL from relative path.
 * @param {string} path - Relative API path
 * @returns {string}
 */
function url(path) {
  return `${BASE_URL}${path}`;
}

/**
 * Parse an error Response, extracting the detail field or falling back to status text.
 * @param {Response} resp
 * @returns {Promise<string>}
 */
async function parseError(resp) {
  try {
    const body = await resp.json();
    return body.detail || JSON.stringify(body);
  } catch {
    return resp.statusText || `HTTP ${resp.status}`;
  }
}

/**
 * Generic JSON POST helper.
 * @param {string} path
 * @param {object} data
 * @returns {Promise<object>}
 */
async function postJSON(path, data) {
  const resp = await fetch(url(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

/**
 * Generic GET helper.
 * @param {string} path
 * @returns {Promise<object>}
 */
async function getJSON(path) {
  const resp = await fetch(url(path));
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

// ─── Owner ID Management ────────────────────────────────────────────────────

const OWNER_ID_KEY = 'pet_finder_owner_id';

/**
 * Get the current owner_id from localStorage, generating a UUID if none exists.
 * @returns {string}
 */
export function getOwnerId() {
  let id = localStorage.getItem(OWNER_ID_KEY);
  if (!id) {
    id = crypto.randomUUID ? crypto.randomUUID() :
      'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => {
        const r = Math.random() * 16 | 0;
        return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
      });
    localStorage.setItem(OWNER_ID_KEY, id);
  }
  return id;
}

/**
 * Explicitly set the owner_id in localStorage.
 * @param {string} id
 */
export function setOwnerId(id) {
  localStorage.setItem(OWNER_ID_KEY, id);
}

// ─── Pet Registration ───────────────────────────────────────────────────────

/**
 * Register a new pet with photos.
 * @param {FormData} formData - Must contain: owner_id, name, species, breed, color, photos (1-5 files)
 * @returns {Promise<{status:string, pet_id:string, photos:string[], valid_photos:number, gallery_ready:boolean, errors:string[]}>}
 */
export async function registerPet(formData) {
  const resp = await fetch(url('/api/pets/register'), {
    method: 'POST',
    body: formData,  // browser sets multipart boundary automatically
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

// ─── Lost Pet Reports ───────────────────────────────────────────────────────

/**
 * Report a pet as lost.
 * @param {{pet_id:string, lost_time:string, lost_location:string, description:string}} data
 * @returns {Promise<{status:string, lost_id:string}>}
 */
export async function reportLost(data) {
  return postJSON('/api/lost/report', data);
}

// ─── Clue Submission & Status ────────────────────────────────────────────────

/**
 * Submit a found-pet clue with a photo.
 * @param {FormData} formData - Must contain: found_location, found_time, photo; optional: uploader_id
 * @returns {Promise<{status:string, clue_id:string, message:string}>}
 */
export async function submitClue(formData) {
  const resp = await fetch(url('/api/clues/submit'), {
    method: 'POST',
    body: formData,
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

/**
 * Get processing status for a clue.
 * @param {string} clueId
 * @returns {Promise<{clue_id:string, process_status:string, retry_count:number, last_error:string|null}>}
 */
export async function getClueStatus(clueId) {
  return getJSON(`/api/clues/${clueId}/status`);
}

/**
 * Poll clue status until process_status is 'done' or 'failed'.
 * @param {string} clueId
 * @param {number} [interval=2000] - Polling interval in ms
 * @param {number} [maxAttempts=30] - Max polls before giving up
 * @returns {Promise<object>} Final status object
 */
export async function pollClueStatus(clueId, interval = 2000, maxAttempts = 30) {
  for (let i = 0; i < maxAttempts; i++) {
    const status = await getClueStatus(clueId);
    if (status.process_status === 'done' || status.process_status === 'failed') {
      return status;
    }
    await new Promise(r => setTimeout(r, interval));
  }
  throw new Error(`Clue ${clueId} processing timed out after ${maxAttempts} attempts`);
}

// ─── Matches & Feedback ─────────────────────────────────────────────────────

/**
 * Get match results for a clue.
 * @param {string} clueId
 * @returns {Promise<{clue_id:string, image_url:string, process_status:string, matches:Array}>}
 */
export async function getMatches(clueId) {
  return getJSON(`/api/matches/${clueId}`);
}

/**
 * Submit owner feedback on a match.
 * @param {string} matchId
 * @param {{owner_feedback:string, review_status:string}} data
 * @returns {Promise<{status:string, match_id:string, owner_feedback:string, review_status:string}>}
 */
export async function submitFeedback(matchId, data) {
  return postJSON(`/api/matches/${matchId}/feedback`, data);
}

// ─── Health Check ────────────────────────────────────────────────────────────

/**
 * Check backend health.
 * @returns {Promise<object>}
 */
export async function healthCheck() {
  return getJSON('/health');
}
