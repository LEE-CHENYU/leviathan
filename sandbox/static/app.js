// Evolutionary Leviathan — Playable Sandbox Controller
// Transport-resilient WS (/ws/live) + HTTP binary fallback (/api/frame.bin)

import {
  decodeBinaryFrame,
  IslandRenderer,
  getCanvasLegendSpec,
  harmonizeTeamRgb,
} from './renderer.js';
import { MullerChart, PersonalityScatter, drawMiniWorld, drawSparkline } from './charts.js';

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function rgbCss(rgb, alpha = 1) {
  const r = rgb?.[0] ?? 100;
  const g = rgb?.[1] ?? 180;
  const b = rgb?.[2] ?? 240;
  return alpha >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
}

function contrastText(rgb) {
  const r = rgb?.[0] ?? 100;
  const g = rgb?.[1] ?? 180;
  const b = rgb?.[2] ?? 240;
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return lum > 152 ? '#09111f' : '#f8fafc';
}

const ACTION_LABELS = {
  attack: 'Raid',
  offer: 'Gift Food',
  clear: 'Open Border',
  offer_land: 'Share Land',
  reproduce: 'Reproduce',
};

const ACTION_TAB_LABELS = {
  attack: 'Raid',
  offer: 'Gift',
  clear: 'Border',
  offer_land: 'Land',
  reproduce: 'Birth',
};

const INPUT_LABELS_FALLBACK = {
  same_color: 'Same team color',
  bias: 'Base urge',
  self_vitality: 'Own health',
  obj_vitality: 'Neighbor health',
  self_cargo: 'Own food stores',
  obj_cargo: 'Neighbor food stores',
  self_land: 'Own territory size',
  obj_land: 'Neighbor territory size',
  self_strength: 'Own strength',
  obj_strength: 'Neighbor strength',
  self_age: 'Own age',
  obj_age: 'Neighbor age',
  self_neighbor: 'Own open-border count',
  obj_neighbor: 'Neighbor open-border count',
};

const BRUSH_META = {
  inspect: {
    mode: 'inspect',
    shortName: 'Inspect',
    dotColor: '#38bdf8',
    badgeText: 'Inspect Mode — hover for tile info · click any creature',
  },
  wall: {
    mode: 'paint',
    shortName: 'Mountain Wall',
    dotColor: '#64748b',
    badgeText: 'Paint: Mountain Wall — drag to raise impassable ridges',
  },
  pass: {
    mode: 'paint',
    shortName: 'Carve Pass',
    dotColor: '#cbd5e1',
    badgeText: 'Paint: Carve Pass — drag to open mountains',
  },
  oasis: {
    mode: 'paint',
    shortName: 'Fertile Oasis',
    dotColor: '#10b981',
    badgeText: 'Paint: Fertile Oasis — drag to enrich soil',
  },
  desert: {
    mode: 'paint',
    shortName: 'Desert',
    dotColor: '#f59e0b',
    badgeText: 'Paint: Desert — drag to dry out soil',
  },
  famine: {
    mode: 'paint',
    shortName: 'Famine',
    dotColor: '#fb7185',
    badgeText: 'Paint: Famine — drag to drain food & health',
  },
  clear_bridge: {
    mode: 'paint',
    shortName: 'Open Bridge',
    dotColor: '#22d3ee',
    badgeText: 'Paint: Open Bridge — drag to build neighbor trust',
  },
  iron_curtain: {
    mode: 'paint',
    shortName: 'Iron Curtain',
    dotColor: '#e11d48',
    badgeText: 'Paint: Iron Curtain — drag to close borders & spark grudges',
  },
  drop_archetype: {
    mode: 'drop',
    shortName: 'Drop Mutant',
    dotColor: '#a78bfa',
    badgeText: 'Drop Mutant — click any tile to spawn',
  },
  drop_specimen: {
    mode: 'drop',
    shortName: 'Drop Specimen',
    dotColor: '#a78bfa',
    badgeText: 'Drop Frozen Specimen — click any tile to clone',
  },
};

const EVENT_PLAIN_LABELS = {
  attack: 'Raid clash',
  offer: 'Food gift',
  offer_land: 'Land shared',
  colonize: 'Land claimed',
  color_change: 'Team switch',
  schism: 'Team schism (betrayal!)',
  birth: 'New creature born',
  kill: 'Defeated in raid',
  death: 'Creature died',
};

const TRACE_FILTER_SPECS = [
  { id: 'all', label: 'All', types: null },
  { id: 'death', label: 'Deaths', types: ['death', 'kill'] },
  { id: 'attack', label: 'Raids', types: ['attack'] },
  { id: 'offer', label: 'Gifts', types: ['offer'] },
  { id: 'team', label: 'Teams', types: ['schism', 'color_change'] },
  { id: 'land', label: 'Land', types: ['offer_land', 'colonize'] },
  { id: 'birth', label: 'Births', types: ['birth'] },
];

const EVENT_BADGE_LABELS = {
  death: 'Death',
  kill: 'Slain',
  attack: 'Raid',
  offer: 'Gift',
  offer_land: 'Land Gift',
  colonize: 'Expand',
  birth: 'Birth',
  schism: 'Betrayal',
  color_change: 'Team Flip',
};

const LENS_ALIASES = {
  empires: 'empires',
  borders: 'empires',
  silk_roads: 'silk_roads',
  silk: 'silk_roads',
  drama: 'drama',
  live_drama: 'drama',
  genes: 'genes',
  personalities: 'genes',
  heat: 'heat',
  churn: 'heat',
};

const TOUR_SHORT_TITLES = {
  neighbors_raids: '1. Neighbors',
  team_colors: '2. Team Colors',
  insider_betrayal: '3. Betrayal',
  open_borders: '4. Silk Roads',
  mountain_divide: '5. Mountains',
};

const DEFAULT_TOUR_CHAPTERS = [
  {
    id: 'neighbors_raids',
    number: 1,
    title: '1. Neighbors & Raids',
    summary:
      'With team colors turned off, creatures rely only on health, food, and past grudges to decide when to raid. Click any creature to open its Glass Brain and watch how raid costs and fight-back risk shape behavior.',
    recommended_lens: 'empires',
    preset: 'modern',
  },
  {
    id: 'team_colors',
    number: 2,
    title: '2. Team Colors & Persuasion',
    summary:
      'Gifts transfer bonus food, share team banners, and gently nudge a neighbor’s outlook. Watch colorful alliances form and compete in the Empire History ribbon.',
    recommended_lens: 'empires',
    preset: 'tribal_wars',
  },
  {
    id: 'insider_betrayal',
    number: 3,
    title: '3. Insider Betrayal',
    summary:
      'Switch to Secret Personalities to spot red-tinted raiders hiding inside peaceful teams. When a founder attacks its own banner, a prism-shatter schism splits the empire.',
    recommended_lens: 'genes',
    preset: 'tribal_wars',
  },
  {
    id: 'open_borders',
    number: 4,
    title: '4. Open-Border Highways',
    summary:
      'With higher trade bonuses and lower hesitation, neighbors grant open passage across each other’s land. Watch glowing cyan-and-gold Silk Roads link distant hubs.',
    recommended_lens: 'silk_roads',
    preset: 'silk_road',
  },
  {
    id: 'mountain_divide',
    number: 5,
    title: '5. Mountain Divide',
    summary:
      'A central mountain wall splits the island into two isolated worlds evolving apart. Grab the Carve Pass brush to breach the ridge and watch rival cultures collide!',
    recommended_lens: 'empires',
    preset: 'mountain_divide',
  },
];

const MV_AXES = {
  attack_cost: {
    label: 'Raid Energy Cost',
    values: [0.0, 1.5, 3.0, 5.0],
    fmt: (v) => Number(v).toFixed(1),
  },
  parameter_influence: {
    label: 'Gift Persuasion',
    values: [0.0, 0.03, 0.08, 0.18],
    fmt: (v) => Number(v).toFixed(2),
  },
  mutation_sigma: {
    label: 'Birth Noise',
    values: [0.02, 0.06, 0.12, 0.22],
    fmt: (v) => Number(v).toFixed(2),
  },
  trade_synergy: {
    label: 'Trade Bonus',
    values: [1.0, 1.1, 1.25, 1.45],
    fmt: (v) => `${Number(v).toFixed(2)}×`,
  },
  color_adopt_prob: {
    label: 'Team Color Pull',
    values: [0.0, 0.35, 0.7, 1.0],
    fmt: (v) => `${Math.round(Number(v) * 100)}%`,
  },
  loot_efficiency: {
    label: 'Raid Loot Share',
    values: [0.0, 0.35, 0.7, 1.0],
    fmt: (v) => `${Math.round(Number(v) * 100)}%`,
  },
  retaliation_rate: {
    label: 'Fight-Back Risk',
    values: [0.0, 0.15, 0.35, 0.55],
    fmt: (v) => `${Math.round(Number(v) * 100)}%`,
  },
  seasonal_amplitude: {
    label: 'Seasons',
    values: [0.0, 0.12, 0.25, 0.4],
    fmt: (v) => `${Math.round(Number(v) * 100)}%`,
  },
  decision_threshold: {
    label: 'Action Hesitation',
    values: [0.45, 0.75, 1.05, 1.4],
    fmt: (v) => Number(v).toFixed(2),
  },
};

const LAW_FORMATTERS = {
  loot_efficiency: (v) => `${Math.round(v * 100)}%`,
  attack_cost: (v) => Number(v).toFixed(2),
  retaliation_rate: (v) => `${Math.round(v * 100)}%`,
  trade_synergy: (v) => `${Number(v).toFixed(2)}×`,
  parameter_influence: (v) => Number(v).toFixed(2),
  color_adopt_prob: (v) => `${Math.round(v * 100)}%`,
  color_cooldown: (v) => (Math.round(v) <= 0 ? 'Off' : `${Math.round(v)}r`),
  mutation_sigma: (v) => Number(v).toFixed(2),
  seasonal_amplitude: (v) => `${Math.round(v * 100)}%`,
  decision_threshold: (v) => Number(v).toFixed(2),
};

class SandboxApp {
  constructor() {
    // Core view state
    this.mode = 'petri'; // petri | multiverse | tour
    this.paused = true;
    this.fps = 10;
    this.lens = 'empires';
    this.overlaySilk = Boolean($('chkOverlaySilk')?.checked);
    this.overlaySparks = $('chkOverlaySparks') ? Boolean($('chkOverlaySparks').checked) : true;
    this.wrapMargin = Boolean($('chkWrapMargin')?.checked);
    this.activeBrush = 'inspect';
    this.brushRadius = 1.5;
    this.armedSpecimenId = null;

    // Frame & replay state
    this.latestFrame = null;
    this.isReplayMode = false;
    this.replayRound = null;
    this.replayBounds = null;
    this.replayFrameCache = new Map(); // round -> decoded frame (instant scrub cache)
    this._connBadgeState = 'connecting';
    this.lastChronicleSig = '';
    this.lastLegendSig = '';
    this.lastEmpiresSig = '';
    this.openBorderAllies = new Map(); // agentId -> Set<allyId>
    this.recentTileEvents = new Map(); // "r,c" -> [event]

    // Inspector & Freezer state
    this.selectedMemberId = null;
    this.inspectorData = null;
    this.selectedDecisionTab = 'attack';
    this.lastInspectRefreshRound = -1;
    this.freezer = [];

    // Right-sidebar & Forensic Round Trace state
    this.rightTab = 'inspector'; // inspector | trace
    this.traceScope = 'round'; // round | all
    this.traceFilter = 'all';
    this.traceMemberId = null;
    this.traceData = null;
    this.traceEventsRendered = [];
    this.traceBounds = null;
    this.traceFetchSeq = 0;
    this.lastTraceRefreshRound = -1;
    this.memberRoster = [];
    this.lastRosterRefreshRound = -1;

    // Guided Tour state
    this.tourChapters = DEFAULT_TOUR_CHAPTERS.slice();
    this.activeChapterIndex = 0;

    // Multiverse state
    this.mvState = null;
    this.mvRunning = false;
    this.mvTimer = null;
    this.mvBusy = false;

    // Transport state
    this.ws = null;
    this.wsAvailable = true;
    this.wsConnected = false;
    this.wsReconnectTimer = null;
    this.pollTimer = null;
    this.pollInFlight = false;
    this.lastControlSeq = -1;
    this.controlInFlight = 0;

    // Pointer painting & hover state
    this.isPainting = false;
    this.lastPaintKey = null;
    this.lastHoverPointer = null; // { clientX, clientY }

    // Debounce timers
    this.lawTimer = null;
    this.pendingLawUpdates = {};
    this.spliceTimer = null;
    this.speedTimer = null;

    // Visual components
    this.renderer = new IslandRenderer($('islandCanvas'));
    this.renderer.setOverlays({
      overlaySilk: this.overlaySilk,
      overlaySparks: this.overlaySparks,
      wrapMargin: this.wrapMargin,
    });
    this.muller = new MullerChart($('mullerCanvas'), $('mullerTooltip'), {
      onHoverClade: (cid) => {
        this.renderer.setSpotlightCoalition(cid);
        this.scatter.setSpotlightCoalition(cid);
      },
    });
    this.scatter = new PersonalityScatter($('scatterCanvas'), $('scatterTooltip'), {
      onHoverAgent: (aid) => this.renderer.setHoveredAgent(aid),
      onSelectAgent: (aid) => this.inspectMember(aid),
    });

    this._bindUI();
    this._bootstrap();
  }

  /* ============================ Transport ============================ */

  async _bootstrap() {
    this.setBrush('inspect');
    this._renderTourPills();
    this._updateMapLegend(true);

    try {
      const [healthRes, stateRes] = await Promise.all([
        fetch('/api/health').then((r) => (r.ok ? r.json() : {})).catch(() => ({})),
        fetch('/api/state').then((r) => (r.ok ? r.json() : {})).catch(() => ({})),
      ]);

      if (typeof healthRes.websockets_available === 'boolean') {
        this.wsAvailable = healthRes.websockets_available;
      } else if (typeof stateRes.websockets_available === 'boolean') {
        this.wsAvailable = stateRes.websockets_available;
      }

      this._hydrateFromState(stateRes);
    } catch {
      // Proceed cleanly to frame fetch & fallback
    }

    // Immediate binary frame fetch so canvas renders immediately
    await this.fetchBinaryFrame();

    if (this.wsAvailable && typeof WebSocket !== 'undefined') {
      this._connectWebSocket();
    } else {
      this._setConnBadge('poll');
      this._startHttpPolling();
    }
  }

  _hydrateFromState(state) {
    if (!state || typeof state !== 'object') return;
    if (Array.isArray(state.tour_chapters) && state.tour_chapters.length > 0) {
      this.tourChapters = state.tour_chapters.map((ch, idx) => ({
        id: ch.id ?? idx + 1,
        number: ch.number ?? idx + 1,
        title: ch.title || `Chapter ${idx + 1}`,
        summary: ch.summary || '',
        recommended_lens: LENS_ALIASES[ch.recommended_lens] || 'empires',
        preset: ch.preset || 'modern',
      }));
      this._renderTourPills();
    }
    if (Array.isArray(state.presets) && state.presets.length > 0) {
      const sel = $('presetSelect');
      if (sel) {
        const current = state.preset || sel.value;
        sel.innerHTML = state.presets
          .map(
            (p) =>
              `<option value="${esc(p.id)}" data-terrain="${esc(p.terrain_preset || 'flat')}">${esc(
                p.name || p.id
              )}</option>`
          )
          .join('');
        if (state.presets.some((p) => p.id === current)) sel.value = current;
        const terrain = sel.selectedOptions[0]?.dataset.terrain;
        if (terrain) $('terrainSelect').value = terrain;
      }
    }
    if (Array.isArray(state.freezer)) {
      this.freezer = state.freezer;
      this._renderFreezer();
    }
    if (state.metadata?.laws) {
      this._syncLawsUI(state.metadata.laws);
    }
    if (typeof state.metadata?.control_seq === 'number' && state.metadata.control_seq > this.lastControlSeq) {
      this.lastControlSeq = state.metadata.control_seq;
    }
    if (typeof state.metadata?.paused === 'boolean' && this.controlInFlight === 0) {
      this._setPausedUI(state.metadata.paused);
    }
    if (typeof state.metadata?.fps === 'number' && this.controlInFlight === 0) {
      this._setSpeedUI(state.metadata.fps);
    }
  }

  _connectWebSocket() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws/live`;

    try {
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;

      const connectGuard = setTimeout(() => {
        if (!this.wsConnected) {
          this._setConnBadge('poll');
          this._startHttpPolling();
        }
      }, 2200);

      ws.addEventListener('open', () => {
        clearTimeout(connectGuard);
        this.wsConnected = true;
        this._stopHttpPolling();
        this._setConnBadge(this.isReplayMode ? 'replay' : 'live');
      });

      ws.addEventListener('message', (event) => {
        if (event.data instanceof ArrayBuffer) {
          try {
            const frame = decodeBinaryFrame(event.data);
            const expectingReplay = this.isReplayMode && this.replayRound !== null;
            if (expectingReplay && frame.round === this.replayRound) {
              this._applyFrame(frame, { isReplay: true });
            } else if (!this.isReplayMode) {
              this._applyFrame(frame, { isReplay: false });
            }
          } catch (err) {
            console.warn('Frame decode error:', err);
          }
        } else if (typeof event.data === 'string') {
          try {
            const msg = JSON.parse(event.data);
            if (msg && msg.ok === false && msg.error) {
              this.showToast(String(msg.error), 'error');
            }
          } catch {
            // Ignore non-JSON status text
          }
        }
      });

      ws.addEventListener('close', () => {
        clearTimeout(connectGuard);
        this.wsConnected = false;
        this._setConnBadge(this.isReplayMode ? 'replay' : 'poll');
        this._startHttpPolling();
        if (this.wsAvailable) {
          clearTimeout(this.wsReconnectTimer);
          this.wsReconnectTimer = setTimeout(() => this._connectWebSocket(), 4000);
        }
      });

      ws.addEventListener('error', () => {
        // Close listener handles fallback cleanly
      });
    } catch {
      this._setConnBadge('poll');
      this._startHttpPolling();
    }
  }

  _startHttpPolling() {
    if (this.pollTimer) return;
    const loop = async () => {
      this.pollTimer = null;
      if (this.wsConnected) return;
      if (!this.isReplayMode && this.mode !== 'multiverse' && !this.pollInFlight) {
        await this.fetchBinaryFrame();
      }
      const delay = this.paused ? 450 : Math.max(60, Math.round(1000 / Math.max(1, this.fps)));
      this.pollTimer = setTimeout(loop, delay);
    };
    this.pollTimer = setTimeout(loop, 180);
  }

  _stopHttpPolling() {
    if (this.pollTimer) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
  }

  async fetchBinaryFrame(round = null) {
    if (round === null) {
      if (this.pollInFlight) return;
      this.pollInFlight = true;
    }
    try {
      const url = round !== null ? `/api/frame.bin?round=${encodeURIComponent(round)}` : '/api/frame.bin';
      const res = await fetch(url, { cache: 'no-store' });
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      const frame = decodeBinaryFrame(buf);
      if (round !== null) {
        if (!this.isReplayMode || this.replayRound !== round) return;
        this._applyFrame(frame, { isReplay: true });
      } else {
        if (this.isReplayMode) return;
        this._applyFrame(frame, { isReplay: false });
      }
    } catch {
      // Transient fetch error ignored; next poll retries
    } finally {
      if (round === null) {
        this.pollInFlight = false;
      }
    }
  }

  _sendWs(payload) {
    if (this.wsConnected && this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(payload));
        return true;
      } catch {
        this.wsConnected = false;
        return false;
      }
    }
    return false;
  }

  _togglePlayPause() {
    if (this.mode === 'multiverse') {
      this.toggleMultiverseRun();
      return;
    }
    const nextPaused = !this.paused;
    const payload = nextPaused ? { cmd: 'pause' } : { cmd: 'play', fps: this.fps };
    this.sendControl(payload, { optimisticPaused: nextPaused });
  }

  async sendControl(payload, { resetVisuals = false, optimisticPaused = null } = {}) {
    if (resetVisuals) {
      this._resetVisualState();
    }
    if (
      payload.cmd === 'play' ||
      payload.cmd === 'step' ||
      payload.cmd === 'reset' ||
      payload.cmd === 'preset' ||
      payload.cmd === 'chapter'
    ) {
      this.exitReplayMode(false);
    }

    const prevPaused = this.paused;
    if (typeof optimisticPaused === 'boolean') {
      this._setPausedUI(optimisticPaused);
    }

    // Use acknowledged HTTP /api/control for transport commands so play/pause/step/reset
    // never get stuck behind queued WS frames or a half-open socket.
    this.controlInFlight += 1;
    let failed = false;
    try {
      const res = await fetch('/api/control', {
        method: 'POST',
        cache: 'no-store',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        failed = true;
        this.showToast('Simulation control request failed.', 'error');
      } else {
        const data = await res.json();
        const seq = typeof data.control_seq === 'number' ? data.control_seq : null;
        const isLatest = seq === null || seq >= this.lastControlSeq;
        if (seq !== null && seq > this.lastControlSeq) {
          this.lastControlSeq = seq;
        }
        if (isLatest && this.controlInFlight === 1) {
          if (typeof data.paused === 'boolean') this._setPausedUI(data.paused);
          if (typeof data.fps === 'number' && !document.activeElement?.matches('#speedSlider')) {
            this._setSpeedUI(data.fps);
          }
          if (Array.isArray(data.replay_available_rounds) && data.replay_available_rounds.length > 0) {
            this._updateReplaySlider(data.replay_available_rounds, data.round ?? 0, { isReplay: false });
          }
        }
        if (!this.wsConnected) {
          await this.fetchBinaryFrame();
        }
      }
    } catch {
      failed = true;
      this.showToast('Could not reach simulation server.', 'error');
    } finally {
      this.controlInFlight = Math.max(0, this.controlInFlight - 1);
      if (failed && this.controlInFlight === 0 && typeof optimisticPaused === 'boolean') {
        this._setPausedUI(prevPaused);
      }
    }
  }

  async sendLaws(updates) {
    if (!updates || Object.keys(updates).length === 0) return;
    if (this._sendWs({ cmd: 'laws', updates })) {
      return;
    }
    try {
      const res = await fetch('/api/laws', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ updates }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.laws) this._syncLawsUI(data.laws);
      }
      await this.fetchBinaryFrame();
    } catch {
      this.showToast('Failed to update world laws.', 'error');
    }
  }

  async sendBrush(kind, r, c, radius, archetype = null) {
    const payload = { cmd: 'brush', kind, r, c, radius };
    if (archetype) payload.archetype = archetype;
    if (this._sendWs(payload)) {
      return;
    }
    try {
      await fetch('/api/brush', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind, r, c, radius, archetype }),
      });
      await this.fetchBinaryFrame();
    } catch {
      this.showToast('Brush edit failed.', 'error');
    }
  }

  /* ============================ Frame Handling ============================ */

  _indexFrameRelations(frame) {
    this.openBorderAllies.clear();
    const edges = frame?.meta?.clear_edges || [];
    for (const edge of edges) {
      if (typeof edge?.from_id !== 'number' || typeof edge?.to_id !== 'number') continue;
      if (!this.openBorderAllies.has(edge.from_id)) this.openBorderAllies.set(edge.from_id, new Set());
      if (!this.openBorderAllies.has(edge.to_id)) this.openBorderAllies.set(edge.to_id, new Set());
      this.openBorderAllies.get(edge.from_id).add(edge.to_id);
      this.openBorderAllies.get(edge.to_id).add(edge.from_id);
    }

    this.recentTileEvents.clear();
    const events = frame?.meta?.events || [];
    for (const ev of events) {
      if (!ev) continue;
      if (Array.isArray(ev.from_pos) && ev.from_pos.length >= 2) {
        const k = `${ev.from_pos[0]},${ev.from_pos[1]}`;
        if (!this.recentTileEvents.has(k)) this.recentTileEvents.set(k, []);
        this.recentTileEvents.get(k).push(ev);
      }
      if (Array.isArray(ev.to_pos) && ev.to_pos.length >= 2) {
        const k2 = `${ev.to_pos[0]},${ev.to_pos[1]}`;
        if (
          !Array.isArray(ev.from_pos) ||
          ev.to_pos[0] !== ev.from_pos[0] ||
          ev.to_pos[1] !== ev.from_pos[1]
        ) {
          if (!this.recentTileEvents.has(k2)) this.recentTileEvents.set(k2, []);
          this.recentTileEvents.get(k2).push(ev);
        }
      }
    }
  }

  _applyFrame(frame, { isReplay = false } = {}) {
    const prevRound = this.latestFrame?.round ?? -1;
    this.latestFrame = frame;
    const meta = frame.meta || {};
    const m = meta.metrics || {};

    this._indexFrameRelations(frame);

    // Clear history automatically if simulation restarted back to round 0
    if (!isReplay && prevRound > 0 && frame.round === 0) {
      this.muller.clear();
      this.scatter.clear();
      this.renderer.clearAnimations();
      this.replayFrameCache.clear();
    }

    // Cache decoded frame for instant, flicker-free replay scrubbing
    this._cacheReplayFrame(frame);

    // Render canvas
    this.renderer.setFrame(frame, { isReplay });

    const colorVisible = meta.laws?.color_visible !== false;
    this.muller.setColorVisible?.(colorVisible);
    const lineageColors = meta.laws?.color_schisms === false && meta.laws?.color_adopt_prob === 0;

    // Sync playback indicators (ignore stale in-flight WS frames older than latest control ack)
    if (!isReplay) {
      const frameControlSeq = typeof meta.control_seq === 'number' ? meta.control_seq : null;
      const isFreshControl = frameControlSeq === null || frameControlSeq >= this.lastControlSeq;
      if (frameControlSeq !== null && frameControlSeq > this.lastControlSeq) {
        this.lastControlSeq = frameControlSeq;
      }
      if (this.controlInFlight === 0 && isFreshControl) {
        if (typeof meta.paused === 'boolean') this._setPausedUI(meta.paused);
        if (typeof meta.fps === 'number' && !document.activeElement?.matches('#speedSlider')) {
          this._setSpeedUI(meta.fps);
        }
      }
      if (typeof meta.seed === 'number' && !document.activeElement?.matches('#seedInput')) {
        $('seedInput').value = String(meta.seed);
      }
      if (meta.laws) {
        this._syncLawsUI(meta.laws);
      }
    }

    // Update top KPI strip (only write DOM text when value actually changes to avoid Safari topbar reflow churn)
    const setText = (id, text) => {
      const el = $(id);
      if (el && el.textContent !== text) el.textContent = text;
    };
    const popCount = m.population ?? (meta.agents?.length || 0);
    setText('kpiRound', String(frame.round));
    setText('kpiPop', String(popCount));
    setText('kpiColorGroupsLabel', lineageColors ? 'Lineages' : 'Teams');
    setText(
      'kpiTeams',
      colorVisible || lineageColors ? String(m.color_groups ?? (meta.clade_shares?.length || 0)) : 'Off'
    );
    setText('mullerTitle', lineageColors ? 'Lineage History' : 'Empire History');
    setText('mullerHint', lineageColors ? 'Lineage share · hover to focus' : 'Team share · hover to focus');
    setText('kpiOpen', `${Math.round((m.clear_density || 0) * 100)}%`);
    setText('kpiSeason', `${Math.round((m.season_multiplier || 1) * 100)}%`);

    // Update charts
    if (!isReplay) {
      this.muller.pushFrame(frame.round, meta.clade_shares || []);
    }
    this.scatter.updateAgents(meta.agents || []);

    // Update dynamic Map Key, World Summary, Tour Note, Chronicle & Replay slider
    this._updateMapLegend(false);
    this._updateBrainEmptySummary();
    if (this.mode === 'tour') {
      this._updateTourContextNote();
    }
    if (!isReplay) {
      this._renderChronicle(meta.chronicle || []);
      if (Array.isArray(meta.trace_available_rounds) && meta.trace_available_rounds.length > 0) {
        this.traceBounds = {
          min: Math.min(...meta.trace_available_rounds),
          max: Math.max(...meta.trace_available_rounds),
        };
      }
    }
    this._updateReplaySlider(meta.replay_available_rounds, frame.round, { isReplay });
    this._updateTraceIndicators(frame);

    // Keep Round Trace panel synchronized with live / replay frame
    if (this.rightTab === 'trace') {
      const shouldRefresh =
        isReplay ||
        this.paused ||
        Math.abs(frame.round - this.lastTraceRefreshRound) >= 2;
      if (shouldRefresh && frame.round !== this.lastTraceRefreshRound) {
        this.lastTraceRefreshRound = frame.round;
        this.refreshTrace();
      }
    }

    // Keep hover tooltip fresh while simulation advances under cursor
    if (this.lastHoverPointer && !$('mapTooltip')?.classList.contains('hidden')) {
      const tile = this.renderer.screenToTile(
        this.lastHoverPointer.clientX,
        this.lastHoverPointer.clientY
      );
      if (tile) {
        this._updateMapTooltip(this.lastHoverPointer, tile);
      }
    }

    // Live-refresh inspected Glass Brain every 2 rounds (or on manual step) while alive
    if (
      !isReplay &&
      this.selectedMemberId !== null &&
      this.inspectorData?.alive !== false &&
      frame.round !== this.lastInspectRefreshRound &&
      (this.paused || Math.abs(frame.round - this.lastInspectRefreshRound) >= 2)
    ) {
      this.lastInspectRefreshRound = frame.round;
      this.inspectMember(this.selectedMemberId, { silent: true });
    }
  }

  _resetVisualState() {
    this.muller.clear();
    this.scatter.clear();
    this.renderer.clearAnimations();
    this.clearInspector();
    this.lastChronicleSig = '';
    this.lastLegendSig = '';
    this.lastEmpiresSig = '';
    this.replayBounds = null;
    this.traceBounds = null;
    this.traceData = null;
    this.traceMemberId = null;
    this.memberRoster = [];
    this.lastTraceRefreshRound = -1;
    this.lastRosterRefreshRound = -1;
    this.replayFrameCache.clear();
    if (this.rightTab === 'trace') {
      this.refreshTrace({ refreshRoster: true });
    }
  }

  /* ============================ UI Binding ============================ */

  _bindUI() {
    // Workspace Mode Switcher
    $('modePetri').addEventListener('click', () => this.setMode('petri'));
    $('modeMultiverse').addEventListener('click', () => this.setMode('multiverse'));
    $('modeTour').addEventListener('click', () => this.setMode('tour'));

    // Transport Controls
    $('btnPlayPause').addEventListener('click', (e) => {
      e.currentTarget?.blur?.();
      this._togglePlayPause();
    });
    $('btnStep').addEventListener('click', () => {
      if (this.mode === 'multiverse') {
        this.stepMultiverse(5);
        return;
      }
      this.sendControl({ cmd: 'step' });
    });
    $('btnReset').addEventListener('click', () => {
      if (this.mode === 'multiverse') {
        this.startMultiverse();
        return;
      }
      const seed = parseInt($('seedInput').value, 10);
      this.sendControl(
        { cmd: 'reset', seed: Number.isFinite(seed) ? seed : 42 },
        { resetVisuals: true }
      );
      this.showToast('Island reset with your current World Laws.', 'success');
    });

    $('speedSlider').addEventListener('input', (e) => {
      const val = Number(e.target.value);
      this._setSpeedUI(val);
      clearTimeout(this.speedTimer);
      this.speedTimer = setTimeout(() => {
        this.sendControl({ cmd: 'speed', fps: val });
      }, 60);
    });
    $('speedSlider').addEventListener('change', (e) => {
      const val = Number(e.target.value);
      this._setSpeedUI(val);
      clearTimeout(this.speedTimer);
      this.sendControl({ cmd: 'speed', fps: val });
    });

    // Left Dock Tabs
    $('dockTabTools').addEventListener('click', () => this._setDockTab('tools'));
    $('dockTabLaws').addEventListener('click', () => this._setDockTab('laws'));

    // Brushes & Back-to-Inspect button
    $('brushGrid').addEventListener('click', (e) => {
      const btn = e.target.closest('.brush-btn');
      if (!btn) return;
      this.setBrush(btn.dataset.brush);
    });

    $('btnBackToInspect')?.addEventListener('click', () => {
      this.setBrush('inspect');
    });

    $('brushSizeSlider').addEventListener('input', (e) => {
      this.brushRadius = Number(e.target.value);
      $('brushSizeValue').textContent = `${this.brushRadius.toFixed(1)} tiles`;
      this.renderer.setBrushState(this.activeBrush, this.brushRadius);
    });

    $('mutantSelect').addEventListener('change', () => {
      this.setBrush('drop_archetype');
    });

    // World Setup
    $('presetSelect').addEventListener('change', (e) => {
      const opt = e.target.selectedOptions?.[0];
      const mappedTerrain = opt?.dataset?.terrain;
      if (mappedTerrain && $('terrainSelect')) {
        $('terrainSelect').value = mappedTerrain;
      }
    });
    $('btnApplyWorld').addEventListener('click', () => this._launchNewWorld());

    // Live World Laws
    $('lawsForm').addEventListener('input', (e) => this._onLawControlInput(e));
    $('lawsForm').addEventListener('change', (e) => this._onLawControlInput(e));

    // Lens Bar & Overlays
    $('lensGroup').addEventListener('click', (e) => {
      const btn = e.target.closest('.lens-pill');
      if (!btn) return;
      this.setLens(btn.dataset.lens);
    });

    $('chkOverlaySilk').addEventListener('change', (e) => {
      this.overlaySilk = Boolean(e.target.checked);
      this.renderer.setOverlays({ overlaySilk: this.overlaySilk });
      this._updateMapLegend(true);
    });
    $('chkOverlaySparks').addEventListener('change', (e) => {
      this.overlaySparks = Boolean(e.target.checked);
      this.renderer.setOverlays({ overlaySparks: this.overlaySparks });
      this._updateMapLegend(true);
    });
    $('chkWrapMargin').addEventListener('change', (e) => {
      this.wrapMargin = Boolean(e.target.checked);
      this.renderer.setOverlays({ wrapMargin: this.wrapMargin });
      this._updateMapLegend(true);
    });

    // Interactive Top Teams row in Map Key (hover spotlights empire, click inspects top member)
    const empiresRow = $('legendEmpires');
    if (empiresRow) {
      empiresRow.addEventListener('pointerover', (e) => {
        const btn = e.target.closest('.legend-empire-btn');
        if (!btn) return;
        const cid = Number(btn.dataset.cid);
        if (Number.isFinite(cid)) {
          this.renderer.setSpotlightCoalition(cid);
          this.scatter.setSpotlightCoalition(cid);
        }
      });
      empiresRow.addEventListener('pointerleave', () => {
        this.renderer.setSpotlightCoalition(null);
        this.scatter.setSpotlightCoalition(null);
      });
      empiresRow.addEventListener('click', (e) => {
        const btn = e.target.closest('.legend-empire-btn');
        if (!btn) return;
        const cid = Number(btn.dataset.cid);
        const directAid = Number(btn.dataset.agentId);
        let targetId = Number.isFinite(directAid) && btn.dataset.agentId !== '' ? directAid : null;
        if (targetId === null && Number.isFinite(cid)) {
          const members = (this.latestFrame?.meta?.agents || []).filter(
            (a) => a.coalition_id === cid
          );
          members.sort((a, b) => (b.land || 0) - (a.land || 0));
          targetId = members[0]?.id ?? null;
        }
        if (targetId !== null) {
          this.setBrush('inspect');
          this.inspectMember(targetId);
          const ag = (this.latestFrame?.meta?.agents || []).find((a) => a.id === targetId);
          if (ag?.pos) {
            this.renderer.triggerBeacon(ag.pos[0], ag.pos[1], ag.rgb || [56, 189, 248]);
          }
        }
      });
    }

    // Main Canvas Pointer Events
    const canvas = $('islandCanvas');
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('pointerdown', (e) => this._onCanvasPointerDown(e));
    canvas.addEventListener('pointermove', (e) => this._onCanvasPointerMove(e));
    window.addEventListener('pointerup', () => {
      this.isPainting = false;
      this.lastPaintKey = null;
    });
    canvas.addEventListener('pointerleave', () => {
      this.lastHoverPointer = null;
      this.renderer.setHoverTile(null);
      this.renderer.setHoveredAgent(null);
      canvas.style.cursor = '';
      $('mapTooltip').classList.add('hidden');
    });

    // Replay & Trace Controls
    $('replaySlider').addEventListener('input', (e) => {
      const targetRound = Number(e.target.value);
      if (this.isReplayMode && this.replayBounds && targetRound >= this.replayBounds.max) {
        this.exitReplayMode(true);
        return;
      }
      this.seekReplay(targetRound);
    });
    $('btnReplayPrev')?.addEventListener('click', () => this.stepReplay(-1));
    $('btnReplayNext')?.addEventListener('click', () => this.stepReplay(1));
    $('btnReturnLive').addEventListener('click', () => this.exitReplayMode(true));
    $('btnReplayLive').addEventListener('click', () => this.exitReplayMode(true));
    $('btnOpenTrace')?.addEventListener('click', () => this.openTrace({ scope: 'round' }));
    $('btnReplayOpenTrace')?.addEventListener('click', () => this.openTrace({ scope: 'round' }));

    // Right Sidebar Tabs & Round Trace Controls
    $('rightTabInspector')?.addEventListener('click', () => this._setRightTab('inspector'));
    $('rightTabTrace')?.addEventListener('click', () => this._setRightTab('trace'));
    $('btnTracePrev')?.addEventListener('click', () => this.stepReplay(-1));
    $('btnTraceNext')?.addEventListener('click', () => this.stepReplay(1));
    $('btnTraceLive')?.addEventListener('click', () => this.exitReplayMode(true));
    $('traceScopeRound')?.addEventListener('click', () => {
      this.traceScope = 'round';
      this._syncTraceScopeButtons();
      this.refreshTrace();
    });
    $('traceScopeAll')?.addEventListener('click', () => {
      this.traceScope = 'all';
      this._syncTraceScopeButtons();
      this.refreshTrace();
    });
    $('traceMemberSelect')?.addEventListener('change', (e) => {
      const raw = e.target.value;
      this.traceMemberId = raw === '' ? null : Number(raw);
      this.refreshTrace();
    });

    // Glass Brain Controls
    $('btnClearInspect').addEventListener('click', () => this.clearInspector());
    $('btnFreezeSpecimen').addEventListener('click', () => this.freezeCurrentSpecimen());
    $('btnBrainTrace')?.addEventListener('click', () => {
      if (this.selectedMemberId !== null) {
        this.openTrace({ scope: 'all', memberId: this.selectedMemberId });
      }
    });
    $('btnInspectTopCreature')?.addEventListener('click', () => this.inspectTopCreature());

    // Specimen Freezer Arena
    $('btnChampionsArena').addEventListener('click', () => this.launchChampionsArena());

    // Guided Tour Controls
    $('btnTourPrev').addEventListener('click', () => {
      const prev = (this.activeChapterIndex - 1 + this.tourChapters.length) % this.tourChapters.length;
      this.loadTourChapter(prev);
    });
    $('btnTourNext').addEventListener('click', () => {
      const next = (this.activeChapterIndex + 1) % this.tourChapters.length;
      this.loadTourChapter(next);
    });
    $('btnTourClose').addEventListener('click', () => this.setMode('petri'));

    $('tourWorldNote')?.addEventListener('click', (e) => {
      const btn = e.target.closest('.tour-action-btn');
      if (!btn) return;
      const act = btn.dataset.tourAction;
      if (act === 'brush:pass') {
        this._setDockTab('tools');
        this.setBrush('pass');
        this.showToast('Carve Pass brush ready — drag across the mountain ridge!', 'info');
      } else if (act === 'lens:genes') {
        this.setLens('genes');
      } else if (act === 'lens:silk_roads') {
        this.setLens('silk_roads');
      } else if (act === 'inspect:top') {
        this.setBrush('inspect');
        this.inspectTopCreature();
      }
    });

    // Multiverse Wall Controls
    $('btnMvStart').addEventListener('click', () => this.startMultiverse());
    $('btnMvStep').addEventListener('click', () => this.stepMultiverse(5));
    $('btnMvRun').addEventListener('click', () => this.toggleMultiverseRun());
    $('mvXAxis').addEventListener('change', () => this.startMultiverse());
    $('mvYAxis').addEventListener('change', () => this.startMultiverse());

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => this._onKeyDown(e));
  }

  _onKeyDown(e) {
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    if (e.code === 'Space') {
      e.preventDefault();
      if (e.repeat) return;
      this._togglePlayPause();
    } else if (e.key === '.') {
      e.preventDefault();
      if (this.mode === 'multiverse') {
        this.stepMultiverse(5);
      } else {
        this.sendControl({ cmd: 'step' });
      }
    } else if (e.key === '1') {
      this.setLens('empires');
    } else if (e.key === '2') {
      this.setLens('silk_roads');
    } else if (e.key === '3') {
      this.setLens('drama');
    } else if (e.key === '4') {
      this.setLens('genes');
    } else if (e.key === '5') {
      this.setLens('heat');
    } else if (e.key === '[' || (e.key === 'ArrowLeft' && (this.paused || this.isReplayMode))) {
      e.preventDefault();
      this.stepReplay(-1);
    } else if (e.key === ']' || (e.key === 'ArrowRight' && (this.paused || this.isReplayMode))) {
      e.preventDefault();
      this.stepReplay(1);
    } else if (e.key === 't' || e.key === 'T') {
      this._setRightTab(this.rightTab === 'trace' ? 'inspector' : 'trace');
    } else if (e.key === 'Escape') {
      this.setBrush('inspect');
      if (this.isReplayMode) this.exitReplayMode(true);
    }
  }

  /* ============================ Mode, Dock & Lenses ============================ */

  setMode(mode) {
    if (this.mode === mode) return;
    this.mode = mode;
    $('modePetri').classList.toggle('active', mode === 'petri');
    $('modeMultiverse').classList.toggle('active', mode === 'multiverse');
    $('modeTour').classList.toggle('active', mode === 'tour');
    $('modePetri').setAttribute('aria-selected', String(mode === 'petri'));
    $('modeMultiverse').setAttribute('aria-selected', String(mode === 'multiverse'));
    $('modeTour').setAttribute('aria-selected', String(mode === 'tour'));

    const isMv = mode === 'multiverse';
    $('petriWorkspace').classList.toggle('hidden', isMv);
    $('multiverseWorkspace').classList.toggle('hidden', !isMv);
    $('tourDrawer').classList.toggle('hidden', mode !== 'tour');

    if (isMv) {
      if (!this.paused) {
        this.sendControl({ cmd: 'pause' }, { optimisticPaused: true });
      }
      if (!this.mvState) {
        this.startMultiverse();
      }
      this._syncPlayPauseButton();
    } else {
      this.stopMultiverseRun();
      this._syncPlayPauseButton();
      requestAnimationFrame(() => {
        this.renderer.resize();
        this.muller.resize();
        this.scatter.resize();
      });
      if (mode === 'tour') {
        // Always enter Tour cleanly in Inspect mode so clicking opens Glass Brain
        this.setBrush('inspect');
        this.loadTourChapter(this.activeChapterIndex);
      }
    }
  }

  _setDockTab(tab) {
    const tools = tab === 'tools';
    $('dockTabTools').classList.toggle('active', tools);
    $('dockTabLaws').classList.toggle('active', !tools);
    $('dockTabTools').setAttribute('aria-selected', String(tools));
    $('dockTabLaws').setAttribute('aria-selected', String(!tools));
    $('dockPanelTools').classList.toggle('active', tools);
    $('dockPanelLaws').classList.toggle('active', !tools);
  }

  setLens(lens) {
    const clean = LENS_ALIASES[lens] || 'empires';
    this.lens = clean;
    this.renderer.setLens(clean);
    for (const btn of $('lensGroup').querySelectorAll('.lens-pill')) {
      btn.classList.toggle('active', btn.dataset.lens === clean);
    }
    this._updateMapLegend(true);
    if (this.mode === 'tour') {
      this._updateTourContextNote();
    }
  }

  setBrush(kind, specimenId = null) {
    const resolved = BRUSH_META[kind] ? kind : 'inspect';
    this.activeBrush = resolved;
    this.armedSpecimenId = resolved === 'drop_specimen' ? specimenId : null;
    this.renderer.setBrushState(resolved, this.brushRadius);

    for (const btn of $('brushGrid').querySelectorAll('.brush-btn')) {
      btn.classList.toggle('active', btn.dataset.brush === resolved);
    }

    const meta = BRUSH_META[resolved] || BRUSH_META.inspect;
    const stage = $('canvasStage');
    if (stage) {
      stage.dataset.toolMode = meta.mode;
    }
    const canvas = $('islandCanvas');
    if (canvas && resolved !== 'inspect') {
      canvas.style.cursor = '';
    }

    // Show contextual controls in Left Dock only when relevant
    const mutantWrap = $('mutantPickerWrap');
    if (mutantWrap) {
      mutantWrap.classList.toggle('hidden', resolved !== 'drop_archetype');
    }
    const sizeWrap = $('brushSizeWrap') || $('brushSizeSlider')?.closest('.control-block');
    if (sizeWrap) {
      sizeWrap.classList.toggle('hidden', meta.mode !== 'paint');
    }

    this._renderFreezer();
    this._updateBrushBadge();
  }

  _updateBrushBadge() {
    const meta = BRUSH_META[this.activeBrush] || BRUSH_META.inspect;
    let text = meta.badgeText;

    if (this.activeBrush === 'drop_specimen' && this.armedSpecimenId) {
      const sp = this.freezer.find((s) => (s.id || s.specimen_id) === this.armedSpecimenId);
      const label = sp ? sp.label || sp.name : 'Specimen';
      text = `Drop Frozen Specimen: ${label} — click any tile`;
    } else if (this.activeBrush === 'drop_archetype') {
      const opt = $('mutantSelect')?.selectedOptions?.[0]?.textContent?.split('—')[0]?.trim();
      text = `Drop Mutant (${opt || 'Raider'}) — click any tile`;
    }

    const badge = $('activeBrushBadge');
    if (badge) {
      badge.classList.toggle('mode-inspect', meta.mode === 'inspect');
      badge.classList.toggle('mode-paint', meta.mode === 'paint');
      badge.classList.toggle('mode-drop', meta.mode === 'drop');
    }

    const dot = $('activeBrushDot');
    if (dot) {
      dot.style.background = meta.dotColor;
    }

    const textEl = $('activeBrushText');
    if (textEl) {
      textEl.textContent = text;
    }

    const exitBtn = $('btnBackToInspect');
    if (exitBtn) {
      exitBtn.classList.toggle('hidden', this.activeBrush === 'inspect');
    }
  }

  _syncPlayPauseButton() {
    const isPaused = this.mode === 'multiverse' ? !this.mvRunning : this.paused;
    const nextIcon = isPaused ? '▶' : '❚❚';
    const nextLabel = isPaused ? 'Play' : 'Pause';
    const iconEl = $('playPauseIcon');
    const labelEl = $('playPauseLabel');
    let changed = false;
    if (iconEl && iconEl.textContent !== nextIcon) {
      iconEl.textContent = nextIcon;
      changed = true;
    }
    if (labelEl && labelEl.textContent !== nextLabel) {
      labelEl.textContent = nextLabel;
      changed = true;
    }
    if (changed) {
      // Force synchronous layout flush after label swap so Safari hit-test stays current
      const btn = $('btnPlayPause');
      if (btn) void btn.offsetHeight;
    }
  }

  _setPausedUI(paused) {
    const changed = this.paused !== Boolean(paused);
    this.paused = Boolean(paused);
    this._syncPlayPauseButton();
    if (changed) {
      this._updateMapLegend(false);
    }
  }

  _setSpeedUI(fps) {
    const val = Math.max(1, Math.min(30, Math.round(Number(fps) || 10)));
    this.fps = val;
    const strVal = String(val);
    const slider = $('speedSlider');
    if (slider && slider.value !== strVal) slider.value = strVal;
    const label = $('speedValue');
    const txt = `${val}/s`;
    if (label && label.textContent !== txt) label.textContent = txt;
  }

  _setConnBadge(state) {
    if (this._connBadgeState === state) return;
    this._connBadgeState = state;
    const el = $('connBadge');
    el.classList.remove('conn-live', 'conn-poll', 'conn-connecting', 'conn-replay');
    if (state === 'live') {
      el.classList.add('conn-live');
      el.textContent = 'Live Stream';
    } else if (state === 'poll') {
      el.classList.add('conn-poll');
      el.textContent = 'HTTP Sync';
    } else if (state === 'replay') {
      el.classList.add('conn-replay');
      el.textContent = 'Replay';
    } else {
      el.classList.add('conn-connecting');
      el.textContent = 'Connecting…';
    }
  }

  /* ============================ Adaptive Map Key / Legend ============================ */

  _getWorldSummarySafe() {
    if (typeof this.renderer.getWorldSummary === 'function') {
      const s = this.renderer.getWorldSummary();
      if (s) return s;
    }
    const frame = this.latestFrame;
    if (!frame) {
      return {
        hasMountains: false,
        hasOases: false,
        hasDeserts: false,
        hasUnclaimed: true,
        unclaimedCount: 0,
        totalTiles: 0,
        colorVisible: true,
        largestEmpire: null,
        mostActiveAgent: null,
        biggestAgent: null,
        topEmpires: [],
      };
    }
    const n = frame.H * frame.W;
    let hasMountains = false;
    let hasOases = false;
    let hasDeserts = false;
    let unclaimedCount = 0;
    for (let i = 0; i < n; i++) {
      if (frame.passable[i] === 0) {
        hasMountains = true;
      } else {
        if (frame.ownerId[i] < 0) unclaimedCount++;
        if (frame.fertility[i] > 165) hasOases = true;
        else if (frame.fertility[i] < 80) hasDeserts = true;
      }
    }
    const colorVisible = frame.meta?.laws?.color_visible !== false;
    const clades = (frame.meta?.clade_shares || [])
      .filter((c) => c && c.share > 0)
      .slice()
      .sort((a, b) => (b.share || 0) - (a.share || 0));
    const agents = (frame.meta?.agents || []).slice();
    agents.sort((a, b) => (b.land || 0) - (a.land || 0));
    const topEmpires = clades.slice(0, 4).map((c) => {
      const lead = agents.find((a) => a.coalition_id === c.id);
      return {
        ...c,
        rgb: harmonizeTeamRgb ? harmonizeTeamRgb(c.rgb) : c.rgb,
        topAgentId: lead?.id ?? null,
      };
    });
    return {
      hasMountains,
      hasOases,
      hasDeserts,
      hasUnclaimed: unclaimedCount > 0,
      unclaimedCount,
      totalTiles: n,
      colorVisible,
      largestEmpire: topEmpires[0] || null,
      biggestAgent: agents[0] || null,
      mostActiveAgent: agents[0] || null,
      topEmpires,
    };
  }

  _updateMapLegend(force = false) {
    const bar = $('mapLegendBar');
    if (!bar) return;

    const summary = this._getWorldSummarySafe();
    const isRoundZeroPaused = this.paused && (this.latestFrame?.round ?? 0) === 0;
    const sig = [
      this.lens,
      this.overlaySilk ? 1 : 0,
      this.overlaySparks ? 1 : 0,
      this.wrapMargin ? 1 : 0,
      summary.colorVisible ? 1 : 0,
      summary.hasMountains ? 1 : 0,
      summary.hasOases ? 1 : 0,
      summary.hasDeserts ? 1 : 0,
      summary.hasUnclaimed ? 1 : 0,
      isRoundZeroPaused ? 1 : 0,
    ].join('|');

    if (force || sig !== this.lastLegendSig) {
      this.lastLegendSig = sig;
      const spec = getCanvasLegendSpec({
        lens: this.lens,
        overlaySilk: this.overlaySilk,
        overlaySparks: this.overlaySparks,
        wrapMargin: this.wrapMargin,
        colorVisible: summary.colorVisible,
        hasMountains: summary.hasMountains,
        hasOases: summary.hasOases,
        hasDeserts: summary.hasDeserts,
        hasUnclaimed: summary.hasUnclaimed,
      });

      const titleEl = $('legendLensName');
      if (titleEl) titleEl.textContent = spec.title || 'Empires & Borders';

      const hintEl = $('legendLensHint');
      if (hintEl) hintEl.textContent = spec.subtitle || '';

      const badgeEl = $('legendContextBadge');
      if (badgeEl) {
        const note =
          spec.modeNote ||
          (isRoundZeroPaused ? 'Paused at start — press Play (Space) or Step (.)' : '');
        badgeEl.textContent = note;
        badgeEl.classList.toggle('hidden', !note);
      }

      const itemsEl = $('legendItems');
      if (itemsEl) {
        const renderChip = (item, isOverlay = false) => {
          const kind = item.kind || 'swatch';
          const swClass = item.swatchClass ? ` ${esc(item.swatchClass)}` : '';
          const overlayClass = isOverlay ? ' legend-chip--overlay' : '';
          const styleParts = [];
          // Only apply inline CSS custom property overrides when no bespoke .sw-* class exists
          // or for the intentional Trade Hub variant (gold core + cyan ring).
          const useInlineVars = !item.swatchClass || item.label === 'Trade Hub';
          if (useInlineVars) {
            if (item.color) styleParts.push(`--sw-color:${esc(item.color)}`);
            if (item.accent) styleParts.push(`--sw-accent:${esc(item.accent)}`);
          }
          const styleAttr = styleParts.length ? ` style="${styleParts.join(';')}"` : '';
          return `
            <span class="legend-chip${overlayClass}" title="${esc(item.detail || item.label)}">
              <i class="legend-sw legend-sw--${esc(kind)}${swClass}"${styleAttr}></i>
              <span class="legend-chip-label">${esc(item.label)}</span>
            </span>
          `;
        };

        const baseHtml = (spec.items || []).map((item) => renderChip(item, false)).join('');
        const overlayHtml = (spec.overlays || []).map((item) => renderChip(item, true)).join('');
        itemsEl.innerHTML = baseHtml + overlayHtml;
      }
    }

    // Update interactive Top Teams strip when Team Color Sight is ON in team-colored lenses
    const empiresRow = $('legendEmpires');
    if (empiresRow) {
      const showEmpires =
        summary.colorVisible &&
        Array.isArray(summary.topEmpires) &&
        summary.topEmpires.length > 0 &&
        (this.lens === 'empires' || this.lens === 'silk_roads' || this.lens === 'drama');

      if (!showEmpires) {
        if (this.lastEmpiresSig !== 'hidden') {
          this.lastEmpiresSig = 'hidden';
          empiresRow.classList.add('hidden');
          empiresRow.innerHTML = '';
        }
      } else {
        const top = summary.topEmpires.slice(0, 4);
        const empSig = top
          .map((e) => `${e.id}:${e.name}:${Math.round((e.share || 0) * 100)}:${e.topAgentId ?? ''}`)
          .join('|');
        if (force || empSig !== this.lastEmpiresSig) {
          this.lastEmpiresSig = empSig;
          empiresRow.classList.remove('hidden');
          empiresRow.innerHTML =
            '<span class="legend-empires-label">Top Teams:</span>' +
            top
              .map((emp) => {
                const pct = Math.round((emp.share || 0) * 100);
                const swatchRgb = emp.rgb || [100, 180, 240];
                return `
                  <button
                    type="button"
                    class="legend-empire-btn"
                    data-cid="${esc(emp.id)}"
                    data-agent-id="${esc(emp.topAgentId ?? '')}"
                    title="Hover to spotlight ${esc(emp.name)} on the map · Click to inspect its largest creature"
                  >
                    <span class="legend-empire-swatch" style="background:${rgbCss(swatchRgb)}"></span>
                    <span>${esc(emp.name)}</span>
                    <span class="legend-empire-share tabular">${pct}%</span>
                  </button>
                `;
              })
              .join('');
        }
      }
    }
  }

  _updateBrainEmptySummary() {
    const sumEl = $('brainWorldSummary');
    const topBtn = $('btnInspectTopCreature');
    const frame = this.latestFrame;
    if (!frame) return;

    const summary = this._getWorldSummarySafe();
    const agents = frame.meta?.agents || [];
    const pop = agents.length;
    if (topBtn) {
      topBtn.disabled = pop === 0;
    }
    if (!sumEl) return;

    if (pop === 0) {
      sumEl.textContent = 'No living creatures remain on the island. Press Reset or Drop a Mutant to repopulate.';
      return;
    }

    const total = Math.max(1, summary.totalTiles || frame.H * frame.W);
    const habitable = Math.max(1, total - (summary.mountainCount || 0));
    const owned =
      typeof summary.ownedCount === 'number'
        ? summary.ownedCount
        : Math.max(0, habitable - (summary.unclaimedCount || 0));
    const claimedPct = Math.max(0, Math.min(100, Math.round((owned / habitable) * 100)));

    let text;
    if (!summary.colorVisible) {
      text = `${pop} independent creatures cover ${claimedPct}% of the island (Team Color Sight is OFF).`;
    } else if (summary.largestEmpire) {
      const topPct = Math.round((summary.largestEmpire.share || 0) * 100);
      const teamCount = frame.meta?.metrics?.color_groups ?? frame.meta?.clade_shares?.length ?? 1;
      text = `${pop} creatures across ${teamCount} ${teamCount === 1 ? 'team' : 'teams'} cover ${claimedPct}% of the island. Biggest: ${summary.largestEmpire.name} (${topPct}%).`;
    } else {
      text = `${pop} creatures cover ${claimedPct}% of the island.`;
    }

    if (summary.hasMountains) {
      text += ' Mountain walls divide the terrain.';
    }
    sumEl.textContent = text;
  }

  inspectTopCreature() {
    const summary = this._getWorldSummarySafe();
    const agents = this.latestFrame?.meta?.agents || [];
    if (agents.length === 0) {
      this.showToast('No living creatures on the island right now.', 'info');
      return;
    }

    let targetId =
      summary?.biggestAgent?.id ??
      summary?.largestEmpire?.topAgentId ??
      summary?.mostActiveAgent?.id ??
      null;

    if (targetId === null) {
      const sorted = agents.slice().sort((a, b) => (b.land || 0) - (a.land || 0));
      targetId = sorted[0]?.id ?? null;
    }

    if (targetId !== null) {
      this.setBrush('inspect');
      this.inspectMember(targetId);
      const ag = agents.find((a) => a.id === targetId);
      if (ag?.pos) {
        this.renderer.triggerBeacon(ag.pos[0], ag.pos[1], ag.rgb || [56, 189, 248]);
      }
    }
  }

  /* ============================ World Setup & Laws ============================ */

  _launchNewWorld() {
    const preset = $('presetSelect').value || 'minimal';
    const terrain = $('terrainSelect').value;
    const seed = parseInt($('seedInput').value, 10);
    const dim = parseInt($('sizeSelect').value, 10) || 24;
    const members = dim <= 18 ? 24 : dim >= 32 ? 52 : 36;

    this.sendControl(
      {
        cmd: 'reset',
        preset,
        terrain_preset: terrain,
        seed: Number.isFinite(seed) ? seed : 42,
        rows: dim,
        cols: dim,
        members,
      },
      { resetVisuals: true }
    );
    this.showToast(`Launched new ${dim}×${dim} island.`, 'success');
  }

  _syncLawsUI(laws) {
    if (!laws || typeof laws !== 'object') return;
    for (const [key, val] of Object.entries(laws)) {
      const el = $(`law_${key}`);
      if (!el || document.activeElement === el) continue;
      if (el.type === 'checkbox') {
        el.checked = Boolean(val);
      } else {
        el.value = String(val);
        const out = $(`val_${key}`);
        if (out && LAW_FORMATTERS[key]) {
          out.textContent = LAW_FORMATTERS[key](Number(val));
        }
      }
    }
  }

  _onLawControlInput(e) {
    const el = e.target;
    const key = el?.dataset?.law;
    if (!key) return;

    let value;
    if (el.type === 'checkbox') {
      value = el.checked;
    } else if (el.tagName === 'SELECT') {
      value = el.value;
    } else {
      value = Number(el.value);
      const out = $(`val_${key}`);
      if (out && LAW_FORMATTERS[key]) {
        out.textContent = LAW_FORMATTERS[key](value);
      }
    }

    this.pendingLawUpdates[key] = value;
    clearTimeout(this.lawTimer);
    this.lawTimer = setTimeout(() => {
      const batch = { ...this.pendingLawUpdates };
      this.pendingLawUpdates = {};
      this.sendLaws(batch);
    }, 80);
  }

  /* ============================ Canvas Pointer & Brushes ============================ */

  _onCanvasPointerDown(e) {
    const tile = this.renderer.screenToTile(e.clientX, e.clientY);
    if (!tile) return;

    // Right-click always inspects without accidentally painting
    if (e.button === 2) {
      const ag = this.renderer.getAgentAt(tile.r, tile.c);
      const deathEv = ag ? null : this.renderer.getDeathAt?.(tile.r, tile.c);
      if (ag) {
        this._setRightTab('inspector');
        this.inspectMember(ag.id);
      } else if (deathEv && typeof deathEv.actor_id === 'number') {
        this._setRightTab('inspector');
        this.inspectMember(deathEv.actor_id);
      } else {
        this.clearInspector();
      }
      return;
    }

    if (e.button !== 0) return;

    if (this.activeBrush === 'inspect') {
      const ag = this.renderer.getAgentAt(tile.r, tile.c);
      const deathEv = ag ? null : this.renderer.getDeathAt?.(tile.r, tile.c);
      if (ag) {
        this._setRightTab('inspector');
        this.inspectMember(ag.id);
      } else if (deathEv && typeof deathEv.actor_id === 'number') {
        this._setRightTab('inspector');
        this.inspectMember(deathEv.actor_id);
      } else {
        this.clearInspector();
      }
      return;
    }

    if (this.isReplayMode) {
      this.exitReplayMode(true);
    }

    if (this.activeBrush === 'drop_specimen' && this.armedSpecimenId) {
      this.dropFrozenSpecimen(this.armedSpecimenId, tile.r, tile.c);
      return;
    }

    if (this.activeBrush === 'drop_archetype') {
      const arch = $('mutantSelect').value || 'raider';
      this.sendBrush('drop_archetype', tile.r, tile.c, 1.0, arch);
      return;
    }

    this.isPainting = true;
    this.lastPaintKey = `${tile.r},${tile.c}`;
    this.sendBrush(this.activeBrush, tile.r, tile.c, this.brushRadius);
  }

  _onCanvasPointerMove(e) {
    const tile = this.renderer.screenToTile(e.clientX, e.clientY);
    this.renderer.setHoverTile(tile);

    const canvas = $('islandCanvas');
    if (!tile) {
      this.lastHoverPointer = null;
      this.renderer.setHoveredAgent(null);
      if (canvas && this.activeBrush === 'inspect') canvas.style.cursor = '';
      $('mapTooltip').classList.add('hidden');
      return;
    }

    this.lastHoverPointer = { clientX: e.clientX, clientY: e.clientY };

    const ag = this.renderer.getAgentAt(tile.r, tile.c);
    const deathEv = ag ? null : this.renderer.getDeathAt?.(tile.r, tile.c);
    this.renderer.setHoveredAgent(ag ? ag.id : null);
    if (canvas && this.activeBrush === 'inspect') {
      canvas.style.cursor = ag || deathEv ? 'pointer' : '';
    }

    this._updateMapTooltip(e, tile);

    if (this.isPainting) {
      const key = `${tile.r},${tile.c}`;
      if (key !== this.lastPaintKey) {
        this.lastPaintKey = key;
        this.sendBrush(this.activeBrush, tile.r, tile.c, this.brushRadius);
      }
    }
  }

  _describePersonality(ag) {
    const agg = Math.round(Math.max(0, Math.min(1, Number(ag?.aggression) || 0)) * 100);
    const gen = Math.round(Math.max(0, Math.min(1, Number(ag?.generosity) || 0)) * 100);
    const open =
      ag?.open_borders !== undefined
        ? Math.round(Math.max(0, Math.min(1, Number(ag.open_borders) || 0)) * 100)
        : null;
    if (open !== null) {
      return `Raider ${agg}% · Gifter ${gen}% · Open ${open}%`;
    }
    return `Raider ${agg}% (Red) · Gifter ${gen}% (Green)`;
  }

  _updateMapTooltip(pointer, tile) {
    const tip = $('mapTooltip');
    const frame = this.latestFrame;
    if (!tip || !frame) {
      tip?.classList.add('hidden');
      return;
    }

    const info =
      typeof this.renderer.getTileInfo === 'function'
        ? this.renderer.getTileInfo(tile.r, tile.c, tile.inCore)
        : null;

    const idx = tile.r * frame.W + tile.c;
    const isPassable = info ? info.terrain !== 'mountain' : frame.passable[idx] !== 0;
    const fertNum = info?.fertilityMultiplier ?? (frame.fertility[idx] / 255) * 2.0;
    const fert = Number(fertNum).toFixed(2);
    const ag = info?.owner ?? this.renderer.getAgentAt(tile.r, tile.c);
    const inCore = info ? info.inCore !== false : tile.inCore !== false;
    const colorVisible = info ? info.colorVisible !== false : frame.meta?.laws?.color_visible !== false;

    const brushMeta = BRUSH_META[this.activeBrush] || BRUSH_META.inspect;
    const wrapBanner = !inCore
      ? `<div class="tip-wrap-tag">Mirrored Wrap Edge · same as (${tile.r}, ${tile.c}) on opposite side</div>`
      : '';

    let html = '';

    if (!isPassable) {
      const cta =
        this.activeBrush === 'inspect'
          ? 'Impassable ridge · use Carve Pass brush to open a canyon'
          : this.activeBrush === 'pass'
            ? 'Drag to carve a walkable pass through this mountain'
            : `${brushMeta.shortName} active · Esc to return to Inspect`;

      html = `
        ${wrapBanner}
        <div class="tip-header">
          <span class="tip-swatch" style="background:#64748b"></span>
          <strong class="tip-title">Mountain Barrier</strong>
          <span class="tip-coords tabular">(${tile.r}, ${tile.c})</span>
        </div>
        <div class="tip-sub">Blocks movement, borders, and expansion across this ridge.</div>
        ${info?.lensNote ? `<div class="tip-lens-note">${esc(info.lensNote)}</div>` : ''}
        <div class="tip-cta">${esc(cta)}</div>
      `;
    } else if (ag) {
      const swatchColor = rgbCss(
        info?.teamRgb || (harmonizeTeamRgb ? harmonizeTeamRgb(ag.rgb) : ag.rgb)
      );
      const isCapital = Boolean(info?.isCapital);
      const creatureName = ag.name || `Creature #${ag.id}`;
      const titleSuffix = isCapital ? ' · Home' : "'s Territory";

      const teamPct =
        typeof info?.teamShare === 'number' && info.teamShare > 0
          ? ` (${Math.round(info.teamShare * 100)}% of island)`
          : '';
      const subText = colorVisible
        ? `${info?.teamName || 'Independent'}${teamPct}`
        : 'Independent creature · Team Color Sight is OFF';

      const metrics = [];
      metrics.push(`<span class="tip-metric">Tiles <strong>${ag.land ?? 1}</strong></span>`);
      const vitVal = ag.vit ?? ag.vitality;
      if (Number.isFinite(Number(vitVal))) {
        metrics.push(`<span class="tip-metric">Health <strong>${Math.round(Number(vitVal))}%</strong></span>`);
      }
      const cargoVal = ag.cargo ?? ag.food;
      if (cargoVal !== undefined && Number.isFinite(Number(cargoVal))) {
        metrics.push(`<span class="tip-metric">Food <strong>${Math.round(Number(cargoVal))}</strong></span>`);
      }
      if (Number.isFinite(Number(ag.age))) {
        metrics.push(`<span class="tip-metric">Age <strong>${Math.round(Number(ag.age))}</strong></span>`);
      }
      if (Number.isFinite(Number(ag.upkeep)) && Number(ag.upkeep) >= 20) {
        metrics.push(`<span class="tip-metric" style="color:#fde68a">Upkeep <strong>-${Number(ag.upkeep).toFixed(0)}/r</strong></span>`);
      }
      const allySet = this.openBorderAllies.get(ag.id);
      const allyCount = allySet ? allySet.size : 0;
      if (allyCount > 0) {
        metrics.push(
          `<span class="tip-metric">Allies <strong>${allyCount}</strong></span>`
        );
      }
      metrics.push(`<span class="tip-metric">Soil <strong>${fert}×</strong></span>`);

      const tileEvs = this.recentTileEvents.get(`${tile.r},${tile.c}`) || [];
      const notableTileEv = tileEvs.find((ev) => ev.type !== 'colonize') || tileEvs[0];
      const tileEvHtml = notableTileEv?.summary
        ? `<div class="tip-lens-note" style="color:#fde68a">This round: ${esc(notableTileEv.summary)}</div>`
        : '';

      // Lens-specific plain-English explanation for THIS tile
      let lensNote = info?.lensNote || '';
      if (this.lens === 'genes') {
        lensNote = `Secret Personality: ${this._describePersonality(ag)}`;
      } else if (this.lens === 'silk_roads') {
        lensNote =
          allyCount > 0
            ? `Silk Roads: ${allyCount} open-border ${allyCount === 1 ? 'highway' : 'highways'} linked here`
            : 'Silk Roads: No open-border trade highways here yet';
      } else if (this.lens === 'heat') {
        const churnPct = Math.round(((info?.churnNorm ?? frame.churn[idx] / 255) || 0) * 100);
        const churnLabel = info?.churnLabel || (churnPct >= 55 ? 'Hot frontier' : churnPct >= 20 ? 'Active border' : 'Calm interior');
        lensNote = `Border Heat: ${churnLabel} (${churnPct}% recent border clashes)`;
      } else if (this.lens === 'drama') {
        const evs = this.recentTileEvents.get(`${tile.r},${tile.c}`) || [];
        if (evs.length > 0) {
          const evText = EVENT_PLAIN_LABELS[evs[0].type] || evs[0].type;
          lensNote = `Live Drama: ${evText} happened here this round`;
        } else {
          lensNote = 'Live Drama: Quiet this round — colored arcs show live trades & raids';
        }
      } else if (this.lens === 'empires') {
        if (isCapital) {
          lensNote = 'Creature Home — outer ring shows health (green ≥65%, amber 35–64%, red <35%)';
        } else if (colorVisible) {
          lensNote = 'Bold dark outline marks rival team border; dashed line separates teammates';
        } else {
          lensNote = 'Color shows family heritage only — each dark outline is one independent creature';
        }
      }

      let cta;
      if (this.activeBrush === 'inspect') {
        cta =
          this.selectedMemberId === ag.id
            ? 'Currently open in Glass Brain'
            : 'Click to open Glass Brain';
      } else if (brushMeta.mode === 'drop') {
        cta = `Click to ${brushMeta.shortName.toLowerCase()} · Right-click to inspect · Esc to exit`;
      } else {
        cta = `Drag to paint ${brushMeta.shortName} · Right-click to inspect · Esc to exit`;
      }

      html = `
        ${wrapBanner}
        <div class="tip-header">
          <span class="tip-swatch" style="background:${swatchColor}"></span>
          <strong class="tip-title">${esc(creatureName)}${esc(titleSuffix)}</strong>
          <span class="tip-coords tabular">(${tile.r}, ${tile.c})</span>
        </div>
        <div class="tip-sub">${esc(subText)}</div>
        <div class="tip-metrics tabular">${metrics.join('')}</div>
        ${tileEvHtml}
        <div class="tip-lens-note">${esc(lensNote)}</div>
        <div class="tip-cta">${esc(cta)}</div>
      `;
    } else {
      // Unclaimed land
      const isOasis = info ? info.terrain === 'oasis' : Number(fert) >= 1.35;
      const isDesert = info ? info.terrain === 'desert' : Number(fert) <= 0.65;
      const terrainTitle = isOasis
        ? 'Unclaimed Fertile Oasis'
        : isDesert
          ? 'Unclaimed Arid Desert'
          : 'Empty Land (Unclaimed)';
      const swatchBg = isOasis ? '#18382c' : isDesert ? '#33271a' : '#1e2730';
      const soilDesc = isOasis
        ? `Lush soil (${fert}× harvest) — unclaimed ground ready to be settled.`
        : isDesert
          ? `Dry barren soil (${fert}× harvest) — yields very little food.`
          : `Open ground (${fert}× harvest) — no creature owns this tile yet.`;

      let lensNote = info?.lensNote || '';
      if (this.lens === 'heat') {
        const churnPct = Math.round(((info?.churnNorm ?? frame.churn[idx] / 255) || 0) * 100);
        lensNote = `Border Heat: ${churnPct}% recent border activity here`;
      }

      const deathEv = this.renderer.getDeathAt?.(tile.r, tile.c);
      const emptyTileEvs = this.recentTileEvents.get(`${tile.r},${tile.c}`) || [];
      const deathHtml = deathEv
        ? `<div class="tip-event-note"><strong>✕ ${esc(deathEv.actor_name || `Creature #${deathEv.actor_id}`)} fell here</strong>${
            deathEv.cause_label ? ` (${esc(deathEv.cause_label)})` : ''
          }<br/>${esc(deathEv.summary || 'Died this round.')}</div>`
        : emptyTileEvs.length > 0 && emptyTileEvs[0]?.summary
          ? `<div class="tip-lens-note" style="color:#fde68a">This round: ${esc(emptyTileEvs[0].summary)}</div>`
          : '';

      const cta =
        this.activeBrush === 'inspect'
          ? deathEv
            ? `Click marker to open ${deathEv.actor_name || 'creature'}'s Autopsy in Glass Brain`
            : 'Hover or click any colored territory to inspect its creature'
          : brushMeta.mode === 'drop'
            ? `Click to ${brushMeta.shortName.toLowerCase()} here · Esc to return to Inspect`
            : `Drag to paint ${brushMeta.shortName} · Esc to return to Inspect`;

      html = `
        ${wrapBanner}
        <div class="tip-header">
          <span class="tip-swatch" style="background:${swatchBg}"></span>
          <strong class="tip-title">${esc(terrainTitle)}</strong>
          <span class="tip-coords tabular">(${tile.r}, ${tile.c})</span>
        </div>
        <div class="tip-sub">${esc(soilDesc)}</div>
        ${deathHtml}
        ${lensNote ? `<div class="tip-lens-note">${esc(lensNote)}</div>` : ''}
        <div class="tip-cta">${esc(cta)}</div>
      `;
    }

    tip.innerHTML = html;
    tip.classList.remove('hidden');

    // Measure actual tooltip dimensions & flip away from stage edges so it never clips
    const stageRect = $('canvasStage').getBoundingClientRect();
    const tipW = tip.offsetWidth || 260;
    const tipH = tip.offsetHeight || 100;
    const relX = pointer.clientX - stageRect.left;
    const relY = pointer.clientY - stageRect.top;

    let x = relX + 16;
    let y = relY + 16;
    if (x + tipW > stageRect.width - 8) {
      x = relX - tipW - 14;
    }
    if (y + tipH > stageRect.height - 8) {
      y = relY - tipH - 14;
    }
    x = Math.max(8, Math.min(stageRect.width - tipW - 8, x));
    y = Math.max(8, Math.min(stageRect.height - tipH - 8, y));
    tip.style.left = `${Math.round(x)}px`;
    tip.style.top = `${Math.round(y)}px`;
  }

  /* ============================ Glass Brain & Gene Splicer ============================ */

  async inspectMember(memberId, { silent = false, switchTab = !silent } = {}) {
    this.selectedMemberId = memberId;
    if (switchTab && this.rightTab !== 'inspector') {
      this._setRightTab('inspector');
    }
    this.renderer.setSelectedAgent(memberId);
    this.scatter.setSelectedAgent(memberId);

    try {
      const res = await fetch(`/api/inspect/${encodeURIComponent(memberId)}`, { cache: 'no-store' });
      if (!res.ok) {
        if (!silent) this.showToast('Creature is no longer on the island.', 'error');
        return;
      }
      const data = await res.json();
      this.inspectorData = data;
      this.lastInspectRefreshRound = this.latestFrame?.round ?? -1;
      this._renderGlassBrain(data);
    } catch {
      if (!silent) this.showToast('Could not load Glass Brain inspector.', 'error');
    }
  }

  clearInspector() {
    this.selectedMemberId = null;
    this.inspectorData = null;
    this.renderer.setSelectedAgent(null);
    this.renderer.setSelectedRelations?.(null);
    this.scatter.setSelectedAgent(null);
    $('brainEmpty').classList.remove('hidden');
    $('brainContent').classList.add('hidden');
    $('brainHeaderActions').classList.add('hidden');
  }

  _renderGlassBrain(d) {
    $('brainEmpty').classList.add('hidden');
    $('brainContent').classList.remove('hidden');
    $('brainHeaderActions').classList.remove('hidden');

    const colorVisible = this.latestFrame?.meta?.laws?.color_visible !== false;
    const displayRgb = harmonizeTeamRgb ? harmonizeTeamRgb(d.rgb) : d.rgb;

    const pill = $('brainTeamPill');
    pill.textContent = colorVisible
      ? d.coalition_name || `Team #${d.coalition_id ?? d.id}`
      : 'Independent';
    pill.title = colorVisible
      ? `Team banner: ${d.coalition_name || `Team #${d.coalition_id ?? d.id}`}`
      : 'Team Color Sight is OFF — creatures do not form color teams right now';
    pill.style.background = rgbCss(displayRgb);
    pill.style.color = contrastText(displayRgb);

    $('brainName').textContent = d.name || `Creature #${d.id}`;
    const status = $('brainStatus');
    const alive = d.alive !== false;
    status.textContent = alive ? 'Alive' : 'Deceased';
    status.classList.toggle('dead', !alive);
    $('btnFreezeSpecimen').disabled = !alive;

    $('brainLineage').textContent = `Gen ${d.generation ?? 0} • Age ${d.age ?? 0} • Children ${d.children_count ?? 0}`;

    // Age upkeep & combat margin visibility
    const upkeepRow = $('brainUpkeepRow');
    if (upkeepRow) {
      const upk = Number(d.upkeep_per_round);
      const margin = Number(d.combat_margin);
      if (Number.isFinite(upk)) {
        const cls = upk >= 40 ? 'danger' : upk >= 25 ? 'warn' : '';
        const marginChip = alive && Number.isFinite(margin)
          ? `<span class="upkeep-pill ${margin <= 35 ? 'danger' : margin <= 55 ? 'warn' : ''}" title="Combat damage this creature can absorb this round before mandatory upkeep kills them (before food healing runs)">Safe Combat Buffer ${margin.toFixed(0)} HP</span>`
          : '';
        upkeepRow.innerHTML = `
          <span class="upkeep-pill ${cls}" title="Mandatory age-based health deducted after combat and before food healing runs">Upkeep -${upk.toFixed(1)} HP/r</span>
          ${marginChip}
        `;
        upkeepRow.classList.remove('hidden');
      } else {
        upkeepRow.classList.add('hidden');
      }
    }

    // Structured Autopsy Card for Deceased Creatures
    const autopsyEl = $('brainAutopsy');
    if (autopsyEl) {
      const dr = d.death_record;
      if (!alive && dr) {
        const chips = [];
        if (Number.isFinite(Number(dr.vit_start))) chips.push(`<span class="wf-chip">Start ${Number(dr.vit_start).toFixed(0)} HP</span>`);
        if (Number(dr.combat_damage_taken) > 0) chips.push(`<span class="wf-chip neg">Raided -${Number(dr.combat_damage_taken).toFixed(1)}</span>`);
        if (Number(dr.raid_self_damage) > 0) chips.push(`<span class="wf-chip neg">Recoil -${Number(dr.raid_self_damage).toFixed(1)}</span>`);
        if (Number(dr.upkeep) > 0 && dr.cause !== 'combat_killed' && dr.cause !== 'combat_recoil') {
          chips.push(`<span class="wf-chip warn">Upkeep -${Number(dr.upkeep).toFixed(1)}</span>`);
        }
        if (Number(dr.cargo_left) > 0) chips.push(`<span class="wf-chip">Unused food ${Math.round(Number(dr.cargo_left))}</span>`);
        if (Number(dr.land_lost) > 0) chips.push(`<span class="wf-chip">${dr.land_lost} tiles lost</span>`);

        const canReplayDeath =
          this.replayBounds &&
          typeof dr.round === 'number' &&
          dr.round >= this.replayBounds.min &&
          dr.round <= this.replayBounds.max;

        autopsyEl.innerHTML = `
          <div class="autopsy-head">
            <span class="autopsy-title">✕ ${esc(dr.cause_label || 'Deceased')}</span>
            <span class="autopsy-round tabular">Round ${esc(dr.round ?? '?')}</span>
          </div>
          <div class="autopsy-detail">${esc(dr.detail || 'Died on the island.')}</div>
          <div class="autopsy-waterfall tabular">${chips.join('')}</div>
          <div class="autopsy-actions">
            ${canReplayDeath ? `<button type="button" class="btn btn-primary btn-xs" data-autopsy-replay="${dr.round}">Replay R${dr.round}</button>` : ''}
            <button type="button" class="btn btn-ghost btn-xs" data-autopsy-trace="${d.id}">Trace ${esc(d.name || 'Creature')} →</button>
          </div>
        `;
        autopsyEl.classList.remove('hidden');
        autopsyEl.onclick = (e) => {
          const repBtn = e.target.closest('[data-autopsy-replay]');
          if (repBtn) {
            const rTarget = Number(repBtn.dataset.autopsyReplay);
            if (Number.isFinite(rTarget)) {
              this.seekReplay(rTarget);
              if (Array.isArray(dr.pos) && dr.pos.length >= 2) {
                this.renderer.triggerBeacon(dr.pos[0], dr.pos[1], [244, 63, 94]);
              }
            }
            return;
          }
          const trBtn = e.target.closest('[data-autopsy-trace]');
          if (trBtn) {
            this.openTrace({ scope: 'all', memberId: d.id });
          }
        };
      } else {
        autopsyEl.classList.add('hidden');
        autopsyEl.innerHTML = '';
      }
    }

    const vit = Number(d.vitality) || 0;
    $('brainVitality').textContent = `${vit.toFixed(0)}%`;
    $('brainVitalityBar').style.width = `${Math.max(0, Math.min(100, vit))}%`;
    $('brainCargo').textContent = (Number(d.cargo) || 0).toFixed(1);
    $('brainLand').textContent = String(d.land_num ?? 0);
    $('brainFertility').textContent = `${(Number(d.avg_tile_fertility) || 1).toFixed(2)}×`;

    // 5 Personality Bars
    const bars = d.personality_bars || {};
    const barDefs = [
      { key: 'aggression', label: 'Aggression', color: '#f43f5e' },
      { key: 'generosity', label: 'Generosity', color: '#10b981' },
      { key: 'open_borders', label: 'Open Borders', color: '#38bdf8' },
      { key: 'land_sharing', label: 'Land Sharing', color: '#f59e0b' },
      { key: 'family', label: 'Family', color: '#a78bfa' },
    ];
    $('personalityBars').innerHTML = barDefs
      .map((b) => {
        const pct = Math.round(Math.max(0, Math.min(1, Number(bars[b.key]) || 0)) * 100);
        return `
          <div class="trait-row">
            <span>${b.label}</span>
            <div class="trait-track"><div class="trait-fill" style="width:${pct}%;background:${b.color}"></div></div>
            <span class="tabular" style="text-align:right;color:var(--text-secondary)">${pct}%</span>
          </div>
        `;
      })
      .join('');

    // Latest Decisions (concise single-row tabs)
    const decisions = d.last_decisions || {};
    const decKeys = Object.keys(decisions);
    if (decKeys.length > 0 && !decisions[this.selectedDecisionTab]) {
      this.selectedDecisionTab = decKeys[0];
    }

    const tabsEl = $('decisionTabs');
    tabsEl.innerHTML = decKeys
      .map((k) => {
        const active = k === this.selectedDecisionTab ? 'active' : '';
        const fullLbl = decisions[k]?.action_label || ACTION_LABELS[k] || k;
        const shortLbl = ACTION_TAB_LABELS[k] || fullLbl;
        return `<button class="dec-tab ${active}" data-action="${esc(k)}" title="${esc(fullLbl)}">${esc(shortLbl)}</button>`;
      })
      .join('');
    tabsEl.onclick = (e) => {
      const btn = e.target.closest('.dec-tab');
      if (!btn) return;
      this.selectedDecisionTab = btn.dataset.action;
      this._renderDecisionDetail(decisions[this.selectedDecisionTab]);
      for (const b of tabsEl.querySelectorAll('.dec-tab')) {
        b.classList.toggle('active', b === btn);
      }
    };

    this._renderDecisionDetail(decisions[this.selectedDecisionTab]);

    // Ego Network + On-Canvas Ally/Grudge Links
    const cleared = d.ego_links?.cleared || [];
    const grudges = d.ego_links?.grudges || [];

    this.renderer.setSelectedRelations?.({
      clearedIds: cleared.map((f) => f.id).filter((id) => Number.isFinite(id)),
      grudgeIds: grudges.map((g) => g.id).filter((id) => Number.isFinite(id)),
    });

    const clearedEl = $('egoCleared');
    clearedEl.innerHTML =
      cleared.length === 0
        ? '<span class="micro-copy">None yet</span>'
        : cleared
            .slice(0, 8)
            .map((f) => {
              const dotRgb = harmonizeTeamRgb ? harmonizeTeamRgb(f.rgb) : f.rgb;
              return `<button class="ego-chip" data-member-id="${f.id}" title="Click to inspect open-border friend ${esc(f.name || `#${f.id}`)}">
                  <span class="ego-dot" style="background:${rgbCss(dotRgb)}"></span>
                  <span>${esc(f.name || `#${f.id}`)}</span>
                </button>`;
            })
            .join('');

    const grudgesEl = $('egoGrudges');
    grudgesEl.innerHTML =
      grudges.length === 0
        ? '<span class="micro-copy">None yet</span>'
        : grudges
            .slice(0, 8)
            .map(
              (g) =>
                `<button class="ego-chip" data-member-id="${g.id}" title="Click to inspect rival ${esc(g.name || `#${g.id}`)}">
                  <span class="ego-dot" style="background:#f43f5e"></span>
                  <span>${esc(g.name || `#${g.id}`)} (${Math.round(g.amount || 0)})</span>
                </button>`
            )
            .join('');

    const onEgoClick = (e) => {
      const chip = e.target.closest('.ego-chip');
      if (!chip) return;
      const mid = parseInt(chip.dataset.memberId, 10);
      if (Number.isFinite(mid)) {
        this.inspectMember(mid);
        const ag = (this.latestFrame?.meta?.agents || []).find((a) => a.id === mid);
        if (ag?.pos) {
          this.renderer.triggerBeacon(ag.pos[0], ag.pos[1], ag.rgb || [56, 189, 248]);
        }
      }
    };
    clearedEl.onclick = onEgoClick;
    grudgesEl.onclick = onEgoClick;

    // Recent Round-by-Round Health & Activity Log
    const histBlock = $('brainHistoryBlock');
    const histList = $('brainRoundHistory');
    const rHist = Array.isArray(d.round_history) ? d.round_history.slice(0, 8) : [];
    if (histBlock && histList) {
      if (rHist.length === 0) {
        histBlock.classList.add('hidden');
        histList.innerHTML = '';
      } else {
        histBlock.classList.remove('hidden');
        histList.innerHTML = rHist
          .map((row) => {
            const dmg = Number(row.combat_taken || 0) + Number(row.raid_self_damage || 0);
            const tagParts = [];
            if (row.died) tagParts.push('Died');
            else if (row.born) tagParts.push('Born');
            if (dmg > 0.1) tagParts.push(`-${dmg.toFixed(0)} fight`);
            if (Number(row.recovered) > 0.1) tagParts.push(`+${Number(row.recovered).toFixed(0)} heal`);
            const hpStr = `${Math.round(row.vit_start)}→${Math.round(row.min_vit)}→${Math.round(row.vit_end)} HP`;
            return `
              <button type="button" class="brain-hist-row ${row.died ? 'is-dead' : ''}" data-round="${row.round}" title="Click to jump Replay & Trace to Round ${row.round}">
                <span class="brain-hist-r tabular">R${row.round}</span>
                <span class="brain-hist-hp tabular">${esc(hpStr)}</span>
                <span class="brain-hist-tag tabular">${esc(tagParts.join(' · ') || `-${Math.round(row.upkeep)} upk`)}</span>
              </button>
            `;
          })
          .join('');
        histList.onclick = (e) => {
          const btn = e.target.closest('.brain-hist-row');
          if (!btn) return;
          const rNum = Number(btn.dataset.round);
          if (!Number.isFinite(rNum)) return;
          if (this.replayBounds && rNum >= this.replayBounds.min && rNum <= this.replayBounds.max) {
            this.seekReplay(rNum);
          }
          this.openTrace({ scope: 'round', memberId: d.id, round: rNum });
        };
      }
    }

    // Live Gene Splicer
    this._renderGeneSplicer(d.id, d.editable_genes || [], alive);
  }

  _renderDecisionDetail(dec) {
    const sumEl = $('decisionSummary');
    const listEl = $('decisionReasons');
    if (!dec) {
      sumEl.innerHTML = '<span>No recent decision recorded yet.</span>';
      listEl.innerHTML = '';
      return;
    }

    const target = dec.target_name ? `toward <strong>${esc(dec.target_name)}</strong>` : '';
    const score = (Number(dec.score) || 0).toFixed(2);
    const thresh = (Number(dec.threshold) || 1).toFixed(2);
    const verdict = dec.fired
      ? '<span class="verdict-pill verdict-yes">Acted</span>'
      : '<span class="verdict-pill verdict-no">Held Back</span>';

    sumEl.innerHTML = `<span>Score <strong class="tabular">${score}</strong> / ${thresh} ${target}</span>${verdict}`;

    const reasons = (dec.top_reasons || []).slice(0, 5);
    if (reasons.length === 0) {
      listEl.innerHTML = '<span class="micro-copy">Driven by baseline instincts.</span>';
      return;
    }

    const maxAbs = Math.max(0.2, ...reasons.map((r) => Math.abs(Number(r.contribution) || 0)));
    listEl.innerHTML = reasons
      .map((r) => {
        const c = Number(r.contribution) || 0;
        const pct = Math.min(50, Math.round((Math.abs(c) / maxAbs) * 50));
        const pos = c >= 0;
        const barStyle = pos ? `left:50%;width:${pct}%` : `left:${50 - pct}%;width:${pct}%`;
        const label = r.label || INPUT_LABELS_FALLBACK[r.input] || 'Local cue';
        return `
          <div class="reason-row" title="Weight ${(Number(r.weight) || 0).toFixed(2)} × Signal ${(Number(r.value) || 0).toFixed(2)}">
            <span class="reason-label">${esc(label)}</span>
            <div class="reason-bar-track">
              <div class="reason-bar-mid"></div>
              <div class="reason-bar-fill ${pos ? 'reason-pos' : 'reason-neg'}" style="${barStyle}"></div>
            </div>
            <span class="reason-num tabular ${pos ? 'num-pos' : 'num-neg'}">${pos ? '+' : ''}${c.toFixed(2)}</span>
          </div>
        `;
      })
      .join('');
  }

  _renderGeneSplicer(memberId, genes, alive) {
    const container = $('geneSplicerList');
    // Skip re-rendering while user is actively dragging a splicer slider
    if (container.contains(document.activeElement)) return;

    if (!Array.isArray(genes) || genes.length === 0) {
      container.innerHTML = '<span class="micro-copy">No editable instincts available.</span>';
      return;
    }

    container.innerHTML = genes
      .map((g, idx) => {
        const actionLabel = g.action_label || ACTION_LABELS[g.action] || g.action;
        const cueLabel = g.label || INPUT_LABELS_FALLBACK[g.input] || 'Instinct';
        const val = Number(g.value) || 0;
        const min = g.min ?? -1;
        const max = g.max ?? 1;
        return `
          <div class="splicer-item">
            <div class="splicer-item-head">
              <span><strong>${esc(actionLabel)}</strong> · ${esc(cueLabel)}</span>
              <span class="tabular splicer-val" data-idx="${idx}">${val.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="${min}"
              max="${max}"
              step="0.05"
              value="${val}"
              ${alive ? '' : 'disabled'}
              data-action="${esc(g.action)}"
              data-input-name="${esc(g.input)}"
              data-idx="${idx}"
            />
          </div>
        `;
      })
      .join('');

    container.oninput = (e) => {
      const slider = e.target;
      if (slider.tagName !== 'INPUT') return;
      const val = Number(slider.value);
      const valLabel = container.querySelector(`.splicer-val[data-idx="${slider.dataset.idx}"]`);
      if (valLabel) valLabel.textContent = val.toFixed(2);

      const action = slider.dataset.action;
      const inputName = slider.dataset.inputName;
      clearTimeout(this.spliceTimer);
      this.spliceTimer = setTimeout(() => this._spliceGene(memberId, action, inputName, val), 70);
    };
  }

  async _spliceGene(memberId, action, inputName, value) {
    try {
      const res = await fetch('/api/splice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          member_id: memberId,
          action,
          input_name: inputName,
          value,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.inspector) {
          this.inspectorData = data.inspector;
          this._renderGlassBrain(data.inspector);
        }
        if (!this.wsConnected) await this.fetchBinaryFrame();
      }
    } catch {
      this.showToast('Gene splice failed.', 'error');
    }
  }

  /* ============================ Specimen Freezer & Arena ============================ */

  async refreshFreezer() {
    try {
      const res = await fetch('/api/freezer', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      this.freezer = Array.isArray(data) ? data : data.specimens || [];
      this._renderFreezer();
    } catch {
      // Ignore transient error
    }
  }

  async freezeCurrentSpecimen() {
    if (this.selectedMemberId === null) return;
    const label = this.inspectorData?.name || `Creature #${this.selectedMemberId}`;
    try {
      const res = await fetch('/api/freezer/freeze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ member_id: this.selectedMemberId, label }),
      });
      if (!res.ok) {
        this.showToast('Could not freeze this creature.', 'error');
        return;
      }
      await this.refreshFreezer();
      this._setDockTab('tools');
      this.showToast(`Froze ${label} in Specimen Freezer!`, 'success');
    } catch {
      this.showToast('Freeze request failed.', 'error');
    }
  }

  async dropFrozenSpecimen(specimenId, r, c) {
    try {
      const res = await fetch('/api/freezer/drop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ specimen_id: specimenId, r, c }),
      });
      if (res.ok) {
        const data = await res.json();
        if (!this.wsConnected) await this.fetchBinaryFrame();
        if (typeof data.member_id === 'number') {
          this.inspectMember(data.member_id, { silent: true });
        }
      }
    } catch {
      this.showToast('Could not drop specimen here.', 'error');
    }
  }

  async deleteSpecimen(specimenId) {
    try {
      await fetch(`/api/freezer/${encodeURIComponent(specimenId)}`, { method: 'DELETE' });
      if (this.armedSpecimenId === specimenId) {
        this.setBrush('inspect');
      }
      await this.refreshFreezer();
    } catch {
      this.showToast('Could not delete specimen.', 'error');
    }
  }

  async launchChampionsArena() {
    if (this.freezer.length < 2) {
      this.showToast('Freeze at least 2 creatures to stage an arena.', 'error');
      return;
    }
    const ids = this.freezer.slice(0, 4).map((s) => s.id || s.specimen_id);
    const seed = parseInt($('seedInput').value, 10) || 42;
    this.exitReplayMode(false);
    this._resetVisualState();

    try {
      const res = await fetch('/api/freezer/arena', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          specimen_ids: ids,
          rows: 20,
          cols: 20,
          copies_each: 4,
          seed,
        }),
      });
      if (res.ok) {
        this.showToast(`Champions Arena live with ${ids.length} lineages!`, 'success');
        await this.fetchBinaryFrame();
      } else {
        this.showToast('Could not launch Champions Arena.', 'error');
      }
    } catch {
      this.showToast('Champions Arena request failed.', 'error');
    }
  }

  _renderFreezer() {
    const list = $('freezerList');
    $('freezerCount').textContent = String(this.freezer.length);
    $('btnChampionsArena').disabled = this.freezer.length < 2;

    if (this.freezer.length === 0) {
      list.innerHTML =
        '<div class="empty-note">No frozen creatures yet. Click a creature on the map and press Freeze Specimen.</div>';
      return;
    }

    list.innerHTML = this.freezer
      .map((sp) => {
        const id = sp.id || sp.specimen_id;
        const armed = this.activeBrush === 'drop_specimen' && this.armedSpecimenId === id;
        const bars = sp.personality_bars || {};
        const agg = Math.round((bars.aggression || 0) * 100);
        const gen = Math.round((bars.generosity || 0) * 100);
        const open = Math.round((bars.open_borders || 0) * 100);
        const title = sp.label || sp.name || 'Saved Creature';
        const swatchRgb = harmonizeTeamRgb ? harmonizeTeamRgb(sp.rgb) : sp.rgb;
        return `
          <div class="specimen-card ${armed ? 'armed' : ''}" data-spec-id="${esc(id)}" title="Click to arm Drop Specimen brush">
            <div class="specimen-top">
              <div class="specimen-title">
                <span class="specimen-swatch" style="background:${rgbCss(swatchRgb)}"></span>
                <span>${esc(title)}</span>
              </div>
              <button class="specimen-del" data-del-id="${esc(id)}" title="Remove specimen">×</button>
            </div>
            <div class="specimen-meta tabular">Gen ${sp.generation ?? 0} • Tiles ${sp.land_num ?? 0} • R${sp.origin_round ?? 0}</div>
            <div class="specimen-bars">
              <div class="spec-mini">Raid
                <div class="spec-track"><div class="spec-fill" style="width:${agg}%;background:#f43f5e"></div></div>
              </div>
              <div class="spec-mini">Gift
                <div class="spec-track"><div class="spec-fill" style="width:${gen}%;background:#10b981"></div></div>
              </div>
              <div class="spec-mini">Open
                <div class="spec-track"><div class="spec-fill" style="width:${open}%;background:#38bdf8"></div></div>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    list.onclick = (e) => {
      const del = e.target.closest('.specimen-del');
      if (del) {
        e.stopPropagation();
        this.deleteSpecimen(del.dataset.delId);
        return;
      }
      const card = e.target.closest('.specimen-card');
      if (!card) return;
      const specId = card.dataset.specId;
      if (this.activeBrush === 'drop_specimen' && this.armedSpecimenId === specId) {
        this.setBrush('inspect');
      } else {
        this.setBrush('drop_specimen', specId);
      }
    };
  }

  /* ============================ Chronicle & Instant Replay ============================ */

  _renderChronicle(entries) {
    const feed = $('chronicleFeed');
    if (!Array.isArray(entries) || entries.length === 0) {
      if (this.lastChronicleSig !== 'empty') {
        this.lastChronicleSig = 'empty';
        feed.innerHTML =
          '<span class="chronicle-empty">Press Play or Step to watch empires rise, open silk roads, and fracture from within.</span>';
      }
      return;
    }

    const recent = entries.slice(-14).reverse();
    const sig = recent.map((c) => c.id || `${c.round}:${c.headline}`).join('|');
    if (sig === this.lastChronicleSig) return;
    this.lastChronicleSig = sig;

    feed.innerHTML = recent
      .map((item, idx) => {
        const kindClass = `kind-${esc(item.kind || 'event')}`;
        const dotColor = rgbCss(item.rgb || [250, 204, 21]);
        return `
          <button class="chronicle-chip ${kindClass}" data-idx="${idx}" title="${esc(item.detail || item.headline)}">
            <span class="ego-dot" style="background:${dotColor}"></span>
            <span class="chronicle-round tabular">R${item.round ?? 0}</span>
            <span>${esc(item.headline)}</span>
          </button>
        `;
      })
      .join('');

    feed.onclick = (e) => {
      const chip = e.target.closest('.chronicle-chip');
      if (!chip) return;
      const item = recent[Number(chip.dataset.idx)];
      if (!item) return;

      if (Array.isArray(item.pos) && item.pos.length >= 2) {
        this.renderer.triggerBeacon(item.pos[0], item.pos[1], item.rgb || [250, 204, 21]);
      }
      if (typeof item.actor_id === 'number' && item.actor_id >= 0) {
        this.inspectMember(item.actor_id, { silent: true });
      }
      if (
        this.replayBounds &&
        typeof item.round === 'number' &&
        item.round >= this.replayBounds.min &&
        item.round <= this.replayBounds.max
      ) {
        this.seekReplay(item.round);
      }
    };
  }

  _cacheReplayFrame(frame) {
    if (!frame || typeof frame.round !== 'number') return;
    this.replayFrameCache.delete(frame.round);
    this.replayFrameCache.set(frame.round, frame);
    while (this.replayFrameCache.size > 40) {
      const oldestKey = this.replayFrameCache.keys().next().value;
      this.replayFrameCache.delete(oldestKey);
    }
  }

  _setReplayLiveButtonActive(active) {
    const btn = $('btnReplayLive');
    if (!btn) return;
    btn.classList.toggle('is-inactive', !active);
    btn.disabled = !active;
    btn.setAttribute('aria-hidden', String(!active));
  }

  _updateReplaySlider(availableRounds, currentRound, { isReplay = false } = {}) {
    const slider = $('replaySlider');
    const label = $('replayRoundLabel');

    if (isReplay) {
      // Never overwrite live slider bounds with the historical snapshot's past replay range.
      const strRound = String(currentRound);
      if (slider.value !== strRound) slider.value = strRound;
      const txt = `R${currentRound}`;
      if (label.textContent !== txt) label.textContent = txt;
      this._syncReplayStepButtons(currentRound);
      return;
    }

    if (Array.isArray(availableRounds) && availableRounds.length > 0) {
      const min = Math.min(...availableRounds);
      const max = Math.max(...availableRounds);
      this.replayBounds = { min, max };
      const strMin = String(min);
      const strMax = String(max);
      if (slider.min !== strMin) slider.min = strMin;
      if (slider.max !== strMax) slider.max = strMax;
      slider.disabled = max <= min;
      if (!this.isReplayMode) {
        if (slider.value !== strMax) slider.value = strMax;
        if (label.textContent !== 'Live') label.textContent = 'Live';
      } else if (this.replayRound !== null) {
        const clamped = Math.max(min, Math.min(max, this.replayRound));
        this.replayRound = clamped;
        const strClamped = String(clamped);
        if (slider.value !== strClamped) slider.value = strClamped;
        const txt = `R${clamped}`;
        if (label.textContent !== txt) label.textContent = txt;
      }
    } else if (!this.isReplayMode) {
      slider.disabled = true;
      const txt = `R${currentRound}`;
      if (label.textContent !== txt) label.textContent = txt;
    }
    this._syncReplayStepButtons(this.isReplayMode ? this.replayRound : currentRound);
  }

  _syncReplayStepButtons(currentRound) {
    const prevBtn = $('btnReplayPrev');
    const nextBtn = $('btnReplayNext');
    const tPrev = $('btnTracePrev');
    const tNext = $('btnTraceNext');
    const tLive = $('btnTraceLive');
    const bounds = this.replayBounds;
    const cur = Number(currentRound);
    const canPrev = Boolean(bounds && Number.isFinite(cur) && cur > bounds.min);
    const canNext = Boolean(bounds && Number.isFinite(cur) && cur < bounds.max);
    if (prevBtn) prevBtn.disabled = !canPrev;
    if (nextBtn) nextBtn.disabled = !canNext;
    if (tPrev) tPrev.disabled = !canPrev;
    if (tNext) tNext.disabled = !canNext;
    if (tLive) tLive.classList.toggle('hidden', !this.isReplayMode);
  }

  stepReplay(delta) {
    const bounds = this.replayBounds;
    if (!bounds || bounds.max <= bounds.min) return;
    const base = this.isReplayMode && this.replayRound !== null
      ? this.replayRound
      : (this.latestFrame?.round ?? bounds.max);
    const target = Math.max(bounds.min, Math.min(bounds.max, base + delta));
    if (target === base) return;
    if (target >= bounds.max && this.isReplayMode) {
      this.exitReplayMode(true);
      return;
    }
    this.seekReplay(target);
  }

  /* ============================ Forensic Round Trace Panel ============================ */

  _setRightTab(tab) {
    const resolved = tab === 'trace' ? 'trace' : 'inspector';
    this.rightTab = resolved;
    const isTrace = resolved === 'trace';
    $('rightTabInspector')?.classList.toggle('active', !isTrace);
    $('rightTabTrace')?.classList.toggle('active', isTrace);
    $('rightTabInspector')?.setAttribute('aria-selected', String(!isTrace));
    $('rightTabTrace')?.setAttribute('aria-selected', String(isTrace));
    $('rightPanelInspector')?.classList.toggle('hidden', isTrace);
    $('rightPanelTrace')?.classList.toggle('hidden', !isTrace);

    if (isTrace) {
      this.lastTraceRefreshRound = this.latestFrame?.round ?? -1;
      this.refreshTrace({ refreshRoster: true });
    } else {
      this.renderer.setHighlightedEvent?.(null);
      requestAnimationFrame(() => {
        this.muller.resize();
        this.scatter.resize();
      });
    }
  }

  openTrace({ scope = null, memberId = undefined, filter = null, round = null } = {}) {
    if (scope === 'round' || scope === 'all') {
      this.traceScope = scope;
    }
    if (memberId !== undefined) {
      this.traceMemberId = memberId === null ? null : Number(memberId);
    }
    if (filter) {
      this.traceFilter = filter;
    }
    this._syncTraceScopeButtons();
    this._setRightTab('trace');
    if (round !== null && Number.isFinite(Number(round))) {
      this.refreshTrace({ refreshRoster: true, explicitRound: Number(round) });
    } else {
      this.refreshTrace({ refreshRoster: true });
    }
  }

  _syncTraceScopeButtons() {
    $('traceScopeRound')?.classList.toggle('active', this.traceScope === 'round');
    $('traceScopeAll')?.classList.toggle('active', this.traceScope === 'all');
    const navRow = $('btnTracePrev')?.closest('.trace-nav-row');
    if (navRow) {
      navRow.classList.toggle('hidden', this.traceScope === 'all');
    }
  }

  _updateTraceIndicators(frame) {
    const events = frame?.meta?.events || [];
    const deaths = events.filter((e) => e && e.type === 'death').length;
    const total = Number.isFinite(frame?.meta?.total_round_events)
      ? frame.meta.total_round_events
      : events.length;

    const badge = $('traceTabBadge');
    if (badge) {
      if (deaths > 0) {
        badge.textContent = `${deaths} ✕`;
        badge.classList.remove('hidden');
      } else if (total > 0) {
        badge.textContent = String(total);
        badge.classList.remove('hidden');
      } else {
        badge.classList.add('hidden');
      }
    }

    const openBtn = $('btnOpenTrace');
    const openCount = $('openTraceCount');
    if (openBtn && openCount) {
      openBtn.classList.toggle('has-deaths', deaths > 0);
      if (deaths > 0) {
        openCount.textContent = `${deaths} died`;
        openCount.classList.remove('hidden');
      } else if (total > 0) {
        openCount.textContent = String(total);
        openCount.classList.remove('hidden');
      } else {
        openCount.classList.add('hidden');
      }
    }
  }

  async refreshRoster() {
    try {
      const res = await fetch('/api/members', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      const members = Array.isArray(data.members) ? data.members : [];
      this.memberRoster = members;
      this.lastRosterRefreshRound = this.latestFrame?.round ?? -1;
      this._renderRosterSelect();
    } catch {
      // Ignore transient roster error
    }
  }

  _renderRosterSelect() {
    const sel = $('traceMemberSelect');
    if (!sel) return;
    const currentVal = this.traceMemberId === null ? '' : String(this.traceMemberId);
    const living = this.memberRoster.filter((m) => m.alive);
    const dead = this.memberRoster.filter((m) => !m.alive);

    let html = `<option value="">All Creatures (${living.length} living, ${dead.length} fallen)</option>`;
    if (living.length > 0) {
      html += `<optgroup label="Living (${living.length})">`;
      html += living
        .map(
          (m) =>
            `<option value="${m.id}">${esc(m.name)} — ${m.land_num} tiles · Age ${m.age} · ${Math.round(m.vitality)}% HP</option>`
        )
        .join('');
      html += '</optgroup>';
    }
    if (dead.length > 0) {
      html += `<optgroup label="Fallen (${dead.length})">`;
      html += dead
        .map(
          (m) =>
            `<option value="${m.id}">✕ ${esc(m.name)} — R${m.death_round ?? '?'} (${esc(m.death_cause_label || 'Deceased')})</option>`
        )
        .join('');
      html += '</optgroup>';
    }
    sel.innerHTML = html;
    sel.value = currentVal;
  }

  async refreshTrace({ refreshRoster = false, explicitRound = null } = {}) {
    if (refreshRoster || this.memberRoster.length === 0 || (this.latestFrame?.round ?? -1) !== this.lastRosterRefreshRound) {
      this.refreshRoster();
    }
    const seq = ++this.traceFetchSeq;
    const params = new URLSearchParams();
    const targetRound =
      explicitRound !== null
        ? explicitRound
        : this.isReplayMode && this.replayRound !== null
          ? this.replayRound
          : (this.latestFrame?.round ?? 0);

    if (this.traceScope === 'round') {
      params.set('round', String(targetRound));
    } else {
      params.set('limit', '250');
    }
    if (this.traceMemberId !== null && Number.isFinite(this.traceMemberId)) {
      params.set('member_id', String(this.traceMemberId));
    }
    const filterSpec = TRACE_FILTER_SPECS.find((f) => f.id === this.traceFilter);
    if (filterSpec && Array.isArray(filterSpec.types)) {
      params.set('types', filterSpec.types.join(','));
    }

    try {
      const res = await fetch(`/api/history?${params.toString()}`, { cache: 'no-store' });
      if (!res.ok || seq !== this.traceFetchSeq) return;
      const data = await res.json();
      if (seq !== this.traceFetchSeq) return;
      this.traceData = data;
      this._renderTrace(data, targetRound);
    } catch {
      // Ignore transient fetch errors
    }
  }

  _renderTrace(data, targetRound) {
    this._syncTraceScopeButtons();
    const titleEl = $('traceRoundTitle');
    if (titleEl) {
      if (data.mode === 'round') {
        const r = Number(data.round ?? targetRound);
        titleEl.textContent = r > 0 ? `Round ${r} (${r - 1} → ${r})` : 'Round 0 (Start)';
      } else {
        const range = data.available_rounds;
        titleEl.textContent =
          Array.isArray(range) && range.length === 2
            ? `All History (R${range[0]}–R${range[1]})`
            : 'All History';
      }
    }
    this._syncReplayStepButtons(targetRound);

    // Filter chips with live counts
    const counts = data.counts || {};
    const totalCount = Object.values(counts).reduce((acc, v) => acc + Number(v || 0), 0);
    const filterRow = $('traceFilterRow');
    if (filterRow) {
      filterRow.innerHTML = TRACE_FILTER_SPECS.map((sp) => {
        const cnt = sp.types
          ? sp.types.reduce((acc, t) => acc + Number(counts[t] || 0), 0)
          : totalCount;
        const active = this.traceFilter === sp.id ? 'active' : '';
        const deathCls = sp.id === 'death' ? `chip-death ${cnt > 0 ? 'has-count' : ''}` : '';
        return `<button type="button" class="trace-filter-chip ${active} ${deathCls}" data-filter="${sp.id}">${sp.label} <span class="tabular">${cnt}</span></button>`;
      }).join('');
      filterRow.onclick = (e) => {
        const btn = e.target.closest('.trace-filter-chip');
        if (!btn) return;
        this.traceFilter = btn.dataset.filter || 'all';
        this.refreshTrace();
      };
    }

    // Round digest banner
    const digestEl = $('traceDigest');
    if (digestEl) {
      if (data.mode === 'round') {
        const seasonPct = Math.round((Number(data.season_multiplier) || 1) * 100);
        digestEl.textContent = data.found
          ? `${data.digest || 'Quiet round'} · Harvest ${seasonPct}%`
          : data.digest || 'No events recorded for this round.';
      } else {
        const evN = Array.isArray(data.events) ? data.events.length : 0;
        const mInfo =
          this.traceMemberId !== null
            ? this.memberRoster.find((m) => m.id === this.traceMemberId)?.name || `Creature #${this.traceMemberId}`
            : 'all creatures';
        digestEl.textContent = `Showing ${evN} newest event${evN === 1 ? '' : 's'} for ${mInfo}. Click any row to jump & highlight.`;
      }
    }

    // Death highlight cards at top (in Round mode)
    const deathsBox = $('traceDeathsBox');
    const roundDeaths = data.mode === 'round' && Array.isArray(data.deaths) ? data.deaths : [];
    if (deathsBox) {
      if (roundDeaths.length > 0 && (this.traceFilter === 'all' || this.traceFilter === 'death')) {
        deathsBox.classList.remove('hidden');
        deathsBox.innerHTML = roundDeaths
          .map((d) => {
            const name = d.actor_name || `Creature #${d.actor_id}`;
            return `
              <div class="autopsy-card">
                <div class="autopsy-head">
                  <span class="autopsy-title">✕ ${esc(name)} — ${esc(d.cause_label || 'Died')}</span>
                  <button type="button" class="btn btn-ghost btn-xs" data-inspect-id="${d.actor_id}">Autopsy</button>
                </div>
                <div class="autopsy-detail">${esc(d.summary || '')}</div>
              </div>
            `;
          })
          .join('');
        deathsBox.onclick = (e) => {
          const btn = e.target.closest('[data-inspect-id]');
          if (!btn) return;
          const mid = Number(btn.dataset.inspectId);
          if (Number.isFinite(mid)) {
            this._setRightTab('inspector');
            this.inspectMember(mid);
          }
        };
      } else {
        deathsBox.classList.add('hidden');
        deathsBox.innerHTML = '';
      }
    }

    // Event feed (capped to keep DOM snappy on busy rounds)
    const listEl = $('traceEventList');
    const events = Array.isArray(data.events) ? data.events : [];
    const MAX_TRACE_ROWS = 250;
    const visibleEvents = events.length > MAX_TRACE_ROWS ? events.slice(0, MAX_TRACE_ROWS) : events;
    this.traceEventsRendered = visibleEvents;
    if (listEl) {
      if (visibleEvents.length === 0) {
        listEl.innerHTML = '<div class="empty-note">No matching events for this filter.</div>';
      } else {
        const overflowNote =
          events.length > MAX_TRACE_ROWS
            ? `<div class="empty-note">Showing first ${MAX_TRACE_ROWS} of ${events.length} events — filter by type or creature above to narrow.</div>`
            : '';
        listEl.innerHTML =
          visibleEvents
            .map((ev, idx) => this._formatTraceEventHtml(ev, idx, data.mode === 'timeline'))
            .join('') + overflowNote;

        listEl.onmouseover = (e) => {
          const row = e.target.closest('.trace-ev-row');
          if (!row) return;
          const ev = this.traceEventsRendered[Number(row.dataset.evIdx)];
          if (ev) this.renderer.setHighlightedEvent?.(ev);
        };
        listEl.onmouseleave = () => {
          this.renderer.setHighlightedEvent?.(null);
        };
        listEl.onclick = (e) => {
          const actorBtn = e.target.closest('.ev-actor-link');
          if (actorBtn) {
            e.stopPropagation();
            const mid = Number(actorBtn.dataset.memberId);
            if (Number.isFinite(mid)) {
              this._setRightTab('inspector');
              this.inspectMember(mid);
            }
            return;
          }
          const rBtn = e.target.closest('.ev-round-btn');
          if (rBtn) {
            e.stopPropagation();
            const rNum = Number(rBtn.dataset.round);
            if (Number.isFinite(rNum)) {
              this.traceScope = 'round';
              this._syncTraceScopeButtons();
              if (this.replayBounds && rNum >= this.replayBounds.min && rNum <= this.replayBounds.max) {
                this.seekReplay(rNum);
              }
              this.refreshTrace({ explicitRound: rNum });
            }
            return;
          }
          const row = e.target.closest('.trace-ev-row');
          if (!row) return;
          const ev = this.traceEventsRendered[Number(row.dataset.evIdx)];
          if (!ev) return;
          if (data.mode === 'timeline' && typeof ev.round === 'number') {
            if (this.replayBounds && ev.round >= this.replayBounds.min && ev.round <= this.replayBounds.max) {
              this.seekReplay(ev.round);
            }
          }
          const pos = ev.to_pos || ev.from_pos;
          if (Array.isArray(pos) && pos.length >= 2) {
            this.renderer.triggerBeacon(pos[0], pos[1], ev.actor_rgb || [56, 189, 248]);
          }
          this.renderer.setHighlightedEvent?.(ev);
        };
      }
    }

    // Creature Health & Food Ledger (Round mode)
    const ledgerDetails = $('traceLedgerDetails');
    const ledgerCount = $('traceLedgerCount');
    const ledgerList = $('traceLedgerList');
    const deltas = data.mode === 'round' && Array.isArray(data.member_deltas) ? data.member_deltas : [];
    if (ledgerDetails && ledgerList) {
      ledgerDetails.classList.toggle('hidden', data.mode !== 'round' || deltas.length === 0);
      if (ledgerCount) ledgerCount.textContent = String(deltas.length);
      ledgerList.innerHTML = deltas
        .map((d) => {
          const swatch = rgbCss(harmonizeTeamRgb ? harmonizeTeamRgb(d.rgb) : d.rgb);
          const dmg = Number(d.combat_taken || 0) + Number(d.raid_self_damage || 0);
          const foodDelta = Number(d.cargo_end || 0) - Number(d.cargo_start || 0);
          const tileDelta = Number(d.land_end || 0) - Number(d.land_start || 0);
          const hpLine = `HP ${Math.round(d.vit_start)}→${Math.round(d.min_vit)}→${Math.round(d.vit_end)}`;
          const bits = [];
          if (dmg > 0.1) bits.push(`fight -${dmg.toFixed(1)}`);
          bits.push(`upkeep -${Number(d.upkeep || 0).toFixed(1)}`);
          if (Number(d.recovered) > 0.1) bits.push(`heal +${Number(d.recovered).toFixed(1)}`);
          bits.push(`food ${foodDelta >= 0 ? '+' : ''}${Math.round(foodDelta)}`);
          bits.push(`tiles ${d.land_start}→${d.land_end}${tileDelta !== 0 ? ` (${tileDelta > 0 ? '+' : ''}${tileDelta})` : ''}`);
          return `
            <div class="ledger-row ${d.died ? 'is-dead' : ''}" data-member-id="${d.id}" title="Click to open ${esc(d.name)}'s Glass Brain">
              <div class="ledger-row-head">
                <span class="ledger-name">
                  <span class="ego-dot" style="background:${swatch}"></span>
                  <span>${d.died ? '✕ ' : ''}${esc(d.name)}</span>
                  <span style="font-weight:500;color:var(--text-muted)">Age ${d.age}</span>
                </span>
                <span class="tabular" style="font-weight:700;color:${d.died ? '#fda4af' : '#e2e8f0'}">${esc(hpLine)}</span>
              </div>
              <div class="ledger-nums tabular">${esc(bits.join(' · '))}</div>
            </div>
          `;
        })
        .join('');
      ledgerList.onclick = (e) => {
        const row = e.target.closest('.ledger-row');
        if (!row) return;
        const mid = Number(row.dataset.memberId);
        if (Number.isFinite(mid)) {
          this._setRightTab('inspector');
          this.inspectMember(mid);
        }
      };
    }
  }

  _formatTraceEventHtml(ev, idx, showRound) {
    const type = String(ev.type || 'event');
    const badge = EVENT_BADGE_LABELS[type] || type;
    const roundBtn = showRound && ev.round !== undefined
      ? `<button type="button" class="ev-round-btn tabular" data-round="${ev.round}" title="Jump to Round ${ev.round}">R${ev.round}</button>`
      : '';
    const phase = ev.phase ? `<span class="ev-phase">${esc(ev.phase)}</span>` : '';

    const actorBtn = (id, name) =>
      typeof id === 'number' && id >= 0
        ? `<button type="button" class="ev-actor-link" data-member-id="${id}">${esc(name || `#${id}`)}</button>`
        : esc(name || 'Unknown');

    let mainLine = esc(ev.summary || EVENT_PLAIN_LABELS[type] || type);
    let subLine = '';

    if (type === 'attack') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} raided ${actorBtn(ev.target_id, ev.target_name)}`;
      const parts = [];
      if (ev.damage !== undefined) parts.push(`-${Number(ev.damage).toFixed(1)} HP`);
      if (ev.steal !== undefined) parts.push(`stole ${Number(ev.steal).toFixed(1)} food`);
      if (ev.target_vit_before !== undefined && ev.target_vit_after !== undefined) {
        parts.push(`target ${Math.round(ev.target_vit_before)}→${Math.round(ev.target_vit_after)} HP`);
      }
      const recoil = Number(ev.attack_cost || 0) + Number(ev.retaliation || 0);
      if (recoil > 0.05) parts.push(`recoil -${recoil.toFixed(1)} HP`);
      subLine = parts.join(' · ');
    } else if (type === 'death') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} died — ${esc(ev.cause_label || 'fell')}`;
      subLine = ev.summary || '';
    } else if (type === 'offer') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} gifted food to ${actorBtn(ev.target_id, ev.target_name)}`;
      const sent = Number(ev.amount || 0).toFixed(1);
      const got = ev.gained !== undefined ? Number(ev.gained).toFixed(1) : sent;
      subLine = `sent ${sent} → +${got} received`;
    } else if (type === 'offer_land') {
      const pos = Array.isArray(ev.from_pos) ? `(${ev.from_pos[0]}, ${ev.from_pos[1]})` : 'a tile';
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} shared tile ${pos} with ${actorBtn(ev.target_id, ev.target_name)}`;
    } else if (type === 'colonize') {
      const pos = Array.isArray(ev.to_pos) ? `(${ev.to_pos[0]}, ${ev.to_pos[1]})` : '';
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} ${ev.conquest ? 'conquered' : 'claimed'} tile ${pos}`;
      subLine = `soil ${Number(ev.amount || 1).toFixed(1)}×`;
    } else if (type === 'schism') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} betrayed teammate ${actorBtn(ev.target_id, ev.target_name)}`;
      if (ev.old_coalition_name && ev.new_coalition_name) {
        subLine = `${ev.old_coalition_name} → ${ev.new_coalition_name}`;
      }
    } else if (type === 'color_change') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} switched team banner`;
      if (ev.old_coalition_name && ev.new_coalition_name) {
        subLine = `${ev.old_coalition_name} → ${ev.new_coalition_name} (trade persuasion)`;
      }
    } else if (type === 'birth') {
      mainLine = `${actorBtn(ev.actor_id, ev.actor_name)} was born (Gen ${Math.round(Number(ev.amount || 0))})`;
      if (Array.isArray(ev.parent_names) && ev.parent_names.length > 0) {
        subLine = `Parents: ${ev.parent_names.join(' & ')}`;
      }
    }

    return `
      <div class="trace-ev-row ev-${esc(type)}" data-ev-idx="${idx}">
        <div class="trace-ev-top">
          ${roundBtn}
          <span class="ev-badge ev-badge-${esc(type)}">${esc(badge)}</span>
          ${phase}
        </div>
        <div class="ev-summary">${mainLine}</div>
        ${subLine ? `<div class="ev-sub tabular">${esc(subLine)}</div>` : ''}
      </div>
    `;
  }

  async seekReplay(roundNum) {
    const target = Number(roundNum);
    if (!Number.isFinite(target)) return;
    if (this.isReplayMode && this.replayRound === target) return;

    // Enter replay mode synchronously before pausing so live WS frames cannot snap the slider back to max.
    this.isReplayMode = true;
    this.replayRound = target;

    const strTarget = String(target);
    const slider = $('replaySlider');
    if (slider.value !== strTarget) slider.value = strTarget;
    const label = $('replayRoundLabel');
    const lblText = `R${target}`;
    if (label.textContent !== lblText) label.textContent = lblText;
    const bannerText = $('replayBannerText');
    const bText = `Viewing Instant Replay — Round ${target}`;
    if (bannerText.textContent !== bText) bannerText.textContent = bText;
    $('replayBanner').classList.remove('hidden');
    this._setReplayLiveButtonActive(true);
    this._setConnBadge('replay');

    // Render immediately from client cache if available so scrubbing is 60fps & flicker-free
    const cached = this.replayFrameCache.get(target);
    if (cached) {
      this._applyFrame(cached, { isReplay: true });
    }

    if (!this.paused) {
      await this.sendControl({ cmd: 'pause' }, { optimisticPaused: true });
      if (!this.isReplayMode || this.replayRound !== target) return;
    }

    if (cached) {
      return;
    }
    if (this._sendWs({ cmd: 'replay_seek', round: target })) {
      return;
    }
    await this.fetchBinaryFrame(target);
  }

  async exitReplayMode(fetchLatest = true) {
    if (!this.isReplayMode) return;
    this.isReplayMode = false;
    this.replayRound = null;
    $('replayBanner').classList.add('hidden');
    this._setReplayLiveButtonActive(false);
    const label = $('replayRoundLabel');
    if (label.textContent !== 'Live') label.textContent = 'Live';
    this._setConnBadge(this.wsConnected ? 'live' : 'poll');
    if (fetchLatest) {
      const liveMax = this.replayBounds?.max;
      const cachedLive = typeof liveMax === 'number' ? this.replayFrameCache.get(liveMax) : null;
      if (cachedLive) {
        this._applyFrame(cachedLive, { isReplay: false });
      } else {
        await this.fetchBinaryFrame();
      }
    }
  }

  /* ============================ Guided Tour ============================ */

  _renderTourPills() {
    const wrap = $('tourChapterPills');
    wrap.innerHTML = this.tourChapters
      .map((ch, idx) => {
        const shortLabel = TOUR_SHORT_TITLES[ch.id] || ch.title;
        return `<button class="tour-pill ${idx === this.activeChapterIndex ? 'active' : ''}" data-ch-idx="${idx}" title="${esc(
          ch.title
        )}">${esc(shortLabel)}</button>`;
      })
      .join('');

    wrap.onclick = (e) => {
      const btn = e.target.closest('.tour-pill');
      if (!btn) return;
      this.loadTourChapter(Number(btn.dataset.chIdx));
    };
  }

  _updateTourContextNote() {
    const noteEl = $('tourWorldNote');
    if (!noteEl) return;

    const ch = this.tourChapters[this.activeChapterIndex];
    if (!ch) {
      noteEl.classList.add('hidden');
      return;
    }

    const colorVisible = this.latestFrame?.meta?.laws?.color_visible !== false;
    let html = '';

    if (ch.id === 'neighbors_raids') {
      html = colorVisible
        ? '<span>Team Color Sight was turned ON in World Laws — creatures now recognize banners.</span>'
        : '<span><strong>Team Color Sight is OFF:</strong> each bordered shape is an independent creature (no color teams yet).</span><button type="button" class="tour-action-btn" data-tour-action="inspect:top">Inspect Biggest Creature</button>';
    } else if (ch.id === 'team_colors') {
      html =
        '<span><strong>Try this:</strong> hover a team in the Map Key or Empire History below to spotlight its territory.</span>';
    } else if (ch.id === 'insider_betrayal') {
      const btn =
        this.lens !== 'genes'
          ? '<button type="button" class="tour-action-btn" data-tour-action="lens:genes">View Secret Personalities</button>'
          : '';
      html = `<span><strong>Watch for traitors:</strong> red-tinted shapes hiding inside green or blue empires are disguised raiders.</span>${btn}`;
    } else if (ch.id === 'open_borders') {
      const btn =
        this.lens !== 'silk_roads'
          ? '<button type="button" class="tour-action-btn" data-tour-action="lens:silk_roads">Switch to Silk Roads</button>'
          : '';
      html = `<span><strong>Trade highways:</strong> glowing cyan-and-gold lines connect neighbors with open borders.</span>${btn}`;
    } else if (ch.id === 'mountain_divide') {
      html =
        '<span><strong>Interactive step:</strong> let both halves evolve ~15 rounds, then breach the central ridge:</span><button type="button" class="tour-action-btn" data-tour-action="brush:pass">Equip Carve Pass Brush</button>';
    }

    if (html) {
      noteEl.innerHTML = html;
      noteEl.classList.remove('hidden');
    } else {
      noteEl.classList.add('hidden');
    }
  }

  async loadTourChapter(index) {
    const idx = Math.max(0, Math.min(this.tourChapters.length - 1, index));
    this.activeChapterIndex = idx;
    const ch = this.tourChapters[idx];

    // Always return cleanly to Inspect mode when switching chapters
    this.setBrush('inspect');

    $('tourTitle').textContent = ch.title;
    $('tourSummary').textContent = ch.summary;
    this._renderTourPills();
    this.setLens(ch.recommended_lens || 'empires');
    this._updateTourContextNote();

    await this.sendControl({ cmd: 'chapter', chapter_id: ch.id }, { resetVisuals: true });
    await this.sendControl({ cmd: 'play', fps: Math.min(10, this.fps || 8) }, { optimisticPaused: false });
  }

  /* ============================ 16-World Multiverse Wall ============================ */

  async startMultiverse() {
    if (this.mvBusy) return;
    this.stopMultiverseRun();
    this.mvBusy = true;

    const xParam = $('mvXAxis').value || 'attack_cost';
    const yParam = $('mvYAxis').value || 'parameter_influence';
    const seed = parseInt($('mvSeed').value, 10) || 42;
    const xDef = MV_AXES[xParam] || MV_AXES.attack_cost;
    const yDef = MV_AXES[yParam] || MV_AXES.parameter_influence;

    try {
      const res = await fetch('/api/multiverse/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          x_param: xParam,
          x_values: xDef.values,
          y_param: yParam,
          y_values: yDef.values,
          rows: 14,
          cols: 14,
          members: 20,
          seed,
        }),
      });
      if (!res.ok) {
        this.showToast('Could not start 16-World Wall.', 'error');
        return;
      }
      this.mvState = await res.json();
      this._renderMultiverse(this.mvState);
    } catch {
      this.showToast('Multiverse connection error.', 'error');
    } finally {
      this.mvBusy = false;
    }
  }

  async stepMultiverse(rounds = 5) {
    if (this.mvBusy) return;
    if (!this.mvState) {
      await this.startMultiverse();
      return;
    }
    this.mvBusy = true;
    try {
      const res = await fetch('/api/multiverse/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rounds }),
      });
      if (res.ok) {
        this.mvState = await res.json();
        this._renderMultiverse(this.mvState);
      }
    } catch {
      this.stopMultiverseRun();
    } finally {
      this.mvBusy = false;
    }
  }

  toggleMultiverseRun() {
    if (this.mvRunning) {
      this.stopMultiverseRun();
    } else {
      this.mvRunning = true;
      $('btnMvRun').textContent = 'Pause Wall';
      this._syncPlayPauseButton();
      const loop = async () => {
        if (!this.mvRunning) return;
        await this.stepMultiverse(4);
        if (this.mvRunning) {
          this.mvTimer = setTimeout(loop, 220);
        }
      };
      loop();
    }
  }

  stopMultiverseRun() {
    this.mvRunning = false;
    if (this.mvTimer) {
      clearTimeout(this.mvTimer);
      this.mvTimer = null;
    }
    const btn = $('btnMvRun');
    if (btn) btn.textContent = 'Run Wall';
    this._syncPlayPauseButton();
  }

  async promoteMultiverseCell(row, col) {
    this.stopMultiverseRun();
    try {
      const res = await fetch('/api/multiverse/promote', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ row, col, scale_up: true }),
      });
      if (!res.ok) {
        this.showToast('Could not open that world.', 'error');
        return;
      }
      this._resetVisualState();
      this.setMode('petri');
      await this.fetchBinaryFrame();
      this.showToast(`Opened World (${row + 1}, ${col + 1}) full-screen!`, 'success');
    } catch {
      this.showToast('Promote request failed.', 'error');
    }
  }

  _renderMultiverse(state) {
    if (!state) return;
    const cells = state.cells || state.grid || [];
    const xParam = state.x_param || $('mvXAxis').value;
    const yParam = state.y_param || $('mvYAxis').value;
    const xDef = MV_AXES[xParam] || { label: xParam, fmt: (v) => String(v), values: [] };
    const yDef = MV_AXES[yParam] || { label: yParam, fmt: (v) => String(v), values: [] };
    const xVals = state.x_values || xDef.values;
    const yVals = state.y_values || yDef.values;

    // Column headers
    $('mvColHeaders').innerHTML =
      `<div class="mv-axis-corner">${esc(yDef.label)} ↓<br/>${esc(xDef.label)} →</div>` +
      xVals.map((v) => `<div class="mv-axis-label tabular">${esc(xDef.fmt(v))}</div>`).join('');

    // Row headers
    $('mvRowHeaders').innerHTML = yVals
      .map(
        (v) =>
          `<div class="mv-row-label"><span class="mv-row-sub">${esc(yDef.label)}</span><span class="tabular">${esc(
            yDef.fmt(v)
          )}</span></div>`
      )
      .join('');

    const grid = $('mvGrid');
    const existingCells = grid.querySelectorAll('.mv-cell');
    if (existingCells.length !== cells.length) {
      grid.innerHTML = cells
        .map(
          (cell, i) => `
          <div class="mv-cell" data-row="${cell.row}" data-col="${cell.col}" data-idx="${i}" title="Click to open this world full-screen in the Petri Dish">
            <div class="mv-canvas-wrap">
              <canvas class="mv-cell-canvas" id="mvCanvas_${i}"></canvas>
            </div>
            <div class="mv-cell-info">
              <div class="mv-badges">
                <div class="mv-badge"><span>Round</span><strong class="tabular mv-round">${cell.round ?? 0}</strong></div>
                <div class="mv-badge"><span>Alive</span><strong class="tabular mv-pop">${cell.population ?? 0}</strong></div>
                <div class="mv-badge"><span>Top Team</span><strong class="tabular mv-dom">${Math.round((cell.dominant_color_share || 0) * 100)}%</strong></div>
                <div class="mv-badge"><span>Open</span><strong class="tabular mv-open">${Math.round((cell.clear_density || 0) * 100)}%</strong></div>
              </div>
              <canvas class="mv-spark" id="mvSpark_${i}"></canvas>
              <div class="mv-promote-hint">Open Full-Screen</div>
            </div>
          </div>
        `
        )
        .join('');

      grid.onclick = (e) => {
        const card = e.target.closest('.mv-cell');
        if (!card) return;
        this.promoteMultiverseCell(Number(card.dataset.row), Number(card.dataset.col));
      };
    } else {
      cells.forEach((cell, i) => {
        const card = existingCells[i];
        card.querySelector('.mv-round').textContent = String(cell.round ?? 0);
        card.querySelector('.mv-pop').textContent = String(cell.population ?? 0);
        card.querySelector('.mv-dom').textContent = `${Math.round((cell.dominant_color_share || 0) * 100)}%`;
        card.querySelector('.mv-open').textContent = `${Math.round((cell.clear_density || 0) * 100)}%`;
      });
    }

    // Draw bitmaps and sparklines
    cells.forEach((cell, i) => {
      drawMiniWorld($(`mvCanvas_${i}`), cell.H, cell.W, cell.rgb_b64);
      drawSparkline($(`mvSpark_${i}`), cell.sparkline || []);
    });
  }

  /* ============================ Toast Notifications ============================ */

  showToast(message, type = 'info') {
    const area = $('toastArea');
    const div = document.createElement('div');
    div.className = `toast ${type === 'error' ? 'toast-error' : type === 'success' ? 'toast-success' : ''}`;
    div.textContent = message;
    area.appendChild(div);
    setTimeout(() => div.remove(), 3200);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__leviathanApp = new SandboxApp();
});
