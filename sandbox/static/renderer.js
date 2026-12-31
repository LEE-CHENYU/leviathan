// Binary LVF1 decoder & High-DPI Interactive Canvas 2D Island Renderer

const textDecoder = new TextDecoder('utf-8');

/**
 * Decode an LVF1 little-endian binary frame matching scratch/contract.md verbatim:
 *   Bytes 0..4   : ASCII "LVF1" ([76, 86, 70, 49])
 *   Bytes 4..8   : uint32 round
 *   Bytes 8..10  : uint16 H
 *   Bytes 10..12 : uint16 W
 *   Bytes 12..16 : uint32 json_len
 *   Bytes 16..20 : uint32 flags
 *   Bytes 20..   : int32[N] owner_id
 *                  uint8[3N] coalition_rgb
 *                  uint8[3N] gene_rgb
 *                  uint8[N] fertility
 *                  uint8[N] passable
 *                  uint8[N] churn
 *                  utf8[json_len] JSON metadata
 */
export function decodeBinaryFrame(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 20) {
    throw new Error('Invalid LVF1 frame: buffer too short');
  }
  const view = new DataView(arrayBuffer);
  if (
    view.getUint8(0) !== 76 ||
    view.getUint8(1) !== 86 ||
    view.getUint8(2) !== 70 ||
    view.getUint8(3) !== 49
  ) {
    throw new Error('Invalid LVF1 frame: magic header mismatch');
  }

  const round = view.getUint32(4, true);
  const H = view.getUint16(8, true);
  const W = view.getUint16(10, true);
  const jsonLen = view.getUint32(12, true);
  const flags = view.getUint32(16, true);

  const N = H * W;
  const gridBytes = 13 * N;
  const jsonOffset = 20 + gridBytes;
  if (arrayBuffer.byteLength < jsonOffset + jsonLen) {
    throw new Error(
      `Invalid LVF1 frame: expected >= ${jsonOffset + jsonLen} bytes, got ${arrayBuffer.byteLength}`
    );
  }

  const ownerId = new Int32Array(arrayBuffer, 20, N);
  const coalitionRgb = new Uint8Array(arrayBuffer, 20 + 4 * N, 3 * N);
  const geneRgb = new Uint8Array(arrayBuffer, 20 + 7 * N, 3 * N);
  const fertility = new Uint8Array(arrayBuffer, 20 + 10 * N, N);
  const passable = new Uint8Array(arrayBuffer, 20 + 11 * N, N);
  const churn = new Uint8Array(arrayBuffer, 20 + 12 * N, N);

  let meta = {};
  if (jsonLen > 0) {
    const jsonSlice = new Uint8Array(arrayBuffer, jsonOffset, jsonLen);
    meta = JSON.parse(textDecoder.decode(jsonSlice));
  }

  return {
    round,
    H,
    W,
    flags,
    ownerId,
    coalitionRgb,
    geneRgb,
    fertility,
    passable,
    churn,
    meta,
  };
}

// ── Shared Cartographic Palette (1:1 synced with style.css & Map Key) ────────

const PALETTE = {
  backdrop: '#070b14',
  emptyFill: '#1e2730',
  emptyGrid: 'rgba(148, 163, 184, 0.16)',
  emptyBevel: 'rgba(255, 255, 255, 0.04)',
  oasisFill: '#18382c',
  oasisPip: 'rgba(52, 211, 153, 0.52)',
  desertFill: '#33271a',
  desertRipple: 'rgba(245, 158, 11, 0.32)',
  mountainBase: '#222a38',
  mountainShadow: '#475569',
  mountainLit: '#64748b',
  mountainCap: '#cbd5e1',
  teamBorder: 'rgba(7, 11, 20, 0.90)',
  individualBorder: 'rgba(7, 11, 20, 0.78)',
  parcelLight: 'rgba(255, 255, 255, 0.28)',
  parcelDark: 'rgba(7, 11, 20, 0.30)',
  homeCore: '#f8fafc',
  homeHalo: '#070b14',
  vitHigh: '#34d399',
  vitMid: '#fbbf24',
  vitLow: '#fb7185',
  silkGlow: 'rgba(56, 189, 248, 0.42)',
  silkCore: 'rgba(253, 224, 71, 0.92)',
  wrapFrame: 'rgba(56, 189, 248, 0.80)',
};

const BRUSH_RING_COLORS = {
  wall: { stroke: 'rgba(203, 213, 225, 0.92)', fill: 'rgba(100, 116, 139, 0.22)' },
  pass: { stroke: 'rgba(226, 232, 240, 0.92)', fill: 'rgba(203, 213, 225, 0.16)' },
  oasis: { stroke: 'rgba(52, 211, 153, 0.92)', fill: 'rgba(16, 185, 129, 0.20)' },
  desert: { stroke: 'rgba(251, 191, 36, 0.92)', fill: 'rgba(245, 158, 11, 0.20)' },
  famine: { stroke: 'rgba(251, 113, 133, 0.94)', fill: 'rgba(244, 63, 94, 0.22)' },
  clear_bridge: { stroke: 'rgba(56, 189, 248, 0.94)', fill: 'rgba(56, 189, 248, 0.20)' },
  iron_curtain: { stroke: 'rgba(244, 63, 94, 0.94)', fill: 'rgba(225, 29, 72, 0.22)' },
  drop_archetype: { stroke: 'rgba(196, 181, 253, 0.95)', fill: 'rgba(167, 139, 250, 0.20)' },
  drop_specimen: { stroke: 'rgba(196, 181, 253, 0.95)', fill: 'rgba(167, 139, 250, 0.20)' },
};

function rgbStr(r, g, b, a = 1) {
  return a >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${a})`;
}

function clampByte(v) {
  return Math.max(0, Math.min(255, Math.round(v)));
}

function rgbToHsl(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const l = (max + min) * 0.5;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h;
  if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) * 60;
  else if (max === gn) h = ((bn - rn) / d + 2) * 60;
  else h = ((rn - gn) / d + 4) * 60;
  return [h, s, l];
}

function hslToRgb(h, s, l) {
  if (s <= 0) {
    const v = clampByte(l * 255);
    return [v, v, v];
  }
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c * 0.5;
  let rn = 0;
  let gn = 0;
  let bn = 0;
  if (h < 60) {
    rn = c;
    gn = x;
  } else if (h < 120) {
    rn = x;
    gn = c;
  } else if (h < 180) {
    gn = c;
    bn = x;
  } else if (h < 240) {
    gn = x;
    bn = c;
  } else if (h < 300) {
    rn = x;
    bn = c;
  } else {
    rn = c;
    bn = x;
  }
  return [clampByte((rn + m) * 255), clampByte((gn + m) * 255), clampByte((bn + m) * 255)];
}

const _harmonizeCache = new Map();

/**
 * Cartographic tone-mapper: preserves exact hue identity while compressing blinding
 * 100%-neon saturation and lifting near-black teams above unclaimed earth.
 */
export function harmonizeTeamRgb(rgb) {
  const r = clampByte(rgb?.[0] ?? 100);
  const g = clampByte(rgb?.[1] ?? 150);
  const b = clampByte(rgb?.[2] ?? 210);
  const key = (r << 16) | (g << 8) | b;
  const hit = _harmonizeCache.get(key);
  if (hit) return hit;

  const [h, s, l] = rgbToHsl(r, g, b);
  // Soft-compress neon saturation so large empires look refined rather than blinding
  const isElectricBlue = h >= 195 && h <= 245;
  const maxSat = isElectricBlue ? 0.66 : 0.72;
  const softS = s <= 0.52 ? s : 0.52 + (s - 0.52) * ((maxSat - 0.52) / 0.48);

  // Keep lightness within a figure-ground-safe band: clearly above dark earth, below bright emblems
  let targetL = Math.max(0.35, Math.min(0.63, l));
  if (isElectricBlue) {
    targetL = Math.min(targetL, 0.50);
  }

  const out = hslToRgb(h, Math.min(maxSat, softS), targetL);
  if (_harmonizeCache.size > 4096) _harmonizeCache.clear();
  _harmonizeCache.set(key, out);
  return out;
}

/**
 * Enhance Secret Personalities RGB around the 0.5 neutral midpoint so clustered
 * traits (e.g. 0.50–0.65) pop cleanly as Red (Raider), Green (Gifter), or Blue (Open Borders)
 * instead of collapsing into muddy olive/tan.
 */
function enhanceGeneRgb(r, g, b) {
  let nr = r / 255;
  let ng = g / 255;
  let nb = b / 255;

  const contrast = 2.15;
  nr = Math.max(0, Math.min(1, 0.5 + (nr - 0.5) * contrast));
  ng = Math.max(0, Math.min(1, 0.5 + (ng - 0.5) * contrast));
  nb = Math.max(0, Math.min(1, 0.5 + (nb - 0.5) * contrast));

  const mean = (nr + ng + nb) / 3;
  const base = 0.20 + mean * 0.38;
  const sat = 2.35;

  nr = Math.max(0.08, Math.min(0.95, base + (nr - mean) * sat));
  ng = Math.max(0.08, Math.min(0.95, base + (ng - mean) * sat));
  nb = Math.max(0.08, Math.min(0.95, base + (nb - mean) * sat));

  return [clampByte(nr * 255), clampByte(ng * 255), clampByte(nb * 255)];
}

function ownerShadeDelta(ownerId) {
  const hash = ((ownerId * 2654435761) >>> 0) % 1000;
  return (hash / 999 - 0.5) * 34; // -17 .. +17 subtle luminance distinction per creature
}

function vitalityRingColor(vit) {
  const v = Number(vit);
  if (!Number.isFinite(v)) return PALETTE.vitHigh;
  if (v >= 65) return PALETTE.vitHigh;
  if (v >= 35) return PALETTE.vitMid;
  return PALETTE.vitLow;
}

function wrapDelta(a, b, size) {
  let d = b - a;
  const half = size * 0.5;
  if (d > half) d -= size;
  else if (d < -half) d += size;
  return d;
}

function heatColor(norm) {
  // Smooth cool slate -> umber -> burnt orange -> amber -> yellow-white ramp
  const t = Math.max(0, Math.min(1, norm));
  let r, g, b;
  if (t < 0.25) {
    const u = t / 0.25;
    r = Math.round(18 + (124 - 18) * u);
    g = Math.round(27 + (45 - 27) * u);
    b = Math.round(45 + (18 - 45) * u);
  } else if (t < 0.55) {
    const u = (t - 0.25) / 0.3;
    r = Math.round(124 + (234 - 124) * u);
    g = Math.round(45 + (88 - 45) * u);
    b = Math.round(18 + (12 - 18) * u);
  } else if (t < 0.85) {
    const u = (t - 0.55) / 0.3;
    r = Math.round(234 + (250 - 234) * u);
    g = Math.round(88 + (204 - 88) * u);
    b = Math.round(12 + (21 - 12) * u);
  } else {
    const u = (t - 0.85) / 0.15;
    r = Math.round(250 + (254 - 250) * u);
    g = Math.round(204 + (249 - 204) * u);
    b = Math.round(21 + (195 - 21) * u);
  }
  return `rgb(${r},${g},${b})`;
}

function sameCoalitionColor(buf, idxA, idxB) {
  const oA = idxA * 3;
  const oB = idxB * 3;
  const diff =
    Math.abs(buf[oA] - buf[oB]) +
    Math.abs(buf[oA + 1] - buf[oB + 1]) +
    Math.abs(buf[oA + 2] - buf[oB + 2]);
  return diff <= 14;
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

/**
 * Single source of truth for the on-screen Map Key / Legend.
 * Keeps swatch colors, labels, and plain-English explanations synced 1:1 with canvas drawing.
 */
export function getCanvasLegendSpec({
  lens = 'empires',
  overlaySilk = false,
  overlaySparks = false,
  wrapMargin = false,
  colorVisible = true,
  hasMountains = false,
  hasOases = false,
  hasDeserts = false,
  hasUnclaimed = true,
} = {}) {
  const items = [];
  const overlays = [];
  let title = 'Empires & Borders';
  let subtitle = 'Matching colors share a team banner; dark borders separate empires.';
  let modeNote = null;

  if (lens === 'empires') {
    if (colorVisible === false) {
      title = 'Creature Territories';
      subtitle = 'Each outlined patch belongs to one independent creature.';
      modeNote = 'Team Color Sight: OFF (lineage colors only)';
      items.push(
        {
          kind: 'swatch',
          swatchClass: 'sw-territory',
          color: '#3b82f6',
          accent: '#10b981',
          label: 'Creature Patch',
          detail: 'Land claimed by one creature (tinted by lineage)',
        },
        {
          kind: 'creature',
          swatchClass: 'sw-home',
          color: PALETTE.homeCore,
          accent: PALETTE.vitHigh,
          label: 'Creature & Health',
          detail: 'White emblem = home tile; ring = health (green/amber/red)',
        },
        {
          kind: 'border',
          swatchClass: 'sw-border-team',
          color: '#070b14',
          accent: 'rgba(255,255,255,0.28)',
          label: 'Neighbor Border',
          detail: 'Dark outline separating rival creatures',
        }
      );
    } else {
      items.push(
        {
          kind: 'swatch',
          swatchClass: 'sw-territory',
          color: '#3b82f6',
          accent: '#10b981',
          label: 'Team Territory',
          detail: 'Land held by creatures sharing a team banner',
        },
        {
          kind: 'creature',
          swatchClass: 'sw-home',
          color: PALETTE.homeCore,
          accent: PALETTE.vitHigh,
          label: 'Creature & Health',
          detail: 'White emblem = home tile; ring = health (green/amber/red)',
        },
        {
          kind: 'border',
          swatchClass: 'sw-border-team',
          color: '#070b14',
          accent: 'rgba(255,255,255,0.28)',
          label: 'Empire Border',
          detail: 'Bold dark outline separating rival teams',
        },
        {
          kind: 'parcel',
          swatchClass: 'sw-border-parcel',
          color: 'rgba(255,255,255,0.45)',
          accent: '#070b14',
          label: 'Teammate Divider',
          detail: 'Subtle dashed line between allies on the same team',
        }
      );
    }

    if (hasUnclaimed) {
      items.push({
        kind: 'swatch',
        swatchClass: 'sw-empty',
        color: PALETTE.emptyFill,
        accent: 'rgba(148,163,184,0.34)',
        label: 'Unclaimed Land',
        detail: 'Empty open soil anyone can expand into',
      });
    }
    if (hasOases) {
      items.push({
        kind: 'swatch',
        swatchClass: 'sw-oasis',
        color: PALETTE.oasisFill,
        accent: '#34d399',
        label: 'Fertile Oasis',
        detail: 'Lush soil that harvests bonus food',
      });
    }
    if (hasDeserts) {
      items.push({
        kind: 'swatch',
        swatchClass: 'sw-desert',
        color: PALETTE.desertFill,
        accent: '#f59e0b',
        label: 'Arid Desert',
        detail: 'Dry soil with sparse food yield',
      });
    }
    if (hasMountains) {
      items.push({
        kind: 'mountain',
        swatchClass: 'sw-mountain',
        color: PALETTE.mountainLit,
        accent: PALETTE.mountainCap,
        label: 'Mountain Barrier',
        detail: 'Impassable ridge blocking raids and trade',
      });
    }
  } else if (lens === 'silk_roads') {
    title = 'Silk Roads';
    subtitle = 'Glowing trade highways link neighbors who allow open passage across their borders.';
    items.push(
      {
        kind: 'line',
        swatchClass: 'sw-silk',
        color: '#38bdf8',
        accent: '#fde047',
        label: 'Open-Border Highway',
        detail: 'Mutual trust route carrying long-range trade',
      },
      {
        kind: 'creature',
        swatchClass: 'sw-home',
        color: '#facc15',
        accent: '#38bdf8',
        label: 'Trade Hub',
        detail: 'Gold ring = major hub (3+ open borders); cyan = active trader',
      },
      {
        kind: 'swatch',
        swatchClass: 'sw-empty',
        color: '#162133',
        accent: 'rgba(148,163,184,0.28)',
        label: 'Muted Land',
        detail: 'Territories dim so highways stand out cleanly',
      }
    );
    if (hasMountains) {
      items.push({
        kind: 'mountain',
        swatchClass: 'sw-mountain',
        color: PALETTE.mountainLit,
        accent: PALETTE.mountainCap,
        label: 'Mountain Barrier',
        detail: 'Impassable ridge blocking trade routes',
      });
    }
  } else if (lens === 'drama') {
    title = 'Live Drama';
    subtitle = 'Animated arcs show live raids, gifts, births, and team-splitting betrayals.';
    items.push(
      {
        kind: 'spark',
        swatchClass: 'sw-spark-raid',
        color: '#f43f5e',
        accent: '#ffe4e6',
        label: 'Raid',
        detail: 'Crimson bolt & slash when a creature attacks a neighbor',
      },
      {
        kind: 'spark',
        swatchClass: 'sw-spark-gift',
        color: '#fbbf24',
        accent: '#fffbeb',
        label: 'Food Gift',
        detail: 'Golden arc transferring food and persuasion',
      },
      {
        kind: 'spark',
        swatchClass: 'sw-spark-birth',
        color: '#34d399',
        accent: '#a7f3d0',
        label: 'Land Share / Birth',
        detail: 'Emerald arc (shared land) or expanding ring (newborn)',
      },
      {
        kind: 'spark',
        swatchClass: 'sw-spark-schism',
        color: '#c084fc',
        accent: '#f0abfc',
        label: 'Betrayal Schism',
        detail: 'Violet prism burst when an insider fractures a team',
      }
    );
  } else if (lens === 'genes') {
    title = 'Secret Personalities';
    subtitle = 'Reveals hidden inner instincts underneath team colors — spot raiders disguised inside peaceful teams.';
    items.push(
      {
        kind: 'swatch',
        swatchClass: 'sw-gene-r',
        color: '#ef4444',
        accent: '#fca5a5',
        label: 'Red = Raider',
        detail: 'Strong raiding / attacking urge',
      },
      {
        kind: 'swatch',
        swatchClass: 'sw-gene-g',
        color: '#22c55e',
        accent: '#86efac',
        label: 'Green = Gifter',
        detail: 'Generous food-giving instinct',
      },
      {
        kind: 'swatch',
        swatchClass: 'sw-gene-b',
        color: '#3b82f6',
        accent: '#93c5fd',
        label: 'Blue = Open Borders',
        detail: 'Prefers open passage and peaceful highways',
      },
      {
        kind: 'border',
        swatchClass: 'sw-border-team',
        color: '#38bdf8',
        accent: '#f8fafc',
        label: 'Team Outline',
        detail: 'Colored rim shows each creature’s outward team banner',
      }
    );
    if (hasUnclaimed) {
      items.push({
        kind: 'swatch',
        swatchClass: 'sw-empty',
        color: PALETTE.emptyFill,
        accent: 'rgba(148,163,184,0.34)',
        label: 'Unclaimed Land',
        detail: 'Empty open soil',
      });
    }
  } else if (lens === 'heat') {
    title = 'Border Heat';
    subtitle = 'Shows which tiles have changed hands most frequently in recent rounds.';
    items.push(
      {
        kind: 'gradient',
        swatchClass: 'sw-heat-bar',
        color: '#121b2d',
        accent: '#fef9c3',
        label: 'Calm → Hot Frontier',
        detail: 'Dark slate = peaceful; orange/yellow = active conflict zone',
      },
      {
        kind: 'border',
        swatchClass: 'sw-border-parcel',
        color: 'rgba(255,255,255,0.42)',
        accent: '#121b2d',
        label: 'Territory Borders',
        detail: 'Faint borders showing where empires meet',
      }
    );
    if (hasMountains) {
      items.push({
        kind: 'mountain',
        swatchClass: 'sw-mountain',
        color: PALETTE.mountainLit,
        accent: PALETTE.mountainCap,
        label: 'Mountain Barrier',
        detail: 'Impassable ridge',
      });
    }
  }

  // Active overlays (only when not redundant with the active primary lens)
  if (overlaySilk && lens !== 'silk_roads') {
    overlays.push({
      id: 'silk',
      kind: 'line',
      swatchClass: 'sw-silk',
      color: '#38bdf8',
      accent: '#fde047',
      label: '+ Silk Roads',
      detail: 'Open-border trade highways overlaid on map',
    });
  }
  if (overlaySparks && lens !== 'drama') {
    overlays.push({
      id: 'sparks',
      kind: 'spark',
      swatchClass: 'sw-spark-gift',
      color: '#fbbf24',
      accent: '#f43f5e',
      label: '+ Live Sparks',
      detail: 'Gold gifts · crimson raids · emerald births · violet schisms',
    });
  }
  if (wrapMargin) {
    overlays.push({
      id: 'wrap',
      kind: 'wrap',
      swatchClass: 'sw-wrap',
      color: PALETTE.wrapFrame,
      accent: '#0f172a',
      label: 'Wrap Edge',
      detail: 'Dimmed mirrored rim showing how opposite map edges connect',
    });
  }

  return { lens, title, subtitle, modeNote, items, overlays };
}

export class IslandRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.frame = null;
    this.agentMap = new Map();
    this.coalitionByOwner = new Map();
    this.cladeMap = new Map();

    // View & Lens state
    this.lens = 'empires'; // empires | silk_roads | drama | genes | heat
    this.overlaySilk = false;
    this.overlaySparks = true;
    this.wrapMargin = false;

    // Interactive highlights
    this.spotlightCoalitionId = null;
    this.hoveredAgentId = null;
    this.selectedAgentId = null;
    this.selectedClearedIds = new Set();
    this.selectedGrudgeIds = new Set();
    this.hoverTile = null;
    this.activeBrush = 'inspect';
    this.brushRadius = 1.5;

    // Animated & pinned overlays
    this.effects = [];
    this.pinnedEvents = [];
    this.deathMarkers = new Map(); // "r,c" -> death event
    this.isReplayFrame = false;
    this.highlightedEvent = null;
    this.beacon = null;
    this.lastEventRound = -1;
    this._colorLerp = null; // smooth RGB cross-fade when an existing creature switches team banner

    // Per-frame caches
    this._cachedEmpireLabels = null;
    this._cachedLabelPlacements = null;
    this._cachedWorldSummary = null;

    // Geometry cache
    this.layout = null;
    this.dpr = window.devicePixelRatio || 1;
    this.cssWidth = 1;
    this.cssHeight = 1;

    this._rafId = null;
    this._needsRedraw = true;

    this._resizeObserver = new ResizeObserver(() => this.resize());
    if (canvas.parentElement) {
      this._resizeObserver.observe(canvas.parentElement);
    }
    this.resize();
  }

  destroy() {
    if (this._rafId) cancelAnimationFrame(this._rafId);
    this._resizeObserver.disconnect();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    const pw = Math.max(1, Math.round(w * dpr));
    const ph = Math.max(1, Math.round(h * dpr));
    if (
      this.canvas.width === pw &&
      this.canvas.height === ph &&
      this.cssWidth === w &&
      this.cssHeight === h &&
      this.dpr === dpr
    ) {
      return;
    }
    this.dpr = dpr;
    this.cssWidth = w;
    this.cssHeight = h;
    this.canvas.width = pw;
    this.canvas.height = ph;
    this._computeLayout();
    // Draw synchronously after resizing so the cleared backing buffer never flashes black for a frame
    this.render();
  }

  setLens(lens) {
    this.lens = lens;
    this.requestRedraw();
  }

  setOverlays({ overlaySilk, overlaySparks, wrapMargin }) {
    if (typeof overlaySilk === 'boolean') this.overlaySilk = overlaySilk;
    if (typeof overlaySparks === 'boolean') this.overlaySparks = overlaySparks;
    if (typeof wrapMargin === 'boolean') {
      this.wrapMargin = wrapMargin;
      this._computeLayout();
    }
    this.requestRedraw();
  }

  setBrushState(brush, radius) {
    this.activeBrush = brush;
    this.brushRadius = radius;
    this.requestRedraw();
  }

  setHoverTile(tile) {
    this.hoverTile = tile;
    this.requestRedraw();
  }

  setSpotlightCoalition(coalitionId) {
    this.spotlightCoalitionId = coalitionId;
    this.requestRedraw();
  }

  setHoveredAgent(agentId) {
    this.hoveredAgentId = agentId;
    this.requestRedraw();
  }

  setSelectedAgent(agentId) {
    this.selectedAgentId = agentId;
    if (agentId === null) {
      this.selectedClearedIds.clear();
      this.selectedGrudgeIds.clear();
    }
    this.requestRedraw();
  }

  setSelectedRelations(relations) {
    this.selectedClearedIds.clear();
    this.selectedGrudgeIds.clear();
    if (relations && typeof relations === 'object') {
      if (Array.isArray(relations.clearedIds)) {
        for (const id of relations.clearedIds) this.selectedClearedIds.add(id);
      }
      if (Array.isArray(relations.grudgeIds)) {
        for (const id of relations.grudgeIds) this.selectedGrudgeIds.add(id);
      }
    }
    this.requestRedraw();
  }

  setHighlightedEvent(ev) {
    this.highlightedEvent = ev || null;
    this.requestRedraw();
  }

  getDeathAt(r, c) {
    if (!this.deathMarkers || this.deathMarkers.size === 0) return null;
    return this.deathMarkers.get(`${r},${c}`) || null;
  }

  triggerBeacon(r, c, rgb = [250, 204, 21]) {
    this.beacon = {
      r,
      c,
      rgb,
      startedAt: performance.now(),
      duration: 2800,
    };
    this.requestRedraw();
  }

  clearAnimations() {
    this.effects = [];
    this.pinnedEvents = [];
    this.deathMarkers.clear();
    this.highlightedEvent = null;
    this.beacon = null;
    this.lastEventRound = -1;
    this._colorLerp = null;
    this.requestRedraw();
  }

  _isColorVisible() {
    return this.frame?.meta?.laws?.color_visible !== false;
  }

  _sampleDisplayedRgb(idx, now) {
    const o3 = idx * 3;
    const target = this.frame.coalitionRgb;
    let r = target[o3];
    let g = target[o3 + 1];
    let b = target[o3 + 2];
    const lerp = this._colorLerp;
    if (lerp && lerp.mask[idx]) {
      const t = Math.max(0, Math.min(1, (now - lerp.startedAt) / lerp.duration));
      if (t < 1) {
        const u = 1 - Math.pow(1 - t, 3);
        const fr = lerp.fromRgb;
        r = Math.round(fr[o3] + (r - fr[o3]) * u);
        g = Math.round(fr[o3 + 1] + (g - fr[o3 + 1]) * u);
        b = Math.round(fr[o3 + 2] + (b - fr[o3 + 2]) * u);
      }
    }
    return [r, g, b];
  }

  setFrame(frame, { isReplay = false } = {}) {
    const prev = this.frame;
    const now = performance.now();

    if (
      !isReplay &&
      prev &&
      prev.H === frame.H &&
      prev.W === frame.W &&
      frame.round > prev.round &&
      frame.round <= prev.round + 2
    ) {
      const n = frame.H * frame.W;
      const fromRgb = new Uint8Array(3 * n);
      const mask = new Uint8Array(n);
      let anyChanged = false;
      for (let i = 0; i < n; i++) {
        const oid = frame.ownerId[i];
        if (oid >= 0 && oid === prev.ownerId[i]) {
          const cur = this._sampleDisplayedRgb(i, now);
          const o3 = i * 3;
          const nr = frame.coalitionRgb[o3];
          const ng = frame.coalitionRgb[o3 + 1];
          const nb = frame.coalitionRgb[o3 + 2];
          if (cur[0] !== nr || cur[1] !== ng || cur[2] !== nb) {
            fromRgb[o3] = cur[0];
            fromRgb[o3 + 1] = cur[1];
            fromRgb[o3 + 2] = cur[2];
            mask[i] = 1;
            anyChanged = true;
          }
        }
      }
      this._colorLerp = anyChanged ? { fromRgb, mask, startedAt: now, duration: 220 } : null;
    } else {
      this._colorLerp = null;
    }

    this.frame = frame;
    this.agentMap.clear();
    this.coalitionByOwner.clear();
    this.cladeMap.clear();
    this._cachedEmpireLabels = null;
    this._cachedLabelPlacements = null;
    this._cachedWorldSummary = null;

    const agents = frame?.meta?.agents || [];
    for (const a of agents) {
      this.agentMap.set(a.id, a);
      this.coalitionByOwner.set(a.id, a.coalition_id);
    }

    const clades = frame?.meta?.clade_shares || [];
    for (const cl of clades) {
      if (cl && cl.id !== undefined) {
        this.cladeMap.set(cl.id, cl);
      }
    }

    this.isReplayFrame = Boolean(isReplay);
    const frameEvents = frame.meta?.events || [];
    this.pinnedEvents = frameEvents;
    this.deathMarkers.clear();
    for (const ev of frameEvents) {
      if (ev && ev.type === 'death' && Array.isArray(ev.from_pos) && ev.from_pos.length >= 2) {
        this.deathMarkers.set(`${ev.from_pos[0]},${ev.from_pos[1]}`, ev);
      }
    }

    if (!isReplay && frame.round !== this.lastEventRound) {
      this.lastEventRound = frame.round;
      this._ingestEvents(frameEvents);
    } else if (isReplay) {
      this.effects = [];
    }

    this._computeLayout();
    this.requestRedraw();
  }

  _ingestEvents(events, replayStatic = false) {
    const now = performance.now();
    const MAX_INGEST_PER_FRAME = 100;
    const MAX_ACTIVE_EFFECTS = 160;

    let batch = events;
    if (Array.isArray(events) && events.length > MAX_INGEST_PER_FRAME) {
      const high = [];
      const rest = [];
      for (const ev of events) {
        if (!ev || !ev.from_pos) continue;
        const t = ev.type;
        if (t === 'schism' || t === 'death' || t === 'kill' || t === 'birth' || t === 'attack') {
          high.push(ev);
        } else {
          rest.push(ev);
        }
      }
      if (high.length >= MAX_INGEST_PER_FRAME) {
        batch = high.slice(0, MAX_INGEST_PER_FRAME);
      } else {
        rest.sort((a, b) => (Number(b.amount) || 0) - (Number(a.amount) || 0));
        batch = high.concat(rest.slice(0, MAX_INGEST_PER_FRAME - high.length));
      }
    }

    for (const ev of batch) {
      if (!ev || !ev.from_pos) continue;
      const type = ev.type;
      let duration = 850;
      let shards = null;
      if (type === 'schism') {
        duration = 1350;
        shards = [];
        for (let i = 0; i < 12; i++) {
          const ang = (Math.PI * 2 * i) / 12 + (i % 2) * 0.18;
          shards.push({
            angle: ang,
            speed: 0.9 + (i % 3) * 0.45,
            hue: (i * 31) % 360,
          });
        }
      } else if (type === 'offer' || type === 'offer_land') {
        duration = 950;
      } else if (type === 'attack') {
        duration = 720;
      } else if (type === 'birth' || type === 'kill' || type === 'death') {
        duration = 900;
      }

      this.effects.push({
        type,
        from: ev.from_pos,
        to: ev.to_pos || ev.from_pos,
        actorRgb: ev.actor_rgb || [248, 250, 252],
        targetRgb: ev.target_rgb || [248, 250, 252],
        sameColor: Boolean(ev.same_color),
        amount: ev.amount || 0,
        createdAt: replayStatic ? now - duration * 0.25 : now,
        duration,
        shards,
      });
    }

    if (this.effects.length > MAX_ACTIVE_EFFECTS) {
      this.effects.splice(0, this.effects.length - MAX_ACTIVE_EFFECTS);
    }
  }

  _computeLayout() {
    if (!this.frame || this.cssWidth <= 1 || this.cssHeight <= 1) {
      this.layout = null;
      return;
    }
    const { H, W } = this.frame;
    if (H <= 0 || W <= 0) {
      this.layout = null;
      return;
    }
    const margin = 14;
    const availW = Math.max(40, this.cssWidth - margin * 2);
    const availH = Math.max(40, this.cssHeight - margin * 2);
    const padTiles = this.wrapMargin ? (Math.min(availW, availH) < 340 ? 1 : 2) : 0;
    const totalCols = W + padTiles * 2;
    const totalRows = H + padTiles * 2;
    const tileSize = Math.max(4, Math.floor(Math.min(availW / totalCols, availH / totalRows)));

    const totalW = tileSize * totalCols;
    const totalH = tileSize * totalRows;
    const outerLeft = Math.floor((this.cssWidth - totalW) * 0.5);
    const outerTop = Math.floor((this.cssHeight - totalH) * 0.5);
    const mapLeft = outerLeft + padTiles * tileSize;
    const mapTop = outerTop + padTiles * tileSize;

    this.layout = {
      H,
      W,
      padTiles,
      tileSize,
      outerLeft,
      outerTop,
      totalW,
      totalH,
      mapLeft,
      mapTop,
      mapW: W * tileSize,
      mapH: H * tileSize,
    };
    this._cachedLabelPlacements = null;
  }

  screenToTile(clientX, clientY) {
    if (!this.layout) return null;
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const { outerLeft, outerTop, totalW, totalH, mapLeft, mapTop, tileSize, H, W } = this.layout;
    if (x < outerLeft || x >= outerLeft + totalW || y < outerTop || y >= outerTop + totalH) {
      return null;
    }
    const rawC = Math.floor((x - mapLeft) / tileSize);
    const rawR = Math.floor((y - mapTop) / tileSize);
    const r = ((rawR % H) + H) % H;
    const c = ((rawC % W) + W) % W;
    return {
      r,
      c,
      inCore: rawR >= 0 && rawR < H && rawC >= 0 && rawC < W,
    };
  }

  getAgentAt(r, c) {
    if (!this.frame) return null;
    const { H, W, ownerId } = this.frame;
    if (r < 0 || r >= H || c < 0 || c >= W) return null;
    const id = ownerId[r * W + c];
    if (id < 0) return null;
    return this.agentMap.get(id) || { id };
  }

  /**
   * Rich plain-English metadata for a tile, powering the Hover Inspector Tooltip.
   */
  getTileInfo(r, c, inCoreOrOpts = true) {
    if (!this.frame) return null;
    const { H, W, ownerId, coalitionRgb, geneRgb, fertility, passable, churn } = this.frame;
    if (r < 0 || r >= H || c < 0 || c >= W) return null;

    const inCore =
      typeof inCoreOrOpts === 'object' && inCoreOrOpts !== null
        ? Boolean(inCoreOrOpts.inCore ?? true)
        : Boolean(inCoreOrOpts);

    const idx = r * W + c;
    const isPassable = passable[idx] !== 0;
    const fertRaw = fertility[idx];
    const fertilityMultiplier = Number(((fertRaw / 255) * 2.0).toFixed(2));
    const churnNorm = churn[idx] / 255;
    const churnLabel =
      churnNorm >= 0.55 ? 'Hot Frontier' : churnNorm >= 0.2 ? 'Active Border' : 'Calm';

    let terrain = 'plains';
    let terrainLabel = 'Open Land';
    if (!isPassable) {
      terrain = 'mountain';
      terrainLabel = 'Mountain Barrier';
    } else if (fertRaw > 165) {
      terrain = 'oasis';
      terrainLabel = 'Fertile Oasis';
    } else if (fertRaw < 80) {
      terrain = 'desert';
      terrainLabel = 'Arid Desert';
    }

    const colorVisible = this._isColorVisible();
    const oid = isPassable ? ownerId[idx] : -1;
    const owner = oid >= 0 ? this.agentMap.get(oid) || { id: oid } : null;
    const isCapital = Boolean(
      owner && Array.isArray(owner.pos) && owner.pos[0] === r && owner.pos[1] === c
    );

    let teamName = null;
    let teamShare = null;
    let rawTeamRgb = null;
    let teamRgb = null;

    if (owner) {
      const o3 = idx * 3;
      rawTeamRgb = owner.rgb
        ? [owner.rgb[0], owner.rgb[1], owner.rgb[2]]
        : [coalitionRgb[o3], coalitionRgb[o3 + 1], coalitionRgb[o3 + 2]];
      teamRgb = harmonizeTeamRgb(rawTeamRgb);
      const clade =
        owner.coalition_id !== undefined ? this.cladeMap.get(owner.coalition_id) : null;
      teamName = clade?.name || owner.coalition_name || `Team #${owner.coalition_id ?? owner.id}`;
      teamShare = typeof clade?.share === 'number' ? clade.share : null;
    }

    // Active-lens plain-English explanation for THIS specific tile
    let lensNote = '';
    if (!isPassable) {
      lensNote = 'Impassable mountain wall — blocks raids, movement, and open-border trade.';
    } else if (this.lens === 'heat') {
      lensNote =
        churnNorm >= 0.55
          ? 'Border Heat: glowing hotspot — ownership flipped here repeatedly.'
          : churnNorm >= 0.2
            ? 'Border Heat: contested frontier with recent territorial changes.'
            : 'Border Heat: calm ground with no recent border clashes.';
    } else if (!owner) {
      lensNote =
        terrain === 'oasis'
          ? 'Unclaimed fertile oasis — bonus harvest waiting to be claimed.'
          : terrain === 'desert'
            ? 'Unclaimed dry desert — low food yield.'
            : 'Unclaimed empty land — creatures can expand or be born here.';
    } else if (this.lens === 'genes') {
      const o3 = idx * 3;
      const gr = geneRgb[o3];
      const gg = geneRgb[o3 + 1];
      const gb = geneRgb[o3 + 2];
      const maxC = Math.max(gr, gg, gb);
      const minC = Math.min(gr, gg, gb);
      let lean = 'Balanced instincts';
      if (maxC - minC >= 18) {
        if (gr >= gg && gr >= gb) lean = 'Red-tinted: strong Raider instinct';
        else if (gg >= gr && gg >= gb) lean = 'Green-tinted: generous Gifter instinct';
        else lean = 'Blue-tinted: Open-Borders builder';
      }
      lensNote = `Secret Personality: ${lean}.`;
    } else if (this.lens === 'silk_roads') {
      const edges = this.frame.meta?.clear_edges || [];
      let deg = 0;
      for (const e of edges) {
        if (e.from_id === owner.id || e.to_id === owner.id) deg++;
      }
      lensNote =
        deg >= 3
          ? `Silk Roads: major trade hub with ${deg} open borders.`
          : deg > 0
            ? `Silk Roads: linked via ${deg} open-border ${deg === 1 ? 'route' : 'routes'}.`
            : 'Silk Roads: no open borders yet.';
    } else if (this.lens === 'drama') {
      lensNote = 'Live Drama: watch for crimson raids, gold gifts, and violet betrayals.';
    } else {
      // empires lens
      if (!colorVisible) {
        lensNote = 'Team Color Sight is OFF — tint is family heritage only; neighbors act independently.';
      } else if (teamShare !== null) {
        lensNote = `Empires: ${teamName} holds ${Math.round(teamShare * 100)}% of claimed land.`;
      } else {
        lensNote = `Empires: territory flying the ${teamName} banner.`;
      }
    }

    return {
      r,
      c,
      inCore,
      terrain,
      terrainLabel,
      fertilityMultiplier,
      churnNorm,
      churnLabel,
      owner,
      isCapital,
      teamName,
      teamShare,
      teamRgb,
      rawTeamRgb,
      colorVisible,
      lensNote,
    };
  }

  /**
   * Compact cached summary of terrain, empires, and standout creatures for Map Key & quick jumps.
   */
  getWorldSummary() {
    if (!this.frame) {
      return {
        hasMountains: false,
        hasOases: false,
        hasDeserts: false,
        hasUnclaimed: true,
        unclaimedCount: 0,
        ownedCount: 0,
        mountainCount: 0,
        totalTiles: 0,
        colorVisible: true,
        largestEmpire: null,
        topEmpires: [],
        biggestAgent: null,
        mostActiveAgent: null,
      };
    }
    if (this._cachedWorldSummary) return this._cachedWorldSummary;

    const { H, W, ownerId, fertility, passable } = this.frame;
    const totalTiles = H * W;
    let unclaimedCount = 0;
    let ownedCount = 0;
    let mountainCount = 0;
    let hasOases = false;
    let hasDeserts = false;

    for (let i = 0; i < totalTiles; i++) {
      if (passable[i] === 0) {
        mountainCount++;
        continue;
      }
      const f = fertility[i];
      if (f > 165) hasOases = true;
      else if (f < 80) hasDeserts = true;
      if (ownerId[i] < 0) unclaimedCount++;
      else ownedCount++;
    }

    const agents = this.frame.meta?.agents || [];
    const topAgentByCoalition = new Map();
    let biggestAgent = null;
    let mostActiveAgent = null;
    let bestActivityScore = -1;

    // Count recent open-border edges + events per creature for mostActiveAgent
    const degreeById = new Map();
    for (const e of this.frame.meta?.clear_edges || []) {
      degreeById.set(e.from_id, (degreeById.get(e.from_id) || 0) + 1);
      degreeById.set(e.to_id, (degreeById.get(e.to_id) || 0) + 1);
    }

    for (const a of agents) {
      const land = Number(a.land) || 0;
      const vit = Number(a.vit) || 0;
      const curTop = topAgentByCoalition.get(a.coalition_id);
      if (!curTop || land > (Number(curTop.land) || 0)) {
        topAgentByCoalition.set(a.coalition_id, a);
      }
      if (!biggestAgent || land > (Number(biggestAgent.land) || 0)) {
        biggestAgent = a;
      }
      const agg = Number(a.aggression) || 0;
      const gen = Number(a.generosity) || 0;
      const deg = degreeById.get(a.id) || 0;
      const score = deg * 1.4 + (agg + gen) * 2.0 + Math.sqrt(Math.max(1, land)) * 0.6;
      if (score > bestActivityScore) {
        bestActivityScore = score;
        mostActiveAgent = a;
      }
    }

    const formatAgentBrief = (a) =>
      a
        ? {
            id: a.id,
            name: a.name || `Creature #${a.id}`,
            land: Number(a.land) || 0,
            vit: Number(a.vit) || 0,
            coalition_id: a.coalition_id,
            rgb: harmonizeTeamRgb(a.rgb),
          }
        : null;

    const clades = [...(this.frame.meta?.clade_shares || [])]
      .filter((c) => c && (Number(c.share) || 0) > 0)
      .sort((a, b) => (Number(b.share) || 0) - (Number(a.share) || 0));

    const topEmpires = clades.slice(0, 4).map((cl) => {
      const lead = topAgentByCoalition.get(cl.id);
      const rawRgb = cl.rgb ? [cl.rgb[0], cl.rgb[1], cl.rgb[2]] : [148, 163, 184];
      return {
        id: cl.id,
        name: cl.name || `Team #${cl.id}`,
        rgb: harmonizeTeamRgb(rawRgb),
        rawRgb,
        share: Number(cl.share) || 0,
        members: cl.members ?? 0,
        tiles: cl.tiles ?? 0,
        topAgentId: lead ? lead.id : null,
      };
    });

    this._cachedWorldSummary = {
      hasMountains: mountainCount > 0,
      hasOases,
      hasDeserts,
      hasUnclaimed: unclaimedCount > 0,
      unclaimedCount,
      ownedCount,
      mountainCount,
      totalTiles,
      colorVisible: this._isColorVisible(),
      largestEmpire: topEmpires[0] || null,
      topEmpires,
      biggestAgent: formatAgentBrief(biggestAgent),
      mostActiveAgent: formatAgentBrief(mostActiveAgent || biggestAgent),
    };
    return this._cachedWorldSummary;
  }

  requestRedraw() {
    this._needsRedraw = true;
    if (!this._rafId) {
      this._rafId = requestAnimationFrame((ts) => this._tick(ts));
    }
  }

  _tick(now) {
    this._rafId = null;

    if (this.effects.length > 0) {
      this.effects = this.effects.filter((e) => now - e.createdAt < e.duration);
    }
    if (this.beacon && now - this.beacon.startedAt >= this.beacon.duration) {
      this.beacon = null;
    }
    if (this._colorLerp && now - this._colorLerp.startedAt >= this._colorLerp.duration) {
      this._colorLerp = null;
    }

    const hasActiveAnim =
      this.effects.length > 0 ||
      this.beacon !== null ||
      this._colorLerp !== null ||
      this.selectedAgentId !== null;

    if (this._needsRedraw || hasActiveAnim) {
      this._needsRedraw = false;
      this.render(now);
    }

    if (hasActiveAnim) {
      this._rafId = requestAnimationFrame((ts) => this._tick(ts));
    }
  }

  render(now = performance.now()) {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);

    if (!this.frame || !this.layout) {
      this._drawPlaceholder(ctx);
      ctx.restore();
      return;
    }

    const { mapLeft, mapTop, mapW, mapH, padTiles, tileSize, H, W } = this.layout;

    // Optional toroidal ghost wrap margin around the core island
    if (padTiles > 0) {
      this._drawGhostMargin(ctx, now);
    }

    // Core Island Frame backdrop
    ctx.fillStyle = PALETTE.backdrop;
    ctx.fillRect(mapLeft - 2, mapTop - 2, mapW + 4, mapH + 4);

    // Draw main grid according to active lens
    this._drawTiles(ctx, mapLeft, mapTop, tileSize, 0, H, 0, W, now);

    // Subtle selection spotlight veil (dims non-selected tiles so chosen creature pops)
    if (this.selectedAgentId !== null) {
      this._drawSelectionSpotlightVeil(ctx);
    }

    // Restrained empire territory labels on large contiguous empires (Empires lens + colorVisible)
    if (
      this.lens === 'empires' &&
      this._isColorVisible() &&
      tileSize >= 14 &&
      this.selectedAgentId === null
    ) {
      this._drawEmpireLabels(ctx);
    }

    // Overlay: Silk Roads (primary in silk_roads lens, or overlaid when checked)
    if (this.lens === 'silk_roads' || this.overlaySilk) {
      this._drawSilkRoads(ctx, this.lens === 'silk_roads' ? 1.0 : 0.80, this.lens === 'silk_roads');
    }

    // Overlay: Live Drama sparks (or persistent static overlays when paused / in Instant Replay)
    if (this.lens === 'drama' || this.overlaySparks) {
      const sparkAlpha =
        this.lens === 'drama' ? 1.0 : this.lens === 'silk_roads' ? 0.28 : 0.84;
      const showPinned =
        (this.isReplayFrame || Boolean(this.frame?.meta?.paused)) &&
        this.effects.length === 0 &&
        this.pinnedEvents.length > 0;
      if (showPinned) {
        this._drawPinnedEvents(ctx, sparkAlpha * 0.72);
      } else {
        this._drawEffects(ctx, now, sparkAlpha);
      }
    }

    // Selected creature friend / grudge relationship links on canvas
    if (this.selectedAgentId !== null) {
      this._drawRelationLinks(ctx);
    }

    // Creature home / capital markers drawn crisp above dimmed background & labels
    this._drawCreatureMarkers(ctx, mapLeft, mapTop, tileSize);

    // Persistent fallen-creature tombstones for deaths occurring on this round frame
    if (this.deathMarkers.size > 0) {
      this._drawDeathMarkers(ctx, mapLeft, mapTop, tileSize);
    }

    // Bright spotlight for a hovered event in the Round Trace panel
    if (this.highlightedEvent) {
      this._drawHighlightedEvent(ctx, this.highlightedEvent);
    }

    // Selection & Hover agent territory outlines
    if (this.hoveredAgentId !== null && this.hoveredAgentId !== this.selectedAgentId) {
      this._drawAgentOutline(ctx, this.hoveredAgentId, 'rgba(224, 242, 254, 0.92)', 2.0, false);
    }
    if (this.selectedAgentId !== null) {
      const pulse = 0.72 + 0.28 * Math.sin(now * 0.007);
      this._drawAgentOutline(
        ctx,
        this.selectedAgentId,
        `rgba(56, 189, 248, ${pulse.toFixed(2)})`,
        2.6,
        true
      );
    }

    // Crisp outer island frame
    ctx.strokeStyle = this.wrapMargin ? PALETTE.wrapFrame : 'rgba(148, 163, 184, 0.34)';
    ctx.lineWidth = this.wrapMargin ? 1.8 : 1.25;
    ctx.setLineDash(this.wrapMargin ? [6, 4] : []);
    ctx.strokeRect(mapLeft - 0.5, mapTop - 0.5, mapW + 1, mapH + 1);
    ctx.setLineDash([]);

    // Epicenter beacon (Chronicle click)
    if (this.beacon) {
      this._drawBeacon(ctx, now);
    }

    // Hover reticle or active paint brush radius ring
    if (this.hoverTile) {
      this._drawBrushCursor(ctx);
    }

    ctx.restore();
  }

  _drawPlaceholder(ctx) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 13px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Connecting to Living Island…', this.cssWidth * 0.5, this.cssHeight * 0.5);
  }

  _drawGhostMargin(ctx, now = performance.now()) {
    const { H, W, padTiles, outerLeft, outerTop, totalW, totalH, mapLeft, mapTop, mapW, mapH, tileSize } =
      this.layout;

    // 1. Mirrored ghost tiles at low opacity
    ctx.save();
    ctx.globalAlpha = 0.28;
    for (let gr = -padTiles; gr < H + padTiles; gr++) {
      for (let gc = -padTiles; gc < W + padTiles; gc++) {
        if (gr >= 0 && gr < H && gc >= 0 && gc < W) continue;
        const r = ((gr % H) + H) % H;
        const c = ((gc % W) + W) % W;
        const x = mapLeft + gc * tileSize;
        const y = mapTop + gr * tileSize;
        this._fillSingleTile(ctx, r, c, x, y, tileSize, true, now);
      }
    }
    ctx.restore();

    // 2. Subtle dark veil + diagonal crosshatch confined strictly to the ghost rim
    ctx.save();
    ctx.beginPath();
    ctx.rect(outerLeft, outerTop, totalW, totalH);
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip('evenodd');

    ctx.fillStyle = 'rgba(7, 11, 20, 0.34)';
    ctx.fillRect(outerLeft, outerTop, totalW, totalH);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const step = 10;
    for (let d = -totalH; d < totalW + totalH; d += step) {
      ctx.moveTo(outerLeft + d, outerTop);
      ctx.lineTo(outerLeft + d - totalH, outerTop + totalH);
    }
    ctx.stroke();
    ctx.restore();

    // 3. Outer subtle border + clear corner tag explaining mirrored wrap context
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    ctx.lineWidth = 1;
    ctx.strokeRect(outerLeft + 0.5, outerTop + 0.5, totalW - 1, totalH - 1);

    const rimH = mapTop - outerTop;
    if (rimH >= 14) {
      const label = totalW >= 260 ? 'WRAP EDGE · MIRRORED' : 'WRAP EDGE';
      ctx.font = '700 9px Inter, system-ui, sans-serif';
      const tw = ctx.measureText(label).width;
      const pillW = tw + 12;
      const pillH = Math.min(16, rimH - 2);
      const px = outerLeft + 5;
      const py = outerTop + Math.max(1, Math.floor((rimH - pillH) * 0.5));
      drawRoundedRectPath(ctx, px, py, pillW, pillH, 4);
      ctx.fillStyle = 'rgba(7, 11, 20, 0.86)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = '#bae6fd';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, px + 6, py + pillH * 0.5 + 0.5);
    }
    ctx.restore();
  }

  _drawTiles(ctx, originX, originY, tileSize, r0, r1, c0, c1, now = performance.now()) {
    const { H, W, ownerId, coalitionRgb, passable } = this.frame;
    const isEmpireLike = this.lens === 'empires' || this.lens === 'silk_roads' || this.lens === 'drama';
    const colorVisible = this._isColorVisible();

    // Pass 1: Tile fills
    for (let r = r0; r < r1; r++) {
      const y = originY + r * tileSize;
      for (let c = c0; c < c1; c++) {
        const x = originX + c * tileSize;
        this._fillSingleTile(ctx, r, c, x, y, tileSize, false, now);
      }
    }

    // Pass 2: Crisp Territory & Parcel Borders
    const teamBorderW = Math.max(1.8, Math.min(3.0, tileSize * 0.125));
    const indivBorderW = Math.max(1.4, Math.min(2.2, tileSize * 0.095));

    for (let r = r0; r < r1; r++) {
      const y = originY + r * tileSize;
      const rUp = (r - 1 + H) % H;
      const rDn = (r + 1) % H;
      for (let c = c0; c < c1; c++) {
        const idx = r * W + c;
        if (passable[idx] === 0) continue;
        const oid = ownerId[idx];
        if (oid < 0) continue;

        const x = originX + c * tileSize;
        const cLt = (c - 1 + W) % W;
        const cRt = (c + 1) % W;

        const neighbors = [
          { nIdx: rUp * W + c, x1: x, y1: y, x2: x + tileSize, y2: y, ix: 0, iy: 1 },
          { nIdx: rDn * W + c, x1: x, y1: y + tileSize, x2: x + tileSize, y2: y + tileSize, ix: 0, iy: -1 },
          { nIdx: r * W + cLt, x1: x, y1: y, x2: x, y2: y + tileSize, ix: 1, iy: 0 },
          { nIdx: r * W + cRt, x1: x + tileSize, y1: y, x2: x + tileSize, y2: y + tileSize, ix: -1, iy: 0 },
        ];

        for (const nb of neighbors) {
          const nPass = passable[nb.nIdx];
          const nOid = ownerId[nb.nIdx];
          const againstEmptyOrWall = nPass === 0 || nOid < 0;
          const diffTeam =
            againstEmptyOrWall || !sameCoalitionColor(coalitionRgb, idx, nb.nIdx);

          if (this.lens === 'genes') {
            if (diffTeam) {
              const o3 = idx * 3;
              const [hr, hg, hb] = harmonizeTeamRgb([
                coalitionRgb[o3],
                coalitionRgb[o3 + 1],
                coalitionRgb[o3 + 2],
              ]);
              ctx.strokeStyle = rgbStr(hr, hg, hb, 0.92);
              ctx.lineWidth = Math.max(1.5, tileSize * 0.105);
              ctx.beginPath();
              ctx.moveTo(nb.x1, nb.y1);
              ctx.lineTo(nb.x2, nb.y2);
              ctx.stroke();
            } else if (nOid !== oid && tileSize >= 12) {
              ctx.strokeStyle = 'rgba(7, 11, 20, 0.35)';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(nb.x1, nb.y1);
              ctx.lineTo(nb.x2, nb.y2);
              ctx.stroke();
            }
          } else if (this.lens === 'heat') {
            if (diffTeam || (!colorVisible && nOid !== oid)) {
              ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(nb.x1, nb.y1);
              ctx.lineTo(nb.x2, nb.y2);
              ctx.stroke();
            }
          } else if (!colorVisible && this.lens === 'empires') {
            // Team Color Sight OFF: clearly outline EVERY independent creature's patch
            if (nOid !== oid || againstEmptyOrWall) {
              ctx.strokeStyle = againstEmptyOrWall ? PALETTE.teamBorder : PALETTE.individualBorder;
              ctx.lineWidth = againstEmptyOrWall ? teamBorderW : indivBorderW;
              ctx.beginPath();
              ctx.moveTo(nb.x1, nb.y1);
              ctx.lineTo(nb.x2, nb.y2);
              ctx.stroke();

              if (tileSize >= 12) {
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(nb.x1 + nb.ix, nb.y1 + nb.iy);
                ctx.lineTo(nb.x2 + nb.ix, nb.y2 + nb.iy);
                ctx.stroke();
              }
            }
          } else if (diffTeam) {
            ctx.strokeStyle = isEmpireLike ? PALETTE.teamBorder : 'rgba(7, 11, 20, 0.72)';
            ctx.lineWidth = teamBorderW;
            ctx.beginPath();
            ctx.moveTo(nb.x1, nb.y1);
            ctx.lineTo(nb.x2, nb.y2);
            ctx.stroke();

            // Subtle inner bright bevel on Empires lens
            if (this.lens === 'empires' && tileSize >= 12) {
              ctx.strokeStyle = 'rgba(255, 255, 255, 0.20)';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(nb.x1 + nb.ix, nb.y1 + nb.iy);
              ctx.lineTo(nb.x2 + nb.ix, nb.y2 + nb.iy);
              ctx.stroke();
            }
          } else if (nOid !== oid && this.lens === 'empires' && tileSize >= 10) {
            // Clean dashed teammate parcel divider (readable on light & dark fills alike)
            ctx.save();
            ctx.strokeStyle = PALETTE.parcelDark;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(nb.x1, nb.y1);
            ctx.lineTo(nb.x2, nb.y2);
            ctx.stroke();

            ctx.strokeStyle = PALETTE.parcelLight;
            ctx.setLineDash([2.5, 2.5]);
            ctx.beginPath();
            ctx.moveTo(nb.x1, nb.y1);
            ctx.lineTo(nb.x2, nb.y2);
            ctx.stroke();
            ctx.restore();
          }
        }
      }
    }
  }

  _drawMountainTile(ctx, x, y, tileSize, isGhost) {
    ctx.fillStyle = PALETTE.mountainBase;
    ctx.fillRect(x, y, tileSize, tileSize);

    if (tileSize >= 8 && !isGhost) {
      // Dark rocky shadow peak
      ctx.fillStyle = PALETTE.mountainShadow;
      ctx.beginPath();
      ctx.moveTo(x + tileSize * 0.1, y + tileSize * 0.88);
      ctx.lineTo(x + tileSize * 0.46, y + tileSize * 0.18);
      ctx.lineTo(x + tileSize * 0.9, y + tileSize * 0.88);
      ctx.closePath();
      ctx.fill();

      // Sunlit right ridge facet
      ctx.fillStyle = PALETTE.mountainLit;
      ctx.beginPath();
      ctx.moveTo(x + tileSize * 0.46, y + tileSize * 0.18);
      ctx.lineTo(x + tileSize * 0.9, y + tileSize * 0.88);
      ctx.lineTo(x + tileSize * 0.56, y + tileSize * 0.88);
      ctx.closePath();
      ctx.fill();

      // Crisp alpine crest / snow cap
      ctx.fillStyle = PALETTE.mountainCap;
      ctx.beginPath();
      ctx.moveTo(x + tileSize * 0.46, y + tileSize * 0.18);
      ctx.lineTo(x + tileSize * 0.62, y + tileSize * 0.44);
      ctx.lineTo(x + tileSize * 0.48, y + tileSize * 0.39);
      ctx.lineTo(x + tileSize * 0.34, y + tileSize * 0.44);
      ctx.closePath();
      ctx.fill();

      // Subtle ridge contour
      ctx.strokeStyle = 'rgba(7, 11, 20, 0.55)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, tileSize - 1, tileSize - 1);
    }
  }

  _fillSingleTile(ctx, r, c, x, y, tileSize, isGhost, now = performance.now()) {
    const { W, ownerId, coalitionRgb, geneRgb, fertility, passable, churn } = this.frame;
    const idx = r * W + c;
    const isPassable = passable[idx] !== 0;

    // Sculpted alpine mountain walls (unmistakable in ALL 5 lenses)
    if (!isPassable) {
      this._drawMountainTile(ctx, x, y, tileSize, isGhost);
      return;
    }

    const oid = ownerId[idx];
    const fert = fertility[idx]; // 128 = 1.0x, 230 = 1.8x oasis, 45 = 0.35x desert

    // Lens 5: Border Heat
    if (this.lens === 'heat') {
      const ch = churn[idx];
      if (oid < 0 && ch === 0) {
        ctx.fillStyle = '#151e2c';
      } else {
        ctx.fillStyle = heatColor(ch / 255);
      }
      ctx.fillRect(x, y, tileSize, tileSize);
      if (oid < 0 && ch === 0 && tileSize >= 10 && !isGhost) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, tileSize - 1, tileSize - 1);
      }
      return;
    }

    // Empty unclaimed passable land — calm, grounded earth palette
    if (oid < 0) {
      if (this.lens === 'silk_roads') {
        ctx.fillStyle = '#121b29';
      } else if (fert > 165) {
        ctx.fillStyle = PALETTE.oasisFill;
      } else if (fert < 80) {
        ctx.fillStyle = PALETTE.desertFill;
      } else {
        ctx.fillStyle = PALETTE.emptyFill;
      }
      ctx.fillRect(x, y, tileSize, tileSize);

      if (tileSize >= 8 && !isGhost) {
        // Subtle recessed ground grid so unclaimed soil immediately reads as empty land tiles
        ctx.strokeStyle = PALETTE.emptyGrid;
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, tileSize - 1, tileSize - 1);

        if (this.lens !== 'silk_roads') {
          if (fert > 165) {
            // Soft botanical meadow sprouts
            ctx.fillStyle = PALETTE.oasisPip;
            const rPip = Math.max(1.2, tileSize * 0.08);
            ctx.beginPath();
            ctx.arc(x + tileSize * 0.34, y + tileSize * 0.36, rPip, 0, Math.PI * 2);
            ctx.arc(x + tileSize * 0.66, y + tileSize * 0.62, rPip * 0.85, 0, Math.PI * 2);
            ctx.fill();
          } else if (fert < 80) {
            // Gentle sand dune ripples
            ctx.strokeStyle = PALETTE.desertRipple;
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(x + tileSize * 0.22, y + tileSize * 0.46);
            ctx.quadraticCurveTo(
              x + tileSize * 0.5,
              y + tileSize * 0.36,
              x + tileSize * 0.78,
              y + tileSize * 0.46
            );
            ctx.moveTo(x + tileSize * 0.28, y + tileSize * 0.68);
            ctx.quadraticCurveTo(
              x + tileSize * 0.52,
              y + tileSize * 0.60,
              x + tileSize * 0.74,
              y + tileSize * 0.68
            );
            ctx.stroke();
          } else if (tileSize >= 14) {
            // Tiny subtle center land dot to anchor empty ground perception
            ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
            ctx.fillRect(x + tileSize * 0.5 - 0.75, y + tileSize * 0.5 - 0.75, 1.5, 1.5);
          }
        }
      }
      return;
    }

    // Owned tile color
    const o3 = idx * 3;
    let cr, cg, cb;
    if (this.lens === 'genes') {
      [cr, cg, cb] = enhanceGeneRgb(geneRgb[o3], geneRgb[o3 + 1], geneRgb[o3 + 2]);
    } else {
      let rawR = coalitionRgb[o3];
      let rawG = coalitionRgb[o3 + 1];
      let rawB = coalitionRgb[o3 + 2];

      if (this._colorLerp && this._colorLerp.mask[idx]) {
        const t = Math.max(0, Math.min(1, (now - this._colorLerp.startedAt) / this._colorLerp.duration));
        if (t < 1) {
          const u = 1 - Math.pow(1 - t, 3);
          const fr = this._colorLerp.fromRgb;
          rawR = Math.round(fr[o3] + (rawR - fr[o3]) * u);
          rawG = Math.round(fr[o3 + 1] + (rawG - fr[o3 + 1]) * u);
          rawB = Math.round(fr[o3 + 2] + (rawB - fr[o3 + 2]) * u);
        }
      }
      [cr, cg, cb] = harmonizeTeamRgb([rawR, rawG, rawB]);

      // When Team Color Sight is OFF in Empires lens, give each creature subtle shade distinction
      if (this.lens === 'empires' && !this._isColorVisible()) {
        const delta = ownerShadeDelta(oid);
        cr = clampByte(cr + delta);
        cg = clampByte(cg + delta);
        cb = clampByte(cb + delta);
      }
    }

    // Mute map fills cleanly for Silk Roads or Live Drama lenses
    if (this.lens === 'silk_roads') {
      cr = Math.round(cr * 0.20 + 14);
      cg = Math.round(cg * 0.22 + 20);
      cb = Math.round(cb * 0.26 + 32);
    } else if (this.lens === 'drama') {
      cr = Math.round(cr * 0.44 + 12);
      cg = Math.round(cg * 0.44 + 16);
      cb = Math.round(cb * 0.44 + 24);
    }

    // Spotlight dimming when hovering an empire in Muller chart or Map Key
    if (this.spotlightCoalitionId !== null) {
      const cid = this.coalitionByOwner.get(oid);
      if (cid !== this.spotlightCoalitionId) {
        cr = Math.round(cr * 0.25 + 10);
        cg = Math.round(cg * 0.25 + 14);
        cb = Math.round(cb * 0.25 + 22);
      }
    }

    ctx.fillStyle = rgbStr(cr, cg, cb);
    ctx.fillRect(x, y, tileSize, tileSize);

    // Subtle oasis / desert tint over owned land in Empires lens
    if (this.lens === 'empires' && !isGhost) {
      if (fert > 165) {
        ctx.fillStyle = 'rgba(110, 231, 183, 0.16)';
        ctx.fillRect(x + 1, y + 1, tileSize - 2, tileSize - 2);
      } else if (fert < 80) {
        ctx.fillStyle = 'rgba(15, 10, 6, 0.24)';
        ctx.fillRect(x, y, tileSize, tileSize);
      }
    }
  }

  _drawSelectionSpotlightVeil(ctx) {
    const { H, W, ownerId } = this.frame;
    const { mapLeft, mapTop, tileSize } = this.layout;
    const sel = this.selectedAgentId;

    ctx.save();
    ctx.fillStyle = 'rgba(7, 11, 20, 0.36)';
    for (let r = 0; r < H; r++) {
      const y = mapTop + r * tileSize;
      for (let c = 0; c < W; c++) {
        const oid = ownerId[r * W + c];
        if (oid === sel) continue;
        if (oid >= 0 && (this.selectedClearedIds.has(oid) || this.selectedGrudgeIds.has(oid))) {
          ctx.fillStyle = 'rgba(7, 11, 20, 0.16)';
          ctx.fillRect(mapLeft + c * tileSize, y, tileSize, tileSize);
          ctx.fillStyle = 'rgba(7, 11, 20, 0.36)';
        } else {
          ctx.fillRect(mapLeft + c * tileSize, y, tileSize, tileSize);
        }
      }
    }
    ctx.restore();
  }

  _computeEmpireLabels() {
    if (this._cachedEmpireLabels) return this._cachedEmpireLabels;
    const { H, W, ownerId, passable } = this.frame;
    const totalTiles = H * W;
    const minTiles = Math.max(12, Math.round(totalTiles * 0.10));

    // Group non-wrapping connected components per coalition_id
    const visited = new Uint8Array(totalTiles);
    const bestCompByCoalition = new Map();
    const totalByCoalition = new Map();

    const queue = new Int32Array(totalTiles);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const start = r * W + c;
        if (visited[start] || passable[start] === 0) continue;
        const oid = ownerId[start];
        if (oid < 0) continue;
        const cid = this.coalitionByOwner.get(oid);
        if (cid === undefined || cid === null) continue;

        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        visited[start] = 1;
        let sumR = 0;
        let sumC = 0;
        const cells = [];

        while (head < tail) {
          const cur = queue[head++];
          const cr = Math.floor(cur / W);
          const cc = cur % W;
          sumR += cr;
          sumC += cc;
          cells.push(cur);

          const dirs = [
            [cr - 1, cc],
            [cr + 1, cc],
            [cr, cc - 1],
            [cr, cc + 1],
          ];
          for (const [nr, nc] of dirs) {
            if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
            const nIdx = nr * W + nc;
            if (visited[nIdx] || passable[nIdx] === 0) continue;
            const nOid = ownerId[nIdx];
            if (nOid < 0) continue;
            if (this.coalitionByOwner.get(nOid) !== cid) continue;
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }

        totalByCoalition.set(cid, (totalByCoalition.get(cid) || 0) + cells.length);
        const prev = bestCompByCoalition.get(cid);
        if (!prev || cells.length > prev.count) {
          const avgR = sumR / cells.length;
          const avgC = sumC / cells.length;
          // Rank candidate cells by interiority (same-team 4-neighbors) & proximity to centroid
          const candidates = cells.map((idx) => {
            const tr = Math.floor(idx / W);
            const tc = idx % W;
            let sameNb = 0;
            if (tr > 0 && ownerId[(tr - 1) * W + tc] >= 0 && this.coalitionByOwner.get(ownerId[(tr - 1) * W + tc]) === cid) sameNb++;
            if (tr < H - 1 && ownerId[(tr + 1) * W + tc] >= 0 && this.coalitionByOwner.get(ownerId[(tr + 1) * W + tc]) === cid) sameNb++;
            if (tc > 0 && ownerId[tr * W + (tc - 1)] >= 0 && this.coalitionByOwner.get(ownerId[tr * W + (tc - 1)]) === cid) sameNb++;
            if (tc < W - 1 && ownerId[tr * W + (tc + 1)] >= 0 && this.coalitionByOwner.get(ownerId[tr * W + (tc + 1)]) === cid) sameNb++;
            const distSq = (tr - avgR) * (tr - avgR) + (tc - avgC) * (tc - avgC);
            return { r: tr, c: tc, sameNb, distSq };
          });
          candidates.sort((a, b) => b.sameNb - a.sameNb || a.distSq - b.distSq);

          bestCompByCoalition.set(cid, {
            cid,
            count: cells.length,
            avgR,
            avgC,
            candidates: candidates.slice(0, 48),
          });
        }
      }
    }

    const labels = [];
    for (const [cid, comp] of bestCompByCoalition.entries()) {
      const total = totalByCoalition.get(cid) || comp.count;
      if (total < minTiles || comp.count < 10) continue;
      const clade = this.cladeMap.get(cid);
      const rawName = String(clade?.name || `Team #${cid}`).trim();
      // Concise first word so empire pills never truncate with "..." (preserve "Team #N" fallback)
      const tokens = rawName.split(/\s+/).filter(Boolean);
      const shortName =
        tokens.length >= 2 && tokens[0].toLowerCase() === 'team'
          ? `${tokens[0]} ${tokens[1]}`
          : (tokens[0] || rawName).slice(0, 11);
      const sharePct = Math.round(((clade?.share ?? total / totalTiles) || 0) * 100);
      const rgb = harmonizeTeamRgb(clade?.rgb || [148, 163, 184]);
      labels.push({
        cid,
        text: `${shortName} · ${sharePct}%`,
        rgb,
        avgR: comp.avgR,
        avgC: comp.avgC,
        candidates: comp.candidates,
        total,
      });
    }

    labels.sort((a, b) => b.total - a.total);
    this._cachedEmpireLabels = labels.slice(0, 4);
    return this._cachedEmpireLabels;
  }

  _resolveEmpireLabelPlacements(ctx) {
    if (this._cachedLabelPlacements) return this._cachedLabelPlacements;
    const labels = this._computeEmpireLabels();
    if (!labels.length) {
      this._cachedLabelPlacements = [];
      return this._cachedLabelPlacements;
    }

    const { H, W, ownerId, passable } = this.frame;
    const { mapLeft, mapTop, mapW, mapH, tileSize } = this.layout;
    const agents = this.frame.meta?.agents || [];

    // Pixel coordinates of every Creature Home emblem so no pill ever collides with a home dot
    const homeClear = Math.max(8, tileSize * 0.36);
    const homes = [];
    for (const a of agents) {
      if (!a.pos || a.pos.length < 2) continue;
      homes.push({
        x: mapLeft + (a.pos[1] + 0.5) * tileSize,
        y: mapTop + (a.pos[0] + 0.5) * tileSize,
      });
    }

    ctx.font = '700 10px Inter, system-ui, sans-serif';
    const placed = [];
    const pillH = 18;
    const padEdge = 4;

    for (const lb of labels) {
      const textW = ctx.measureText(lb.text).width;
      const pillW = Math.ceil(textW) + 18;
      let bestSlot = null;
      let bestScore = -Infinity;

      for (const cand of lb.candidates) {
        const cx = mapLeft + (cand.c + 0.5) * tileSize;
        const cy = mapTop + (cand.r + 0.5) * tileSize;
        const px = Math.max(mapLeft + padEdge, Math.min(mapLeft + mapW - pillW - padEdge, cx - pillW * 0.5));
        const py = Math.max(mapTop + padEdge, Math.min(mapTop + mapH - pillH - padEdge, cy - pillH * 0.5));

        // Ensure pill center still lies on a tile owned by this coalition
        const centerCol = Math.floor((px + pillW * 0.5 - mapLeft) / tileSize);
        const centerRow = Math.floor((py + pillH * 0.5 - mapTop) / tileSize);
        if (centerRow < 0 || centerRow >= H || centerCol < 0 || centerCol >= W) continue;
        const centerIdx = centerRow * W + centerCol;
        if (passable[centerIdx] === 0 || ownerId[centerIdx] < 0) continue;
        if (this.coalitionByOwner.get(ownerId[centerIdx]) !== lb.cid) continue;

        // Hard reject if any Creature Home dot falls inside or touches the pill bounding box
        let blocked = false;
        let minHomeDist = Infinity;
        for (const h of homes) {
          const dx = Math.max(px - h.x, 0, h.x - (px + pillW));
          const dy = Math.max(py - h.y, 0, h.y - (py + pillH));
          const dist = Math.hypot(dx, dy);
          if (dist < homeClear) {
            blocked = true;
            break;
          }
          if (dist < minHomeDist) minHomeDist = dist;
        }
        if (blocked) continue;

        // Hard reject if overlapping any already-placed empire pill
        for (const p of placed) {
          if (
            px < p.px + p.pillW + 4 &&
            px + pillW + 4 > p.px &&
            py < p.py + p.pillH + 4 &&
            py + pillH + 4 > p.py
          ) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        // Prefer clear interior slots farthest from home dots and near the territory centroid
        const centroidDist = Math.hypot(cand.r - lb.avgR, cand.c - lb.avgC);
        const homeBonus = Math.min(minHomeDist, tileSize * 2.5);
        const score = homeBonus * 2.2 + cand.sameNb * 8 - centroidDist * 3.0;
        if (score > bestScore) {
          bestScore = score;
          bestSlot = { cid: lb.cid, text: lb.text, rgb: lb.rgb, px, py, pillW, pillH };
        }
      }

      // If no unobstructed interior slot exists, cleanly skip the pill (Top Teams + tooltip already name it)
      if (bestSlot) {
        placed.push(bestSlot);
      }
    }

    this._cachedLabelPlacements = placed;
    return placed;
  }

  _drawEmpireLabels(ctx) {
    ctx.save();
    const placed = this._resolveEmpireLabelPlacements(ctx);
    if (!placed.length) {
      ctx.restore();
      return;
    }
    const { mapLeft, mapTop, mapW, mapH } = this.layout;

    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    ctx.font = '700 10px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    for (const lb of placed) {
      const dimmed =
        this.spotlightCoalitionId !== null && lb.cid !== this.spotlightCoalitionId;
      ctx.globalAlpha = dimmed ? 0.22 : 0.92;

      drawRoundedRectPath(ctx, lb.px, lb.py, lb.pillW, lb.pillH, 9);
      ctx.fillStyle = 'rgba(7, 11, 20, 0.80)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.20)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Team color swatch dot
      ctx.fillStyle = rgbStr(lb.rgb[0], lb.rgb[1], lb.rgb[2]);
      ctx.beginPath();
      ctx.arc(lb.px + 8.5, lb.py + lb.pillH * 0.5, 3.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(lb.text, lb.px + 15, lb.py + lb.pillH * 0.5 + 0.5);
    }

    ctx.restore();
  }

  _drawCreatureMarkers(ctx, originX, originY, tileSize) {
    if (tileSize < 8) return;
    const agents = this.frame.meta?.agents || [];
    if (agents.length === 0) return;

    const isMutedLens = this.lens === 'heat' || this.lens === 'silk_roads';
    const isGenes = this.lens === 'genes';

    ctx.save();
    for (const a of agents) {
      if (!a.pos || a.pos.length < 2) continue;
      const cx = originX + (a.pos[1] + 0.5) * tileSize;
      const cy = originY + (a.pos[0] + 0.5) * tileSize;

      const isSelected = a.id === this.selectedAgentId;
      const isHovered = a.id === this.hoveredAgentId;
      const isFriend = this.selectedAgentId !== null && this.selectedClearedIds.has(a.id);
      const isGrudge = this.selectedAgentId !== null && this.selectedGrudgeIds.has(a.id);
      const dimmedBySpotlight =
        this.spotlightCoalitionId !== null && a.coalition_id !== this.spotlightCoalitionId;
      const dimmedBySelect =
        this.selectedAgentId !== null && !isSelected && !isFriend && !isGrudge;

      const land = Number(a.land) || 1;
      const baseR = isMutedLens
        ? Math.max(1.8, Math.min(3.5, tileSize * 0.13))
        : isGenes
          ? Math.max(2.3, Math.min(5.2, tileSize * 0.17))
          : Math.max(2.8, Math.min(6.8, tileSize * 0.21 + (land >= 8 ? 0.9 : 0)));
      const rad = isSelected ? baseR + 1.5 : isHovered ? baseR + 0.9 : baseR;

      const alpha = dimmedBySpotlight
        ? 0.22
        : dimmedBySelect
          ? 0.42
          : isMutedLens
            ? 0.65
            : 0.98;
      ctx.globalAlpha = alpha;

      // Dark outer halo for instant readability over bright or dark land
      ctx.fillStyle = PALETTE.homeHalo;
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 1.6, 0, Math.PI * 2);
      ctx.fill();

      // Bright ivory core emblem
      ctx.fillStyle = isSelected ? '#e0f2fe' : PALETTE.homeCore;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(1.4, rad * 0.64), 0, Math.PI * 2);
      ctx.fill();

      // Vitality health arc ring (drawn whenever tileSize >= 12 and not heat/silk muted)
      if (!isMutedLens && tileSize >= 12) {
        const vit = Math.max(0, Math.min(100, Number(a.vit ?? 80)));
        const frac = vit / 100;
        const ringColor = isFriend
          ? '#34d399'
          : isGrudge
            ? '#fb7185'
            : vitalityRingColor(vit);

        // Faint full ring track
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
        ctx.lineWidth = Math.max(1.3, Math.min(2.3, tileSize * 0.08));
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.stroke();

        // Active health arc starting at 12 o'clock
        ctx.strokeStyle = ringColor;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.arc(cx, cy, rad, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * frac);
        ctx.stroke();
      } else if (isFriend || isGrudge) {
        ctx.strokeStyle = isFriend ? '#34d399' : '#fb7185';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(cx, cy, rad + 0.8, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Subtle golden center crown pip for large landholders (Empires lens)
      if (this.lens === 'empires' && land >= 10 && tileSize >= 16) {
        ctx.fillStyle = '#facc15';
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(1.3, rad * 0.3), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  _drawSilkRoads(ctx, opacity, primaryMode = false) {
    const edges = this.frame?.meta?.clear_edges || [];
    const { mapLeft, mapTop, mapW, mapH, tileSize, H, W } = this.layout;

    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    if (edges.length === 0) {
      if (primaryMode) {
        const msg = 'No open-border highways yet — press Play or raise Trade Bonus';
        ctx.font = '600 11px Inter, system-ui, sans-serif';
        const tw = ctx.measureText(msg).width;
        const pw = Math.min(mapW - 16, tw + 22);
        const ph = 26;
        const px = mapLeft + (mapW - pw) * 0.5;
        const py = mapTop + mapH - ph - 12;
        drawRoundedRectPath(ctx, px, py, pw, ph, 13);
        ctx.fillStyle = 'rgba(7, 11, 20, 0.82)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = '#bae6fd';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(msg, px + pw * 0.5, py + ph * 0.5 + 0.5, pw - 14);
      }
      ctx.restore();
      return;
    }

    const degreeCount = new Map();
    ctx.globalAlpha = opacity;
    ctx.lineCap = 'round';

    const glowW = primaryMode
      ? Math.max(4.0, tileSize * 0.28)
      : Math.max(2.6, tileSize * 0.18);
    const coreW = primaryMode
      ? Math.max(1.6, tileSize * 0.10)
      : Math.max(1.1, tileSize * 0.065);

    for (const edge of edges) {
      if (!edge.from_pos || !edge.to_pos) continue;
      const r1 = edge.from_pos[0];
      const c1 = edge.from_pos[1];
      const r2 = edge.to_pos[0];
      const c2 = edge.to_pos[1];

      degreeCount.set(edge.from_id, (degreeCount.get(edge.from_id) || 0) + 1);
      degreeCount.set(edge.to_id, (degreeCount.get(edge.to_id) || 0) + 1);

      const dr = wrapDelta(r1, r2, H);
      const dc = wrapDelta(c1, c2, W);
      const wraps = Math.abs(r2 - r1) > H * 0.5 || Math.abs(c2 - c1) > W * 0.5;

      const x1 = mapLeft + (c1 + 0.5) * tileSize;
      const y1 = mapTop + (r1 + 0.5) * tileSize;

      const glowColor = primaryMode ? 'rgba(56, 189, 248, 0.50)' : PALETTE.silkGlow;
      const coreColor = primaryMode ? 'rgba(254, 240, 138, 0.96)' : PALETTE.silkCore;

      if (!wraps) {
        const x2 = mapLeft + (c2 + 0.5) * tileSize;
        const y2 = mapTop + (r2 + 0.5) * tileSize;
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5;
        const nx = -(y2 - y1) * 0.15;
        const ny = (x2 - x1) * 0.15;

        ctx.strokeStyle = glowColor;
        ctx.lineWidth = glowW;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx + nx, my + ny, x2, y2);
        ctx.stroke();

        ctx.strokeStyle = coreColor;
        ctx.lineWidth = coreW;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx + nx, my + ny, x2, y2);
        ctx.stroke();
      } else {
        // Wrapped border exit/entry stubs clipped cleanly at island boundary
        const tx1 = x1 + dc * tileSize * 0.52;
        const ty1 = y1 + dr * tileSize * 0.52;
        const x2 = mapLeft + (c2 + 0.5) * tileSize;
        const y2 = mapTop + (r2 + 0.5) * tileSize;
        const tx2 = x2 - dc * tileSize * 0.52;
        const ty2 = y2 - dr * tileSize * 0.52;

        ctx.strokeStyle = glowColor;
        ctx.lineWidth = glowW * 0.85;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(tx1, ty1);
        ctx.moveTo(x2, y2);
        ctx.lineTo(tx2, ty2);
        ctx.stroke();

        ctx.strokeStyle = coreColor;
        ctx.lineWidth = coreW;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(tx1, ty1);
        ctx.moveTo(x2, y2);
        ctx.lineTo(tx2, ty2);
        ctx.stroke();
      }
    }

    // Glowing trade hub rings
    const agents = this.frame?.meta?.agents || [];
    for (const a of agents) {
      const deg = degreeCount.get(a.id) || 0;
      if (deg < 2 || !a.pos) continue;
      const cx = mapLeft + (a.pos[1] + 0.5) * tileSize;
      const cy = mapTop + (a.pos[0] + 0.5) * tileSize;
      const rad = Math.min(tileSize * (primaryMode ? 0.46 : 0.38), 3.0 + deg * 0.85);

      ctx.fillStyle = deg >= 3 ? 'rgba(250, 204, 21, 0.28)' : 'rgba(56, 189, 248, 0.24)';
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = deg >= 3 ? '#facc15' : '#38bdf8';
      ctx.strokeStyle = '#070b14';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, rad * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }

  _drawRelationLinks(ctx) {
    const sel = this.agentMap.get(this.selectedAgentId);
    if (!sel || !sel.pos || (this.selectedClearedIds.size === 0 && this.selectedGrudgeIds.size === 0)) {
      return;
    }
    const { mapLeft, mapTop, mapW, mapH, tileSize, H, W } = this.layout;
    const x1 = mapLeft + (sel.pos[1] + 0.5) * tileSize;
    const y1 = mapTop + (sel.pos[0] + 0.5) * tileSize;

    const drawSet = (idSet, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      for (const tid of idSet) {
        const target = this.agentMap.get(tid);
        if (!target || !target.pos) continue;
        const dr = wrapDelta(sel.pos[0], target.pos[0], H);
        const dc = wrapDelta(sel.pos[1], target.pos[1], W);
        const x2 = x1 + dc * tileSize;
        const y2 = y1 + dr * tileSize;
        const mx = (x1 + x2) * 0.5 - (y2 - y1) * 0.14;
        const my = (y1 + y2) * 0.5 + (x2 - x1) * 0.14;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx, my, x2, y2);
        ctx.stroke();
      }
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    drawSet(this.selectedClearedIds, 'rgba(52, 211, 153, 0.88)');
    drawSet(this.selectedGrudgeIds, 'rgba(251, 113, 133, 0.90)');

    ctx.setLineDash([]);
    ctx.restore();
  }

  _drawEffects(ctx, now, opacity) {
    if (this.effects.length === 0) return;
    const { mapLeft, mapTop, mapW, mapH, tileSize, H, W } = this.layout;

    ctx.save();
    // Strictly clip animated arcs & raid crosses to core island so nothing spills into the void
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    for (const ef of this.effects) {
      const t = (now - ef.createdAt) / ef.duration;
      if (t < 0 || t >= 1) continue;
      const alpha = (1 - t) * opacity;

      const r1 = ef.from[0];
      const c1 = ef.from[1];
      const r2 = ef.to[0];
      const c2 = ef.to[1];
      const x1 = mapLeft + (c1 + 0.5) * tileSize;
      const y1 = mapTop + (r1 + 0.5) * tileSize;

      const dr = wrapDelta(r1, r2, H);
      const dc = wrapDelta(c1, c2, W);
      const x2 = x1 + dc * tileSize;
      const y2 = y1 + dr * tileSize;

      if (ef.type === 'offer' || ef.type === 'offer_land') {
        const mx = (x1 + x2) * 0.5 - (y2 - y1) * 0.22;
        const my = (y1 + y2) * 0.5 + (x2 - x1) * 0.22;
        const col = ef.type === 'offer_land' ? [52, 211, 153] : [251, 191, 36];

        ctx.strokeStyle = rgbStr(col[0], col[1], col[2], alpha * 0.80);
        ctx.lineWidth = Math.max(1.6, tileSize * 0.105);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx, my, x2, y2);
        ctx.stroke();

        const u = Math.min(1, t * 1.35);
        const omt = 1 - u;
        const sx = omt * omt * x1 + 2 * omt * u * mx + u * u * x2;
        const sy = omt * omt * y1 + 2 * omt * u * my + u * u * y2;
        ctx.fillStyle = rgbStr(255, 251, 235, alpha);
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(2.3, tileSize * 0.15), 0, Math.PI * 2);
        ctx.fill();
      } else if (ef.type === 'attack') {
        ctx.strokeStyle = `rgba(244, 63, 94, ${(alpha * 0.94).toFixed(2)})`;
        ctx.lineWidth = Math.max(1.9, tileSize * 0.125);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        const slash = tileSize * (0.26 + t * 0.22);
        ctx.strokeStyle = `rgba(255, 228, 230, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x2 - slash, y2 - slash);
        ctx.lineTo(x2 + slash, y2 + slash);
        ctx.moveTo(x2 + slash * 0.72, y2 - slash * 0.72);
        ctx.lineTo(x2 - slash * 0.72, y2 + slash * 0.72);
        ctx.stroke();
      } else if (ef.type === 'schism') {
        const rad = tileSize * (0.4 + t * 2.1);
        ctx.strokeStyle = `rgba(192, 132, 252, ${(alpha * 0.96).toFixed(2)})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(x1, y1, rad, 0, Math.PI * 2);
        ctx.stroke();

        if (ef.shards) {
          for (const sh of ef.shards) {
            const dist = tileSize * (0.2 + t * 1.9 * sh.speed);
            const sx = x1 + Math.cos(sh.angle) * dist;
            const sy = y1 + Math.sin(sh.angle) * dist;
            ctx.fillStyle = `hsla(${sh.hue}, 95%, 68%, ${alpha.toFixed(2)})`;
            ctx.save();
            ctx.translate(sx, sy);
            ctx.rotate(sh.angle + t * 4);
            const sz = Math.max(2.5, tileSize * 0.18 * (1 - t * 0.4));
            ctx.fillRect(-sz * 0.5, -sz * 0.5, sz, sz * 1.4);
            ctx.restore();
          }
        }
      } else if (ef.type === 'birth') {
        const rad = tileSize * (0.25 + t * 0.85);
        ctx.strokeStyle = `rgba(52, 211, 153, ${(alpha * 0.92).toFixed(2)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x1, y1, rad, 0, Math.PI * 2);
        ctx.stroke();
      } else if (ef.type === 'kill' || ef.type === 'death') {
        const rad = tileSize * (0.2 + t * 0.95);
        ctx.strokeStyle = `rgba(251, 113, 133, ${(alpha * 0.84).toFixed(2)})`;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(x2, y2, rad, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawPinnedEvents(ctx, opacity) {
    if (!this.pinnedEvents || this.pinnedEvents.length === 0) return;
    const { mapLeft, mapTop, mapW, mapH, tileSize, H, W } = this.layout;
    const MAX_PINNED_DRAWN = 200;

    let drawList = this.pinnedEvents;
    if (drawList.length > MAX_PINNED_DRAWN) {
      const high = [];
      const rest = [];
      for (const ev of drawList) {
        if (!ev) continue;
        const t = ev.type;
        if (t === 'schism' || t === 'attack' || t === 'birth' || t === 'offer_land') {
          high.push(ev);
        } else if (t === 'offer') {
          rest.push(ev);
        }
      }
      if (high.length >= MAX_PINNED_DRAWN) {
        drawList = high.slice(0, MAX_PINNED_DRAWN);
      } else {
        rest.sort((a, b) => (Number(b.amount) || 0) - (Number(a.amount) || 0));
        drawList = high.concat(rest.slice(0, MAX_PINNED_DRAWN - high.length));
      }
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    for (const ev of drawList) {
      if (!ev || !Array.isArray(ev.from_pos) || ev.from_pos.length < 2) continue;
      const type = ev.type;
      if (type === 'colonize' || type === 'death' || type === 'kill') continue;

      const r1 = ev.from_pos[0];
      const c1 = ev.from_pos[1];
      const toPos = Array.isArray(ev.to_pos) && ev.to_pos.length >= 2 ? ev.to_pos : ev.from_pos;
      const r2 = toPos[0];
      const c2 = toPos[1];
      const x1 = mapLeft + (c1 + 0.5) * tileSize;
      const y1 = mapTop + (r1 + 0.5) * tileSize;
      const dr = wrapDelta(r1, r2, H);
      const dc = wrapDelta(c1, c2, W);
      const x2 = x1 + dc * tileSize;
      const y2 = y1 + dr * tileSize;

      if (type === 'attack') {
        ctx.strokeStyle = `rgba(244, 63, 94, ${(opacity * 0.78).toFixed(2)})`;
        ctx.lineWidth = Math.max(1.5, tileSize * 0.09);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Small directional arrowhead at target
        const ang = Math.atan2(y2 - y1, x2 - x1);
        const head = Math.max(4, tileSize * 0.22);
        ctx.fillStyle = `rgba(254, 205, 211, ${(opacity * 0.9).toFixed(2)})`;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(ang - 0.42), y2 - head * Math.sin(ang - 0.42));
        ctx.lineTo(x2 - head * Math.cos(ang + 0.42), y2 - head * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();
      } else if (type === 'offer' || type === 'offer_land') {
        const mx = (x1 + x2) * 0.5 - (y2 - y1) * 0.2;
        const my = (y1 + y2) * 0.5 + (x2 - x1) * 0.2;
        const col = type === 'offer_land' ? [52, 211, 153] : [251, 191, 36];
        ctx.strokeStyle = rgbStr(col[0], col[1], col[2], opacity * 0.52);
        ctx.lineWidth = Math.max(1.2, tileSize * 0.07);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx, my, x2, y2);
        ctx.stroke();
      } else if (type === 'schism') {
        ctx.strokeStyle = `rgba(192, 132, 252, ${(opacity * 0.95).toFixed(2)})`;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(x1, y1, Math.max(6, tileSize * 0.65), 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (type === 'birth') {
        ctx.strokeStyle = `rgba(52, 211, 153, ${(opacity * 0.85).toFixed(2)})`;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(x2, y2, Math.max(5, tileSize * 0.5), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawDeathMarkers(ctx, originX, originY, tileSize) {
    if (tileSize < 6) return;
    const { mapLeft, mapTop, mapW, mapH } = this.layout;
    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    for (const ev of this.deathMarkers.values()) {
      const [r, c] = ev.from_pos;
      const cx = originX + (c + 0.5) * tileSize;
      const cy = originY + (r + 0.5) * tileSize;
      const rad = Math.max(5.2, Math.min(10.5, tileSize * 0.36));
      const teamRgb = harmonizeTeamRgb(ev.actor_rgb || [244, 63, 94]);

      // Crimson outer alert ring
      ctx.fillStyle = 'rgba(136, 19, 55, 0.88)';
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 2.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 2.2, 0, Math.PI * 2);
      ctx.stroke();

      // Former team color inner ring
      ctx.strokeStyle = rgbStr(teamRgb[0], teamRgb[1], teamRgb[2], 0.95);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, cy, rad * 0.78, 0, Math.PI * 2);
      ctx.stroke();

      // Crisp white X marker
      const arm = Math.max(2.6, rad * 0.48);
      ctx.strokeStyle = '#fff1f2';
      ctx.lineWidth = 2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(cx - arm, cy - arm);
      ctx.lineTo(cx + arm, cy + arm);
      ctx.moveTo(cx + arm, cy - arm);
      ctx.lineTo(cx - arm, cy + arm);
      ctx.stroke();

      // Compact name tag when tiles are large enough
      if (tileSize >= 14 && ev.actor_name) {
        const label = `✕ ${ev.actor_name}`;
        ctx.font = '700 9.5px Inter, system-ui, sans-serif';
        const tw = ctx.measureText(label).width;
        const pw = tw + 10;
        const ph = 15;
        const px = Math.max(mapLeft + 3, Math.min(mapLeft + mapW - pw - 3, cx - pw * 0.5));
        const py = Math.max(mapTop + 3, cy - rad - ph - 4);
        drawRoundedRectPath(ctx, px, py, pw, ph, 4);
        ctx.fillStyle = 'rgba(136, 19, 55, 0.92)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(251, 113, 133, 0.8)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = '#fff1f2';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, px + pw * 0.5, py + ph * 0.5 + 0.5);
      }
    }
    ctx.restore();
  }

  _drawHighlightedEvent(ctx, ev) {
    if (!ev || !Array.isArray(ev.from_pos) || ev.from_pos.length < 2) return;
    const { mapLeft, mapTop, mapW, mapH, tileSize, H, W } = this.layout;
    const r1 = ev.from_pos[0];
    const c1 = ev.from_pos[1];
    const toPos = Array.isArray(ev.to_pos) && ev.to_pos.length >= 2 ? ev.to_pos : ev.from_pos;
    const r2 = toPos[0];
    const c2 = toPos[1];
    const x1 = mapLeft + (c1 + 0.5) * tileSize;
    const y1 = mapTop + (r1 + 0.5) * tileSize;
    const dr = wrapDelta(r1, r2, H);
    const dc = wrapDelta(c1, c2, W);
    const x2 = x1 + dc * tileSize;
    const y2 = y1 + dr * tileSize;

    const colorByType = {
      attack: '#fb7185',
      kill: '#f43f5e',
      death: '#f43f5e',
      offer: '#fbbf24',
      offer_land: '#34d399',
      colonize: '#34d399',
      birth: '#6ee7b7',
      schism: '#c084fc',
      color_change: '#38bdf8',
    };
    const stroke = colorByType[ev.type] || '#38bdf8';

    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    // Spotlight line/arc if two distinct points
    if (Math.hypot(x2 - x1, y2 - y1) >= 2) {
      ctx.strokeStyle = 'rgba(7, 11, 20, 0.85)';
      ctx.lineWidth = 6;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      ctx.strokeStyle = stroke;
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      const ang = Math.atan2(y2 - y1, x2 - x1);
      const head = Math.max(7, tileSize * 0.34);
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - head * Math.cos(ang - 0.42), y2 - head * Math.sin(ang - 0.42));
      ctx.lineTo(x2 - head * Math.cos(ang + 0.42), y2 - head * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
    }

    // Bright endpoint rings
    const ringR = Math.max(7, tileSize * 0.46);
    for (const [px, py] of [[x1, y1], [x2, y2]]) {
      ctx.strokeStyle = '#070b14';
      ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.arc(px, py, ringR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(px, py, ringR, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.restore();
  }

  _drawAgentOutline(ctx, agentId, strokeColor, lineWidth, drawHalo) {
    const { H, W, ownerId } = this.frame;
    const { mapLeft, mapTop, tileSize } = this.layout;

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.beginPath();

    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (ownerId[r * W + c] !== agentId) continue;
        const x = mapLeft + c * tileSize;
        const y = mapTop + r * tileSize;
        const rUp = (r - 1 + H) % H;
        const rDn = (r + 1) % H;
        const cLt = (c - 1 + W) % W;
        const cRt = (c + 1) % W;

        if (ownerId[rUp * W + c] !== agentId) {
          ctx.moveTo(x, y);
          ctx.lineTo(x + tileSize, y);
        }
        if (ownerId[rDn * W + c] !== agentId) {
          ctx.moveTo(x, y + tileSize);
          ctx.lineTo(x + tileSize, y + tileSize);
        }
        if (ownerId[r * W + cLt] !== agentId) {
          ctx.moveTo(x, y);
          ctx.lineTo(x, y + tileSize);
        }
        if (ownerId[r * W + cRt] !== agentId) {
          ctx.moveTo(x + tileSize, y);
          ctx.lineTo(x + tileSize, y + tileSize);
        }
      }
    }
    ctx.stroke();

    if (drawHalo) {
      const ag = this.agentMap.get(agentId);
      if (ag?.pos) {
        const cx = mapLeft + (ag.pos[1] + 0.5) * tileSize;
        const cy = mapTop + (ag.pos[0] + 0.5) * tileSize;
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(5.5, tileSize * 0.34), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawBeacon(ctx, now) {
    const b = this.beacon;
    const elapsed = now - b.startedAt;
    const t = elapsed / b.duration;
    if (t >= 1) return;
    const { mapLeft, mapTop, mapW, mapH, tileSize } = this.layout;
    const cx = mapLeft + (b.c + 0.5) * tileSize;
    const cy = mapTop + (b.r + 0.5) * tileSize;

    ctx.save();
    ctx.beginPath();
    ctx.rect(mapLeft, mapTop, mapW, mapH);
    ctx.clip();

    for (let k = 0; k < 3; k++) {
      const phase = (t * 3 - k * 0.32) % 1;
      if (phase < 0) continue;
      const rad = tileSize * (0.4 + phase * 3.0);
      const alpha = (1 - phase) * (1 - t * 0.45);
      ctx.strokeStyle = rgbStr(b.rgb[0], b.rgb[1], b.rgb[2], alpha);
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawBrushCursor(ctx) {
    const { mapLeft, mapTop, tileSize } = this.layout;
    const { r, c } = this.hoverTile;
    const x = mapLeft + c * tileSize;
    const y = mapTop + r * tileSize;
    const cx = x + tileSize * 0.5;
    const cy = y + tileSize * 0.5;

    ctx.save();
    if (this.activeBrush === 'inspect') {
      // Crisp tile corner brackets ONLY — never a paint brush ring in Inspect mode
      const pad = 1.5;
      const len = Math.max(3, Math.min(7, tileSize * 0.32));
      const x0 = x + pad;
      const y0 = y + pad;
      const x1 = x + tileSize - pad;
      const y1 = y + tileSize - pad;

      ctx.strokeStyle = 'rgba(224, 242, 254, 0.94)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x0, y0 + len);
      ctx.lineTo(x0, y0);
      ctx.lineTo(x0 + len, y0);

      ctx.moveTo(x1 - len, y0);
      ctx.lineTo(x1, y0);
      ctx.lineTo(x1, y0 + len);

      ctx.moveTo(x0, y1 - len);
      ctx.lineTo(x0, y1);
      ctx.lineTo(x0 + len, y1);

      ctx.moveTo(x1 - len, y1);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1, y1 - len);
      ctx.stroke();
    } else if (this.activeBrush === 'drop_archetype' || this.activeBrush === 'drop_specimen') {
      // Violet target box + center drop crosshair
      ctx.fillStyle = 'rgba(167, 139, 250, 0.18)';
      ctx.fillRect(x + 1, y + 1, tileSize - 2, tileSize - 2);
      ctx.strokeStyle = 'rgba(196, 181, 253, 0.96)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, tileSize - 2, tileSize - 2);

      const arm = Math.max(3, tileSize * 0.22);
      ctx.beginPath();
      ctx.moveTo(cx - arm, cy);
      ctx.lineTo(cx + arm, cy);
      ctx.moveTo(cx, cy - arm);
      ctx.lineTo(cx, cy + arm);
      ctx.stroke();
    } else {
      // Color-coded paint brush preview ring (ONLY shown when a paint brush is active)
      const col = BRUSH_RING_COLORS[this.activeBrush] || {
        stroke: 'rgba(125, 211, 252, 0.88)',
        fill: 'rgba(56, 189, 248, 0.15)',
      };
      const pxRad = Math.max(tileSize * 0.5, this.brushRadius * tileSize);
      ctx.fillStyle = col.fill;
      ctx.strokeStyle = col.stroke;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, pxRad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Center anchor dot
      ctx.fillStyle = col.stroke;
      ctx.beginPath();
      ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}
