// Live Canvas Telemetry Charts: Muller Family-Ribbon, 2D Personality Scatter, and Multiverse Thumbnails

import { harmonizeTeamRgb } from './renderer.js';

function rgbCss(rgb, a = 1) {
  const r = rgb?.[0] ?? 148;
  const g = rgb?.[1] ?? 163;
  const b = rgb?.[2] ?? 184;
  return a >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${a})`;
}

function escHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function positionClampedTooltip(tooltipEl, containerW, containerH, x, y, html) {
  if (!tooltipEl) return;
  tooltipEl.innerHTML = html;
  tooltipEl.classList.remove('hidden');

  const tipW = tooltipEl.offsetWidth || 160;
  const tipH = tooltipEl.offsetHeight || 26;
  const pad = 6;

  let tx = x + 10;
  if (tx + tipW > containerW - pad) {
    tx = x - tipW - 10;
  }
  tx = Math.max(pad, Math.min(containerW - tipW - pad, tx));

  let ty = y - tipH - 8;
  if (ty < pad) {
    ty = y + 12;
  }
  ty = Math.max(pad, Math.min(containerH - tipH - pad, ty));

  tooltipEl.style.left = `${Math.round(tx)}px`;
  tooltipEl.style.top = `${Math.round(ty)}px`;
}

/**
 * Rolling stacked area ribbon chart of active team/clade shares over ~160 rounds.
 * Hovering any ribbon spotlights that empire on the main map.
 */
export class MullerChart {
  constructor(canvas, tooltipEl, { onHoverClade } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.tooltipEl = tooltipEl;
    this.onHoverClade = onHoverClade || (() => {});

    this.maxPoints = 160;
    this.history = []; // [{ round, clades: [{ id, name, rgb, share, members, tiles }] }]
    this.cladeOrder = []; // stable clade ID ordering
    this.cladeMeta = new Map(); // id -> { name, rgb }
    this.hoveredCladeId = null;
    this.hoveredRoundIdx = null;
    this.colorVisible = true;

    this.dpr = window.devicePixelRatio || 1;
    this.cssWidth = 1;
    this.cssHeight = 1;
    this.pad = { left: 32, right: 8, top: 10, bottom: 18 };

    this._resizeObserver = new ResizeObserver(() => this.resize());
    if (canvas.parentElement) this._resizeObserver.observe(canvas.parentElement);
    this._bindEvents();
    this.resize();
  }

  destroy() {
    this._resizeObserver.disconnect();
  }

  setColorVisible(visible) {
    const next = visible !== false;
    if (this.colorVisible !== next) {
      this.colorVisible = next;
      this.render();
    }
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    this.cssWidth = Math.max(1, Math.floor(rect.width));
    this.cssHeight = Math.max(1, Math.floor(rect.height));
    this.dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(this.cssWidth * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.cssHeight * this.dpr));
    this.render();
  }

  clear() {
    this.history = [];
    this.cladeOrder = [];
    this.cladeMeta.clear();
    this.hoveredCladeId = null;
    this.hoveredRoundIdx = null;
    this._hideTooltip();
    this.render();
  }

  pushFrame(round, cladeShares) {
    if (!Array.isArray(cladeShares)) return;
    const clean = cladeShares
      .filter((c) => c && c.share > 0)
      .map((c) => ({
        id: c.id,
        name: c.name || `Team #${c.id}`,
        rgb: harmonizeTeamRgb(c.rgb || [148, 163, 184]),
        share: Number(c.share) || 0,
        members: c.members ?? 0,
        tiles: c.tiles ?? 0,
      }));

    for (const c of clean) {
      if (!this.cladeMeta.has(c.id)) {
        this.cladeOrder.push(c.id);
      }
      this.cladeMeta.set(c.id, { name: c.name, rgb: c.rgb });
    }

    const last = this.history[this.history.length - 1];
    if (last && last.round === round) {
      last.clades = clean;
    } else if (last && round < last.round) {
      return;
    } else {
      this.history.push({ round, clades: clean });
      if (this.history.length > this.maxPoints) {
        this.history.shift();
      }
    }

    const seen = new Set();
    for (const pt of this.history) {
      for (const c of pt.clades) seen.add(c.id);
    }
    this.cladeOrder = this.cladeOrder.filter((id) => seen.has(id));

    this.render();
  }

  _bindEvents() {
    this.canvas.addEventListener('pointermove', (e) => {
      if (this.history.length === 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const { left, right, top, bottom } = this.pad;
      const plotW = Math.max(1, this.cssWidth - left - right);
      const plotH = Math.max(1, this.cssHeight - top - bottom);

      if (x < left || x > left + plotW || y < top || y > top + plotH) {
        this._clearHover();
        return;
      }

      const t = (x - left) / plotW;
      const idx =
        this.history.length === 1
          ? 0
          : Math.max(0, Math.min(this.history.length - 1, Math.round(t * (this.history.length - 1))));
      const pt = this.history[idx];
      const normY = 1 - (y - top) / plotH;

      const mapById = new Map(pt.clades.map((c) => [c.id, c]));
      let total = 0;
      for (const c of pt.clades) total += c.share;
      if (total <= 0) {
        this._clearHover();
        return;
      }

      let acc = 0;
      let hit = null;
      for (const cid of this.cladeOrder) {
        const c = mapById.get(cid);
        if (!c) continue;
        const frac = c.share / total;
        if (normY >= acc && normY <= acc + frac) {
          hit = c;
          break;
        }
        acc += frac;
      }

      if (hit) {
        const changed = this.hoveredCladeId !== hit.id || this.hoveredRoundIdx !== idx;
        this.hoveredRoundIdx = idx;
        if (this.hoveredCladeId !== hit.id) {
          this.hoveredCladeId = hit.id;
          this.onHoverClade(hit.id);
        }
        if (changed) this.render();

        const pct = Math.round((hit.share / total) * 100);
        const creatureWord = hit.members === 1 ? 'creature' : 'creatures';
        const swatch = `<span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${rgbCss(hit.rgb)};margin-right:5px;vertical-align:middle"></span>`;
        positionClampedTooltip(
          this.tooltipEl,
          this.cssWidth,
          this.cssHeight,
          x,
          y,
          `${swatch}<strong>${escHtml(hit.name)}</strong> • ${pct}% land • ${hit.members} ${creatureWord} • Round ${pt.round}`
        );
      } else {
        this._clearHover();
      }
    });

    this.canvas.addEventListener('pointerleave', () => this._clearHover());
  }

  _clearHover() {
    if (this.hoveredCladeId !== null || this.hoveredRoundIdx !== null) {
      this.hoveredCladeId = null;
      this.hoveredRoundIdx = null;
      this.onHoverClade(null);
      this.render();
    }
    this._hideTooltip();
  }

  _hideTooltip() {
    if (this.tooltipEl) this.tooltipEl.classList.add('hidden');
  }

  render() {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);

    const { left, right, top, bottom } = this.pad;
    const plotW = Math.max(1, this.cssWidth - left - right);
    const plotH = Math.max(1, this.cssHeight - top - bottom);

    // Plot frame & Y-axis ticks (0% / 50% / 100%)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, plotW, plotH);

    ctx.fillStyle = '#64748b';
    ctx.font = '600 9px Inter, system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('100%', left - 4, top + 3);
    ctx.fillText('50%', left - 4, top + plotH * 0.5);
    ctx.fillText('0%', left - 4, top + plotH - 2);

    if (this.history.length === 0) {
      ctx.fillStyle = '#64748b';
      ctx.font = '500 11px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Land share history appears as rounds advance', left + plotW * 0.5, top + plotH * 0.5);
      ctx.restore();
      return;
    }

    const n = this.history.length;
    const xs = new Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = n === 1 ? left + plotW : left + (i / (n - 1)) * plotW;
    }

    const totals = this.history.map((pt) => {
      let s = 0;
      for (const c of pt.clades) s += c.share;
      return s > 0 ? s : 1;
    });
    const pointMaps = this.history.map((pt) => new Map(pt.clades.map((c) => [c.id, c.share])));
    const baseline = new Float64Array(n);

    for (const cid of this.cladeOrder) {
      const meta = this.cladeMeta.get(cid);
      const topLine = new Float64Array(n);
      let hasAny = false;
      for (let i = 0; i < n; i++) {
        const share = (pointMaps[i].get(cid) || 0) / totals[i];
        if (share > 0) hasAny = true;
        topLine[i] = baseline[i] + share;
      }

      if (hasAny) {
        const isDimmed = this.hoveredCladeId !== null && this.hoveredCladeId !== cid;
        const isHovered = this.hoveredCladeId === cid;
        ctx.beginPath();
        if (n === 1) {
          const yBot = top + plotH * (1 - baseline[0]);
          const yTop = top + plotH * (1 - topLine[0]);
          ctx.rect(left, yTop, plotW, yBot - yTop);
        } else {
          ctx.moveTo(xs[0], top + plotH * (1 - topLine[0]));
          for (let i = 1; i < n; i++) {
            ctx.lineTo(xs[i], top + plotH * (1 - topLine[i]));
          }
          for (let i = n - 1; i >= 0; i--) {
            ctx.lineTo(xs[i], top + plotH * (1 - baseline[i]));
          }
          ctx.closePath();
        }
        ctx.fillStyle = rgbCss(meta?.rgb, isDimmed ? 0.24 : isHovered ? 0.96 : 0.86);
        ctx.fill();

        // Crisp subtle separator between ribbons
        ctx.strokeStyle = isHovered ? 'rgba(255, 255, 255, 0.90)' : 'rgba(7, 11, 20, 0.35)';
        ctx.lineWidth = isHovered ? 1.5 : 0.8;
        ctx.stroke();
      }

      for (let i = 0; i < n; i++) baseline[i] = topLine[i];
    }

    // Subtle 25% / 50% / 75% reference gridlines on top
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const gy = top + plotH * frac;
      ctx.beginPath();
      ctx.moveTo(left, gy);
      ctx.lineTo(left + plotW, gy);
      ctx.stroke();
    }
    ctx.restore();

    // Hovered round hairline
    if (this.hoveredRoundIdx !== null && this.hoveredRoundIdx < n) {
      const hx = n === 1 ? left + plotW * 0.5 : xs[this.hoveredRoundIdx];
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, top);
      ctx.lineTo(hx, top + plotH);
      ctx.stroke();
    }

    // Context badge when Team Color Sight is OFF (e.g. Tour Ch. 1)
    if (!this.colorVisible) {
      const note = 'Lineages (Team Sight Off)';
      ctx.font = '600 9px Inter, system-ui, sans-serif';
      const tw = ctx.measureText(note).width;
      const bw = tw + 10;
      const bx = left + plotW - bw - 4;
      const by = top + 4;
      ctx.fillStyle = 'rgba(7, 11, 20, 0.78)';
      ctx.fillRect(bx, by, bw, 14);
      ctx.fillStyle = '#cbd5e1';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(note, bx + 5, by + 7.5);
    }

    // Round axis ticks (avoid duplicating label on single-round history)
    const firstRound = this.history[0].round;
    const lastRound = this.history[n - 1].round;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 9.5px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    ctx.fillText(`Round ${firstRound}`, left, this.cssHeight - 4);
    if (lastRound !== firstRound) {
      ctx.textAlign = 'right';
      ctx.fillText(`Round ${lastRound}`, left + plotW, this.cssHeight - 4);
    }

    ctx.restore();
  }
}

/**
 * Live 2D Personality Scatter (Aggression vs Generosity) with fading trails & interactive click-to-inspect.
 */
export class PersonalityScatter {
  constructor(canvas, tooltipEl, { onHoverAgent, onSelectAgent } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.tooltipEl = tooltipEl;
    this.onHoverAgent = onHoverAgent || (() => {});
    this.onSelectAgent = onSelectAgent || (() => {});

    this.agents = [];
    this.trails = new Map(); // id -> [{ x, y, rgb }]
    this.maxTrail = 10;
    this.hoveredAgentId = null;
    this.selectedAgentId = null;
    this.spotlightCoalitionId = null;

    this.dpr = window.devicePixelRatio || 1;
    this.cssWidth = 1;
    this.cssHeight = 1;
    this.pad = { left: 32, right: 12, top: 12, bottom: 24 };

    this._resizeObserver = new ResizeObserver(() => this.resize());
    if (canvas.parentElement) this._resizeObserver.observe(canvas.parentElement);
    this._bindEvents();
    this.resize();
  }

  destroy() {
    this._resizeObserver.disconnect();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    this.cssWidth = Math.max(1, Math.floor(rect.width));
    this.cssHeight = Math.max(1, Math.floor(rect.height));
    this.dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(this.cssWidth * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.cssHeight * this.dpr));
    this.render();
  }

  clear() {
    this.agents = [];
    this.trails.clear();
    this.hoveredAgentId = null;
    this._hideTooltip();
    this.render();
  }

  setSelectedAgent(id) {
    this.selectedAgentId = id;
    this.render();
  }

  setSpotlightCoalition(coalitionId) {
    this.spotlightCoalitionId = coalitionId;
    this.render();
  }

  updateAgents(agents) {
    this.agents = Array.isArray(agents) ? agents : [];
    const aliveIds = new Set();

    for (const a of this.agents) {
      aliveIds.add(a.id);
      const x = Math.max(0, Math.min(1, Number(a.aggression) || 0));
      const y = Math.max(0, Math.min(1, Number(a.generosity) || 0));
      let arr = this.trails.get(a.id);
      if (!arr) {
        arr = [];
        this.trails.set(a.id, arr);
      }
      const prev = arr[arr.length - 1];
      if (!prev || Math.abs(prev.x - x) > 0.002 || Math.abs(prev.y - y) > 0.002) {
        arr.push({ x, y, rgb: harmonizeTeamRgb(a.rgb) });
        if (arr.length > this.maxTrail) arr.shift();
      }
    }

    for (const id of this.trails.keys()) {
      if (!aliveIds.has(id)) this.trails.delete(id);
    }
    this.render();
  }

  _toScreen(xNorm, yNorm) {
    const { left, right, top, bottom } = this.pad;
    const w = Math.max(1, this.cssWidth - left - right);
    const h = Math.max(1, this.cssHeight - top - bottom);
    return {
      px: left + xNorm * w,
      py: top + (1 - yNorm) * h,
    };
  }

  _hitTest(mx, my) {
    let best = null;
    let bestDist = 12;
    for (const a of this.agents) {
      const { px, py } = this._toScreen(
        Math.max(0, Math.min(1, Number(a.aggression) || 0)),
        Math.max(0, Math.min(1, Number(a.generosity) || 0))
      );
      const d = Math.hypot(px - mx, py - my);
      if (d < bestDist) {
        bestDist = d;
        best = a;
      }
    }
    return best;
  }

  _bindEvents() {
    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = this._hitTest(mx, my);
      if (hit) {
        this.canvas.style.cursor = 'pointer';
        if (this.hoveredAgentId !== hit.id) {
          this.hoveredAgentId = hit.id;
          this.onHoverAgent(hit.id);
          this.render();
        }
        const rgb = harmonizeTeamRgb(hit.rgb);
        const swatch = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${rgbCss(rgb)};margin-right:5px;vertical-align:middle"></span>`;
        const land = hit.land ?? '?';
        positionClampedTooltip(
          this.tooltipEl,
          this.cssWidth,
          this.cssHeight,
          mx,
          my,
          `${swatch}<strong>${escHtml(hit.name || `Creature #${hit.id}`)}</strong> • Raids ${Math.round((hit.aggression || 0) * 100)}% • Gifts ${Math.round((hit.generosity || 0) * 100)}% • ${land} tiles`
        );
      } else {
        this.canvas.style.cursor = 'default';
        this._clearHover();
      }
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.canvas.style.cursor = 'default';
      this._clearHover();
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const hit = this._hitTest(e.clientX - rect.left, e.clientY - rect.top);
      if (hit) this.onSelectAgent(hit.id);
    });
  }

  _clearHover() {
    if (this.hoveredAgentId !== null) {
      this.hoveredAgentId = null;
      this.onHoverAgent(null);
      this.render();
    }
    this._hideTooltip();
  }

  _hideTooltip() {
    if (this.tooltipEl) this.tooltipEl.classList.add('hidden');
  }

  render() {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);

    const { left, right, top, bottom } = this.pad;
    const w = Math.max(1, this.cssWidth - left - right);
    const h = Math.max(1, this.cssHeight - top - bottom);

    // Subtle semantic quadrant tints
    ctx.fillStyle = 'rgba(16, 185, 129, 0.045)'; // Top-left: Peaceful Givers
    ctx.fillRect(left, top, w * 0.5, h * 0.5);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.045)'; // Top-right: Bold Traders
    ctx.fillRect(left + w * 0.5, top, w * 0.5, h * 0.5);
    ctx.fillStyle = 'rgba(148, 163, 184, 0.03)'; // Bottom-left: Quiet Hermits
    ctx.fillRect(left, top + h * 0.5, w * 0.5, h * 0.5);
    ctx.fillStyle = 'rgba(244, 63, 94, 0.055)'; // Bottom-right: Raiders
    ctx.fillRect(left + w * 0.5, top + h * 0.5, w * 0.5, h * 0.5);

    // Subtle grid & midlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, w, h);

    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(left + w * 0.5, top);
    ctx.lineTo(left + w * 0.5, top + h);
    ctx.moveTo(left, top + h * 0.5);
    ctx.lineTo(left + w, top + h * 0.5);
    ctx.stroke();
    ctx.setLineDash([]);

    // Readable quadrant archetype labels
    ctx.font = '600 9.5px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = 'rgba(110, 231, 183, 0.72)';
    ctx.textAlign = 'left';
    ctx.fillText('Peaceful Givers', left + 6, top + 12);

    ctx.fillStyle = 'rgba(148, 163, 184, 0.68)';
    ctx.fillText('Quiet Hermits', left + 6, top + h - 5);

    ctx.fillStyle = 'rgba(125, 211, 252, 0.74)';
    ctx.textAlign = 'right';
    ctx.fillText('Bold Traders', left + w - 6, top + 12);

    ctx.fillStyle = 'rgba(253, 164, 175, 0.76)';
    ctx.fillText('Raiders', left + w - 6, top + h - 5);

    // Axis ticks (0% / 100%) & plain-English axis titles
    ctx.fillStyle = '#64748b';
    ctx.font = '600 8.5px Inter, system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText('100', left - 4, top + 7);
    ctx.fillText('0', left - 4, top + h);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 9.5px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Aggression (Raids) →', left + w * 0.5, this.cssHeight - 6);

    ctx.save();
    ctx.translate(10, top + h * 0.5);
    ctx.rotate(-Math.PI * 0.5);
    ctx.fillText('Generosity (Gifts) →', 0, 0);
    ctx.restore();

    // Fading movement trails
    for (const a of this.agents) {
      const trail = this.trails.get(a.id);
      if (!trail || trail.length < 2) continue;
      const dimmed =
        this.spotlightCoalitionId !== null && a.coalition_id !== this.spotlightCoalitionId;
      const rgb = harmonizeTeamRgb(a.rgb);
      for (let i = 1; i < trail.length; i++) {
        const p0 = this._toScreen(trail[i - 1].x, trail[i - 1].y);
        const p1 = this._toScreen(trail[i].x, trail[i].y);
        const fade = (i / trail.length) * (dimmed ? 0.14 : 0.45);
        ctx.strokeStyle = rgbCss(rgb, fade);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(p0.px, p0.py);
        ctx.lineTo(p1.px, p1.py);
        ctx.stroke();
      }
    }

    // Creature dots (size softly reflects territory size, dark outer ring ensures crisp contrast)
    for (const a of this.agents) {
      const { px, py } = this._toScreen(
        Math.max(0, Math.min(1, Number(a.aggression) || 0)),
        Math.max(0, Math.min(1, Number(a.generosity) || 0))
      );
      const isSelected = a.id === this.selectedAgentId;
      const isHovered = a.id === this.hoveredAgentId;
      const dimmed =
        this.spotlightCoalitionId !== null && a.coalition_id !== this.spotlightCoalitionId;
      const land = Math.max(1, Number(a.land) || 1);
      const baseR = Math.min(5.4, 2.8 + Math.sqrt(land) * 0.45);
      const radius = isSelected ? baseR + 1.8 : isHovered ? baseR + 1.2 : baseR;
      const rgb = harmonizeTeamRgb(a.rgb);

      ctx.fillStyle = rgbCss(rgb, dimmed ? 0.25 : 0.96);
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isSelected
        ? '#38bdf8'
        : isHovered
          ? '#ffffff'
          : dimmed
            ? 'rgba(7, 11, 20, 0.35)'
            : 'rgba(7, 11, 20, 0.85)';
      ctx.lineWidth = isSelected || isHovered ? 2.0 : 1.1;
      ctx.stroke();
    }

    ctx.restore();
  }
}

/**
 * Draw a compact mini-world RGB bitmap from base64 uint8[H*W*3].
 */
export function drawMiniWorld(canvas, H, W, rgbB64) {
  if (!canvas || !H || !W || !rgbB64) return;
  const ctx = canvas.getContext('2d');
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  let binary;
  try {
    binary = atob(rgbB64);
  } catch {
    return;
  }
  const img = ctx.createImageData(W, H);
  const data = img.data;
  const n = H * W;
  const maxBytes = Math.min(n * 3, binary.length);

  for (let i = 0, p = 0; i < maxBytes; i += 3, p += 4) {
    const r = binary.charCodeAt(i);
    const g = binary.charCodeAt(i + 1);
    const b = binary.charCodeAt(i + 2);
    if (r === 0 && g === 0 && b === 0) {
      // Match calm matte unclaimed earth (#1e2730)
      data[p] = 30;
      data[p + 1] = 39;
      data[p + 2] = 48;
    } else {
      const [hr, hg, hb] = harmonizeTeamRgb([r, g, b]);
      data[p] = hr;
      data[p + 1] = hg;
      data[p + 2] = hb;
    }
    data[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Draw a tiny inline sparkline of dominant empire share (0..1).
 */
export function drawSparkline(canvas, values) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, canvas.clientWidth || 84);
  const h = Math.max(1, canvas.clientHeight || 24);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  // Subtle 50% midpoint guide
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.setLineDash([2, 2]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(2, h * 0.5);
  ctx.lineTo(w - 2, h * 0.5);
  ctx.stroke();
  ctx.setLineDash([]);

  if (!Array.isArray(values) || values.length < 2) {
    ctx.restore();
    return;
  }

  const n = values.length;
  let lastX = 2;
  let lastY = h - 3;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * (w - 6) + 3;
    const v = Math.max(0, Math.min(1, Number(values[i]) || 0));
    const y = h - 3 - v * (h - 6);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    lastX = x;
    lastY = y;
  }
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.lineTo(lastX, h - 2);
  ctx.lineTo(3, h - 2);
  ctx.closePath();
  ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
  ctx.fill();

  // Current value endpoint dot
  ctx.fillStyle = '#bae6fd';
  ctx.beginPath();
  ctx.arc(lastX, lastY, 2, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}
