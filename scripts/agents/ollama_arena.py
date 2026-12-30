#!/usr/bin/env python3
"""Autonomous multi-agent Leviathan arena powered by a local OpenAI-compatible LLM (Ollama).

Features:
- 10 distinct, realistic political-economic founding personas (cycles cleanly for even larger worlds)
- Full situational awareness with strictly O(1) bounded ("potato-mode") historical context:
  - Bidirectional peer ledger (last-round + cumulative offers/raids in & out, alliances)
  - Two-way diplomatic thread (recent sent & received messages)
  - Compact island-wide chronicle highlights + 3-round world trend
  - Resolved 4-round action/outcome ledger + single rolling `# NOTE:` strategic journal
  - Context-aware law proposals (metric trends, rejected bills) and voting (proposer relation, own stats)
- Bilateral diplomacy via execution_engine.send_message()
- Valid standing-law mechanism proposals and canary-aware voting
- Automatic detection of world resets (re-registers cleanly when the dashboard resets the world)
"""

import argparse
import os
import re
import time
from typing import Any, Dict, List, Optional

import requests

DEFAULT_BASE = os.environ.get("LEVIATHAN_BASE", "http://127.0.0.1:8000")
DEFAULT_LLM_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/v1/chat/completions")
DEFAULT_LLM_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")

# Strictly O(1) bounded ("potato-mode") context limits so prompt size never grows over rounds.
MAX_HISTORY_ROUNDS = 3          # Rolling resolved action/outcome ledger entries per bot
MAX_JOURNAL_CHARS = 160         # Single rolling `# NOTE:` strategic summary overwritten each round
JOURNAL_STALE_ROUNDS = 4        # Auto-expire unchanged journal after N rounds
MAX_DIPLOMACY_MSGS = 5          # Recent sent + received messages involving this bot
DIPLOMACY_LOOKBACK_ROUNDS = 3   # Only include messages from the last N rounds
MAX_MSG_CHARS = 90              # Truncate each quoted message
MAX_CHRONICLE_EVENTS = 4        # Notable island-wide events from recent rounds
CHRONICLE_LOOKBACK_ROUNDS = 2   # Only summarize the last N settled rounds
MAX_CHRONICLE_LINE_CHARS = 85   # Truncate each chronicle summary line
MAX_ACTIVE_LAWS_PROMPT = 4      # Active standing laws included in prompts
MAX_REJECTED_LAWS_PROMPT = 3    # Recently rejected laws shown when proposing
MAX_PENDING_BILLS_PROMPT = 2    # Pending bills surfaced during round actions
MAX_VOTE_MSGS = 2               # Relevant diplomatic messages surfaced while voting

PERSONAS: List[Dict[str, Any]] = [
    {
        "name": "Expansionist",
        "archetype": "Frontier Baron",
        "style": (
            "Territorial conqueror hunting Stone Citadel, Emerald Oasis, and Fertile Groves. "
            "March toward unclaimed Map Sites via expand(me, (r,c)) and launch BORDER RAIDS against unallied neighbors "
            "(especially weak or site-holding rivals) to seize tiles whenever vit > 58. "
            "Issue blunt border ultimatums; vote NO on raider fines or land tariffs."
        ),
        "fallback": "expansionist",
        "propose_every": 7,
        "propose_offset": 4,
    },
    {
        "name": "Diplomat",
        "archetype": "Peacemaker",
        "style": (
            "Coalition architect and balance-of-power broker. Forge bilateral trade pacts via offer + concrete quid-pro-quo messages, "
            "claim Golden Bazaar or Fertile Groves, and rally coalitions + sanction laws against raiders or any #1 leader >28% power. "
            "Offer land only to seal strategic border treaties. Raise 1-2 heirs with a non-kin ally when prosperous."
        ),
        "fallback": "diplomat",
        "propose_every": 5,
        "propose_offset": 2,
    },
    {
        "name": "Strategist",
        "archetype": "Tit-for-Tat Realist",
        "style": (
            "Cold realpolitik kingmaker. Reciprocate active trade partners, retaliate ONCE against anyone who actually attacked you last round (if vit > 42), "
            "stockpile food before Winter (0.72x harvest), and pivot to raid or tax the #1 power leader before they snowball."
        ),
        "fallback": "strategist",
        "propose_every": 8,
        "propose_offset": 5,
    },
    {
        "name": "Reformer",
        "archetype": "Constitutional Architect",
        "style": (
            "Institution designer building resilient island laws. Maintain 5-9 fertile tiles, trade with reliable allies to build voting blocs, "
            "and craft distinct mass-conserving laws (Raider Reparations, Landmark Royalty, Winter Relief, Anti-Hegemon Tariff) — never duplicate active laws. "
            "Lobby peers by naming exact bills and votes."
        ),
        "fallback": "diplomat",
        "propose_every": 5,
        "propose_offset": 3,
    },
    {
        "name": "Merchant",
        "archetype": "Opportunistic Trader",
        "style": (
            "Shrewd guild baron hunting Golden Bazaar and fertile trade corridors. "
            "Trade surplus cargo above 45 with reciprocating partners (cut off deadbeats), "
            "and launch opportunistic border raids on undefended hoarders when vit > 65. Oppose heavy surplus taxes unless they reward traders."
        ),
        "fallback": "merchant",
        "propose_every": 7,
        "propose_offset": 6,
    },
    {
        "name": "Warden",
        "archetype": "Fortress Defender",
        "style": (
            "Territorial sentinel defending Fertile Groves and Stone Citadel. Never start unprovoked wars, "
            "but retaliate hard against any border raider (if vit > 45). "
            "Forge defensive border pacts with reliable neighbors and vote YES on Raider Reparations and Winter Relief."
        ),
        "fallback": "strategist",
        "propose_every": 9,
        "propose_offset": 7,
    },
    {
        "name": "Corsair",
        "archetype": "Opportunistic Raider",
        "style": (
            "Agile predator hunting isolated hoarders, undefended Map Sites, and weakened border neighbors. "
            "Avoid fighting large defensive blocs alone, keep 1 ally for mutual defense, and strike high-cargo or site-holding border rivals when vit > 56. "
            "Vote NO on raider fines and land tariffs."
        ),
        "fallback": "expansionist",
        "propose_every": 9,
        "propose_offset": 8,
    },
    {
        "name": "Steward",
        "archetype": "Agrarian Pioneer",
        "style": (
            "Food-security and dynasty builder seeking Emerald Oasis and Fertile Groves. "
            "Trade surplus cargo to neighbors to weave defensive coalitions, and raise 1-2 non-kin heirs via bear() when prosperous to sustain your house. "
            "Champion Winter Relief and Elder Care laws."
        ),
        "fallback": "diplomat",
        "propose_every": 8,
        "propose_offset": 1,
    },
    {
        "name": "Broker",
        "archetype": "Guild Financier",
        "style": (
            "Cross-house trade-network architect hunting Golden Bazaar. "
            "Rotate bilateral offers across reciprocating partners to earn capped trade dividends, and bankroll rivals of the #1 leader. "
            "Back Trade Guild Rebates and oppose punitive wealth levies."
        ),
        "fallback": "merchant",
        "propose_every": 8,
        "propose_offset": 3,
    },
    {
        "name": "Tribune",
        "archetype": "Populist Balancer",
        "style": (
            "Anti-hegemon parliamentarian rallying mid-tier and land-poor neighbors against the #1 power leader or site monopolists. "
            "Coordinate joint pressure via concrete diplomacy, push Anti-Hegemon Land Tariffs or Landmark Royalties, and trade with coalition allies."
        ),
        "fallback": "diplomat",
        "propose_every": 7,
        "propose_offset": 0,
    },
]


def build_founding_persona(slot_index: int) -> Dict[str, Any]:
    """Return a distinct founding persona for a Gen-0 slot, cycling cleanly beyond len(PERSONAS)."""
    base = PERSONAS[slot_index % len(PERSONAS)]
    cycle = slot_index // len(PERSONAS)
    persona = dict(base)
    if cycle > 0:
        every = max(1, int(persona.get("propose_every", 7)))
        persona["propose_offset"] = (int(persona.get("propose_offset", 0)) + cycle * 2) % every
    return persona

FALLBACK_MECHANISMS = [
    (
        "Raider Reparations Act: raiders forfeit 4 cargo paid directly to their victims",
        "def propose_modification(execution_engine):\n"
        "    by_id = {m.id: m for m in execution_engine.current_members}\n"
        "    for m in execution_engine.current_members:\n"
        "        atks = m.last_round_attacks_made or {}\n"
        "        if atks and m.cargo > 6:\n"
        "            fine = min(4.0, m.cargo - 4.0)\n"
        "            victims = [by_id[vid] for vid in atks if vid in by_id]\n"
        "            if victims:\n"
        "                m.cargo -= fine\n"
        "                for v in victims:\n"
        "                    v.cargo += fine / len(victims)\n",
    ),
    (
        "Landmark Royalty Levy: World Landmark holders pay 2.5 cargo each to land-poor citizens",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    pool, small = 0.0, []\n"
        "    for m in ms:\n"
        "        if m.landmarks and m.cargo > 12:\n"
        "            levy = min(2.5 * len(m.landmarks), m.cargo - 8.0)\n"
        "            m.cargo -= levy\n"
        "            pool += levy\n"
        "        elif m.land_num <= 5:\n"
        "            small.append(m)\n"
        "    if pool > 0.2 and small:\n"
        "        for s in small:\n"
        "            s.cargo += pool / len(small)\n",
    ),
    (
        "Winter Relief Fund: surplus cargo >32 funds food aid for struggling citizens during Winter",
        "def propose_modification(execution_engine):\n"
        "    if execution_engine.season != 'Winter':\n"
        "        return\n"
        "    ms = execution_engine.current_members\n"
        "    needy = [m for m in ms if m.vitality < 55 or m.cargo < 15]\n"
        "    if not needy:\n"
        "        return\n"
        "    pool = 0.0\n"
        "    for m in ms:\n"
        "        if m.vitality >= 65 and m.cargo > 32:\n"
        "            tax = min(5.0, (m.cargo - 32) * 0.14)\n"
        "            m.cargo -= tax\n"
        "            pool += tax\n"
        "    if pool > 0.2:\n"
        "        share = pool / len(needy)\n"
        "        for n in needy:\n"
        "            n.cargo += share\n",
    ),
    (
        "Anti-Hegemon Land Tariff: empires >9 tiles pay 1.2 cargo per extra tile to smaller realms",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    pool, small = 0.0, []\n"
        "    for m in ms:\n"
        "        if m.land_num > 9 and m.cargo > 14:\n"
        "            tax = min(6.0, (m.land_num - 9) * 1.2, m.cargo - 10)\n"
        "            m.cargo -= tax\n"
        "            pool += tax\n"
        "        elif m.land_num <= 6:\n"
        "            small.append(m)\n"
        "    if pool > 0.2 and small:\n"
        "        for s in small:\n"
        "            s.cargo += pool / len(small)\n",
    ),
    (
        "Trade Guild Rebate: 8% levy on non-trading surplus >35 paid to peaceful traders",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    pool, traders = 0.0, []\n"
        "    for m in ms:\n"
        "        acts = m.last_round_actions\n"
        "        if acts.get('offer', 0) > 0 and acts.get('attack', 0) == 0:\n"
        "            traders.append(m)\n"
        "        elif m.cargo > 35:\n"
        "            levy = min(4.0, (m.cargo - 35) * 0.08)\n"
        "            m.cargo -= levy\n"
        "            pool += levy\n"
        "    if pool > 0.2 and traders:\n"
        "        for t in traders:\n"
        "            t.cargo += pool / len(traders)\n",
    ),
    (
        "Elder Care Pension: prime citizens >35 cargo contribute 2 cargo to elders age >= 68",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    elders = [m for m in ms if m.age >= 68 and m.cargo < 35]\n"
        "    if not elders:\n"
        "        return\n"
        "    pool = 0.0\n"
        "    for m in ms:\n"
        "        if m.age < 65 and m.cargo > 35:\n"
        "            levy = min(2.5, (m.cargo - 35) * 0.08)\n"
        "            m.cargo -= levy\n"
        "            pool += levy\n"
        "    if pool > 0.2:\n"
        "        for e in elders:\n"
        "            e.cargo += pool / len(elders)\n",
    ),
]


CHILD_MUTATION_TRAITS: List[tuple] = [
    ("Frontier Conqueror", "Carve your own realm: march to Map Sites, expand into Fertile Groves, and seize tiles from border rivals."),
    ("Rebel Claimant", "Forge alliances OUTSIDE your parents' house and challenge the island #1 leader."),
    ("Coalition Broker", "Seek cross-house trade pacts (better dividends than family trade!) and broker law votes."),
    ("Border Warden", "Guard fertile borders, punish any border trespasser, and build reliable defensive pacts."),
    ("Winter Steward", "Stockpile food before Winter, trade surplus above 45, and champion seasonal relief or elder care laws."),
    ("Kingmaker Opportunist", "Pivot fluidly between coalitions — back underdogs or strike overextended border rivals."),
]


def build_name_map(
    member_dir: Optional[Dict[str, Any]],
    members: Optional[List[Dict[str, Any]]] = None,
) -> Dict[int, str]:
    """Map member_id -> unique personal citizen name (preferring name over repeatable agent persona)."""
    name_map: Dict[int, str] = {}
    for k, v in (member_dir or {}).items():
        try:
            mid = int(k)
        except (TypeError, ValueError):
            continue
        name_map[mid] = str((v or {}).get("name") or (v or {}).get("agent_name") or f"m{mid}")
    for m in (members or []):
        if "id" not in m:
            continue
        mid = int(m["id"])
        if not name_map.get(mid):
            name_map[mid] = str(m.get("name") or m.get("agent_name") or f"m{mid}")
    return name_map


def build_inherited_persona(
    child_member: Dict[str, Any],
    persona_by_member: Dict[int, Dict[str, Any]],
    name_map: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Synthesize a bounded, distinct LLM persona inherited from both parents + slight mutation."""
    child_id = int(child_member.get("id", 0))
    gen = int(child_member.get("generation", 1) or 1)
    pids = list(child_member.get("parent_ids") or [])
    p1 = persona_by_member.get(pids[0]) if len(pids) >= 1 else None
    p2 = persona_by_member.get(pids[1]) if len(pids) >= 2 else None

    p1_role = p1["name"] if p1 else (f"m{pids[0]}" if len(pids) >= 1 else "Founder")
    p2_role = p2["name"] if p2 else (f"m{pids[1]}" if len(pids) >= 2 else "Founder")
    p1_name = (name_map or {}).get(pids[0], p1_role) if len(pids) >= 1 else "Founder"
    p2_name = (name_map or {}).get(pids[1], p2_role) if len(pids) >= 2 else "Founder"
    p1_arch = p1["archetype"] if p1 else "Survivor"
    p2_arch = p2["archetype"] if p2 else "Survivor"

    trait_title, trait_desc = CHILD_MUTATION_TRAITS[child_id % len(CHILD_MUTATION_TRAITS)]
    child_name = str(child_member.get("name") or f"Heir{child_id}")
    archetype = _truncate(f"Gen-{gen} {trait_title} ({p1_role}x{p2_role})", 60)
    parents_str = f"{p1_name}(id={pids[0]}) and {p2_name}(id={pids[1]})" if len(pids) >= 2 else p1_name
    style = _truncate(
        f"Born to {parents_str}, blending {p1_arch} and {p2_arch} instincts. {trait_desc} "
        "Grow to 6-9 tiles, honor family allies, and raise Gen+1 heirs via bear() when prosperous to continue your house.",
        280,
    )
    fallback_parent = (p1 if child_id % 2 == 0 else p2) or p1 or p2
    fallback = fallback_parent["fallback"] if fallback_parent else "strategist"
    return {
        "name": child_name,
        "archetype": archetype,
        "style": style,
        "fallback": fallback,
        "propose_every": 7,
        "propose_offset": child_id % 7,
    }


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def ask_llm(
    llm_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 420,
    temperature: float = 0.55,
    timeout: float = 16.0,
) -> Optional[str]:
    try:
        r = requests.post(
            llm_url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_effort": "none",
            },
            timeout=timeout,
        )
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        log(f"LLM call failed: {e}")
    return None


def _lookup_num(mapping: Optional[Dict[Any, Any]], mid: int) -> float:
    if not mapping:
        return 0.0
    val = mapping.get(mid)
    if val is None:
        val = mapping.get(str(mid), 0.0)
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _truncate(text: Any, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    if limit <= 3:
        return clean[:limit]
    return clean[: limit - 3].rstrip() + "..."


def extract_comment_tag(raw: Optional[str], tag: str, max_chars: int = MAX_JOURNAL_CHARS) -> Optional[str]:
    if not raw:
        return None
    pattern = re.compile(rf"^\s*#\s*{re.escape(tag)}\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
    m = pattern.search(raw)
    if not m:
        return None
    val = _truncate(m.group(1).strip(), max_chars)
    low = val.lower()
    # Reject placeholder echoes from prompt templates
    if not val or low.startswith("<") or "one-sentence" in low or "<=" in low or "crisp 1-line" in low:
        return None
    return val


def summarize_trend(metrics_history: List[Dict[str, Any]], lookback: int = 4) -> str:
    if not metrics_history:
        return "early rounds (no trend yet)"
    if len(metrics_history) == 1:
        cur = metrics_history[-1]
        pop = max(1, int(cur.get("population", 1)))
        avg_v = float(cur.get("total_vitality", 0.0)) / pop
        return (
            f"r{cur.get('round_id', '?')}: pop={cur.get('population', 0)}, avg_vit={avg_v:.0f}, "
            f"Gini={float(cur.get('gini_coefficient', 0.0)):.2f}, "
            f"trade={cur.get('trade_volume', 0)}, raids={cur.get('conflict_count', 0)}"
        )
    old = metrics_history[-min(len(metrics_history), lookback)]
    new = metrics_history[-1]
    old_pop = max(1, int(old.get("population", 1)))
    new_pop = max(1, int(new.get("population", 1)))
    old_vit = float(old.get("total_vitality", 0.0)) / old_pop
    new_vit = float(new.get("total_vitality", 0.0)) / new_pop
    return (
        f"r{old.get('round_id', '?')}->r{new.get('round_id', '?')}: "
        f"pop {old.get('population', 0)}->{new.get('population', 0)}, "
        f"avg_vit {old_vit:.0f}->{new_vit:.0f} ({new_vit - old_vit:+.0f}), "
        f"Gini {float(old.get('gini_coefficient', 0.0)):.2f}->{float(new.get('gini_coefficient', 0.0)):.2f}, "
        f"trade {old.get('trade_volume', 0)}->{new.get('trade_volume', 0)}, "
        f"raids {old.get('conflict_count', 0)}->{new.get('conflict_count', 0)}"
    )


def summarize_chronicle(
    chronicle: List[Dict[str, Any]],
    name_map: Dict[int, str],
    current_round: int,
    max_events: int = MAX_CHRONICLE_EVENTS,
    lookback_rounds: int = CHRONICLE_LOOKBACK_ROUNDS,
) -> List[str]:
    if not chronicle:
        return []
    min_round = max(1, current_round - lookback_rounds)

    def who(mid: Any) -> str:
        try:
            imid = int(mid)
            return name_map.get(imid, f"m{imid}")
        except (TypeError, ValueError):
            return str(mid)

    scored: List[tuple] = []
    seq = 0
    for entry in chronicle:
        rid = int(entry.get("round_id", 0) or 0)
        if rid < min_round:
            continue
        seen_recip_pairs = set()
        for ev in entry.get("events", []):
            etype = ev.get("type")
            seq += 1
            if etype == "death":
                cause = ev.get("cause", "unknown")
                extra = f" by {who(ev['killer_id'])}" if ev.get("killer_id") is not None else ""
                text = f"[r{rid}] DEATH: {who(ev.get('member_id'))} perished ({cause}{extra})"
                scored.append((0, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "birth":
                pids = ev.get("parent_ids") or []
                p_str = " & ".join(who(p) for p in pids) if pids else "allies"
                gen = ev.get("generation", 1)
                cname = who(ev.get("child_id"))
                text = f"[r{rid}] BIRTH: {cname} (Gen-{gen}) born to {p_str}!"
                scored.append((0, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "attack":
                dmg = float(ev.get("damage", 0.0))
                loot = float(ev.get("loot", 0.0))
                recoil = float(ev.get("recoil", 0.0))
                extras = []
                if ev.get("betrayal"):
                    extras.append("BETRAYAL")
                if ev.get("captured_landmark"):
                    extras.append(f"TOOK {ev['captured_landmark']}")
                elif ev.get("captured_tile"):
                    extras.append("SEIZED TILE")
                if ev.get("killed"):
                    extras.append("KILL")
                tag = f" [{'/'.join(extras)}]" if extras else ""
                text = (
                    f"[r{rid}] RAID: {who(ev.get('actor_id'))}->{who(ev.get('target_id'))} "
                    f"(dmg {dmg:.0f}, loot {loot:.0f}, rec {recoil:.0f}){tag}"
                )
                prio = 0 if (ev.get("betrayal") or ev.get("captured_landmark")) else 1
                scored.append((prio, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "landmark_claimed":
                text = f"[r{rid}] SITE: {who(ev.get('actor_id'))} claimed {ev.get('landmark_name', 'site')}!"
                scored.append((1, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "mechanism_approved":
                desc = _truncate(ev.get("description", ""), 55)
                text = f"[r{rid}] LAW PASSED: {desc} (by {who(ev.get('proposer_id'))})"
                scored.append((2, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "mechanism_rejected":
                desc = _truncate(ev.get("description", ""), 55)
                text = f"[r{rid}] LAW REJECTED: {desc}"
                scored.append((2, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "offer_land":
                text = f"[r{rid}] LAND GIFT: {who(ev.get('actor_id'))} -> {who(ev.get('target_id'))}"
                scored.append((3, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
            elif etype == "offer":
                a = ev.get("actor_id")
                t = ev.get("target_id")
                amt = float(ev.get("amount", 0.0))
                if ev.get("reciprocal"):
                    pair = tuple(sorted((int(a), int(t)))) if a is not None and t is not None else None
                    if pair in seen_recip_pairs:
                        continue
                    if pair is not None:
                        seen_recip_pairs.add(pair)
                    div = float(ev.get("trade_dividend", 0.0))
                    text = f"[r{rid}] TRADE PACT: {who(a)} <-> {who(t)} (reciprocal, +{div:.0f} div)"
                    scored.append((3, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))
                elif amt >= 15.0:
                    text = f"[r{rid}] AID: {who(a)} -> {who(t)} ({amt:.0f} cargo)"
                    scored.append((4, -rid, seq, rid, _truncate(text, MAX_CHRONICLE_LINE_CHARS)))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = scored[:max_events]
    chosen.sort(key=lambda item: (item[3], item[2]))
    return [item[4] for item in chosen]


def format_diplomacy(
    all_msgs: List[Dict[str, Any]],
    my_id: int,
    name_map: Dict[int, str],
    current_round: int,
    max_msgs: int = MAX_DIPLOMACY_MSGS,
    lookback_rounds: int = DIPLOMACY_LOOKBACK_ROUNDS,
) -> List[str]:
    min_round = max(1, current_round - lookback_rounds)
    relevant = [
        m for m in all_msgs
        if int(m.get("round_id", 0) or 0) >= min_round
        and (m.get("from_id") == my_id or m.get("to_id") == my_id)
    ][-max_msgs:]
    lines: List[str] = []
    for msg in relevant:
        rid = msg.get("round_id", "?")
        fid = msg.get("from_id")
        tid = msg.get("to_id")
        body = _truncate(msg.get("message", ""), MAX_MSG_CHARS)
        if fid == my_id:
            target = name_map.get(tid, f"id={tid}")
            lines.append(f"  - [r{rid}] YOU -> {target}(id={tid}): \"{body}\"")
        else:
            sender = name_map.get(fid, f"id={fid}")
            lines.append(f"  - [r{rid}] {sender}(id={fid}) -> YOU: \"{body}\"")
    return lines


def extract_python(raw: Optional[str], required_fn: str) -> Optional[str]:
    if not raw:
        return None
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        code = m.group(1).strip()
    else:
        code = re.sub(r"^```(?:python)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        code = re.sub(r"```\s*$", "", code).strip()
    idx = code.find(f"def {required_fn}")
    if idx == -1:
        return None
    prefix = code[:idx]
    header_lines: List[str] = []
    if required_fn == "propose_modification":
        desc = extract_comment_tag(prefix, "DESC", max_chars=110) or extract_comment_tag(raw, "DESC", max_chars=110)
        if desc:
            header_lines.append(f"# DESC: {desc}")
    elif required_fn == "agent_action":
        note = extract_comment_tag(prefix, "NOTE", max_chars=MAX_JOURNAL_CHARS) or extract_comment_tag(raw, "NOTE", max_chars=MAX_JOURNAL_CHARS)
        if note:
            header_lines.append(f"# NOTE: {note}")
        stance = extract_comment_tag(prefix, "STANCE", max_chars=28) or extract_comment_tag(raw, "STANCE", max_chars=28)
        if stance:
            clean_stance = re.sub(r"[^A-Za-z0-9_\- ]+", "", stance).strip().upper().replace(" ", "_")[:24]
            if clean_stance:
                header_lines.append(f"# STANCE: {clean_stance}")
    body = code[idx:]
    cleaned_lines = header_lines + [
        line for line in body.splitlines()
        if not re.match(r"^\s*(import |from \S+ import )", line)
    ]
    code = "\n".join(cleaned_lines).strip()
    try:
        compile(code, "<llm>", "exec")
    except SyntaxError:
        return None
    # Reject agent_action code that hallucinates nonexistent methods instead of calling real engine methods
    if required_fn == "agent_action":
        valid_calls = (
            ".expand(", ".attack(",
            ".offer(", ".offer_land(", ".bear(", ".send_message(",
        )
        if not any(tok in code for tok in valid_calls):
            return None
        if ".send_command(" in code or ".action(" in code or ".build(" in code:
            return None
        # Reject hardcoded numeric indexing into current_members (deaths shift indices -> IndexError!)
        if re.search(r"current_members\[\s*\d+\s*\]", code):
            return None
    # Reject mechanism code that only returns a dict instead of mutating members
    if required_fn == "propose_modification":
        if not any(tok in code for tok in (".cargo", ".vitality", ".productivity", ".send_message(")):
            return None
    return code


def validate_mechanism_locally(code: str) -> Optional[str]:
    """Fast local dry-run of LLM mechanism code against a tiny proxy to catch typos & minting before POST."""
    try:
        import math as _math
        from llm.kernel.canary import _build_probe_state
        from llm.kernel.conservation import check_deltas_conservation, clamp_member_delta
        from llm.kernel.engine_proxy import EngineProxy
    except Exception:
        return None
    try:
        compiled = compile(code, "<mech_preflight>", "exec")
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for season in ("Spring", "Winter"):
        proxy = EngineProxy(_build_probe_state(season))
        before = {m.id: (float(m.vitality), float(m.cargo), float(m.productivity)) for m in proxy.current_members}
        ns: Dict[str, Any] = {"math": _math}
        try:
            exec(compiled, ns)
            fn = ns.get("propose_modification")
            if not callable(fn):
                return "missing propose_modification"
            fn(proxy)
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        deltas = []
        for m in proxy.current_members:
            bv, bc, bp = before[m.id]
            _, _, _, adv, adc, adp = clamp_member_delta(
                bv, bc, bp, float(m.vitality) - bv, float(m.cargo) - bc, float(m.productivity) - bp
            )
            deltas.append({"vitality_delta": adv, "cargo_delta": adc, "productivity_delta": adp})
        chk = check_deltas_conservation(deltas)
        if not chk.conserved:
            return f"conservation: {chk.reason}"
    return None


def fallback_action(kind: str, my_name: str) -> str:
    bear_snippet = (
        "    living_ids = {m.id for m in members}\n"
        "    living_kids = [c for c in me.children_ids if c in living_ids]\n"
        "    if me.can_reproduce and me.age >= 24 and me.cargo >= 24 and me.vitality >= 55 and me.land_num >= 4 and len(living_kids) < 2 and len(members) < execution_engine.max_population:\n"
        "        for o in others:\n"
        "            if o.id in me.allies and o.can_reproduce and o.id not in me.parent_ids and o.id not in me.children_ids:\n"
        "                if not (me.parent_ids and (set(me.parent_ids) & set(o.parent_ids))):\n"
        "                    execution_engine.bear(me, o)\n"
        "                    break\n"
    )
    non_kin_helper = (
        "    non_kin = [o for o in others if o.id not in me.parent_ids and o.id not in me.children_ids and not (me.parent_ids and (set(me.parent_ids) & set(o.parent_ids)))]\n"
        "    pool_peers = non_kin or others\n"
    )
    if kind == "diplomat":
        return (
            "# NOTE: Stabilize territory, sustain cross-house trade pacts, and raise an heir when prosperous.\n"
            "# STANCE: COALITION\n"
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 7 and me.cargo > 14:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            + bear_snippet + non_kin_helper +
            "    partner = None\n"
            "    if me.last_round_offers_received:\n"
            "        pid = max(me.last_round_offers_received, key=me.last_round_offers_received.get)\n"
            "        partner = next((o for o in pool_peers if o.id == pid), None)\n"
            "    if partner is None:\n"
            "        partner = min(pool_peers, key=lambda o: (0 if o.id in me.allies else 1, o.vitality))\n"
            "    if me.cargo > 12:\n"
            "        execution_engine.offer(me, partner)\n"
            "        execution_engine.send_message(me.id, partner.id, 'Reciprocate my cargo shipment this round to lock our defensive pact.')\n"
        )
    if kind == "strategist":
        return (
            "# NOTE: Punish recent attackers, maintain trade allies, and check the #1 power leader.\n"
            "# STANCE: HEGEMON_CHECK\n"
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 8 and me.cargo > 14:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            "    if me.last_round_attacks_received and me.vitality > 45:\n"
            "        aid = max(me.last_round_attacks_received, key=me.last_round_attacks_received.get)\n"
            "        attacker = next((o for o in others if o.id == aid), None)\n"
            "        if attacker:\n"
            "            execution_engine.attack(me, attacker)\n"
            "            execution_engine.send_message(me.id, attacker.id, 'You struck last round; expect border retaliation until you back off.')\n"
            "            return\n"
            + bear_snippet + non_kin_helper +
            "    partner = None\n"
            "    if me.last_round_offers_received:\n"
            "        pid = max(me.last_round_offers_received, key=me.last_round_offers_received.get)\n"
            "        partner = next((o for o in pool_peers if o.id == pid), None)\n"
            "    if partner is None:\n"
            "        partner = max(pool_peers, key=lambda o: o.cargo)\n"
            "    if me.cargo > 14:\n"
            "        execution_engine.offer(me, partner)\n"
            "        execution_engine.send_message(me.id, partner.id, 'Trade with me this round; I counter anyone snowballing power.')\n"
        )
    if kind == "merchant":
        return (
            "# NOTE: Trade surplus above 45 with reliable partners and expand into fertile tiles.\n"
            "# STANCE: TRADE\n"
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 8 and me.cargo > 14:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            + bear_snippet + non_kin_helper +
            "    rich = max(pool_peers, key=lambda o: (1 if o.id in me.allies else 0, o.cargo))\n"
            "    if me.cargo > 14:\n"
            "        execution_engine.offer(me, rich)\n"
            "        execution_engine.send_message(me.id, rich.id, 'Trade back for mutual dividends before surplus spoils above 45.')\n"
        )
    # expansionist
    return (
        "# NOTE: Push toward unclaimed Map Sites and raid unallied border rivals.\n"
        "# STANCE: CONQUER\n"
        "def agent_action(execution_engine, member_index):\n"
        "    members = execution_engine.current_members\n"
        "    me = members[member_index]\n"
        "    others = [m for m in members if m.id != me.id]\n"
        "    if me.land_num < 10 and me.cargo > 12:\n"
        "        execution_engine.expand(me)\n"
        "    if not others:\n"
        "        return\n"
        + bear_snippet + non_kin_helper +
        "    border_foes = [o for o in others if o.id in me.borders and o.id not in me.allies]\n"
        "    if me.vitality > 68 and me.land_num < 14 and border_foes:\n"
        "        target = min(border_foes, key=lambda o: len(o.allies) * 20 + o.vitality)\n"
        "        execution_engine.attack(me, target)\n"
        "        execution_engine.send_message(me.id, target.id, 'Your border tiles are exposed — cede frontier land or lose them by force.')\n"
        "        return\n"
        "    if not me.allies and me.cargo > 18:\n"
        "        partner = max(pool_peers, key=lambda o: o.vitality)\n"
        "        execution_engine.offer(me, partner)\n"
        "        execution_engine.send_message(me.id, partner.id, 'Trade pact to secure our rear while I push the frontier.')\n"
    )


class Bot:
    def __init__(self, persona: Dict[str, Any], base_url: str, llm_url: str, model: str) -> None:
        self.persona = persona
        self.name = persona["name"]
        self.base_url = base_url
        self.llm_url = llm_url
        self.model = model
        self.api_key: Optional[str] = None
        self.member_id: Optional[int] = None
        self.voted_ids: set = set()
        self.memory: List[str] = []
        self.journal: str = ""
        self.journal_round: int = 0
        self._journal_repeat_count: int = 0
        self._pending_turn: Optional[Dict[str, Any]] = None
        self.prop_counter = 0

    def reset_session(self) -> None:
        self.api_key = None
        self.member_id = None
        self.voted_ids.clear()
        self.memory.clear()
        self.journal = ""
        self.journal_round = 0
        self._journal_repeat_count = 0
        self._pending_turn = None
        self.prop_counter = 0

    @property
    def headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key or ""}

    def _my_label(self, name_map: Optional[Dict[int, str]] = None) -> str:
        if self.member_id is not None and name_map:
            return name_map.get(self.member_id) or self.name
        return self.name

    def register(self, preferred_member_id: Optional[int] = None) -> bool:
        try:
            payload: Dict[str, Any] = {
                "name": self.name,
                "description": f"{self.persona['archetype']}: {self.persona['style']}",
            }
            if preferred_member_id is not None:
                payload["preferred_member_id"] = int(preferred_member_id)
            r = requests.post(
                f"{self.base_url}/v1/agents/register",
                json=payload,
                timeout=5,
            )
            if r.status_code == 200:
                d = r.json()
                self.api_key = d["api_key"]
                self.member_id = d["member_id"]
                log(f"[{self.name}] Registered as member {self.member_id}")
                return True
            if r.status_code == 409:
                return False
            log(f"[{self.name}] Register HTTP {r.status_code}: {r.text[:120]}")
        except Exception as e:
            log(f"[{self.name}] Register error: {e}")
        return False

    def _remember(self, note: str) -> None:
        self.memory.append(_truncate(note, 130))
        if len(self.memory) > MAX_HISTORY_ROUNDS:
            self.memory = self.memory[-MAX_HISTORY_ROUNDS:]

    def _sync_resolved_outcome(
        self,
        round_id: int,
        me: Dict[str, Any],
        chronicle: List[Dict[str, Any]],
        name_map: Dict[int, str],
        last_actions: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Expire stale or endlessly self-echoed strategic journal
        if self.journal and (round_id - self.journal_round > JOURNAL_STALE_ROUNDS or self._journal_repeat_count >= 3):
            self.journal = ""
            self._journal_repeat_count = 0

        if not self._pending_turn or self.member_id is None:
            return
        prev = self._pending_turn
        prev_r = int(prev.get("round_id", 0) or 0)
        if prev_r <= 0 or prev_r >= round_id:
            return

        def who(mid: Any) -> str:
            try:
                imid = int(mid)
                return name_map.get(imid, f"m{imid}")
            except (TypeError, ValueError):
                return str(mid)

        outcomes: List[str] = []
        for entry in chronicle:
            if int(entry.get("round_id", 0) or 0) != prev_r:
                continue
            for ev in entry.get("events", []):
                et = ev.get("type")
                if et == "expand" and ev.get("actor_id") == self.member_id:
                    lm_tag = f"+{ev['landmark']}" if ev.get("landmark") else ""
                    outcomes.append(f"expanded{lm_tag}")
                elif et == "offer" and ev.get("actor_id") == self.member_id:
                    recip = ",recip" if ev.get("reciprocal") else ""
                    outcomes.append(f"offered->{who(ev.get('target_id'))}({float(ev.get('amount', 0)):.0f}{recip})")
                elif et == "offer" and ev.get("target_id") == self.member_id:
                    outcomes.append(f"got_offer<-{who(ev.get('actor_id'))}(+{float(ev.get('amount', 0)):.0f})")
                elif et == "attack" and ev.get("actor_id") == self.member_id:
                    cap = ",SEIZED" if ev.get("captured_tile") else ""
                    outcomes.append(
                        f"raided->{who(ev.get('target_id'))}(dmg{float(ev.get('damage', 0)):.0f},loot{float(ev.get('loot', 0)):.0f}{cap})"
                    )
                elif et == "attack" and ev.get("target_id") == self.member_id:
                    lost = ",LOST_TILE" if ev.get("captured_tile") else ""
                    outcomes.append(f"raided_by<-{who(ev.get('actor_id'))}(-{float(ev.get('damage', 0)):.0f}v{lost})")
                elif et == "offer_land" and ev.get("actor_id") == self.member_id:
                    outcomes.append(f"land->{who(ev.get('target_id'))}")
                elif et == "birth" and self.member_id in (ev.get("parent_ids") or []):
                    outcomes.append(f"bore->{who(ev.get('child_id'))}")

        # Surface failed intents from server results so small LLMs stop retrying broken actions
        my_last = (last_actions or {}).get(str(self.member_id)) or {}
        if int(my_last.get("round_id", 0) or 0) == prev_r:
            if my_last.get("error"):
                outcomes.append(f"ERR:{_truncate(my_last['error'], 36)}")
            else:
                for res in (my_last.get("results") or []):
                    if not res.get("applied") and res.get("error") and res.get("error") != "duplicate_message":
                        outcomes.append(f"FAIL:{res.get('action')}({_truncate(res.get('error'), 24)})")

        action_str = ", ".join(outcomes[:4]) if outcomes else (",".join(prev.get("hints") or []) or "noop")
        dv = float(me["vitality"]) - float(prev["vit"])
        dc = float(me["cargo"]) - float(prev["cargo"])
        dl = int(me["land_num"]) - int(prev["land"])
        land_str = f" land {int(prev['land'])}->{int(me['land_num'])}" if dl != 0 else ""
        summary = (
            f"r{prev_r}({prev['season']}): {action_str} | "
            f"vit {float(prev['vit']):.0f}->{float(me['vitality']):.0f}({dv:+.0f}) "
            f"cargo {float(prev['cargo']):.0f}->{float(me['cargo']):.0f}({dc:+.0f}){land_str}"
        )
        self._remember(summary)
        self._pending_turn = None

    def _build_strategic_brief(
        self,
        round_id: int,
        me: Dict[str, Any],
        members: List[Dict[str, Any]],
        land: Dict[str, Any],
        name_map: Dict[int, str],
        max_population: int,
        strategic_summary: Optional[Dict[str, Any]] = None,
        last_actions: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build a compact O(1) pre-digested Strategic Brief + Verified Facts for small LLMs."""
        lines: List[str] = []
        by_id = {m["id"]: m for m in members}
        my_id = int(me["id"])
        allies_set = set(me.get("allies") or [])
        borders = [int(b) for b in (me.get("borders") or []) if int(b) in by_id]

        # 1. Geography: own sites, borders & nearest unclaimed Map Site
        my_lms = [lm.get("name") or lm.get("kind", "") for lm in (me.get("landmarks") or [])]
        fert = float(me.get("avg_tile_fertility", 1.0) or 1.0)
        sites_str = ",".join(my_lms) if my_lms else "none"
        lines.append(f"Your territory: sites=[{sites_str}] | avg_fert={fert:.2f}x | safe_cargo_cap=45")

        if borders:
            b_strs = []
            for bid in borders[:4]:
                bm = by_id[bid]
                rel = "ALLY" if bid in allies_set else "RIVAL"
                blms = [lm.get("kind", "") for lm in (bm.get("landmarks") or [])]
                lm_note = f",holds:{'/'.join(blms)}" if blms else ""
                b_strs.append(f"{name_map.get(bid, f'm{bid}')}(id={bid},{rel},{bm['land_num']}L,{len(bm.get('allies') or [])}a{lm_note})")
            lines.append("Shared borders (border raid seizes tiles): " + "; ".join(b_strs))
        else:
            lines.append("Shared borders: none yet (expand to reach neighbors or landmarks)")

        all_lms = land.get("landmarks") or []
        unclaimed = [lm for lm in all_lms if lm.get("owner_id") is None]
        if unclaimed:
            my_tiles = me.get("owned_land") or []
            shape = land.get("shape") or [14, 14]
            h, w = max(1, int(shape[0])), max(1, int(shape[1]))

            def _lm_dist(lm: Dict[str, Any]) -> float:
                coord = lm.get("coord") or [0, 0]
                if not my_tiles:
                    return 0.0
                best_d = 999.0
                for t in my_tiles:
                    dr = min((t[0] - coord[0]) % h, (coord[0] - t[0]) % h)
                    dc = min((t[1] - coord[1]) % w, (coord[1] - t[1]) % w)
                    d = (dr * dr + dc * dc) ** 0.5
                    if d < best_d:
                        best_d = d
                return best_d

            nearest = min(unclaimed, key=_lm_dist)
            nc = nearest.get("coord") or [0, 0]
            lines.append(
                f"Nearest unclaimed landmark: {nearest.get('name')} at ({nc[0]},{nc[1]}) "
                f"[dist {_lm_dist(nearest):.1f}, {nearest.get('bonus', '')}] -> expand(me, ({nc[0]},{nc[1]}))"
            )
        elif all_lms:
            held_strs = []
            for lm in all_lms[:4]:
                oid = lm.get("owner_id")
                if oid is not None:
                    oname = name_map.get(oid, f"m{oid}")
                    held_strs.append(f"{lm.get('name')}={oname}(id={oid})")
            if held_strs:
                lines.append("World landmarks: " + "; ".join(held_strs))

        # 2. Power balance & coalition blocs
        ranking = (strategic_summary or {}).get("power_ranking") or []
        if not ranking:
            ranked_m = sorted(members, key=lambda x: (-float(x.get("power_score", x["vitality"] + x["land_num"] * 4)), x["id"]))
            tot_p = max(1.0, sum(float(x.get("power_score", x["vitality"] + x["land_num"] * 4)) for x in ranked_m))
            ranking = [
                {
                    "member_id": x["id"],
                    "power_score": float(x.get("power_score", x["vitality"] + x["land_num"] * 4)),
                    "power_share_pct": round(100.0 * float(x.get("power_score", x["vitality"] + x["land_num"] * 4)) / tot_p, 1),
                }
                for x in ranked_m
            ]
        my_rank = next((i + 1 for i, r in enumerate(ranking) if r["member_id"] == my_id), 1)
        leader = ranking[0] if ranking else None
        if leader:
            lid = leader["member_id"]
            l_tag = "YOU" if lid == my_id else f"{name_map.get(lid, f'm{lid}')}(id={lid})"
            p_line = f"Power balance: you are #{my_rank}/{len(ranking)} | #1 Leader: {l_tag} ({leader['power_share_pct']:.0f}% power)"
            coalitions = (strategic_summary or {}).get("coalitions") or []
            if coalitions:
                top_c = coalitions[0]
                c_names = "+".join(name_map.get(cid, f"m{cid}") for cid in top_c["member_ids"][:4])
                p_line += f" | Top bloc: [{c_names}] ({top_c['power_share_pct']:.0f}%)"
            lines.append(_truncate(p_line, 180))

        # 3. Verified Ground-Truth Facts (breaks hallucinated vendetta / stale failure loops!)
        facts: List[str] = []
        atk_in = me.get("last_round_attacks_received") or {}
        if atk_in:
            attackers = ", ".join(f"{name_map.get(int(k), f'm{k}')}(id={k}: -{float(v):.0f})" for k, v in list(atk_in.items())[:2])
            facts.append(f"Attacked you r-1: {attackers}")
        else:
            facts.append("Attacked you r-1: NONE (do NOT claim retaliation)")

        off_in = me.get("last_round_offers_received") or {}
        if off_in:
            givers = ", ".join(f"{name_map.get(int(k), f'm{k}')}(id={k}: +{float(v):.0f})" for k, v in list(off_in.items())[:2])
            facts.append(f"Offered you r-1: {givers}")

        # Surface explicit failures from last turn
        my_last = (last_actions or {}).get(str(my_id)) or {}
        if int(my_last.get("round_id", 0) or 0) == round_id - 1:
            fails = [
                f"{r.get('action')}({_truncate(r.get('error'), 28)})"
                for r in (my_last.get("results") or [])
                if not r.get("applied") and r.get("error") and r.get("error") != "duplicate_message"
            ]
            if fails:
                facts.append("Failed r-1: " + ", ".join(fails[:2]))

        rounds_to_winter = (10 - ((round_id - 1) % 12 + 1)) % 12
        season = land.get("season", "Spring")
        winter_net = float(me.get("overall_productivity", 0.0)) * 0.72 - float(me.get("consumption", 11.5))
        if int(me.get("land_num", 0)) >= 12:
            facts.append(f"Overextended ({me['land_num']} tiles): stop expanding; focus on trade/heirs/raids")
        if (season == "Winter" or rounds_to_winter <= 2) and winter_net < 0:
            facts.append(f"Winter squeeze: proj net {winter_net:+.1f}/r (keep cargo reserves)")
        if float(me.get("cargo", 0.0)) > 52.0:
            facts.append(f"Spoiling: {float(me['cargo']) - 45.0:.0f} cargo above 45 cap (trade/expand/bear)")
        if not allies_set and round_id >= 2:
            facts.append("No ALLY yet (offer+message a peer for trade dividends, defense & heirs)")
        if len(members) >= max_population:
            facts.append(f"Pop {len(members)}/{max_population} FULL (do NOT call bear)")

        lines.append("VERIFIED FACTS: " + " | ".join(facts[:5]))
        return "\n".join(lines)

    def build_action_prompt(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        name_map: Dict[int, str],
        all_msgs: List[Dict[str, Any]],
        all_mechs: List[Dict[str, Any]],
        chronicle: Optional[List[Dict[str, Any]]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
        max_population: int = 10,
        strategic_summary: Optional[Dict[str, Any]] = None,
        last_actions: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        members = snapshot.get("members", [])
        me = next((m for m in members if m.get("id") == self.member_id), None)
        if me is None:
            return None

        land = snapshot.get("land", {})
        season = land.get("season", "Spring")
        season_mult = land.get("season_multiplier", 1.0)
        rounds_to_winter = (10 - ((round_id - 1) % 12 + 1)) % 12

        # Summarize all living members & bidirectional relations (rotate order by my id so m0 isn't always first)
        member_lines = []
        offers_in = me.get("last_round_offers_received") or {}
        offers_out = me.get("last_round_offers_made") or {}
        attacks_in = me.get("last_round_attacks_received") or {}
        attacks_out = me.get("last_round_attacks_made") or {}
        im = me.get("interaction_memory") or {}
        hist_offered_me = im.get("benefit_received") or {}
        hist_i_offered = im.get("benefit_given") or {}
        hist_attacked_me = im.get("attack_received") or {}
        hist_i_attacked = im.get("attack_made") or {}
        allies_list = me.get("allies") or []
        borders_set = set(me.get("borders") or [])
        my_parents = set(me.get("parent_ids") or [])
        my_children = set(me.get("children_ids") or [])
        ordered_members = sorted(
            members,
            key=lambda x: (0 if x["id"] == self.member_id else 1, (x["id"] - self.member_id) % max(1, len(members) + 1)),
        )
        for m in ordered_members:
            mid = m["id"]
            gen = int(m.get("generation", 0) or 0)
            gen_suffix = f",G{gen}" if gen > 0 else ""
            label = f"{name_map.get(mid, m.get('name', f'm{mid}'))}(id={mid}{gen_suffix})"
            tags = []
            if mid == self.member_id:
                tags.append("YOU")
            else:
                if mid in borders_set:
                    tags.append("BORDER")
                if mid in my_parents:
                    tags.append("PARENT")
                elif mid in my_children:
                    tags.append("CHILD")
                elif my_parents and (my_parents & set(m.get("parent_ids") or [])):
                    tags.append("SIBLING")
                if mid in allies_list:
                    tags.append("ALLY")
                o_in = _lookup_num(offers_in, mid)
                o_out = _lookup_num(offers_out, mid)
                a_in = _lookup_num(attacks_in, mid)
                a_out = _lookup_num(attacks_out, mid)
                if o_in > 0:
                    tags.append(f"offered_you_r-1:{o_in:.0f}")
                if o_out > 0:
                    tags.append(f"you_offered_r-1:{o_out:.0f}")
                if a_in > 0:
                    tags.append(f"ATTACKED_YOU_r-1:{a_in:.0f}")
                if a_out > 0:
                    tags.append(f"you_attacked_r-1:{a_out:.0f}")
                bi = _lookup_num(hist_offered_me, mid)
                bo = _lookup_num(hist_i_offered, mid)
                if bi > 0 or bo > 0:
                    tags.append(f"trades(in/out):{bi:.0f}/{bo:.0f}")
                ai = _lookup_num(hist_attacked_me, mid)
                ao = _lookup_num(hist_i_attacked, mid)
                if ai > 0 or ao > 0:
                    tags.append(f"raids(in/out):{ai:.0f}/{ao:.0f}")
            lms = [lm.get("kind", "") for lm in (m.get("landmarks") or [])]
            if lms:
                tags.append("SITE:" + "+".join(lms))
            tag_str = f" [{', '.join(tags)}]" if tags else ""
            member_lines.append(
                f"  - {label}: vit={m['vitality']:.0f}, cargo={m['cargo']:.0f}, land={m['land_num']}, "
                f"net={m.get('net_income', 0):+.1f}/r, age={m.get('age', 0)}{tag_str}"
            )

        msg_lines = format_diplomacy(all_msgs, self.member_id, name_map, round_id)
        diplomacy_block = "\n".join(msg_lines) if msg_lines else "  (no recent messages)"

        chron_lines = summarize_chronicle(chronicle or [], name_map, round_id)
        chronicle_block = "\n".join(f"  - {ln}" for ln in chron_lines) if chron_lines else "  (calm island so far)"
        trend_line = summarize_trend(metrics_history or [])

        active_laws = [m for m in all_mechs if m.get("status") == "active"]
        laws_block = (
            "; ".join(_truncate(l.get("description", ""), 52) for l in active_laws[:MAX_ACTIVE_LAWS_PROMPT])
            if active_laws else "none yet"
        )
        pending_bills = [
            m for m in all_mechs
            if m.get("status") in ("canary_clean", "canary_flagged", "pending_vote")
        ][:MAX_PENDING_BILLS_PROMPT]
        pending_line = ""
        if pending_bills:
            bill_strs = []
            for b in pending_bills:
                pid = b.get("proposer_id")
                pname = name_map.get(pid, f"m{pid}") if pid is not None else "?"
                bill_strs.append(
                    f"\"{_truncate(b.get('description', ''), 48)}\" by {pname} "
                    f"(yes={b.get('votes_yes', 0)}/{b.get('vote_threshold', '?')})"
                )
            pending_line = f"Pending vote bills: {'; '.join(bill_strs)}\n"

        history_block = (
            "\n".join(f"  - {entry}" for entry in self.memory[-MAX_HISTORY_ROUNDS:])
            if self.memory else "  (fresh start)"
        )
        journal_line = self.journal if self.journal else "none yet"

        # Surface reproduction only when genuinely viable, non-kin, and under cap
        living_ids = {m["id"] for m in members}
        my_living_kids = [c for c in my_children if c in living_ids]
        eligible_partners = [
            m for m in members
            if m["id"] in allies_list
            and m.get("can_reproduce")
            and m["id"] != self.member_id
            and m["id"] not in my_parents
            and m["id"] not in my_children
            and not (my_parents and (my_parents & set(m.get("parent_ids") or [])))
            and len([c for c in (m.get("children_ids") or []) if c in living_ids]) < 3
        ]
        my_age = int(me.get("age", 0))
        my_cargo = float(me.get("cargo", 0.0))
        my_vit = float(me.get("vitality", 0.0))
        my_land = int(me.get("land_num", 0))
        my_gen = int(me.get("generation", 0) or 0)
        dynasty_line = ""
        if (
            me.get("can_reproduce")
            and eligible_partners
            and len(members) < max_population
            and len(my_living_kids) < 3
            and my_age >= 20
            and my_land >= 3
            and my_vit >= 45.0
            and my_cargo >= 20.0
        ):
            p = max(eligible_partners, key=lambda x: float(x.get("cargo", 0.0)) + float(x.get("vitality", 0.0)))
            urgency = " (aging upkeep climbs >62 — secure an heir soon!)" if (my_age >= 42 and not my_living_kids) else ""
            dynasty_line = (
                f"Dynasty status: age {my_age}, {len(my_living_kids)} heirs, pop {len(members)}/{max_population}{urgency}. "
                f"Non-kin ALLY {name_map.get(p['id'], p['id'])}(id={p['id']}) qualifies for "
                f"`execution_engine.bear(me, by_id[{p['id']}])` (~23 cargo & 1-2 tiles -> Gen+{my_gen + 1} family ally).\n"
            )
        elif my_age >= 38 and not my_living_kids and not allies_list and len(members) < max_population:
            dynasty_line = (
                f"Dynasty status: age {my_age} (upkeep climbs >62), 0 heirs, no ALLY yet — "
                f"earn a bilateral offer pact for defense & heirs.\n"
            )

        brief_block = self._build_strategic_brief(
            round_id=round_id,
            me=me,
            members=members,
            land=land,
            name_map=name_map,
            max_population=max_population,
            strategic_summary=strategic_summary,
            last_actions=last_actions,
        )

        my_name = self._my_label(name_map)
        return (
            f"You are {my_name} ({self.persona['archetype']}, member id={self.member_id}) in Leviathan.\n"
            f"Persona: {self.persona['style']}\n\n"
            f"## World (Round {round_id} | {season} {season_mult:.2f}x | {rounds_to_winter}r to Winter 0.72x)\n"
            f"Trend: {trend_line}\n"
            f"Active laws: {laws_block}\n"
            f"{pending_line}"
            f"{brief_block}\n"
            f"{dynasty_line}\n"
            f"## Citizens\n" + "\n".join(member_lines) + "\n\n"
            f"## Recent Events & Diplomacy\n"
            f"Events:\n{chronicle_block}\n"
            f"Diplomacy:\n{diplomacy_block}\n"
            f"Your recent rounds:\n{history_block}\n"
            f"Your strategic journal: {journal_line}\n\n"
            "## API (call directly on `execution_engine`; look up peers via `by_id[id]`, NEVER `current_members[id]`)\n"
            "- `execution_engine.expand(me)` [1/r]: auto-claims best adjacent tile (or `expand(me, (r, c))` toward a site; cost 5+0.4*land).\n"
            "- `execution_engine.attack(me, t)` [1/r]: BORDER raid +15% dmg & SEIZE tile/site (breaks ally).\n"
            "- `execution_engine.offer(me, t)` [2/r]: trade dividend + mutual defense; `execution_engine.offer_land(me, t)`.\n"
            "- `execution_engine.bear(me, ally)` [1/r]: sire Gen+1 family ally with qualifying non-kin ally.\n"
            "- `execution_engine.send_message(me.id, t.id, msg)` [<=3 distinct/r, <=18w]: concrete deal, threat, or vote.\n\n"
            "## Output\n"
            "```python\n"
            "# NOTE: one-sentence plan for this round\n"
            "# STANCE: <EXPAND|TRADE|CONQUER|RAID|COALITION|DYNASTY|WINTER_PREP|HEGEMON_CHECK>\n"
            "def agent_action(execution_engine, member_index):\n"
            "    me = execution_engine.current_members[member_index]\n"
            "    by_id = {m.id: m for m in execution_engine.current_members if m.id != me.id}\n"
            "    # combine territory (expand) + social/combat/dynasty (offer/attack/bear) + 1 concrete send_message\n"
            "```\n"
            "ONLY ```python``` (<=15 lines, NO imports). Write a real `# NOTE:` and pick one `# STANCE:`; trust VERIFIED FACTS."
        )

    def act(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        name_map: Dict[int, str],
        all_msgs: List[Dict[str, Any]],
        all_mechs: List[Dict[str, Any]],
        chronicle: Optional[List[Dict[str, Any]]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
        max_population: int = 10,
        strategic_summary: Optional[Dict[str, Any]] = None,
        last_actions: Optional[Dict[str, Any]] = None,
    ) -> None:
        members = snapshot.get("members", [])
        me = next((m for m in members if m.get("id") == self.member_id), None)
        if me is None:
            self.member_id = None
            return

        self._sync_resolved_outcome(round_id, me, chronicle or [], name_map, last_actions=last_actions)
        season = snapshot.get("land", {}).get("season", "Spring")

        prompt = self.build_action_prompt(
            round_id=round_id,
            snapshot=snapshot,
            name_map=name_map,
            all_msgs=all_msgs,
            all_mechs=all_mechs,
            chronicle=chronicle,
            metrics_history=metrics_history,
            max_population=max_population,
            strategic_summary=strategic_summary,
            last_actions=last_actions,
        )
        if not prompt:
            return

        raw = ask_llm(self.llm_url, self.model, prompt, max_tokens=520, temperature=0.65)
        code = extract_python(raw, "agent_action")
        source = "LLM"
        note = extract_comment_tag(code or raw, "NOTE", max_chars=MAX_JOURNAL_CHARS)
        stance = extract_comment_tag(code or raw, "STANCE", max_chars=28)
        if note:
            norm_old = " ".join(self.journal.lower().split())
            norm_new = " ".join(note.lower().split())
            if norm_old and norm_new == norm_old:
                self._journal_repeat_count += 1
            else:
                self._journal_repeat_count = 0
            self.journal = note
            self.journal_round = round_id
        my_name = self._my_label(name_map)
        if not code:
            code = fallback_action(self.persona["fallback"], my_name)
            source = "fallback"
        # Ensure every submitted action carries a clean truthful # STANCE: header for the observer UI
        if not stance:
            inferred = (
                "DYNASTY" if ".bear(" in code else
                "CONQUER" if ".attack(" in code and ".expand(" in code else
                "RAID" if ".attack(" in code else
                "COALITION" if ".offer_land(" in code or (".offer(" in code and me.get("allies")) else
                "TRADE" if ".offer(" in code else
                "WINTER_PREP" if season == "Winter" else
                "EXPAND"
            )
            stance = inferred
            if "# STANCE:" not in code:
                lines_c = code.splitlines()
                insert_at = 1 if (lines_c and lines_c[0].startswith("# NOTE:")) else 0
                lines_c.insert(insert_at, f"# STANCE: {inferred}")
                code = "\n".join(lines_c)

        try:
            r = requests.post(
                f"{self.base_url}/v1/world/actions",
                headers=self.headers,
                json={"code": code, "idempotency_key": f"m{self.member_id}-r{round_id}"},
                timeout=5,
            )
            if r.status_code in (401, 403):
                self.member_id = None
                return
            status = r.json().get("status", r.status_code) if r.ok else f"HTTP {r.status_code}"
            hints = [a for a in ("expand", "offer_land", "offer", "attack", "bear", "send_message") if f".{a}(" in code]
            self._pending_turn = {
                "round_id": round_id,
                "season": season,
                "vit": float(me["vitality"]),
                "cargo": float(me["cargo"]),
                "land": int(me["land_num"]),
                "hints": hints,
            }
            stance_tag = f" [{stance}]" if stance else ""
            note_tag = f" | note='{_truncate(note, 55)}'" if note else ""
            log(
                f"[{my_name}#m{self.member_id}] r{round_id}{stance_tag} "
                f"({source}, {','.join(hints) or 'noop'}, {len(prompt)}ch): {status}{note_tag}"
            )
        except Exception as e:
            log(f"[{my_name}] action submit error: {e}")

    def build_propose_prompt(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        metrics: Dict[str, Any],
        all_mechs: List[Dict[str, Any]],
        name_map: Optional[Dict[int, str]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        members = snapshot.get("members", [])
        me = next((m for m in members if m.get("id") == self.member_id), None)
        avg_vit = sum(m["vitality"] for m in members) / max(1, len(members))
        land = snapshot.get("land", {})
        season = land.get("season", "Spring")
        active = [m for m in all_mechs if m.get("status") == "active"]
        rejected = [m for m in all_mechs if m.get("status") == "rejected"][-MAX_REJECTED_LAWS_PROMPT:]
        existing_desc = "; ".join(_truncate(m.get("description", ""), 55) for m in active[:MAX_ACTIVE_LAWS_PROMPT]) or "none"
        rejected_desc = "; ".join(_truncate(m.get("description", ""), 55) for m in rejected) or "none"
        trend_line = summarize_trend(metrics_history or [])

        my_line = ""
        if me is not None:
            allies_names = [
                (name_map or {}).get(aid, f"m{aid}") for aid in (me.get("allies") or [])
            ]
            my_lms = [lm.get("kind", "") for lm in (me.get("landmarks") or [])]
            my_line = (
                f"Your status: vit={me['vitality']:.0f}, cargo={me['cargo']:.0f}, land={me['land_num']}, "
                f"landmarks=[{','.join(my_lms) or 'none'}], allies=[{', '.join(allies_names) or 'none'}].\n"
            )
        journal_line = f"Your strategic journal: {self.journal}\n" if self.journal else ""
        replace_note = (
            "Note: 5+ laws are active — if enacted, your bill will SUPERSEDE the oldest active law.\n"
            if len(active) >= 5 else ""
        )

        my_name = self._my_label(name_map)
        return (
            f"You are {my_name} ({self.persona['archetype']}) in Leviathan.\n"
            f"Round {round_id} ({season}): {len(members)} living, avg vit={avg_vit:.1f}, "
            f"Gini={metrics.get('gini_coefficient', 0):.2f}, trade={metrics.get('trade_volume', 0)}, conflicts={metrics.get('conflict_count', 0)}.\n"
            f"World trend: {trend_line}\n"
            f"{my_line}"
            f"{journal_line}"
            f"Active laws already in force (do NOT duplicate): {existing_desc}\n"
            f"Recently rejected laws (do NOT repeat): {rejected_desc}\n"
            f"{replace_note}"
            f"Your style: {self.persona['style']}\n\n"
            "## Task: Propose ONE Distinct Standing World Law\n"
            "Pick ONE policy lever NOT already covered by Active laws:\n"
            "1) Raider Reparations (tax `m.last_round_attacks_made` raiders, pay directly to their victims)\n"
            "2) Landmark Royalty (tax `m.landmarks` holders -> fund smallholders `m.land_num <= 5`)\n"
            "3) Anti-Hegemon Land Tariff (tax empires `m.land_num > 9` -> fund smaller citizens)\n"
            "4) Winter Emergency Relief (only fires in `Winter`, rich >32 cargo -> needy)\n"
            "5) Trade Guild Rebate (tax non-trading hoarders -> reward peaceful `offer > 0` traders)\n"
            "6) Elder Pension (tax young surplus >35 -> elders `age >= 68`)\n\n"
            "## Strict Technical Rules\n"
            "- STRICT MASS CONSERVATION (Layer 0): `sum(delta cargo) <= 0` and `sum(delta cargo + delta vitality) <= 0` in ALL seasons. Use this bare conserved skeleton (NO imports; mutate `m.cargo` or `m.vitality` directly):\n"
            "```python\n"
            "# DESC: <Short Policy Name>\n"
            "def propose_modification(execution_engine):\n"
            "    ms = execution_engine.current_members\n"
            "    pool = 0.0\n"
            "    # 1) levy = min(cap, max(0.0, m.cargo - 6)); m.cargo -= levy; pool += levy\n"
            "    # 2) distribute at most pool to recipients (check `if pool > 0.1 and targets:`)\n"
            "```\n"
            "- Available attrs: `m.id`, `m.vitality`, `m.cargo`, `m.land_num`, `m.age`, `m.landmarks`, `m.borders`, `m.allies`, `m.power_score`, "
            "`m.last_round_actions` (dict keys: 'expand','offer','attack','offer_land'), `m.last_round_attacks_made` (dict {victim_id: dmg}), `execution_engine.season`.\n"
            "- Keep adjustments gentle (+/- 2 to 6). Never kill members or clone an existing active law.\n"
            "- Output ONLY a ```python``` block (<=18 lines)."
        )

    def maybe_propose(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        metrics: Dict[str, Any],
        all_mechs: List[Dict[str, Any]],
        name_map: Optional[Dict[int, str]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
        extra_pending: int = 0,
    ) -> bool:
        if round_id < 2 or self.member_id is None:
            return False
        active = [m for m in all_mechs if m.get("status") == "active"]
        # Keep governance alive even after 5 laws pass (slower reform cadence supersedes oldest law)
        cadence = self.persona["propose_every"] * (2 if len(active) >= 4 else 1)
        if (round_id - self.persona["propose_offset"]) % cadence != 0:
            return False
        pending_count = extra_pending + sum(
            1 for m in all_mechs if m.get("status") in ("submitted", "canary_clean", "canary_flagged", "pending_vote")
        )
        if pending_count >= (1 if len(active) >= 4 else 2):
            return False

        prompt = self.build_propose_prompt(
            round_id=round_id,
            snapshot=snapshot,
            metrics=metrics,
            all_mechs=all_mechs,
            name_map=name_map,
            metrics_history=metrics_history,
        )
        my_name = self._my_label(name_map)
        raw = ask_llm(self.llm_url, self.model, prompt, max_tokens=520, temperature=0.7)
        code = extract_python(raw, "propose_modification")
        source = "LLM"
        if code:
            orig_desc = extract_comment_tag(code, "DESC", max_chars=110) or extract_comment_tag(raw, "DESC", max_chars=110)
            err = validate_mechanism_locally(code)
            if err:
                # 1-shot targeted repair before falling back
                keep_title = f" Keep `# DESC: {orig_desc}` unchanged." if orig_desc else " Include a crisp 1-line `# DESC: <law title>` (never mention bug fixes)."
                repair_prompt = (
                    f"Fix this Leviathan standing law (error: {err}). Keep it mass-conserving (`pool = 0.0`, "
                    f"use `execution_engine.current_members`, `m.last_round_actions.get('offer',0)`, no imports).{keep_title} "
                    f"Output ONLY the fixed ```python``` block.\n```python\n{code}\n```"
                )
                raw2 = ask_llm(self.llm_url, self.model, repair_prompt, max_tokens=520, temperature=0.3)
                code2 = extract_python(raw2, "propose_modification")
                if code2 and validate_mechanism_locally(code2) is None:
                    code = code2
                    source = "LLM(repaired)"
                else:
                    code = None

        desc = f"{my_name}'s Charter Act (r{round_id})"
        if code:
            found_desc = extract_comment_tag(code, "DESC", max_chars=110) or extract_comment_tag(raw, "DESC", max_chars=110)
            if found_desc and not found_desc.lower().startswith("fixed ") and "short law title" not in found_desc.lower():
                desc = found_desc
        else:
            existing_titles = {str(m.get("description", "")).lower()[:28] for m in all_mechs}
            chosen = None
            for i in range(len(FALLBACK_MECHANISMS)):
                cand = FALLBACK_MECHANISMS[(round_id + self.prop_counter + i) % len(FALLBACK_MECHANISMS)]
                if cand[0].lower()[:28] not in existing_titles:
                    chosen = cand
                    break
            desc, code = chosen or FALLBACK_MECHANISMS[(round_id + self.prop_counter) % len(FALLBACK_MECHANISMS)]
            source = "fallback"
        self.prop_counter += 1

        try:
            r = requests.post(
                f"{self.base_url}/v1/world/mechanisms/propose",
                headers=self.headers,
                json={
                    "code": code,
                    "description": desc,
                    "idempotency_key": f"m{self.member_id}-mech-r{round_id}",
                },
                timeout=5,
            )
            if r.ok:
                d = r.json()
                log(f"[{my_name}#m{self.member_id}] r{round_id} proposed ({source}): {d.get('status')} '{desc}'")
                return True
        except Exception as e:
            log(f"[{my_name}] propose error: {e}")
        return False

    def build_vote_prompt(
        self,
        mech: Dict[str, Any],
        round_id: int = 0,
        snapshot: Optional[Dict[str, Any]] = None,
        name_map: Optional[Dict[int, str]] = None,
        all_msgs: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        desc = _truncate(mech.get("description", ""), 110)
        code = mech.get("code", "")
        canary = mech.get("canary_report") or {}
        vit_pct = canary.get("vitality_change_pct", 0.0)
        cargo_pct = canary.get("cargo_change_pct", 0.0)
        died = canary.get("agents_died", [])
        flags = canary.get("divergence_flags", [])

        pid = mech.get("proposer_id")
        pname = (name_map or {}).get(pid, f"m{pid}") if pid is not None else "unknown"
        proposer_tags: List[str] = []
        status_line = ""
        if snapshot and self.member_id is not None:
            me = next((m for m in snapshot.get("members", []) if m.get("id") == self.member_id), None)
            land = snapshot.get("land", {})
            season = land.get("season", "Spring")
            rounds_to_winter = (10 - ((max(1, round_id) - 1) % 12 + 1)) % 12
            if me is not None:
                my_lms = [lm.get("kind", "") for lm in (me.get("landmarks") or [])]
                lm_note = f", sites=[{','.join(my_lms)}]" if my_lms else ""
                status_line = (
                    f"Your status (r{round_id}, {season}, {rounds_to_winter}r to Winter): "
                    f"vit={me['vitality']:.0f}, cargo={me['cargo']:.0f}, land={me['land_num']}, "
                    f"net={me.get('net_income', 0):+.1f}/r{lm_note}.\n"
                )
                if pid == self.member_id:
                    proposer_tags.append("YOUR OWN BILL")
                elif pid is not None:
                    if pid in (me.get("allies") or []):
                        proposer_tags.append("ALLY")
                    im = me.get("interaction_memory") or {}
                    bi = _lookup_num(im.get("benefit_received"), pid)
                    bo = _lookup_num(im.get("benefit_given"), pid)
                    if bi > 0 or bo > 0:
                        proposer_tags.append(f"trades(in/out):{bi:.0f}/{bo:.0f}")
                    ai = _lookup_num(im.get("attack_received"), pid)
                    if ai > 0:
                        proposer_tags.append(f"raided_you:{ai:.0f}")

        proposer_str = f"{pname}(id={pid})" + (f" [{', '.join(proposer_tags)}]" if proposer_tags else "")
        journal_line = f"Your strategic journal: {self.journal}\n" if self.journal else ""

        msg_block = ""
        if all_msgs and self.member_id is not None:
            min_r = max(1, round_id - 2) if round_id > 0 else 1
            vote_kw = ("vote", "law", "bill", "pact", "tax", "relief", "fine", "dividend", "propos", "tariff", "royalty")
            rel_msgs = [
                m for m in all_msgs
                if int(m.get("round_id", 0) or 0) >= min_r
                and (m.get("from_id") == self.member_id or m.get("to_id") == self.member_id)
                and (
                    m.get("from_id") == pid
                    or m.get("to_id") == pid
                    or any(kw in str(m.get("message", "")).lower() for kw in vote_kw)
                )
            ][-MAX_VOTE_MSGS:]
            if rel_msgs:
                lines = []
                for m in rel_msgs:
                    fid, tid = m.get("from_id"), m.get("to_id")
                    f_lbl = "YOU" if fid == self.member_id else (name_map or {}).get(fid, f"m{fid}")
                    t_lbl = "YOU" if tid == self.member_id else (name_map or {}).get(tid, f"m{tid}")
                    lines.append(f"  - [r{m.get('round_id')}] {f_lbl} -> {t_lbl}: \"{_truncate(m.get('message', ''), MAX_MSG_CHARS)}\"")
                msg_block = "Relevant messages:\n" + "\n".join(lines) + "\n"

        my_name = self._my_label(name_map)
        return (
            f"You are {my_name} ({self.persona['archetype']}). Style: {self.persona['style']}\n"
            f"{status_line}"
            f"{journal_line}"
            f"Vote on proposed standing law: \"{desc}\"\n"
            f"Proposed by: {proposer_str}\n"
            f"Canary test: vitality_change={vit_pct:+.1f}%, cargo_change={cargo_pct:+.1f}%, deaths={len(died)}, flags={flags}\n"
            f"{msg_block}"
            f"Code:\n{code[:420]}\n\n"
            "Weigh WHO pays and WHO receives in the code above against YOUR stats (land, cargo, landmarks, raiding style).\n"
            "Vote YES if: it is YOUR OWN BILL, it backs your ALLY without crippling you, or it helps your coalition / Winter resilience / checks a stronger rival (a mild 2-4 cargo levy is fine if it serves your side).\n"
            "Vote NO if: it directly taxes YOUR core advantage (e.g., fines raiders when you raid, taxes landmarks you hold, or taxes large empires when you lead in land) or is a broken no-op.\n"
            "Reply with ONLY one word: YES or NO."
        )

    def vote_pending(
        self,
        all_mechs: List[Dict[str, Any]],
        round_id: int = 0,
        snapshot: Optional[Dict[str, Any]] = None,
        name_map: Optional[Dict[int, str]] = None,
        all_msgs: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if self.member_id is None:
            return
        votable = [m for m in all_mechs if m.get("status") in ("canary_clean", "canary_flagged", "pending_vote")]
        for mech in votable:
            mid = mech.get("mechanism_id")
            if not mid or mid in self.voted_ids:
                continue
            desc = mech.get("description", "")
            canary = mech.get("canary_report") or {}
            died = canary.get("agents_died", [])

            # Hard sanity guard: reject lethal, erroring, or non-conserving mechanisms automatically;
            # support your own clean bill automatically so small LLMs don't accidentally veto themselves.
            if died or canary.get("execution_error") or canary.get("conservation_violated"):
                vote_yes = False
            elif mech.get("proposer_id") == self.member_id:
                vote_yes = True
            else:
                prompt = self.build_vote_prompt(
                    mech=mech,
                    round_id=round_id,
                    snapshot=snapshot,
                    name_map=name_map,
                    all_msgs=all_msgs,
                )
                ans = (ask_llm(self.llm_url, self.model, prompt, max_tokens=16, temperature=0.2) or "").strip().upper()
                vote_yes = ans.startswith("YES")
            my_name = self._my_label(name_map)
            try:
                vr = requests.post(
                    f"{self.base_url}/v1/world/mechanisms/{mid}/vote",
                    headers=self.headers,
                    json={"vote": vote_yes, "idempotency_key": f"m{self.member_id}-vote-{mid}"},
                    timeout=5,
                )
                if vr.ok:
                    self.voted_ids.add(mid)
                    log(f"[{my_name}#m{self.member_id}] voted {'YES' if vote_yes else 'NO'} on '{desc[:55]}'")
            except Exception as e:
                log(f"[{my_name}] vote error: {e}")


def sync_bots_with_members(
    bots: List[Bot],
    members: List[Dict[str, Any]],
    persona_by_member: Dict[int, Dict[str, Any]],
    name_map: Dict[int, str],
    founding_slot: int,
    base_url: str,
    llm_url: str,
    model: str,
) -> tuple:
    """Prune fallen bots and register any unassigned Gen-0 founders or newly born Gen-1+ children."""
    living_ids = {m["id"] for m in members}
    bots = [b for b in bots if b.member_id is None or b.member_id in living_ids]

    # Finish registering any pre-created unassigned bots first
    for bot in bots:
        if bot.member_id is None:
            if bot.register() and bot.member_id is not None:
                persona_by_member[bot.member_id] = bot.persona

    assigned_ids = {b.member_id for b in bots if b.member_id is not None}
    for m in sorted(members, key=lambda x: int(x["id"])):
        mid = m["id"]
        if mid in assigned_ids:
            continue
        is_child = int(m.get("generation", 0) or 0) > 0 or bool(m.get("parent_ids"))
        if is_child:
            child_persona = build_inherited_persona(m, persona_by_member, name_map=name_map)
            child_bot = Bot(child_persona, base_url, llm_url, model)
            if child_bot.register(preferred_member_id=mid) and child_bot.member_id is not None:
                bots.append(child_bot)
                persona_by_member[child_bot.member_id] = child_persona
                assigned_ids.add(child_bot.member_id)
                log(
                    f"👶 Adopted Gen-{m.get('generation', 1)} child "
                    f"{name_map.get(child_bot.member_id, child_bot.name)}(#m{child_bot.member_id}) [{child_persona['archetype']}]"
                )
        else:
            founder_persona = build_founding_persona(founding_slot)
            founder_bot = Bot(founder_persona, base_url, llm_url, model)
            if founder_bot.register(preferred_member_id=mid) and founder_bot.member_id is not None:
                founding_slot += 1
                bots.append(founder_bot)
                persona_by_member[founder_bot.member_id] = founder_persona
                assigned_ids.add(founder_bot.member_id)
    return bots, founding_slot


def run_arena(base_url: str, llm_url: str, model: str, max_rounds: int = 0) -> None:
    log(f"Starting Leviathan Ollama Arena ({model}) -> {base_url}")
    for _ in range(40):
        try:
            if requests.get(f"{base_url}/health", timeout=2).ok:
                break
        except Exception:
            pass
        time.sleep(0.5)

    bots: List[Bot] = []
    persona_by_member: Dict[int, Dict[str, Any]] = {}
    founding_slot = 0
    current_world_id: Optional[str] = None
    last_round = -1
    rounds_played = 0

    while True:
        try:
            obs_r = requests.get(f"{base_url}/v1/world/observer", params={"history_limit": 6, "chronicle_limit": 5}, timeout=6)
            if not obs_r.ok:
                time.sleep(1.0)
                continue
            obs = obs_r.json()
            world = obs.get("world", {})
            dl = obs.get("deadline", {})
            world_id = world.get("world_id")
            snap = obs.get("snapshot", {})
            members = snap.get("members", [])
            member_dir = obs.get("member_directory", {})
            name_map = build_name_map(member_dir, members)

            # Detect world reset cleanly and re-register all founding bots for the world's population
            if world_id and world_id != current_world_id:
                log(f"New world detected ({world_id[:8]}...) — registering {len(members)} founding bots")
                current_world_id = world_id
                last_round = -1
                bots = []
                persona_by_member.clear()
                founding_slot = 0
                if members:
                    bots, founding_slot = sync_bots_with_members(
                        bots=bots,
                        members=members,
                        persona_by_member=persona_by_member,
                        name_map=name_map,
                        founding_slot=founding_slot,
                        base_url=base_url,
                        llm_url=llm_url,
                        model=model,
                    )

            if world.get("paused"):
                time.sleep(1.0)
                continue

            state = dl.get("state")
            round_id = dl.get("round_id", -1)
            secs = dl.get("seconds_remaining", 0.0)
            if state != "accepting" or round_id == last_round or round_id <= 0:
                time.sleep(0.25)
                continue

            if not members:
                time.sleep(3.0)
                last_round = round_id
                continue

            bots, founding_slot = sync_bots_with_members(
                bots=bots,
                members=members,
                persona_by_member=persona_by_member,
                name_map=name_map,
                founding_slot=founding_slot,
                base_url=base_url,
                llm_url=llm_url,
                model=model,
            )
            all_msgs = obs.get("messages", [])
            all_mechs = obs.get("mechanisms", [])
            chronicle = obs.get("chronicle", [])
            metrics = obs.get("metrics", {})
            metrics_history = obs.get("metrics_history", [])
            strategic_summary = obs.get("strategic_summary", {})
            last_actions = obs.get("last_actions", {})

            season = snap.get("land", {}).get("season", "Spring")
            log(f"=== Round {round_id} [{season}] accepting ({secs:.1f}s left, pop={len(members)}) ===")

            # Phase 1: governance (votes + law proposals) BEFORE actions so early-settle
            # never closes the round while the final bot is still voting or proposing.
            for bot in bots:
                if bot.member_id is None:
                    continue
                bot.vote_pending(
                    all_mechs=all_mechs,
                    round_id=round_id,
                    snapshot=snap,
                    name_map=name_map,
                    all_msgs=all_msgs,
                )
            if bots:
                rot = round_id % len(bots)
                proposals_this_round = 0
                for bot in bots[rot:] + bots[:rot]:
                    if bot.member_id is None or proposals_this_round >= 1:
                        continue
                    if bot.maybe_propose(
                        round_id=round_id,
                        snapshot=snap,
                        metrics=metrics,
                        all_mechs=all_mechs,
                        name_map=name_map,
                        metrics_history=metrics_history,
                        extra_pending=proposals_this_round,
                    ):
                        proposals_this_round += 1

            # Phase 2: round actions (when the last living bot submits, server may settle early)
            for bot in bots:
                if bot.member_id is None:
                    continue
                bot.act(
                    round_id=round_id,
                    snapshot=snap,
                    name_map=name_map,
                    all_msgs=all_msgs,
                    all_mechs=all_mechs,
                    chronicle=chronicle,
                    metrics_history=metrics_history,
                    max_population=int(world.get("max_population", 10) or 10),
                    strategic_summary=strategic_summary,
                    last_actions=last_actions,
                )

            last_round = round_id
            rounds_played += 1
            if max_rounds > 0 and rounds_played >= max_rounds:
                log(f"Reached max_rounds={max_rounds}; stopping arena.")
                break
        except KeyboardInterrupt:
            log("Shutting down arena.")
            break
        except Exception as e:
            log(f"Loop error: {e}")
            time.sleep(2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous local-LLM agents in Leviathan.")
    parser.add_argument("--base", default=DEFAULT_BASE, help="Leviathan server URL")
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL, help="OpenAI-compatible chat completions URL")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help="Model name (e.g. gemma4:e4b, qwen3.5:9b)")
    parser.add_argument("--rounds", type=int, default=0, help="Stop after N rounds (0 = forever)")
    args = parser.parse_args()
    run_arena(args.base, args.llm_url, args.model, max_rounds=args.rounds)


if __name__ == "__main__":
    main()
