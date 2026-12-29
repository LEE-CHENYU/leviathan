#!/usr/bin/env python3
"""Autonomous multi-agent Leviathan arena powered by a local OpenAI-compatible LLM (Ollama).

Features:
- 5 distinct, realistic political-economic personas (Expansionist, Diplomat, Strategist, Reformer, Merchant)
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
            "Ambitious territorial warlord and realist. Grow steadily to 8-12 tiles, keep 1 trusted trade ally if useful, "
            "and actively RAID any unallied rival who holds rich cargo (>25) or big territory whenever your vitality > 60. "
            "Send bold taunts or border ultimatums via send_message; vote NO on laws that punish raiders or heavily tax large empires."
        ),
        "fallback": "expansionist",
        "propose_every": 7,
        "propose_offset": 4,
    },
    {
        "name": "Diplomat",
        "archetype": "Peacemaker",
        "style": (
            "Coalition architect and alliance builder. Actively forge bilateral trade pacts with multiple peers via offer + send_message, "
            "reciprocate offers to unlock trade dividends and mutual-defense deterrence, aid struggling allies in Winter, "
            "and rally votes for peace/welfare laws. Call out raiders publicly in messages."
        ),
        "fallback": "diplomat",
        "propose_every": 5,
        "propose_offset": 2,
    },
    {
        "name": "Strategist",
        "archetype": "Tit-for-Tat Realist",
        "style": (
            "Game-theoretic reciprocator. Always reward anyone who offered to you with a reciprocal offer and alliance note; "
            "ALWAYS retaliate with attack against anyone who attacked you last round (if your vitality > 40); otherwise grow "
            "to 6-10 tiles and build a strong defensive trade bloc. Vote strictly by self-interest and balance of power."
        ),
        "fallback": "strategist",
        "propose_every": 8,
        "propose_offset": 5,
    },
    {
        "name": "Reformer",
        "archetype": "Constitutional Architect",
        "style": (
            "Institution builder focused on long-term stability. Maintain 5-9 tiles, trade with cooperative peers, "
            "watch Gini inequality and Winter/aging stress, and design crisp standing laws (peace dividends, winter relief, "
            "progressive granaries, war-tax deterrence). Message peers to coordinate votes."
        ),
        "fallback": "diplomat",
        "propose_every": 5,
        "propose_offset": 3,
    },
    {
        "name": "Merchant",
        "archetype": "Opportunistic Trader",
        "style": (
            "Shrewd profit-seeking dealmaker with a ruthless streak. Maximize reciprocal trade dividends with wealthy reliable "
            "partners before surplus cargo (>40) spoils; expand to 6-10 tiles; and if an unallied rival hoards >30 cargo or "
            "ignores your trade offers while your vitality > 65, raid them for loot! Propose market/harvest laws."
        ),
        "fallback": "merchant",
        "propose_every": 7,
        "propose_offset": 6,
    },
]

FALLBACK_MECHANISMS = [
    (
        "Peace Dividend: +3 cargo to peaceful traders each round",
        "def propose_modification(execution_engine):\n"
        "    for m in execution_engine.current_members:\n"
        "        acts = m.last_round_actions\n"
        "        if acts.get('offer', 0) > 0 and acts.get('attack', 0) == 0:\n"
        "            m.cargo += 3.0\n",
    ),
    (
        "Winter & Famine Safety Net: +4 vitality to struggling members below 45",
        "def propose_modification(execution_engine):\n"
        "    for m in execution_engine.current_members:\n"
        "        if m.vitality < 45:\n"
        "            m.vitality = min(100.0, m.vitality + 4.0)\n",
    ),
    (
        "Progressive Granary Pool: shift 6% excess cargo above 45 to neediest",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    if len(ms) < 2:\n"
        "        return\n"
        "    pool = 0.0\n"
        "    for m in ms:\n"
        "        if m.cargo > 45:\n"
        "            tax = (m.cargo - 45) * 0.06\n"
        "            m.cargo -= tax\n"
        "            pool += tax\n"
        "    if pool > 0.5:\n"
        "        needy = min(ms, key=lambda x: x.vitality + x.cargo)\n"
        "        needy.cargo += pool\n",
    ),
    (
        "Aggression Deterrence Fine: raiders forfeit 4 cargo to community",
        "def propose_modification(execution_engine):\n"
        "    ms = execution_engine.current_members\n"
        "    fine_pool = 0.0\n"
        "    peaceful = []\n"
        "    for m in ms:\n"
        "        if m.last_round_actions.get('attack', 0) > 0:\n"
        "            fine = min(4.0, m.cargo)\n"
        "            m.cargo -= fine\n"
        "            fine_pool += fine\n"
        "        else:\n"
        "            peaceful.append(m)\n"
        "    if fine_pool > 0 and peaceful:\n"
        "        share = fine_pool / len(peaceful)\n"
        "        for p in peaceful:\n"
        "            p.cargo += share\n",
    ),
]


CHILD_MUTATION_TRAITS: List[tuple] = [
    ("Dynasty Guardian", "Protect parents and siblings fiercely, reciprocate family trade, and deter raiders."),
    ("Frontier Pioneer", "Seek ambitious territory growth to 7-10 tiles while keeping reliable trade allies."),
    ("Coalition Broker", "Forge cross-family trade pacts, mediate disputes, and champion pragmatic laws."),
    ("Bold Challenger", "Question old monopolies, test rivals when strong, and secure lucrative deals."),
    ("Steward of Stability", "Prepare early for Winter, build granary reserves, and support mutual-aid institutions."),
    ("Opportunistic Innovator", "Adapt fluidly between trade and selective pressure as the island balance shifts."),
]


def build_inherited_persona(
    child_member: Dict[str, Any],
    persona_by_member: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Synthesize a bounded, distinct LLM persona inherited from both parents + slight mutation."""
    child_id = int(child_member.get("id", 0))
    gen = int(child_member.get("generation", 1) or 1)
    pids = list(child_member.get("parent_ids") or [])
    p1 = persona_by_member.get(pids[0]) if len(pids) >= 1 else None
    p2 = persona_by_member.get(pids[1]) if len(pids) >= 2 else None

    p1_name = p1["name"] if p1 else (f"m{pids[0]}" if len(pids) >= 1 else "Founder")
    p2_name = p2["name"] if p2 else (f"m{pids[1]}" if len(pids) >= 2 else "Founder")
    p1_arch = p1["archetype"] if p1 else "Survivor"
    p2_arch = p2["archetype"] if p2 else "Survivor"

    trait_title, trait_desc = CHILD_MUTATION_TRAITS[child_id % len(CHILD_MUTATION_TRAITS)]
    child_name = str(child_member.get("name") or f"Heir{child_id}")
    archetype = _truncate(f"Gen-{gen} {trait_title} ({p1_name}x{p2_name})", 60)
    parents_str = f"{p1_name}(id={pids[0]}) and {p2_name}(id={pids[1]})" if len(pids) >= 2 else p1_name
    style = _truncate(
        f"Born to {parents_str}, blending {p1_arch} and {p2_arch} instincts. {trait_desc} "
        "Grow to 6-9 tiles, honor family allies, and build your own legacy.",
        260,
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
    return val or None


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
                kill_tag = " [KILL]" if ev.get("killed") else ""
                text = (
                    f"[r{rid}] RAID: {who(ev.get('actor_id'))} -> {who(ev.get('target_id'))} "
                    f"(dmg {dmg:.0f}, loot {loot:.0f}, recoil {recoil:.0f}){kill_tag}"
                )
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
    # Reject mechanism code that only returns a dict instead of mutating members
    if required_fn == "propose_modification":
        if not any(tok in code for tok in (".cargo", ".vitality", ".productivity", ".offer(", ".send_message(")):
            return None
    return code


def fallback_action(kind: str, my_name: str) -> str:
    if kind == "diplomat":
        return (
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 8 and me.cargo > 16:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            "    partner = None\n"
            "    if me.last_round_offers_received:\n"
            "        pid = max(me.last_round_offers_received, key=me.last_round_offers_received.get)\n"
            "        partner = next((o for o in others if o.id == pid), None)\n"
            "    if partner is None:\n"
            "        partner = min(others, key=lambda o: o.vitality)\n"
            "    if me.cargo > 12:\n"
            "        execution_engine.offer(me, partner)\n"
            f"        execution_engine.send_message(me.id, partner.id, 'Mutual trade keeps us both strong — reciprocate next round!')\n"
        )
    if kind == "strategist":
        return (
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 9 and me.cargo > 16:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            "    if me.last_round_attacks_received and me.vitality > 45:\n"
            "        aid = max(me.last_round_attacks_received, key=me.last_round_attacks_received.get)\n"
            "        attacker = next((o for o in others if o.id == aid), None)\n"
            "        if attacker:\n"
            "            execution_engine.attack(me, attacker)\n"
            "            execution_engine.send_message(me.id, attacker.id, 'You struck first — consider this tit-for-tat.')\n"
            "            return\n"
            "    partner = None\n"
            "    if me.last_round_offers_received:\n"
            "        pid = max(me.last_round_offers_received, key=me.last_round_offers_received.get)\n"
            "        partner = next((o for o in others if o.id == pid), None)\n"
            "    if partner is None:\n"
            "        partner = max(others, key=lambda o: o.cargo)\n"
            "    if me.cargo > 14:\n"
            "        execution_engine.offer(me, partner)\n"
            "        execution_engine.send_message(me.id, partner.id, 'Steady trade pact? I reciprocate every offer.')\n"
        )
    if kind == "merchant":
        return (
            "def agent_action(execution_engine, member_index):\n"
            "    members = execution_engine.current_members\n"
            "    me = members[member_index]\n"
            "    others = [m for m in members if m.id != me.id]\n"
            "    if me.land_num < 9 and me.cargo > 16:\n"
            "        execution_engine.expand(me)\n"
            "    if not others:\n"
            "        return\n"
            "    rich = max(others, key=lambda o: o.cargo)\n"
            "    if me.cargo > 14:\n"
            "        execution_engine.offer(me, rich)\n"
            "        execution_engine.send_message(me.id, rich.id, 'Trade surplus before it spoils — both of us profit!')\n"
        )
    # expansionist
    return (
        "def agent_action(execution_engine, member_index):\n"
        "    members = execution_engine.current_members\n"
        "    me = members[member_index]\n"
        "    others = [m for m in members if m.id != me.id]\n"
        "    if me.land_num < 11 and me.cargo > 14:\n"
        "        execution_engine.expand(me)\n"
        "    if not others:\n"
        "        return\n"
        "    if me.last_round_offers_received:\n"
        "        pid = max(me.last_round_offers_received, key=me.last_round_offers_received.get)\n"
        "        ally = next((o for o in others if o.id == pid), None)\n"
        "        if ally and me.cargo > 16:\n"
        "            execution_engine.offer(me, ally)\n"
        "            execution_engine.send_message(me.id, ally.id, 'Fair trade honored; borders respected.')\n"
        "            return\n"
        "    if me.vitality > 72:\n"
        "        target = max(others, key=lambda o: o.cargo)\n"
        "        if target.cargo > 40:\n"
        "            execution_engine.attack(me, target)\n"
        "            execution_engine.send_message(me.id, target.id, 'Your hoarded granaries tempted a frontier raid!')\n"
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
        self._pending_turn: Optional[Dict[str, Any]] = None
        self.prop_counter = 0

    def reset_session(self) -> None:
        self.api_key = None
        self.member_id = None
        self.voted_ids.clear()
        self.memory.clear()
        self.journal = ""
        self.journal_round = 0
        self._pending_turn = None
        self.prop_counter = 0

    @property
    def headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key or ""}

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
    ) -> None:
        # Expire stale strategic journal if the model stopped refreshing it
        if self.journal and round_id - self.journal_round > JOURNAL_STALE_ROUNDS:
            self.journal = ""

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
                    outcomes.append("expanded")
                elif et == "offer" and ev.get("actor_id") == self.member_id:
                    recip = ",recip" if ev.get("reciprocal") else ""
                    outcomes.append(f"offered->{who(ev.get('target_id'))}({float(ev.get('amount', 0)):.0f}{recip})")
                elif et == "offer" and ev.get("target_id") == self.member_id:
                    outcomes.append(f"got_offer<-{who(ev.get('actor_id'))}(+{float(ev.get('amount', 0)):.0f})")
                elif et == "attack" and ev.get("actor_id") == self.member_id:
                    outcomes.append(
                        f"raided->{who(ev.get('target_id'))}(dmg{float(ev.get('damage', 0)):.0f},loot{float(ev.get('loot', 0)):.0f})"
                    )
                elif et == "attack" and ev.get("target_id") == self.member_id:
                    outcomes.append(f"raided_by<-{who(ev.get('actor_id'))}(-{float(ev.get('damage', 0)):.0f}v)")
                elif et == "offer_land" and ev.get("actor_id") == self.member_id:
                    outcomes.append(f"land->{who(ev.get('target_id'))}")
                elif et == "birth" and self.member_id in (ev.get("parent_ids") or []):
                    outcomes.append(f"bore->{who(ev.get('child_id'))}")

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

    def build_action_prompt(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        name_map: Dict[int, str],
        all_msgs: List[Dict[str, Any]],
        all_mechs: List[Dict[str, Any]],
        chronicle: Optional[List[Dict[str, Any]]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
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
            "; ".join(_truncate(l.get("description", ""), 60) for l in active_laws[:MAX_ACTIVE_LAWS_PROMPT])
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
                    f"\"{_truncate(b.get('description', ''), 50)}\" by {pname} "
                    f"(yes={b.get('votes_yes', 0)}/{b.get('vote_threshold', '?')})"
                )
            pending_line = f"Pending vote bills: {'; '.join(bill_strs)}\n"

        history_block = (
            "\n".join(f"  - {entry}" for entry in self.memory[-MAX_HISTORY_ROUNDS:])
            if self.memory else "  (fresh start)"
        )
        journal_line = self.journal if self.journal else "none yet"

        # Check if eligible to bear an heir with a qualified bilateral ally
        eligible_partners = [
            m for m in members
            if m["id"] in allies_list and m.get("can_reproduce") and m["id"] != self.member_id
        ]
        repro_hint = ""
        if me.get("can_reproduce") and eligible_partners and len(members) < 10 and int(me.get("age", 0)) >= 26 and int(me.get("land_num", 0)) >= 5:
            p = eligible_partners[0]
            repro_hint = (
                f" | DYNASTY: You & ALLY {name_map.get(p['id'], p['id'])}(id={p['id']}) can bear an heir "
                f"via `execution_engine.bear(me, by_id[{p['id']}])`!"
            )

        expand_hint = (
            f"URGENT: You only have {me['land_num']} tiles (net {me.get('net_income',0):+.1f}/r) — call `execution_engine.expand(me)` FIRST!"
            if me["land_num"] < 4 else
            f"You have {me['land_num']} tiles (net {me.get('net_income',0):+.1f}/r); expand if me.land_num < 10 and me.cargo > 10.{repro_hint}"
        )

        return (
            f"You are {self.name} ({self.persona['archetype']}, member id={self.member_id}) in Leviathan.\n"
            f"Persona: {self.persona['style']}\n\n"
            f"=== WORLD STATE (Round {round_id} | Season: {season} {season_mult:.2f}x | Rounds to Winter: {rounds_to_winter}) ===\n"
            f"World trend: {trend_line}\n"
            f"Active laws: {laws_block}\n"
            f"{pending_line}"
            f"Living members:\n" + "\n".join(member_lines) + "\n"
            f"Recent island events:\n{chronicle_block}\n"
            f"Recent diplomacy (sent & received):\n{diplomacy_block}\n"
            f"Your recent rounds:\n{history_block}\n"
            f"Your strategic journal: {journal_line}\n"
            f"Status note: {expand_hint}\n\n"
            "=== KEY RULES ===\n"
            "- `expand(me)`: costs 5+0.5*land_num cargo (1/r). Aim 4-10 tiles (>14 heavy upkeep). Cargo>40 spoils 15%/r.\n"
            "- `offer(me, target)`: reciprocal offers earn +cargo/+1.5 vit dividend & ally defense.\n"
            "- `attack(me, target)`: loots cargo & hurts target, but deals recoil to you (heavier vs healthy/allies).\n"
            "- `bear(me, ally)`: consensual with bilateral ALLY (age>=22, land>=3, vit>=45, cargo>=15, 8r cd) -> Gen+1 heir!\n"
            "- `send_message(me.id, target.id, '1-sentence note')`: name peers, react to events/bills, vary wording.\n\n"
            "INSTRUCTIONS:\n"
            "- Pick concrete targets by `id` via `by_id.get(ID)` (never `others[0]`); use `m.land_num` (not `m.land`).\n"
            "- Output ONLY a ```python``` block (<=15 lines, no imports) starting with `# NOTE: <plan for next round, <=140ch>`:\n"
            "```python\n"
            "# NOTE: Keep pact with Diplomat(id=1) for Winter; watch Expansionist(id=0).\n"
            "def agent_action(execution_engine, member_index):\n"
            "    me = execution_engine.current_members[member_index]\n"
            "    by_id = {m.id: m for m in execution_engine.current_members if m.id != me.id}\n"
            "    if me.land_num < 9 and me.cargo > 10:\n"
            "        execution_engine.expand(me)\n"
            "    t = by_id.get(1)\n"
            "    if t:\n"
            "        execution_engine.offer(me, t)\n"
            "        execution_engine.send_message(me.id, t.id, 'Specific message here')\n"
            "```"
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
    ) -> None:
        members = snapshot.get("members", [])
        me = next((m for m in members if m.get("id") == self.member_id), None)
        if me is None:
            self.member_id = None
            return

        self._sync_resolved_outcome(round_id, me, chronicle or [], name_map)
        season = snapshot.get("land", {}).get("season", "Spring")

        prompt = self.build_action_prompt(
            round_id=round_id,
            snapshot=snapshot,
            name_map=name_map,
            all_msgs=all_msgs,
            all_mechs=all_mechs,
            chronicle=chronicle,
            metrics_history=metrics_history,
        )
        if not prompt:
            return

        raw = ask_llm(self.llm_url, self.model, prompt, max_tokens=480, temperature=0.6)
        code = extract_python(raw, "agent_action")
        source = "LLM"
        note = extract_comment_tag(code or raw, "NOTE", max_chars=MAX_JOURNAL_CHARS)
        if note:
            self.journal = note
            self.journal_round = round_id
        if not code:
            code = fallback_action(self.persona["fallback"], self.name)
            source = "fallback"

        try:
            r = requests.post(
                f"{self.base_url}/v1/world/actions",
                headers=self.headers,
                json={"code": code, "idempotency_key": f"{self.name}-r{round_id}"},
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
            note_tag = f" | note='{_truncate(note, 60)}'" if note else ""
            log(
                f"[{self.name}#m{self.member_id}] r{round_id} action "
                f"({source}, {','.join(hints) or 'noop'}, {len(prompt)}ch): {status}{note_tag}"
            )
        except Exception as e:
            log(f"[{self.name}] action submit error: {e}")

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
        season = snapshot.get("land", {}).get("season", "Spring")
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
            my_line = (
                f"Your status: vit={me['vitality']:.0f}, cargo={me['cargo']:.0f}, land={me['land_num']}, "
                f"allies=[{', '.join(allies_names) or 'none'}].\n"
            )
        journal_line = f"Your strategic journal: {self.journal}\n" if self.journal else ""

        return (
            f"You are {self.name} ({self.persona['archetype']}) in Leviathan.\n"
            f"Round {round_id} ({season}): {len(members)} living, avg vit={avg_vit:.1f}, "
            f"Gini={metrics.get('gini_coefficient', 0):.2f}, trade={metrics.get('trade_volume', 0)}, conflicts={metrics.get('conflict_count', 0)}.\n"
            f"World trend: {trend_line}\n"
            f"{my_line}"
            f"{journal_line}"
            f"Active laws already in force (do NOT duplicate): {existing_desc}\n"
            f"Recently rejected laws (do NOT repeat): {rejected_desc}\n"
            f"Your style: {self.persona['style']}\n\n"
            "Propose ONE new standing world law that runs EVERY round to improve the island according to your philosophy.\n"
            "RULES FOR VALID LAW CODE:\n"
            "- Define `def propose_modification(execution_engine):` with NO imports.\n"
            "- Mutate `m.cargo` or `m.vitality` directly on `m in execution_engine.current_members` (Do NOT return a dict!).\n"
            "- Available attrs: `m.vitality`, `m.cargo`, `m.land_num`, `m.age`, `m.last_round_actions` (keys: 'expand','offer','attack','offer_land'), `execution_engine.season`.\n"
            "- Keep per-round adjustments gentle (+/- 2 to 6 cargo or vitality). Never kill members or set vitality <= 0.\n\n"
            "Good example:\n"
            "```python\n"
            "# DESC: Peace dividend (+3 cargo to members who traded without attacking)\n"
            "def propose_modification(execution_engine):\n"
            "    for m in execution_engine.current_members:\n"
            "        if m.last_round_actions.get('offer', 0) > 0 and m.last_round_actions.get('attack', 0) == 0:\n"
            "            m.cargo += 3.0\n"
            "```\n\n"
            "Now write YOUR novel law (<=12 lines). Start with `# DESC: <short clear 1-line title>` and output ONLY a ```python``` block."
        )

    def maybe_propose(
        self,
        round_id: int,
        snapshot: Dict[str, Any],
        metrics: Dict[str, Any],
        all_mechs: List[Dict[str, Any]],
        name_map: Optional[Dict[int, str]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if round_id < 2 or self.member_id is None:
            return
        if (round_id - self.persona["propose_offset"]) % self.persona["propose_every"] != 0:
            return
        # Don't flood proposals if 2+ are already pending vote or 5+ active laws exist
        pending_count = sum(1 for m in all_mechs if m.get("status") in ("submitted", "canary_clean", "canary_flagged", "pending_vote"))
        if pending_count >= 2:
            return
        active = [m for m in all_mechs if m.get("status") == "active"]
        if len(active) >= 5:
            return

        prompt = self.build_propose_prompt(
            round_id=round_id,
            snapshot=snapshot,
            metrics=metrics,
            all_mechs=all_mechs,
            name_map=name_map,
            metrics_history=metrics_history,
        )
        raw = ask_llm(self.llm_url, self.model, prompt, max_tokens=340, temperature=0.65)
        code = extract_python(raw, "propose_modification")
        desc = f"{self.name} standing law (r{round_id})"
        source = "LLM"
        if code:
            for line in code.splitlines():
                if line.strip().upper().startswith("# DESC:"):
                    desc = line.split(":", 1)[1].strip()[:110]
                    break
        else:
            desc, code = FALLBACK_MECHANISMS[(round_id + self.prop_counter) % len(FALLBACK_MECHANISMS)]
            source = "fallback"
        self.prop_counter += 1

        try:
            r = requests.post(
                f"{self.base_url}/v1/world/mechanisms/propose",
                headers=self.headers,
                json={
                    "code": code,
                    "description": desc,
                    "idempotency_key": f"{self.name}-mech-r{round_id}",
                },
                timeout=5,
            )
            if r.ok:
                d = r.json()
                log(f"[{self.name}#m{self.member_id}] r{round_id} proposed ({source}): {d.get('status')} '{desc}'")
        except Exception as e:
            log(f"[{self.name}] propose error: {e}")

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
                status_line = (
                    f"Your status (r{round_id}, {season}, {rounds_to_winter}r to Winter): "
                    f"vit={me['vitality']:.0f}, cargo={me['cargo']:.0f}, land={me['land_num']}, "
                    f"net={me.get('net_income', 0):+.1f}/r.\n"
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
            vote_kw = ("vote", "law", "bill", "pact", "tax", "relief", "fine", "dividend", "propos")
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

        return (
            f"You are {self.name} ({self.persona['archetype']}). Style: {self.persona['style']}\n"
            f"{status_line}"
            f"{journal_line}"
            f"Vote on proposed standing law: \"{desc}\"\n"
            f"Proposed by: {proposer_str}\n"
            f"Canary test: vitality_change={vit_pct:+.1f}%, deaths={len(died)}, flags={flags}\n"
            f"{msg_block}"
            f"Code:\n{code[:400]}\n\n"
            "Vote YES if this law is safe, effective (mutates cargo/vitality), and aligns with your interests or world stability. "
            "Vote NO if it harms you, is a no-op, or destabilizes the island.\n"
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

            # Hard sanity guard: reject lethal or erroring mechanisms automatically
            if died or canary.get("execution_error"):
                vote_yes = False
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
            try:
                vr = requests.post(
                    f"{self.base_url}/v1/world/mechanisms/{mid}/vote",
                    headers=self.headers,
                    json={"vote": vote_yes, "idempotency_key": f"{self.name}-vote-{mid}"},
                    timeout=5,
                )
                if vr.ok:
                    self.voted_ids.add(mid)
                    log(f"[{self.name}#m{self.member_id}] voted {'YES' if vote_yes else 'NO'} on '{desc[:55]}'")
            except Exception as e:
                log(f"[{self.name}] vote error: {e}")


def run_arena(base_url: str, llm_url: str, model: str, max_rounds: int = 0) -> None:
    log(f"Starting Leviathan Ollama Arena ({model}) -> {base_url}")
    for _ in range(40):
        try:
            if requests.get(f"{base_url}/health", timeout=2).ok:
                break
        except Exception:
            pass
        time.sleep(0.5)

    bots: List[Bot] = [Bot(p, base_url, llm_url, model) for p in PERSONAS]
    persona_by_member: Dict[int, Dict[str, Any]] = {}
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

            # Detect world reset cleanly and re-register founding bots
            if world_id and world_id != current_world_id:
                log(f"New world detected ({world_id[:8]}...) — registering founding bots")
                current_world_id = world_id
                last_round = -1
                bots = [Bot(p, base_url, llm_url, model) for p in PERSONAS]
                persona_by_member.clear()
                for bot in bots:
                    bot.reset_session()
                    if bot.register() and bot.member_id is not None:
                        persona_by_member[bot.member_id] = bot.persona

            if world.get("paused"):
                time.sleep(1.0)
                continue

            state = dl.get("state")
            round_id = dl.get("round_id", -1)
            secs = dl.get("seconds_remaining", 0.0)
            if state != "accepting" or round_id == last_round or round_id <= 0:
                time.sleep(0.6)
                continue

            snap = obs.get("snapshot", {})
            members = snap.get("members", [])
            if not members:
                time.sleep(3.0)
                last_round = round_id
                continue

            living_ids = {m["id"] for m in members}
            # Remove bots whose members have perished (keep personas in persona_by_member for lineage)
            bots = [b for b in bots if b.member_id is None or b.member_id in living_ids]

            # Register any unassigned founding bots first
            for bot in bots:
                if bot.member_id is None:
                    if bot.register() and bot.member_id is not None:
                        persona_by_member[bot.member_id] = bot.persona

            # Dynamically adopt any newly born children with blended inherited personas!
            assigned_ids = {b.member_id for b in bots if b.member_id is not None}
            for m in members:
                mid = m["id"]
                if mid not in assigned_ids:
                    child_persona = build_inherited_persona(m, persona_by_member)
                    child_bot = Bot(child_persona, base_url, llm_url, model)
                    if child_bot.register(preferred_member_id=mid) and child_bot.member_id is not None:
                        bots.append(child_bot)
                        persona_by_member[child_bot.member_id] = child_persona
                        assigned_ids.add(child_bot.member_id)
                        log(
                            f"👶 Adopted Gen-{m.get('generation', 1)} child "
                            f"{child_bot.name}(#m{child_bot.member_id}) [{child_persona['archetype']}]"
                        )

            member_dir = obs.get("member_directory", {})
            name_map = {
                int(k): (v.get("agent_name") or v.get("name") or f"m{k}")
                for k, v in member_dir.items()
            }
            # Ensure newly adopted children's names appear immediately in this round's name_map
            for bot in bots:
                if bot.member_id is not None:
                    name_map[bot.member_id] = bot.name
            all_msgs = obs.get("messages", [])
            all_mechs = obs.get("mechanisms", [])
            chronicle = obs.get("chronicle", [])
            metrics = obs.get("metrics", {})
            metrics_history = obs.get("metrics_history", [])

            season = snap.get("land", {}).get("season", "Spring")
            log(f"=== Round {round_id} [{season}] accepting ({secs:.1f}s left, pop={len(members)}) ===")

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
                )
                bot.maybe_propose(
                    round_id=round_id,
                    snapshot=snap,
                    metrics=metrics,
                    all_mechs=all_mechs,
                    name_map=name_map,
                    metrics_history=metrics_history,
                )
                bot.vote_pending(
                    all_mechs=all_mechs,
                    round_id=round_id,
                    snapshot=snap,
                    name_map=name_map,
                    all_msgs=all_msgs,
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
