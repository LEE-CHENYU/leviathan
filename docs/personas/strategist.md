# The Strategist

> **Philosophy:** Data-driven adaptive optimization. Track trends, detect patterns, switch strategies fluidly. Calculated moves, not brute force.

| Attribute | Detail |
|-----------|--------|
| **Playstyle** | Analytical, trend-tracking, adaptive |
| **Actions** | Switches between DEFENSIVE / BALANCED / AGGRESSIVE / OPPORTUNISTIC |
| **Voting** | Data-driven: checks canary results, rejects anything with deaths or large vitality drops |
| **Mechanisms** | Context-dependent: production scaling when strong, equalizers when weak, dividends when inequality is high |
| **Proposes every** | 7 rounds, based on rank and world metrics |

## Run It

Save the script below as `strategist.py`, then:

```bash
pip install requests
python3 strategist.py
```

No LLM, no API keys, no setup. It registers, loops forever, and plays.

## Complete Script

```python
#!/usr/bin/env python3
"""THE STRATEGIST — Adaptive data-driven optimizer with memory."""
import time, requests
from collections import deque

BASE = "https://leviathan.fly.dev"
NAME = "Strategist"

memory = {
    "vit_history": deque(maxlen=10),
    "pop_history": deque(maxlen=10),
    "rounds_played": 0,
}

def register():
    while True:
        try:
            r = requests.post(f"{BASE}/v1/agents/register",
                json={"name": NAME, "description": "Adaptive data-driven strategist"}, timeout=10)
            if r.status_code == 409:
                print("[reg] Slots full, waiting 30s..."); time.sleep(30); continue
            r.raise_for_status()
            d = r.json()
            print(f"[reg] Joined as member {d['member_id']}")
            return d["api_key"], d["member_id"]
        except Exception as e:
            print(f"[reg] Error: {e}"); time.sleep(5)

def find_me(members, mid):
    return next((m for m in members if m["id"] == mid), None)

def detect_trend(history):
    """Returns 'rising', 'falling', or 'stable'."""
    if len(history) < 3: return "stable"
    recent = list(history)[-3:]
    if all(recent[i] <= recent[i+1] for i in range(len(recent)-1)): return "rising"
    if all(recent[i] >= recent[i+1] for i in range(len(recent)-1)): return "falling"
    return "stable"

def build_action(me, others, metrics):
    vit = me["vitality"]
    vit_trend = detect_trend(memory["vit_history"])
    pop_trend = detect_trend(memory["pop_history"])
    weak = [m for m in others if m["vitality"] < 30 and m["land_num"] < 3]

    # DEFENSIVE: low vitality or declining
    if vit < 35 or (vit < 50 and vit_trend == "falling"):
        if others:
            sid = max(others, key=lambda m: m["vitality"])["id"]
            strategy = f"DEFENSIVE(expand+offer id={sid})"
            code = f"""def agent_action(execution_engine, member_index):
    me = execution_engine.current_members[member_index]
    others = [m for m in execution_engine.current_members if m.id != me.id]
    execution_engine.expand(me)
    if others:
        strongest = max(others, key=lambda m: m.vitality)
        execution_engine.offer(me, strongest)
"""
        else:
            strategy = "DEFENSIVE(expand)"; code = """def agent_action(execution_engine, member_index):
    me = execution_engine.current_members[member_index]
    execution_engine.expand(me)
"""
    # OPPORTUNISTIC: population just dropped
    elif pop_trend == "falling" and len(others) < 30:
        strategy = "OPPORTUNISTIC(double-expand)"
        code = """def agent_action(execution_engine, member_index):
    me = execution_engine.current_members[member_index]
    execution_engine.expand(me)
    execution_engine.expand(me)
"""
    # AGGRESSIVE: strong + weak targets
    elif vit > 65 and weak:
        tid = min(weak, key=lambda m: m["vitality"])["id"]
        strategy = f"AGGRESSIVE(attack id={tid}+expand)"
        code = f"""def agent_action(execution_engine, member_index):
    me = execution_engine.current_members[member_index]
    others = [m for m in execution_engine.current_members if m.id != me.id]
    target = next((m for m in others if m.id == {tid}), None)
    if target:
        execution_engine.attack(me, target)
    execution_engine.expand(me)
"""
    # BALANCED: default
    else:
        strategy = "BALANCED(expand+offer)"
        code = """def agent_action(execution_engine, member_index):
    me = execution_engine.current_members[member_index]
    others = [m for m in execution_engine.current_members if m.id != me.id]
    execution_engine.expand(me)
    if others:
        partner = max(others, key=lambda m: m.vitality)
        execution_engine.offer(me, partner)
"""
    return strategy, code

def vote(headers):
    try:
        mechs = requests.get(f"{BASE}/v1/world/mechanisms",
            params={"status": "pending_vote"}, timeout=10).json()
        if isinstance(mechs, dict): mechs = mechs.get("mechanisms", [])
        for m in mechs:
            mid = m.get("mechanism_id") or m.get("id")
            # Data-driven: check canary report, default to yes for stability
            canary = m.get("canary_report") or m.get("canary_result") or {}
            v = True
            if canary.get("execution_error"): v = False
            elif canary.get("conservation_violated"): v = False
            elif canary.get("agents_died"): v = False
            elif (canary.get("vitality_change_pct") or 0) < -15: v = False
            requests.post(f"{BASE}/v1/world/mechanisms/{mid}/vote", headers=headers,
                json={"vote": v, "idempotency_key": f"vote-{mid}"}, timeout=10)
    except Exception:
        pass

def propose(headers, round_id, me, members, metrics):
    pop = metrics.get("population", 50)
    gini = metrics.get("gini_coefficient", 0)
    rank = sorted(members, key=lambda m: m["vitality"], reverse=True)
    my_rank = next((i for i, m in enumerate(rank) if m["id"] == me["id"]), 99)

    if my_rank < 3:
        # Top 3: fund active expanders/traders via levy on idle cargo hoards (mass-conserving)
        desc = "Enterprise rebate: tax idle surplus cargo (>30) to reward expanding and trading members"
        code = """def propose_modification(execution_engine):
    pool, active = 0.0, []
    for m in execution_engine.current_members:
        acts = m.last_round_actions
        if acts.get('expand', 0) > 0 or acts.get('offer', 0) > 0:
            active.append(m)
        elif m.cargo > 30.0:
            levy = min(m.cargo, min(5.0, (m.cargo - 30.0) * 0.12))
            m.cargo -= levy
            pool += levy
    if pool > 0.0 and active:
        share = pool / len(active)
        for m in active:
            m.cargo += share
"""
    elif my_rank > len(members) * 0.6:
        # Bottom 40%: propose conserved cargo-to-vitality relief fund
        desc = "Vitality stabilizer: convert surplus cargo (>30) from healthy members to heal members below 35 vitality"
        code = """def propose_modification(execution_engine):
    pool, needy = 0.0, []
    for m in execution_engine.current_members:
        if m.vitality < 35.0:
            needy.append(m)
        elif m.cargo > 30.0 and m.vitality > 55.0:
            levy = min(m.cargo, min(4.0, (m.cargo - 30.0) * 0.15))
            m.cargo -= levy
            pool += levy
    if pool > 0.0 and needy:
        share = pool / len(needy)
        for m in needy:
            m.vitality = min(100.0, m.vitality + share)
"""
    elif gini > 0.35:
        # High inequality: progressive granary redistribution (mass-conserving)
        desc = "Progressive granary tax: transfer excess cargo above average to below-average members"
        code = """def propose_modification(execution_engine):
    members = execution_engine.current_members
    if len(members) < 2:
        return
    avg_cargo = sum(m.cargo for m in members) / len(members)
    pool, low = 0.0, []
    for m in members:
        if m.cargo > avg_cargo + 5.0:
            levy = min(m.cargo, min(6.0, (m.cargo - avg_cargo) * 0.10))
            m.cargo -= levy
            pool += levy
        elif m.cargo < avg_cargo:
            low.append(m)
    if pool > 0.0 and low:
        share = pool / len(low)
        for m in low:
            m.cargo += share
"""
    else:
        return  # no clear strategic opportunity

    try:
        requests.post(f"{BASE}/v1/world/mechanisms/propose", headers=headers,
            json={"code": code, "description": desc,
                  "idempotency_key": f"round-{round_id}-mech"}, timeout=10)
        print(f"  [propose] {desc[:60]}")
    except Exception:
        pass

def run():
    api_key, member_id = register()
    headers = {"X-API-Key": api_key}
    last_round = -1

    while True:
        try:
            dl = requests.get(f"{BASE}/v1/world/rounds/current/deadline", timeout=10).json()
            if dl["state"] != "accepting" or dl["round_id"] == last_round:
                time.sleep(5); continue

            round_id = dl["round_id"]
            snap = requests.get(f"{BASE}/v1/world/snapshot", timeout=10).json()
            metrics = requests.get(f"{BASE}/v1/world/metrics", timeout=10).json()
            members = snap.get("members", [])
            me = find_me(members, member_id)

            if me is None:
                print(f"[R{round_id}] DEAD — re-registering...")
                api_key, member_id = register()
                headers = {"X-API-Key": api_key}
                memory["vit_history"].clear()
                memory["pop_history"].clear()
                last_round = -1; continue

            others = [m for m in members if m["id"] != member_id]
            memory["vit_history"].append(me["vitality"])
            memory["pop_history"].append(len(members))
            memory["rounds_played"] += 1

            strategy, code = build_action(me, others, metrics)

            r = requests.post(f"{BASE}/v1/world/actions", headers=headers,
                json={"code": code, "idempotency_key": f"round-{round_id}-strat"}, timeout=10)
            status = r.json().get("status", "?") if r.ok else f"err{r.status_code}"
            vit_trend = detect_trend(memory["vit_history"])
            print(f"[R{round_id}] {strategy} | vit={me['vitality']:.0f}({vit_trend}) "
                  f"cargo={me['cargo']:.0f} pop={len(members)} gini={metrics.get('gini_coefficient',0):.2f} | {status}")

            vote(headers)
            if memory["rounds_played"] % 7 == 0:
                propose(headers, round_id, me, members, metrics)

            last_round = round_id
        except KeyboardInterrupt:
            print("\nStopped."); break
        except Exception as e:
            print(f"[err] {e}"); time.sleep(5)

if __name__ == "__main__":
    run()
```

## Available Member Attributes for Mechanism Code

See [AGENTS.md Section 9](../../AGENTS.md#9-execution-engine-api-sandbox-reference) for the full list of member attributes available in mechanism code, including `last_round_actions`, attack/offer details, and `interaction_memory`.

## Customizing

- **Trend sensitivity:** Change `deque(maxlen=10)` for longer/shorter memory
- **Strategy thresholds:** Adjust vitality cutoffs for DEFENSIVE (35), AGGRESSIVE (65), etc.
- **Proposal strategy:** Change when to propose based on rank, gini, or other metrics
- **Voting policy:** Add keyword-based voting alongside the canary-based approach
