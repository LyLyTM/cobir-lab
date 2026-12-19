"""Toy simulation of COBIR intervention-mode routing (arXiv:2612.28357).

Model
-----
A reasoning trajectory has T steps.  The latent reasoning state ("health")
is one of CLEAN / MISCONCEPTION / DERAILED.  At each step the weak model
proposes a step; a verifier intercepts it with probability q[health]
(route point).  At a route point the router picks an intervention mode:

* TAKEOVER  - strong model rewrites the step.  Fixes the local step
  reliably, but does not diagnose the underlying misconception and adds
  context shift: from MISCONCEPTION it often falls back to MISCONCEPTION,
  and from DERAILED it is the only mode that reliably recovers.
* GUIDANCE  - strong model gives targeted feedback, weak model revises.
  Best at clearing a MISCONCEPTION (it names the error), poor when the
  trajectory is DERAILED (weak model stays anchored), and more expensive
  in strong-model output tokens.  Guidance is budget-limited (paper's
  main setting: at most one per trajectory).

Non-intercepted steps can silently worsen health.  Final-answer
correctness depends on terminal health.

Everything that can be computed exactly is: optimal policies by backward
DP over (step, health, guidance budget), policy evaluation (accuracy,
cost, guidance use) by exact recursion, and expected counterfactual
utilities.  Monte Carlo is used only where the paper itself is Monte
Carlo: constructing paired counterfactual trajectories, deriving
backward-recurrence labels (Eq. 11-12 of the paper) from *realised*
utilities, and training a logistic router on noisy route-point features
(a hidden-state proxy signal + structured trajectory features).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from functools import lru_cache

CLEAN, MISC, DERAILED = 0, 1, 2
HEALTH_NAMES = ("clean", "misconception", "derailed")
TAKEOVER, GUIDANCE = "T", "G"


@dataclass(frozen=True)
class Params:
    T: int = 12
    start: tuple = (0.55, 0.35, 0.10)          # P(health) at step 0
    intercept: tuple = (0.08, 0.45, 0.70)      # verifier interception q[h]
    # health transition when a step is accepted without intervention
    silent: tuple = ((0.97, 0.03, 0.00),
                     (0.05, 0.85, 0.10),
                     (0.00, 0.10, 0.90))
    # health transition after TAKEOVER at a route point
    takeover: tuple = ((0.95, 0.05, 0.00),
                       (0.35, 0.55, 0.10),
                       (0.20, 0.35, 0.45))
    # health transition after GUIDANCE at a route point
    guidance: tuple = ((0.90, 0.10, 0.00),
                       (0.75, 0.20, 0.05),
                       (0.05, 0.25, 0.70))
    correct: tuple = (0.92, 0.45, 0.08)        # P(final correct | health)
    cost_takeover: float = 100.0               # strong-model output tokens
    cost_guidance: float = 180.0
    # P(signal = s | health = h): hidden-state proxy the router sees.
    signal: tuple = ((0.80, 0.15, 0.05),
                     (0.20, 0.65, 0.15),
                     (0.05, 0.25, 0.70))
    # weak-model self-assessment signal (overconfident: misconception
    # usually looks clean to itself)
    self_signal: tuple = ((0.85, 0.12, 0.03),
                          (0.70, 0.25, 0.05),
                          (0.35, 0.40, 0.25))


def utility(correct: int, cost_tokens: float, scale: float = 1.0) -> float:
    """Paper Eq. (10): U = Correct - C_s / (1 + C_s).

    `scale` divides the token cost before the saturating term.  With raw
    tokens (scale=1) the cost term is ~1 for any realistic trajectory and
    cost differences are compressed to ~1e-4; with cost measured in
    thousands of tokens (scale=1000, as in the paper's Table 1) the term
    is meaningfully graded.  The lab measures how much this matters.
    """
    c = cost_tokens / scale
    return correct - c / (1.0 + c)


# --------------------------------------------------------------------------
# Exact DP: optimal policy and policy evaluation (linear objective)
# --------------------------------------------------------------------------

def _step_branches(p: Params, h: int):
    """Yield (prob, intercepted, silent_next_dist)."""
    q = p.intercept[h]
    yield 1.0 - q, False, p.silent[h]
    yield q, True, None


def optimal_policy(p: Params, budget: int = 1, w_cost: float = 0.0):
    """Backward DP maximising E[correct] - w_cost * E[cost_tokens].

    Returns (value, policy) where policy[(t, h, b)] in {T, G} is the
    optimal action at a route point (true health known: an oracle bound
    for any feature-based router).
    """
    memo = {}
    policy = {}

    def V(t, h, b):
        if t >= p.T:
            return p.correct[h]
        key = (t, h, b)
        if key in memo:
            return memo[key]
        total = 0.0
        for prob, intercepted, dist in _step_branches(p, h):
            if prob == 0:
                continue
            if not intercepted:
                total += prob * sum(dist[h2] * V(t + 1, h2, b)
                                     for h2 in range(3) if dist[h2])
            else:
                best_val, best_act = None, TAKEOVER
                for act, table, cost, b2 in (
                        (TAKEOVER, p.takeover, p.cost_takeover, b),
                        (GUIDANCE, p.guidance, p.cost_guidance, b - 1)):
                    if act == GUIDANCE and b <= 0:
                        continue
                    val = -w_cost * cost + sum(
                        table[h][h2] * V(t + 1, h2, b2)
                        for h2 in range(3) if table[h][h2])
                    if best_val is None or val > best_val:
                        best_val, best_act = val, act
                policy[key] = best_act
                total += prob * best_val
        memo[key] = total
        return total

    value = sum(p.start[h] * V(0, h, budget) for h in range(3))
    return value, policy


def evaluate_policy(p: Params, policy_fn, budget: int = 1,
                    signal_table=None):
    """Exact evaluation of a policy.

    policy_fn(t, obs, b, n_intercepts, streak) -> TAKEOVER/GUIDANCE, where
    obs is the true health if signal_table is None, else a signal drawn
    from signal_table[health] (expectation taken over the signal).
    Returns dict with accuracy, mean strong-token cost, guidance uses,
    route points, and guidance rate by true health at route points.
    """
    memo = {}

    def E(t, h, b, nint, streak):
        # returns (acc, cost, guidance, route_points, g_by_health tuple,
        #          rp_by_health tuple)
        if t >= p.T:
            return (p.correct[h], 0.0, 0.0, 0.0, (0.0,) * 3, (0.0,) * 3)
        key = (t, h, b, nint, streak)
        if key in memo:
            return memo[key]
        acc = cost = guid = rps = 0.0
        g_h = [0.0] * 3
        rp_h = [0.0] * 3
        q = p.intercept[h]
        # accepted without intervention
        if q < 1.0:
            for h2 in range(3):
                pr = (1.0 - q) * p.silent[h][h2]
                if not pr:
                    continue
                sub = E(t + 1, h2, b, nint, 0)
                acc += pr * sub[0]; cost += pr * sub[1]
                guid += pr * sub[2]; rps += pr * sub[3]
                for i in range(3):
                    g_h[i] += pr * sub[4][i]; rp_h[i] += pr * sub[5][i]
        # route point
        if q > 0.0:
            if signal_table is None:
                actions = [(1.0, policy_fn(t, h, b, nint, streak))]
            else:
                actions = [(signal_table[h][s],
                            policy_fn(t, s, b, nint, streak))
                           for s in range(3) if signal_table[h][s] > 0]
            for ps, act in actions:
                if act == GUIDANCE and b <= 0:
                    act = TAKEOVER
                table = p.guidance if act == GUIDANCE else p.takeover
                c = p.cost_guidance if act == GUIDANCE else p.cost_takeover
                b2 = b - 1 if act == GUIDANCE else b
                for h2 in range(3):
                    pr = q * ps * table[h][h2]
                    if not pr:
                        continue
                    sub = E(t + 1, h2, b2, nint + 1, streak + 1)
                    acc += pr * sub[0]
                    cost += pr * (c + sub[1])
                    guid += pr * ((1.0 if act == GUIDANCE else 0.0) + sub[2])
                    rps += pr * (1.0 + sub[3])
                    for i in range(3):
                        g_h[i] += pr * sub[4][i]; rp_h[i] += pr * sub[5][i]
                    rp_h[h] += pr
                    if act == GUIDANCE:
                        g_h[h] += pr
        out = (acc, cost, guid, rps, tuple(g_h), tuple(rp_h))
        memo[key] = out
        return out

    tot = [0.0] * 4
    g_h = [0.0] * 3
    rp_h = [0.0] * 3
    for h in range(3):
        sub = E(0, h, budget, 0, 0)
        for i in range(4):
            tot[i] += p.start[h] * sub[i]
        for i in range(3):
            g_h[i] += p.start[h] * sub[4][i]
            rp_h[i] += p.start[h] * sub[5][i]
    return {
        "accuracy": tot[0], "cost": tot[1], "guidance": tot[2],
        "route_points": tot[3],
        "guidance_rate_by_health": tuple(
            g_h[i] / rp_h[i] if rp_h[i] > 0 else 0.0 for i in range(3)),
        "route_points_by_health": tuple(rp_h),
    }


_EU_CACHE = {}


def expected_utility_from(p: Params, t: int, h: int, budget: int,
                          cost_so_far: float, policy_fn, scale: float = 1.0,
                          signal_table=None):
    """Exact E[U] of continuing from (t, h) under policy_fn, where the
    realised utility uses total cost including cost_so_far (Eq. 10)."""
    # cache across calls for the common Always-Takeover continuation
    cacheable = policy_fn is ALWAYS_TAKEOVER and signal_table is None
    memo = _EU_CACHE.setdefault((p, scale), {}) if cacheable else {}

    def E(t, h, b, cost):
        if t >= p.T:
            return (p.correct[h] * utility(1, cost, scale)
                    + (1 - p.correct[h]) * utility(0, cost, scale))
        key = (t, h, b, round(cost, 6))
        if key in memo:
            return memo[key]
        q = p.intercept[h]
        total = 0.0
        if q < 1.0:
            for h2 in range(3):
                pr = (1 - q) * p.silent[h][h2]
                if pr:
                    total += pr * E(t + 1, h2, b, cost)
        if q > 0.0:
            if signal_table is None:
                actions = [(1.0, policy_fn(t, h, b, 0, 0))]
            else:
                actions = [(signal_table[h][s], policy_fn(t, s, b, 0, 0))
                           for s in range(3) if signal_table[h][s] > 0]
            for ps, act in actions:
                if act == GUIDANCE and b <= 0:
                    act = TAKEOVER
                table = p.guidance if act == GUIDANCE else p.takeover
                c = p.cost_guidance if act == GUIDANCE else p.cost_takeover
                b2 = b - 1 if act == GUIDANCE else b
                for h2 in range(3):
                    pr = q * ps * table[h][h2]
                    if pr:
                        total += pr * E(t + 1, h2, b2, cost + c)
        memo[key] = total
        return total

    return E(t, h, budget, cost_so_far)


def guidance_value_curve(p: Params, budget: int = 1, w_cost: float = 0.0):
    """Exact value of Guidance minus Takeover at a route point, by
    (step, health), under optimal continuation (linear objective)."""
    _, policy = optimal_policy(p, budget, w_cost)
    memo = {}

    def V(t, h, b):
        if t >= p.T:
            return p.correct[h]
        key = (t, h, b)
        if key in memo:
            return memo[key]
        q = p.intercept[h]
        total = (1 - q) * sum(p.silent[h][h2] * V(t + 1, h2, b)
                              for h2 in range(3) if p.silent[h][h2])
        act = policy.get(key, TAKEOVER)
        if act == GUIDANCE and b <= 0:
            act = TAKEOVER
        table = p.guidance if act == GUIDANCE else p.takeover
        c = p.cost_guidance if act == GUIDANCE else p.cost_takeover
        b2 = b - 1 if act == GUIDANCE else b
        total += q * (-w_cost * c + sum(
            table[h][h2] * V(t + 1, h2, b2)
            for h2 in range(3) if table[h][h2]))
        memo[key] = total
        return total

    curve = {}
    for t in range(p.T):
        for h in range(3):
            def q_val(act):
                table = p.guidance if act == GUIDANCE else p.takeover
                c = p.cost_guidance if act == GUIDANCE else p.cost_takeover
                b2 = budget - 1 if act == GUIDANCE else budget
                return -w_cost * c + sum(
                    table[h][h2] * V(t + 1, h2, b2)
                    for h2 in range(3) if table[h][h2])
            curve[(t, h)] = q_val(GUIDANCE) - q_val(TAKEOVER)
    return curve


# --------------------------------------------------------------------------
# Trajectory simulation with common random numbers (paired counterfactuals)
# --------------------------------------------------------------------------

def _draw(dist, u):
    acc = 0.0
    for i, pr in enumerate(dist):
        acc += pr
        if u < acc:
            return i
    return len(dist) - 1


@dataclass
class Trajectory:
    correct: int
    cost: float
    route_points: list = field(default_factory=list)  # dicts, in order
    final_health: int = CLEAN


def simulate(p: Params, rng: random.Random, policy_fn, budget: int = 1,
             uniforms=None, signal_table=None, start_health=None,
             start_t: int = 0, cost_so_far: float = 0.0,
             force_first_action=None):
    """Simulate one trajectory.

    policy_fn(t, obs, b, n_intercepts, streak) -> action at route points
    (obs = true health, or signal if signal_table given).
    `uniforms` optionally supplies pre-drawn randomness per step so that
    counterfactual forks share downstream randomness (paired design).
    Returns (Trajectory, uniforms_used).
    """
    if uniforms is None:
        uniforms = {
            "start": rng.random(),
            "intercept": [rng.random() for _ in range(p.T)],
            "transition": [rng.random() for _ in range(p.T)],
            "signal": [rng.random() for _ in range(p.T)],
            "score": [rng.random() for _ in range(p.T)],
            "final": rng.random(),
        }
    h = start_health if start_health is not None else _draw(
        p.start, uniforms["start"])
    b = budget
    cost = cost_so_far
    nint = 0
    streak = 0
    route_points = []
    first = True
    for t in range(start_t, p.T):
        forced = first and force_first_action is not None
        if forced or uniforms["intercept"][t] < p.intercept[h]:
            if signal_table is None:
                obs = h
                sig = h
            else:
                sig = _draw(signal_table[h], uniforms["signal"][t])
                obs = sig
            if first and force_first_action is not None:
                act = force_first_action
            else:
                act = policy_fn(t, obs, b, nint, streak)
            if act == GUIDANCE and b <= 0:
                act = TAKEOVER
            # verifier score feature: lower = worse; centred by signal
            mu = (0.62, 0.45, 0.28)[sig]
            score = min(0.99, max(0.01, mu + (uniforms["score"][t] - 0.5) * 0.3))
            route_points.append({
                "t": t, "health": h, "signal": sig, "score": score,
                "n_intercepts": nint, "streak": streak, "action": act,
                "cost_before": cost, "budget_before": b,
            })
            table = p.guidance if act == GUIDANCE else p.takeover
            cost += p.cost_guidance if act == GUIDANCE else p.cost_takeover
            if act == GUIDANCE:
                b -= 1
            h = _draw(table[h], uniforms["transition"][t])
            nint += 1
            streak += 1
        else:
            h = _draw(p.silent[h], uniforms["transition"][t])
            streak = 0
        first = False
    correct = 1 if uniforms["final"] < p.correct[h] else 0
    return Trajectory(correct, cost, route_points, h), uniforms


ALWAYS_TAKEOVER = lambda t, obs, b, n, s: TAKEOVER
ALWAYS_GUIDANCE = lambda t, obs, b, n, s: GUIDANCE


# --------------------------------------------------------------------------
# Counterfactual supervision exactly as in the paper (Sec. 3.3-3.4)
# --------------------------------------------------------------------------

def features_of(rp: dict, p: Params, kind: str = "all"):
    """Route-point features: signal one-hot + structured trajectory feats."""
    sig = [1.0 if rp["signal"] == s else 0.0 for s in range(3)]
    structured = [rp["t"] / max(1, p.T - 1), rp["n_intercepts"] / 5.0,
                  rp["streak"] / 3.0, rp["score"]]
    if kind == "signal":
        return sig
    if kind == "structured":
        return structured
    if kind == "none":
        return [1.0]
    return sig + structured


def counterfactual_dataset(p: Params, n_problems: int, seed: int = 0,
                           repeats: int = 1, paired: bool = True,
                           scale: float = 1.0, signal_table=None):
    """Build paper-style supervision.

    For each problem: one Always-Takeover trajectory Y^T (utility U^T);
    for each route point i, `repeats` one-Guidance forks Y_i^G (Guidance
    at i, Takeover afterwards), averaged.  With paired=True forks share
    the base trajectory's downstream uniforms (common random numbers);
    otherwise each fork redraws them.  Note the base trajectory's own
    realised utility is a single sample even when repeats > 1, matching
    the paper (and one of the noise sources measured in the lab).

    Each record: features, t, health, signal, U_T, U_G (mean over repeats),
    naive label (Guidance iff U_G > U_T), backward label (Eq. 11-12:
    Guidance iff U_G beats every future option and never spending).
    """
    if signal_table is None:
        signal_table = p.signal
    rng = random.Random(seed)
    records = []
    for _ in range(n_problems):
        base, uniforms = simulate(p, rng, ALWAYS_TAKEOVER, budget=1,
                                  signal_table=signal_table)
        u_t = utility(base.correct, base.cost, scale)
        rps = base.route_points
        u_g_list = []
        for rp in rps:
            vals = []
            for r in range(repeats):
                if paired:
                    fork, _ = simulate(
                        p, rng, ALWAYS_TAKEOVER, budget=1,
                        uniforms=uniforms, signal_table=signal_table,
                        start_health=rp["health"], start_t=rp["t"],
                        cost_so_far=rp["cost_before"],
                        force_first_action=GUIDANCE)
                else:
                    fork, _ = simulate(
                        p, rng, ALWAYS_TAKEOVER, budget=1,
                        signal_table=signal_table,
                        start_health=rp["health"], start_t=rp["t"],
                        cost_so_far=rp["cost_before"],
                        force_first_action=GUIDANCE)
                vals.append(utility(fork.correct, fork.cost, scale))
            u_g_list.append(sum(vals) / len(vals))
        # backward recurrence, Eq. (11)-(12)
        labels_backward = [TAKEOVER] * len(rps)
        c_next = u_t
        for i in range(len(rps) - 1, -1, -1):
            if u_g_list[i] > c_next:
                labels_backward[i] = GUIDANCE
            c_next = max(u_g_list[i], c_next)
        for i, rp in enumerate(rps):
            records.append({
                "features": features_of(rp, p),
                "t": rp["t"], "health": rp["health"], "signal": rp["signal"],
                "score": rp["score"], "n_intercepts": rp["n_intercepts"],
                "streak": rp["streak"],
                "u_t": u_t, "u_g": u_g_list[i],
                "naive": GUIDANCE if u_g_list[i] > u_t else TAKEOVER,
                "backward": labels_backward[i],
                "index_in_traj": i, "k_route_points": len(rps),
                "cost_before": rp["cost_before"],
            })
    return records


def expected_fork_utility(p: Params, t: int, h: int, action: str,
                          cost_before: float, scale: float = 1.0):
    """Exact E[U] given a route point at (t, h) handled with `action`,
    then Always-Takeover afterwards (the paper's one-Guidance fork,
    in expectation rather than one realised sample)."""
    table = p.guidance if action == GUIDANCE else p.takeover
    c = p.cost_guidance if action == GUIDANCE else p.cost_takeover
    return sum(table[h][h2] * expected_utility_from(
        p, t + 1, h2, 0, cost_before + c, ALWAYS_TAKEOVER, scale=scale)
        for h2 in range(3) if table[h][h2])


def expected_labels(p: Params, records, scale: float = 1.0):
    """Ground-truth (expected-utility) naive/backward labels for records
    grouped by trajectory order as produced above is not recoverable, so
    this works per record for the naive comparison and returns expected
    U_G and expected U_T-continuation from that route point."""
    out = []
    for r in records:
        eu_g = expected_fork_utility(p, r["t"], r["health"], GUIDANCE,
                                     r["cost_before"], scale)
        eu_t = expected_fork_utility(p, r["t"], r["health"], TAKEOVER,
                                     r["cost_before"], scale)
        out.append((eu_t, eu_g))
    return out


# --------------------------------------------------------------------------
# Logistic router (pure Python, standardised features, class weighting)
# --------------------------------------------------------------------------

class LogisticRouter:
    def __init__(self, feature_kind="all", lr=1.0, epochs=100, l2=1e-3,
                 class_weight=True):
        self.feature_kind = feature_kind
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.class_weight = class_weight
        self.w = None
        self.mu = None
        self.sd = None

    def _vec(self, record_or_rp, p):
        return features_of(record_or_rp, p, self.feature_kind)

    def fit(self, records, labels, p: Params):
        X = [self._vec(r, p) for r in records]
        y = [1.0 if lab == GUIDANCE else 0.0 for lab in labels]
        d = len(X[0])
        self.mu = [sum(x[j] for x in X) / len(X) for j in range(d)]
        self.sd = []
        for j in range(d):
            var = sum((x[j] - self.mu[j]) ** 2 for x in X) / len(X)
            self.sd.append(math.sqrt(var) or 1.0)
        Xs = [[(x[j] - self.mu[j]) / self.sd[j] for j in range(d)]
              for x in X]
        pos = sum(y)
        neg = len(y) - pos
        w_pos = (len(y) / (2 * pos)) if (self.class_weight and pos) else 1.0
        w_neg = (len(y) / (2 * neg)) if (self.class_weight and neg) else 1.0
        weights = [w_pos if yi else w_neg for yi in y]
        w = [0.0] * d
        bias = 0.0
        n = len(Xs)
        for _ in range(self.epochs):
            gw = [0.0] * d
            gb = 0.0
            for x, yi, wi in zip(Xs, y, weights):
                z = bias + sum(wj * xj for wj, xj in zip(w, x))
                pr = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                err = wi * (pr - yi)
                for j in range(d):
                    gw[j] += err * x[j]
                gb += err
            for j in range(d):
                w[j] -= self.lr * (gw[j] / n + self.l2 * w[j])
            bias -= self.lr * gb / n
        self.w, self.bias = w, bias
        return self

    def prob_guidance(self, rp, p: Params):
        x = self._vec(rp, p)
        z = self.bias + sum(
            self.w[j] * (x[j] - self.mu[j]) / self.sd[j]
            for j in range(len(x)))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def policy(self, p: Params, threshold: float = 0.5):
        """Deployment policy over signals (for evaluate_policy)."""
        def fn(t, signal, b, nint, streak):
            if b <= 0:
                return TAKEOVER
            mu = (0.62, 0.45, 0.28)[signal]
            rp = {"t": t, "signal": signal, "score": mu,
                  "n_intercepts": nint, "streak": streak}
            return GUIDANCE if self.prob_guidance(rp, p) >= threshold \
                else TAKEOVER
        return fn


def train_router(p: Params, n_problems: int = 2000, seed: int = 0,
                 label_kind: str = "backward", repeats: int = 1,
                 paired: bool = True, scale: float = 1.0,
                 feature_kind: str = "all", signal_table=None,
                 class_weight: bool = True):
    records = counterfactual_dataset(
        p, n_problems, seed=seed, repeats=repeats, paired=paired,
        scale=scale, signal_table=signal_table)
    labels = [r[label_kind] for r in records]
    router = LogisticRouter(feature_kind=feature_kind,
                            class_weight=class_weight)
    router.fit(records, labels, p)
    return router, records


def calibrate_threshold(p: Params, router: LogisticRouter, budget: int = 1,
                        signal_table=None, grid=None):
    """Pick threshold maximising exact accuracy - tiny cost tie-break."""
    if signal_table is None:
        signal_table = p.signal
    if grid is None:
        grid = [i / 20 for i in range(1, 20)]
    best = None
    for th in grid:
        ev = evaluate_policy(p, router.policy(p, th), budget=budget,
                             signal_table=signal_table)
        score = ev["accuracy"] - 1e-5 * ev["cost"]
        if best is None or score > best[0]:
            best = (score, th, ev)
    return best[1], best[2]
