"""Benchmarks for cobir-lab (15 tables).

Exact DP/policy evaluation wherever possible; Monte Carlo only for the
paper's own supervision pipeline (counterfactual forks -> labels ->
logistic router), averaged over seeds where stated.
Run: python3 benchmarks/bench_cobir.py
"""

import random
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cobir_lab.core import (  # noqa: E402
    ALWAYS_GUIDANCE, ALWAYS_TAKEOVER, CLEAN, DERAILED, GUIDANCE, MISC,
    TAKEOVER, LogisticRouter, Params, calibrate_threshold,
    counterfactual_dataset, evaluate_policy, expected_labels,
    guidance_value_curve, optimal_policy, simulate, train_router, utility,
)

P = Params()


def fmt(ev):
    return (f"acc {ev['accuracy']:.4f}  cost {ev['cost']:6.1f}  "
            f"guidance {ev['guidance']:.3f}  route_pts {ev['route_points']:.2f}")


def router_eval(p, seeds=(1, 2, 3), n=2000, **kw):
    accs, costs, guids = [], [], []
    for s in seeds:
        sig = kw.pop("signal_table", None) if s == seeds[0] else sig
        router, _ = train_router(p, n, seed=s, signal_table=sig, **kw)
        _, ev = calibrate_threshold(p, router, signal_table=sig,
                                    budget=kw.get("deploy_budget", 1))
        accs.append(ev["accuracy"]); costs.append(ev["cost"])
        guids.append(ev["guidance"])
    return statistics.mean(accs), statistics.mean(costs), statistics.mean(guids)


def main():
    t0 = time.time()
    print("== 1. Main policies (exact evaluation; router = 3 seeds) ==")
    for name, fn, b in (("always-Takeover", ALWAYS_TAKEOVER, 1),
                        ("always-Guidance budget1", ALWAYS_GUIDANCE, 1),
                        ("always-Guidance unlimited", ALWAYS_GUIDANCE, 99)):
        print(f"  {name:28s} {fmt(evaluate_policy(P, fn, budget=b))}")
    v, pol = optimal_policy(P, budget=1)
    ev = evaluate_policy(P, lambda t, h, b, n, s: pol.get((t, h, b), TAKEOVER),
                         budget=1)
    print(f"  {'oracle DP (true state) b1':28s} {fmt(ev)}")
    for kind in ("backward", "naive"):
        a, c, g = router_eval(P, label_kind=kind)
        print(f"  router[{kind:8s}] labels      acc {a:.4f}  cost {c:6.1f}"
              f"  guidance {g:.3f}")

    print("\n== 2. Guidance budget sweep (oracle DP, exact) ==")
    for b in range(6):
        v, pol = optimal_policy(P, budget=b)
        ev = evaluate_policy(
            P, lambda t, h, bb, n, s, pol=pol: pol.get((t, h, bb), TAKEOVER),
            budget=b)
        print(f"  budget {b}: {fmt(ev)}")

    print("\n== 3. Cost weight Pareto (oracle DP budget 3) ==")
    for w in (0.0, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.003):
        _, pol = optimal_policy(P, budget=3, w_cost=w)
        ev = evaluate_policy(
            P, lambda t, h, b, n, s, pol=pol: pol.get((t, h, b), TAKEOVER),
            budget=3)
        print(f"  w={w:<8g} {fmt(ev)}")

    print("\n== 4. Guidance minus Takeover value by step/health (exact) ==")
    for budget in (1, 99):
        curve = guidance_value_curve(P, budget=budget)
        print(f"  budget {budget}:")
        for h, name in ((CLEAN, "clean"), (MISC, "misconception"),
                        (DERAILED, "derailed")):
            row = " ".join(f"{curve[(t, h)]:+.3f}" for t in range(P.T))
            print(f"    {name:14s} {row}")

    print("\n== 5. Label noise: what averaging can and cannot fix ==")
    # Paper estimator: one realised base utility U^T vs one fork U_i^G.
    # Averaging independent forks still compares against the single
    # realised base; averaging PAIRED differences (fresh common random
    # numbers per repeat, Guidance fork minus Takeover fork from the
    # same route point) estimates the expected difference directly.
    recs = counterfactual_dataset(P, 600, seed=11)
    exp = expected_labels(P, recs)
    exp_label = [eg > et for et, eg in exp]
    agree = sum((r["naive"] == GUIDANCE) == e
                for r, e in zip(recs, exp_label)) / len(recs)
    print(f"  paper single paired fork: agreement {agree:.3f}, "
          f"Guidance rate {sum(r['naive'] == GUIDANCE for r in recs) / len(recs):.3f}")
    for repeats in (2, 4, 8, 32):
        recs_r = counterfactual_dataset(P, 600, seed=11, repeats=repeats,
                                        paired=False)
        agree = sum((r["naive"] == GUIDANCE) == e
                    for r, e in zip(recs_r, exp_label)) / len(recs_r)
        print(f"  fork-averaged x{repeats} (base still single sample): "
              f"agreement {agree:.3f}")
    for repeats in (1, 2, 4, 8, 32):
        rng = random.Random(123)
        agree = 0
        for r, e in zip(recs, exp_label):
            diffs = []
            for _ in range(repeats):
                uniforms = {
                    "start": rng.random(),
                    "intercept": [rng.random() for _ in range(P.T)],
                    "transition": [rng.random() for _ in range(P.T)],
                    "signal": [rng.random() for _ in range(P.T)],
                    "score": [rng.random() for _ in range(P.T)],
                    "final": rng.random(),
                }
                fork_g, _ = simulate(P, rng, ALWAYS_TAKEOVER, budget=1,
                                     uniforms=uniforms,
                                     start_health=r["health"],
                                     start_t=r["t"],
                                     cost_so_far=r["cost_before"],
                                     force_first_action=GUIDANCE)
                fork_t, _ = simulate(P, rng, ALWAYS_TAKEOVER, budget=1,
                                     uniforms=uniforms,
                                     start_health=r["health"],
                                     start_t=r["t"],
                                     cost_so_far=r["cost_before"],
                                     force_first_action=TAKEOVER)
                diffs.append(utility(fork_g.correct, fork_g.cost)
                             - utility(fork_t.correct, fork_t.cost))
            agree += (sum(diffs) / len(diffs) > 0) == e
        print(f"  paired-difference averaged x{repeats}: "
              f"agreement {agree / len(recs):.3f}")
    print(f"  expected-utility Guidance-better rate: "
          f"{sum(exp_label) / len(exp_label):.3f}")

    print("\n== 6. Backward vs naive vs expected-utility labels (router) ==")
    # expected-utility backward labels reconstructed per trajectory
    for kind in ("backward", "naive", "expected_backward", "expected_naive"):
        accs = []
        for s in (1, 2, 3):
            recs = counterfactual_dataset(P, 2000, seed=s)
            if kind.startswith("expected"):
                exp = expected_labels(P, recs)
                eu_g = [eg for _, eg in exp]
                labels = [TAKEOVER] * len(recs)
                # group by trajectory
                groups, group = [], []
                for i, r in enumerate(recs):
                    if r["index_in_traj"] == 0 and group:
                        groups.append(group); group = []
                    group.append(i)
                if group:
                    groups.append(group)
                for g in groups:
                    if kind == "expected_naive":
                        for i in g:
                            labels[i] = GUIDANCE if eu_g[i] > exp[i][0] \
                                else TAKEOVER
                    else:
                        # expected base utility from first route point is
                        # not U^T; use max future expected fork vs expected
                        # takeover continuation at each point
                        c_next = None
                        for i in reversed(g):
                            threshold = exp[i][0] if c_next is None \
                                else max(exp[i][0], c_next)
                            labels[i] = GUIDANCE if eu_g[i] > threshold \
                                else TAKEOVER
                            c_next = eu_g[i] if c_next is None \
                                else max(eu_g[i], c_next)
            else:
                labels = [r[kind] for r in recs]
            router = LogisticRouter().fit(recs, labels, P)
            _, ev = calibrate_threshold(P, router)
            accs.append(ev["accuracy"])
        print(f"  {kind:18s} router acc {statistics.mean(accs):.4f}")

    print("\n== 7. Feature ablation / signal quality (router, 3 seeds) ==")
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for name, kw, p2 in (
            ("all features", {}, P),
            ("signal only", {"feature_kind": "signal"}, P),
            ("structured only", {"feature_kind": "structured"}, P),
            ("no features", {"feature_kind": "none"}, P),
            ("self-assessment signal",
             {"signal_table": P.self_signal}, P),
            ("perfect signal", {"signal_table": identity},
             replace(P, signal=identity))):
        a, c, g = router_eval(p2, **kw)
        print(f"  {name:24s} acc {a:.4f}  cost {c:6.1f}  guidance {g:.3f}")

    print("\n== 8. Training-set size (router backward labels, 3 seeds) ==")
    for n in (200, 500, 2000, 8000):
        a, c, g = router_eval(P, n=n)
        print(f"  {n:5d} problems: acc {a:.4f}  cost {c:6.1f}  "
              f"guidance {g:.3f}")

    print("\n== 9. Utility cost scale (Eq. 10 saturation) ==")
    print(f"  utility gap 741 vs 1047 tokens: raw "
          f"{utility(1, 741.0) - utility(1, 1047.0):.5f}, thousands "
          f"{utility(1, 741.0, 1000.0) - utility(1, 1047.0, 1000.0):.4f}")
    base_recs = counterfactual_dataset(P, 1000, seed=4, scale=1.0)
    for scale in (10.0, 100.0, 1000.0):
        recs = counterfactual_dataset(P, 1000, seed=4, scale=scale)
        flips = sum(a["backward"] != b["backward"]
                    for a, b in zip(base_recs, recs)) / len(recs)
        print(f"  scale {scale:g}: backward labels flipped vs raw-token "
              f"scale: {flips:.3f}")

    print("\n== 10. Regime sweep: when does always-Guidance lose? (exact) ==")
    print("  guidance misconception-fix prob:")
    for fix in (0.45, 0.55, 0.65, 0.75, 0.85):
        g = list(P.guidance); g[MISC] = (fix, 0.95 - fix, 0.05)
        p2 = replace(P, guidance=tuple(g))
        ev_t = evaluate_policy(p2, ALWAYS_TAKEOVER, budget=1)
        ev_g = evaluate_policy(p2, ALWAYS_GUIDANCE, budget=99)
        v, _ = optimal_policy(p2, budget=1)
        print(f"    fix {fix:.2f}: alwaysT {ev_t['accuracy']:.4f}  "
              f"alwaysG {ev_g['accuracy']:.4f} (cost {ev_g['cost']:.0f})  "
              f"oracle b1 {v:.4f}")
    print("  takeover misconception-fix prob (context shift):")
    for fix in (0.10, 0.20, 0.35, 0.50, 0.65):
        tk = list(P.takeover); tk[MISC] = (fix, 0.90 - fix, 0.10)
        p2 = replace(P, takeover=tuple(tk))
        ev_t = evaluate_policy(p2, ALWAYS_TAKEOVER, budget=1)
        ev_g = evaluate_policy(p2, ALWAYS_GUIDANCE, budget=99)
        v, _ = optimal_policy(p2, budget=1)
        print(f"    fix {fix:.2f}: alwaysT {ev_t['accuracy']:.4f}  "
              f"alwaysG {ev_g['accuracy']:.4f}  oracle b1 {v:.4f}")
    print("  start derailed share:")
    for der in (0.05, 0.10, 0.25, 0.40):
        p2 = replace(P, start=(0.65 - der, 0.35, der))
        ev_t = evaluate_policy(p2, ALWAYS_TAKEOVER, budget=1)
        ev_g = evaluate_policy(p2, ALWAYS_GUIDANCE, budget=99)
        v, _ = optimal_policy(p2, budget=1)
        print(f"    derailed {der:.2f}: alwaysT {ev_t['accuracy']:.4f}  "
              f"alwaysG {ev_g['accuracy']:.4f}  oracle b1 {v:.4f}")

    print("\n== 11. Guidance token cost (oracle w=0.0002, budget 3) ==")
    for cg in (80.0, 120.0, 180.0, 260.0, 400.0):
        p2 = replace(P, cost_guidance=cg)
        _, pol = optimal_policy(p2, budget=3, w_cost=0.0002)
        ev = evaluate_policy(
            p2, lambda t, h, b, n, s, pol=pol: pol.get((t, h, b), TAKEOVER),
            budget=3)
        print(f"  cost_guidance {cg:5.0f}: {fmt(ev)}")

    print("\n== 12. Distribution shift: stale router vs retrained ==")
    router, _ = train_router(P, 2000, seed=1)
    th, _ = calibrate_threshold(P, router)
    shifts = {
        "guidance fix 0.75->0.50": replace(
            P, guidance=(P.guidance[0], (0.50, 0.45, 0.05), P.guidance[2])),
        "intercept x1.5": replace(
            P, intercept=tuple(min(0.95, 1.5 * q) for q in P.intercept)),
        "start derailed 0.30": replace(P, start=(0.35, 0.35, 0.30)),
        "signal noisier": replace(
            P, signal=((0.6, 0.3, 0.1), (0.35, 0.45, 0.2),
                       (0.15, 0.35, 0.5))),
    }
    for name, p2 in shifts.items():
        sig = p2.signal
        stale = evaluate_policy(p2, router.policy(p2, th), budget=1,
                                signal_table=sig)
        th2, recal = calibrate_threshold(p2, router, signal_table=sig)
        r2, _ = train_router(p2, 2000, seed=1, signal_table=sig)
        _, fresh = calibrate_threshold(p2, r2, signal_table=sig)
        base = evaluate_policy(p2, ALWAYS_TAKEOVER, budget=1)
        v, _ = optimal_policy(p2, budget=1)
        print(f"  {name:24s} alwaysT {base['accuracy']:.4f}  stale "
              f"{stale['accuracy']:.4f}  recal-th {recal['accuracy']:.4f}  "
              f"retrained {fresh['accuracy']:.4f}  oracle {v:.4f}")

    print("\n== 13. Budget-2 deployment of one-Guidance-trained router ==")
    a1, c1, g1 = router_eval(P)
    # deploy same training with budget 2 (threshold calibrated at b=2)
    accs = []
    for s in (1, 2, 3):
        router, _ = train_router(P, 2000, seed=s)
        _, ev = calibrate_threshold(P, router, budget=2)
        accs.append((ev["accuracy"], ev["guidance"]))
    v2, _ = optimal_policy(P, budget=2)
    print(f"  router budget1 acc {a1:.4f} guidance {g1:.3f}")
    print(f"  router budget2 acc {statistics.mean(a for a, _ in accs):.4f} "
          f"guidance {statistics.mean(g for _, g in accs):.3f}  "
          f"(oracle budget2 {v2:.4f})")

    print("\n== 14. Where guidance gets spent (Monte Carlo 20000) ==")
    router, _ = train_router(P, 2000, seed=1)
    th, _ = calibrate_threshold(P, router)
    rng = random.Random(9)
    spend_t = [0] * P.T
    spend_h = [0] * 3
    total_g = 0
    for _ in range(20000):
        traj, _ = simulate(P, rng, router.policy(P, th), budget=1,
                           signal_table=P.signal)
        for rp in traj.route_points:
            if rp["action"] == GUIDANCE:
                spend_t[rp["t"]] += 1
                spend_h[rp["health"]] += 1
                total_g += 1
    print("  router guidance by step:",
          " ".join(f"{x / max(1, total_g):.2f}" for x in spend_t))
    print("  router guidance by true health (clean/misc/derailed):",
          [round(x / max(1, total_g), 3) for x in spend_h],
          f" spend rate {total_g / 20000:.3f}/trajectory")
    recs = counterfactual_dataset(P, 2000, seed=6)
    for kind in ("backward", "naive"):
        ts = [r["t"] for r in recs if r[kind] == GUIDANCE]
        print(f"  {kind} Guidance labels: {len(ts)} "
              f"({len(ts) / len(recs):.3f} of route points), "
              f"mean step {statistics.mean(ts):.2f}")
    # multi-Guidance backward labels per trajectory
    groups, group = [], []
    for r in recs:
        if r["index_in_traj"] == 0 and group:
            groups.append(group); group = []
        group.append(r)
    if group:
        groups.append(group)
    multi = sum(sum(r["backward"] == GUIDANCE for r in g) > 1
                for g in groups)
    print(f"  trajectories with >1 backward Guidance label: "
          f"{multi}/{len(groups)}")

    print("\n== 15. Verifier intercept-rate scale (exact oracle) ==")
    for scale in (0.5, 0.75, 1.0, 1.25, 1.5):
        p2 = replace(P, intercept=tuple(min(0.95, scale * q)
                                         for q in P.intercept))
        ev_t = evaluate_policy(p2, ALWAYS_TAKEOVER, budget=1)
        v, _ = optimal_policy(p2, budget=1)
        print(f"  q x{scale}: route_pts {ev_t['route_points']:.2f}  "
              f"alwaysT {ev_t['accuracy']:.4f}  oracle b1 {v:.4f}  "
              f"gain {v - ev_t['accuracy']:+.4f}")

    print(f"\n(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
