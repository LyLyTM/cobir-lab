import random
import unittest
from dataclasses import replace

from cobir_lab.core import (
    ALWAYS_GUIDANCE, ALWAYS_TAKEOVER, CLEAN, DERAILED, GUIDANCE, MISC,
    TAKEOVER, LogisticRouter, Params, calibrate_threshold,
    counterfactual_dataset, evaluate_policy, expected_fork_utility,
    expected_labels, guidance_value_curve, optimal_policy, simulate,
    train_router, utility,
)


class TestUtility(unittest.TestCase):
    def test_paper_formula(self):
        self.assertAlmostEqual(utility(1, 741.0), 1 - 741 / 742)
        self.assertAlmostEqual(utility(0, 0.0), 0.0)

    def test_raw_token_cost_saturates(self):
        # 741 vs 1047 tokens (paper's oracle comparison) differ by ~4e-4
        # in utility at raw-token scale, ~0.085 at thousands scale.
        d_raw = utility(1, 741.0) - utility(1, 1047.0)
        d_k = utility(1, 741.0, 1000.0) - utility(1, 1047.0, 1000.0)
        self.assertLess(d_raw, 0.001)
        self.assertGreater(d_k, 0.05)

    def test_correctness_dominates_cost_at_raw_scale(self):
        self.assertGreater(utility(1, 100000.0), utility(0, 0.0))


class TestExactDP(unittest.TestCase):
    def setUp(self):
        self.p = Params()

    def test_budget_zero_is_always_takeover(self):
        v, _ = optimal_policy(self.p, budget=0)
        ev = evaluate_policy(self.p, ALWAYS_TAKEOVER, budget=0)
        self.assertAlmostEqual(v, ev["accuracy"], places=9)

    def test_optimal_beats_fixed_policies(self):
        v, pol = optimal_policy(self.p, budget=1)
        for fn, b in ((ALWAYS_TAKEOVER, 1), (ALWAYS_GUIDANCE, 1),
                      (ALWAYS_GUIDANCE, 99)):
            ev = evaluate_policy(self.p, fn, budget=b)
            if b == 1:
                self.assertGreaterEqual(v + 1e-9, ev["accuracy"])

    def test_budget_monotone_with_diminishing_returns(self):
        vals = [optimal_policy(self.p, budget=b)[0] for b in range(5)]
        gains = [vals[i + 1] - vals[i] for i in range(4)]
        self.assertTrue(all(g >= -1e-9 for g in gains))
        self.assertGreater(gains[0], gains[-1])

    def test_optimal_guidance_only_on_misconception(self):
        _, pol = optimal_policy(self.p, budget=1)
        for (t, h, b), act in pol.items():
            if act == GUIDANCE:
                self.assertEqual(h, MISC)

    def test_guidance_value_signs(self):
        curve = guidance_value_curve(self.p, budget=1)
        # guidance hurts on clean and derailed states at every step
        for t in range(self.p.T):
            self.assertLess(curve[(t, CLEAN)], 0)
            self.assertLess(curve[(t, DERAILED)], 0)
        # and helps on late misconception route points
        self.assertGreater(curve[(self.p.T - 2, MISC)], 0)

    def test_cost_weight_reduces_guidance(self):
        uses = []
        for w in (0.0, 0.0002, 0.001, 0.01):
            _, pol = optimal_policy(self.p, budget=3, w_cost=w)
            ev = evaluate_policy(
                self.p, lambda t, h, b, n, s, pol=pol: pol.get((t, h, b),
                                                               TAKEOVER),
                budget=3)
            uses.append(ev["guidance"])
        # guidance use is not strictly monotone in the cost weight
        # (timing shifts), but a large weight eliminates it
        self.assertEqual(uses[-1], 0.0)
        self.assertLess(uses[-1], uses[0])

    def test_policy_eval_matches_monte_carlo(self):
        ev = evaluate_policy(self.p, ALWAYS_TAKEOVER, budget=1)
        rng = random.Random(7)
        n = 20000
        acc = cost = 0.0
        for _ in range(n):
            traj, _ = simulate(self.p, rng, ALWAYS_TAKEOVER, budget=1)
            acc += traj.correct
            cost += traj.cost
        self.assertAlmostEqual(acc / n, ev["accuracy"], delta=0.01)
        self.assertAlmostEqual(cost / n, ev["cost"], delta=8.0)

    def test_expected_fork_utility_ordering(self):
        # guidance fork beats takeover fork in expectation on
        # misconception, loses on derailed (late step, no budget value)
        t = self.p.T - 2
        self.assertGreater(
            expected_fork_utility(self.p, t, MISC, GUIDANCE, 0.0),
            expected_fork_utility(self.p, t, MISC, TAKEOVER, 0.0))
        self.assertLess(
            expected_fork_utility(self.p, t, DERAILED, GUIDANCE, 0.0),
            expected_fork_utility(self.p, t, DERAILED, TAKEOVER, 0.0))


class TestCounterfactualLabels(unittest.TestCase):
    def setUp(self):
        self.p = Params()
        self.records = counterfactual_dataset(self.p, 400, seed=3)

    def test_backward_labels_are_suffix_record_highs(self):
        # Eq. (11)-(12) can label SEVERAL route points Guidance in one
        # trajectory: every suffix record high of U_i^G above U^T.  Only
        # the first is reachable under a one-Guidance budget at deploy
        # time; the rest are supervision for states the deployed router
        # (having spent) will never route on.
        group = []
        groups = []
        for r in self.records:
            if r["index_in_traj"] == 0 and group:
                groups.append(group)
                group = []
            group.append(r)
        if group:
            groups.append(group)
        multi = 0
        for g in groups:
            best_future = g[0]["u_t"]
            expected = [False] * len(g)
            for i in range(len(g) - 1, -1, -1):
                expected[i] = g[i]["u_g"] > best_future
                best_future = max(g[i]["u_g"], best_future)
            self.assertEqual(
                [r["backward"] == GUIDANCE for r in g], expected)
            if sum(expected) > 1:
                multi += 1
        self.assertGreater(multi, 0)  # multi-Guidance labels do occur

    def test_backward_subset_of_naive(self):
        # a backward Guidance label must also beat the base utility
        for r in self.records:
            if r["backward"] == GUIDANCE:
                self.assertEqual(r["naive"], GUIDANCE)

    def test_sampled_labels_are_rescue_events(self):
        # at raw-token scale a Guidance label requires the fork to be
        # correct while the base was wrong (or much cheaper): labels are
        # far rarer than the expected-utility advantage rate
        exp = expected_labels(self.p, self.records)
        frac_exp = sum(eg > et for et, eg in exp) / len(exp)
        frac_sampled = sum(r["naive"] == GUIDANCE
                           for r in self.records) / len(self.records)
        self.assertGreater(frac_exp, frac_sampled + 0.1)

    def test_paired_forks_share_randomness(self):
        # same seed -> identical dataset; deterministic
        again = counterfactual_dataset(self.p, 50, seed=3)
        first = counterfactual_dataset(self.p, 50, seed=3)
        self.assertEqual([r["u_g"] for r in again],
                         [r["u_g"] for r in first])

    def test_guidance_budget_respected_in_simulation(self):
        rng = random.Random(0)
        for _ in range(200):
            traj, _ = simulate(self.p, rng, ALWAYS_GUIDANCE, budget=1)
            g = sum(rp["action"] == GUIDANCE for rp in traj.route_points)
            self.assertLessEqual(g, 1)


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.p = Params()

    def test_router_beats_always_takeover(self):
        router, _ = train_router(self.p, 2000, seed=1)
        _, ev = calibrate_threshold(self.p, router)
        base = evaluate_policy(self.p, ALWAYS_TAKEOVER, budget=1)
        self.assertGreater(ev["accuracy"], base["accuracy"] + 0.005)

    def test_router_spends_mostly_on_misconception(self):
        router, _ = train_router(self.p, 2000, seed=1)
        _, ev = calibrate_threshold(self.p, router)
        rates = ev["guidance_rate_by_health"]
        self.assertGreater(rates[MISC], rates[CLEAN])
        self.assertGreater(rates[MISC], rates[DERAILED])

    def test_perfect_signal_router_beats_noisy(self):
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        p_perf = replace(self.p, signal=identity)
        r_perf, _ = train_router(p_perf, 2000, seed=1,
                                 signal_table=identity)
        _, ev_perf = calibrate_threshold(p_perf, r_perf,
                                         signal_table=identity)
        r_noisy, _ = train_router(self.p, 2000, seed=1)
        _, ev_noisy = calibrate_threshold(self.p, r_noisy)
        self.assertGreater(ev_perf["accuracy"], ev_noisy["accuracy"])

    def test_logistic_learns_separable_labels(self):
        records = counterfactual_dataset(self.p, 300, seed=5)
        labels = [GUIDANCE if r["signal"] == MISC else TAKEOVER
                  for r in records]
        router = LogisticRouter().fit(records, labels, self.p)
        rp_misc = {"t": 6, "signal": MISC, "score": 0.45,
                   "n_intercepts": 1, "streak": 1}
        rp_clean = dict(rp_misc, signal=CLEAN, score=0.62)
        self.assertGreater(router.prob_guidance(rp_misc, self.p),
                           router.prob_guidance(rp_clean, self.p) + 0.3)


if __name__ == "__main__":
    unittest.main()
