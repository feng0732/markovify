import math
import unittest

from markovify.chain import Chain, BEGIN, END


class ExpectationStatisticsTest(unittest.TestCase):
    def test_deterministic_chain(self):
        chain = Chain([["a", "b"]], 1)
        stats = chain.expected_statistics()
        self.assertEqual(stats["termination_probability"], 1.0)
        self.assertEqual(stats["expected_length"], 2.0)
        self.assertEqual(stats["expected_word_counts"], {"a": 1.0, "b": 1.0})
        self.assertEqual(stats["expected_state_visits"][(BEGIN,)], 1.0)

    def test_geometric_chain_accurate(self):
        # From (a,): 1/2 -> a, 1/2 -> b. From (b,): -> END.
        chain = Chain([["a", "b"], ["a", "a", "b"], ["a", "a", "a", "b"]], 1)
        stats = chain.expected_statistics()
        # E[visits to (a,)] = 1 (from BEGIN) + 1/2 * itself = 2
        self.assertAlmostEqual(stats["expected_state_visits"][("a",)], 2.0, places=12)
        self.assertAlmostEqual(stats["expected_state_visits"][("b",)], 1.0, places=12)
        self.assertAlmostEqual(stats["expected_word_counts"]["a"], 2.0, places=12)
        self.assertAlmostEqual(stats["expected_word_counts"]["b"], 1.0, places=12)
        self.assertAlmostEqual(stats["expected_length"], 3.0, places=12)
        self.assertEqual(stats["termination_probability"], 1.0)

    def test_small_chain_error_below_one_ppb(self):
        # A chain whose exact expectations are non-trivial rationals.
        # (s,): 1/2 -> s, 1/4 -> t, 1/4 -> END; (t,): -> END.
        model = {
            (BEGIN,): {"s": 4},
            ("s",): {"s": 2, "t": 1, END: 1},
            ("t",): {END: 3},
        }
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics()
        # E[visits to (s,)] = 1 / (1 - 1/2) = 2; E[visits to (t,)] = 2 * 1/4 = 0.5
        self.assertLess(abs(stats["expected_state_visits"][("s",)] - 2.0), 1e-9)
        self.assertLess(abs(stats["expected_state_visits"][("t",)] - 0.5), 1e-9)
        # "s" is emitted once from BEGIN and with prob 1/2 per visit to (s,).
        self.assertLess(abs(stats["expected_word_counts"]["s"] - 2.0), 1e-9)
        self.assertLess(abs(stats["expected_word_counts"]["t"] - 0.5), 1e-9)
        self.assertLess(abs(stats["expected_length"] - 2.5), 1e-9)
        self.assertLess(abs(stats["termination_probability"] - 1.0), 1e-9)

    def test_non_terminating_branch(self):
        model = {
            (BEGIN,): {"a": 1},
            ("a",): {"b": 1, "c": 1},
            ("b",): {END: 1},
            ("c",): {"c": 1},  # loops forever
        }
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics()
        self.assertAlmostEqual(stats["termination_probability"], 0.5, places=12)
        self.assertEqual(stats["expected_length"], math.inf)
        self.assertEqual(stats["expected_state_visits"][("c",)], math.inf)
        self.assertEqual(stats["expected_word_counts"]["c"], math.inf)
        # Terminable parts stay finite and exact.
        self.assertAlmostEqual(stats["expected_state_visits"][("a",)], 1.0, places=12)
        self.assertAlmostEqual(stats["expected_state_visits"][("b",)], 0.5, places=12)
        self.assertAlmostEqual(stats["expected_word_counts"]["a"], 1.0, places=12)
        self.assertAlmostEqual(stats["expected_word_counts"]["b"], 0.5, places=12)
        self.assertEqual(stats["state_termination_probabilities"][("c",)], 0.0)
        self.assertEqual(stats["state_termination_probabilities"][("b",)], 1.0)

    def test_certain_non_termination(self):
        model = {
            (BEGIN,): {"a": 1},
            ("a",): {"a": 1},
        }
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics()
        self.assertEqual(stats["termination_probability"], 0.0)
        self.assertEqual(stats["expected_length"], math.inf)
        self.assertEqual(stats["expected_word_counts"]["a"], math.inf)

    def test_mixed_finite_and_infinite_word_counts(self):
        model = {
            (BEGIN,): {"a": 1},
            ("a",): {"b": 1, "c": 1, END: 2},
            ("b",): {"b": 1},  # non-terminating, emits b forever
            ("c",): {END: 1},
        }
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics()
        counts = stats["expected_word_counts"]
        self.assertEqual(counts["b"], math.inf)
        self.assertAlmostEqual(counts["a"], 1.0, places=12)
        self.assertAlmostEqual(counts["c"], 0.25, places=12)
        self.assertEqual(stats["expected_length"], math.inf)
        self.assertAlmostEqual(stats["termination_probability"], 0.75, places=12)

    def test_compiled_matches_uncompiled(self):
        corpus = [
            ["a", "b", "c"],
            ["a", "b"],
            ["a", "c"],
            ["b", "a", "c"],
        ]
        chain = Chain(corpus, 2)
        compiled = chain.compile(inplace=False)
        before = chain.expected_statistics()
        after = compiled.expected_statistics()
        self.assertEqual(
            before["termination_probability"], after["termination_probability"]
        )
        self.assertEqual(before["expected_length"], after["expected_length"])
        self.assertEqual(before["expected_word_counts"], after["expected_word_counts"])
        self.assertEqual(
            before["expected_state_visits"], after["expected_state_visits"]
        )
        self.assertEqual(
            before["state_termination_probabilities"],
            after["state_termination_probabilities"],
        )

    def test_compiled_matches_uncompiled_with_loop(self):
        model = {
            (BEGIN,): {"a": 1},
            ("a",): {"b": 1, "c": 1},
            ("b",): {END: 1},
            ("c",): {"c": 1},
        }
        chain = Chain(None, 1, model=model)
        compiled = chain.compile(inplace=False)
        before = chain.expected_statistics()
        after = compiled.expected_statistics()
        self.assertEqual(before, after)

    def test_init_state(self):
        model = {
            (BEGIN,): {"a": 1},
            ("a",): {"b": 1, END: 1},
            ("b",): {END: 1},
        }
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics(init_state=("b",))
        self.assertEqual(stats["termination_probability"], 1.0)
        # From state ("b",) the chain ends immediately; "b" itself is emitted
        # by the transition *into* ("b",), which never happens from here.
        self.assertEqual(stats["expected_length"], 0.0)
        self.assertEqual(stats["expected_word_counts"], {"a": 0.0, "b": 0.0})
        self.assertEqual(stats["expected_state_visits"][("a",)], 0.0)

    def test_large_cyclic_component_iterative_solve(self):
        # A ring of 200 states (> _DENSE_SOLVE_MAX), each moving to the next
        # with probability 1/2 and ending with probability 1/2. This forces
        # the iterative solver path. E[visits to s_j] = 2**-j / (1 - 2**-200).
        n = 200
        model = {(BEGIN,): {"s0": 1}}
        for i in range(n):
            model[("s%d" % i,)] = {"s%d" % ((i + 1) % n): 1, END: 1}
        chain = Chain(None, 1, model=model)
        stats = chain.expected_statistics()
        self.assertEqual(stats["termination_probability"], 1.0)
        norm = 1.0 - 2.0**-n
        for j in (0, 1, 10, 100):
            expected = 2.0**-j / norm
            actual = stats["expected_state_visits"][("s%d" % j,)]
            self.assertLess(abs(actual - expected), 1e-9)
        self.assertLess(abs(stats["expected_length"] - 2.0), 1e-9)
        # Word counts must sum to the expected length.
        total = sum(stats["expected_word_counts"].values())
        self.assertLess(abs(total - stats["expected_length"]), 1e-9)

    def test_unknown_init_state_raises(self):
        chain = Chain([["a"]], 1)
        with self.assertRaises(KeyError):
            chain.expected_statistics(init_state=("nope",))


if __name__ == "__main__":
    unittest.main()
