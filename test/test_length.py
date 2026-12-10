import os
import random
import unittest
from collections import Counter

import markovify
from markovify.chain import BEGIN, END, UnreachableLengthError

# A state_size=1 chain with branches, a self-loop and several terminal
# states. Hand-built so the exact length-conditioned distribution can be
# enumerated independently of the implementation under test.
FIXTURE_MODEL = {
    (BEGIN,): {"a": 4, "b": 2, END: 3},
    ("a",): {"b": 4, "c": 3, END: 2},
    ("b",): {"d": 2, "e": 1, "b": 1},
    ("c",): {END: 3},
    ("d",): {END: 3},
    ("e",): {END: 1},
}

# Only even-length runs are possible here (2-cycle before END), so odd
# lengths and length zero are provably unreachable.
PARITY_MODEL = {
    (BEGIN,): {"x": 1},
    ("x",): {"y": 1},
    ("y",): {"x": 1, END: 1},
}

# The length-2 run exists only through a single weight-1 edge, against
# 999 weight on the competing length-1 branch.
RARE_MODEL = {
    (BEGIN,): {"common": 999, "rare": 1},
    ("common",): {END: 1},
    ("rare",): {"deep": 1},
    ("deep",): {END: 1},
}

# A state_size=2 model. Length 1 is unreachable (no state directly after
# the first token can terminate); length 2 has three enumerable paths:
# (a,c) = 5*2*1, (a,d) = 5*1*1, (b,c) = 3*1*2.
FIXTURE_MODEL_SS2 = {
    (BEGIN, BEGIN): {"a": 5, "b": 3},
    (BEGIN, "a"): {"c": 2, "d": 1},
    (BEGIN, "b"): {"c": 1},
    ("a", "c"): {END: 1},
    ("a", "d"): {END: 1},
    ("b", "c"): {END: 2},
}

# A purely acyclic chain whose longest run has exactly three items; every
# length past three must be reported unreachable without looping or error.
DAG_MODEL = {
    (BEGIN,): {"a": 1},
    ("a",): {"b": 1},
    ("b",): {"c": 1},
    ("c",): {END: 1},
}


def exact_conditional_paths(model, state, remaining):
    """
    Enumerate every terminating path of exactly `remaining` items from
    `state` in an uncompiled model dict, returning a
    {path_tuple: conditional_probability} mapping.
    """
    paths = []

    def walk(current, left, prefix, weight):
        transitions = model.get(current, {})
        if left == 0:
            end_weight = transitions.get(END, 0)
            if end_weight:
                paths.append((tuple(prefix), weight * end_weight))
            return
        for next_item, edge_weight in transitions.items():
            if next_item == END:
                continue
            next_state = tuple(current[1:]) + (next_item,)
            walk(next_state, left - 1, prefix + [next_item], weight * edge_weight)

    walk(state, remaining, [], 1)
    total = sum(weight for _, weight in paths)
    return {path: weight / total for path, weight in paths}, total


class LengthSamplingChainTest(unittest.TestCase):
    def setUp(self):
        self.chain = markovify.Chain(None, 1, FIXTURE_MODEL)
        self.compiled = self.chain.compile()

    def _assert_matches_exact_distribution(self, chain_obj, length, samples=25000):
        exact, total_mass = exact_conditional_paths(FIXTURE_MODEL, (BEGIN,), length)
        self.assertGreater(total_mass, 0)
        random.seed(2024 + length)
        observed = Counter(
            tuple(chain_obj.walk_with_length(length)) for _ in range(samples)
        )
        # Every sampled run must have the requested length and be a path
        # that genuinely terminates in the trained chain.
        for path, count in observed.items():
            self.assertEqual(len(path), length)
            self.assertIn(path, exact)
        # Every theoretically possible path must have been drawn at least
        # once (none is so rare as to be silently unreachable).
        self.assertEqual(set(observed), set(exact))
        for path, expected_prob in exact.items():
            observed_prob = observed[path] / samples
            self.assertLessEqual(
                abs(observed_prob - expected_prob),
                0.025,
                msg=(
                    f"path {path} at length {length}: expected "
                    f"{expected_prob:.4f}, observed {observed_prob:.4f}"
                ),
            )

    def test_distribution_uncompiled(self):
        for length in range(1, 5):
            self._assert_matches_exact_distribution(self.chain, length)

    def test_distribution_compiled(self):
        for length in range(1, 5):
            self._assert_matches_exact_distribution(self.compiled, length)

    def test_compiled_and_uncompiled_identical_distribution(self):
        """
        Compilation must not alter the length-conditioned distribution.
        Both representations run from identical random streams, so the
        resulting runs should match one-for-one.
        """
        for length in range(1, 6):
            random.seed(99 + length)
            plain = [self.chain.walk_with_length(length) for _ in range(500)]
            random.seed(99 + length)
            compiled = [self.compiled.walk_with_length(length) for _ in range(500)]
            self.assertEqual(plain, compiled)

    def test_rare_but_reachable_length_succeeds_directly(self):
        # Rejection sampling would need ~1000 attempts on average and could
        # plausibly fail inside a small try budget; conditioned sampling
        # must find the lone weight-1 path immediately.
        chain = markovify.Chain(None, 1, RARE_MODEL)
        for obj in (chain, chain.compile()):
            self.assertEqual(obj.walk_with_length(2), ["rare", "deep"])
            # The competing length remains available with its own mass.
            self.assertEqual(obj.walk_with_length(1), ["common"])

    def test_unreachable_length_raises_finitely(self):
        chain = markovify.Chain(None, 1, PARITY_MODEL)
        for obj in (chain, chain.compile()):
            for bad_length in (0, 1, 3, 5):
                with self.assertRaises(UnreachableLengthError) as ctx:
                    obj.walk_with_length(bad_length)
                self.assertEqual(ctx.exception.length, bad_length)
            for good_length in (2, 4, 6, 8):
                run = obj.walk_with_length(good_length)
                self.assertEqual(len(run), good_length)

    def test_reachable_zero_length(self):
        # FIXTURE_MODEL allows BEGIN -> END directly.
        for obj in (self.chain, self.compiled):
            self.assertEqual(obj.walk_with_length(0), [])
            self.assertEqual(list(obj.gen_with_length(0)), [])

    def test_negative_and_non_integer_lengths(self):
        for bad_length in (-1, -10):
            with self.assertRaises(UnreachableLengthError):
                self.chain.walk_with_length(bad_length)
        for bad_length in (1.5, "3", None, True, False):
            with self.assertRaises(TypeError):
                self.chain.walk_with_length(bad_length)

    def test_gen_is_lazy_generator(self):
        gen = self.chain.gen_with_length(3)
        self.assertEqual(len(list(gen)), 3)

    def test_dp_table_reused_and_invalidated_on_compile(self):
        # A single growing table is extended on demand and shared across
        # calls, rather than rebuilt per requested length.
        levels = self.chain._ensure_length_levels(4)
        self.assertEqual(len(levels), 5)
        same = self.chain._ensure_length_levels(2)
        self.assertIs(same, levels)
        mass_before = levels.level(4).get((BEGIN,))

        # Compiling in place swaps the model representation and must not
        # leave DP tables keyed to the old one.
        self.chain.compile(inplace=True)
        self.assertIsNone(self.chain._length_levels)
        fresh = self.chain._ensure_length_levels(4)
        self.assertEqual(fresh.level(4).get((BEGIN,)), mass_before)
        self.chain.walk_with_length(4)

    def test_table_extends_incrementally(self):
        levels = self.chain._ensure_length_levels(2)
        self.assertEqual(len(levels), 3)
        # Asking for a larger length keeps already-computed levels.
        levels = self.chain._ensure_length_levels(6)
        self.assertEqual(len(levels), 7)
        self.chain.walk_with_length(6)

    def test_clear_length_cache_releases_indexes(self):
        self.chain.walk_with_length(3)
        self.assertIsNotNone(self.chain._length_levels)
        self.assertIsNotNone(self.chain._adjacency)
        self.assertIsNotNone(self.chain._predecessor_cache)
        self.chain.clear_length_cache()
        self.assertIsNone(self.chain._length_levels)
        self.assertIsNone(self.chain._adjacency)
        self.assertIsNone(self.chain._predecessor_cache)
        # The trained model is untouched and sampling still works.
        self.assertTrue(self.chain.model)
        self.assertEqual(len(self.chain.walk_with_length(3)), 3)

    def test_from_json_preserves_length_sampling(self):
        rehydrated = markovify.Chain.from_json(self.chain.to_json())
        self.assertFalse(rehydrated.compiled)
        run = rehydrated.walk_with_length(3)
        self.assertEqual(len(run), 3)
        exact, _ = exact_conditional_paths(FIXTURE_MODEL, (BEGIN,), 3)
        self.assertIn(tuple(run), exact)

        compiled_json = markovify.Chain.from_json(self.compiled.to_json())
        self.assertTrue(compiled_json.compiled)
        self.assertEqual(len(compiled_json.walk_with_length(3)), 3)

    def test_init_state_conditioning(self):
        # From ('b',) length-1 runs are ['d'] or ['e']. Their conditional
        # weights are edge * terminal mass: d = 2*3 = 6, e = 1*1 = 1,
        # so 'e' must appear with probability 1/7 (not the raw 1/3 edge
        # share, which ignores the differing exit weights).
        random.seed(7)
        runs = [
            tuple(self.chain.walk_with_length(1, init_state=("b",)))
            for _ in range(20000)
        ]
        self.assertEqual(set(runs), {("d",), ("e",)})
        e_share = Counter(runs)[("e",)] / len(runs)
        self.assertLess(abs(e_share - 1 / 7), 0.025)

    def test_finite_chain_lengths_past_max_are_unreachable(self):
        chain = markovify.Chain(None, 1, DAG_MODEL)
        for obj in (chain, chain.compile()):
            self.assertEqual(obj.walk_with_length(3), ["a", "b", "c"])
            for bad_length in (0, 1, 2, 4, 10, 10000):
                with self.assertRaises(UnreachableLengthError) as ctx:
                    obj.walk_with_length(bad_length)
                self.assertEqual(ctx.exception.length, bad_length)

    def test_float_mode_matches_exact_distribution(self):
        # Force the exact->float switch after two-digit path weights so
        # the small fixture actually exercises floating-point tables.
        original_limit = markovify.chain.EXACT_INTEGER_DIGIT_LIMIT
        markovify.chain.EXACT_INTEGER_DIGIT_LIMIT = 2
        try:
            chain = markovify.Chain(None, 1, FIXTURE_MODEL)
            for length in range(3, 8):
                exact, total_mass = exact_conditional_paths(
                    FIXTURE_MODEL, (BEGIN,), length
                )
                if total_mass == 0:
                    continue
                random.seed(800 + length)
                samples = 30000
                observed = Counter(
                    tuple(chain.walk_with_length(length)) for _ in range(samples)
                )
                self.assertFalse(chain._length_levels.is_exact(length))
                for path, expected_prob in exact.items():
                    observed_prob = observed[path] / samples
                    self.assertLessEqual(abs(observed_prob - expected_prob), 0.025)
        finally:
            markovify.chain.EXACT_INTEGER_DIGIT_LIMIT = original_limit

    def test_very_long_run_does_not_overflow(self):
        # The self-loop in PARITY_MODEL supports arbitrarily long runs;
        # integer path weights would overflow float conversion long before
        # this length, exercising the scaled-float tables end to end.
        chain = markovify.Chain(None, 1, PARITY_MODEL)
        for obj in (chain, chain.compile()):
            run = obj.walk_with_length(500)
            self.assertEqual(len(run), 500)
            self.assertEqual(set(run), {"x", "y"})

    def test_float_mode_compiled_matches_uncompiled(self):
        original_limit = markovify.chain.EXACT_INTEGER_DIGIT_LIMIT
        markovify.chain.EXACT_INTEGER_DIGIT_LIMIT = 2
        try:
            plain = markovify.Chain(None, 1, FIXTURE_MODEL)
            compiled = plain.compile()
            for length in range(3, 7):
                random.seed(400 + length)
                plain_runs = [plain.walk_with_length(length) for _ in range(300)]
                random.seed(400 + length)
                compiled_runs = [compiled.walk_with_length(length) for _ in range(300)]
                self.assertEqual(plain_runs, compiled_runs)
        finally:
            markovify.chain.EXACT_INTEGER_DIGIT_LIMIT = original_limit


class LengthSamplingChainStateSizeTwoTest(unittest.TestCase):
    def test_state_size_two_distribution(self):
        chain = markovify.Chain(None, 2, FIXTURE_MODEL_SS2)
        begin = (BEGIN, BEGIN)

        # Length 1 is unreachable: no state one step from BEGIN can exit.
        for obj in (chain, chain.compile()):
            with self.assertRaises(UnreachableLengthError):
                obj.walk_with_length(1)

        exact, total_mass = exact_conditional_paths(FIXTURE_MODEL_SS2, begin, 2)
        self.assertEqual(total_mass, 10 + 5 + 6)
        self.assertEqual(set(exact), {("a", "c"), ("a", "d"), ("b", "c")})
        for obj in (chain, chain.compile()):
            random.seed(11)
            samples = 25000
            observed = Counter(tuple(obj.walk_with_length(2)) for _ in range(samples))
            for path, expected_prob in exact.items():
                observed_prob = observed[path] / samples
                self.assertLessEqual(abs(observed_prob - expected_prob), 0.025)
                self.assertEqual(len(path), 2)


class LengthSamplingTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(
            os.path.join(os.path.dirname(__file__), "texts/sherlock.txt"),
            encoding="utf-8",
        ) as f:
            cls.text = f.read()

    def _model_pairs(self, state_size=2):
        plain = markovify.Text(self.text, state_size=state_size)
        return plain, plain.compile()

    def test_sentence_has_exact_word_count(self):
        for model in self._model_pairs():
            for length in (3, 7, 12):
                sentence = model.make_sentence_with_length(length, test_output=False)
                self.assertIsNotNone(sentence)
                self.assertEqual(len(sentence.split(" ")), length)

    def test_unreachable_length_raises(self):
        for model in self._model_pairs():
            with self.assertRaises(markovify.UnreachableLengthError):
                model.make_sentence_with_length(0, test_output=False)

    def test_filter_rejection_returns_none_finitely(self):
        model = markovify.Text(self.text, state_size=2)
        # An impossibly strict novelty rule rejects every generated run,
        # but the call must still terminate after `tries` attempts.
        result = model.make_sentence_with_length(
            5, tries=3, max_overlap_ratio=0.0, max_overlap_total=0
        )
        self.assertIsNone(result)

    def test_init_state_prefix_accounting(self):
        model = markovify.Text(self.text, state_size=2, retain_original=False)
        sentence = model.make_sentence_with_length(
            5, init_state=("Sherlock", "Holmes"), test_output=False
        )
        self.assertIsNotNone(sentence)
        self.assertEqual(len(sentence.split(" ")), 5)
        self.assertTrue(sentence.startswith("Sherlock Holmes"))

    def test_json_round_trip(self):
        model = markovify.Text(self.text, state_size=2, retain_original=False)
        reloaded = markovify.Text.from_json(model.to_json())
        sentence = reloaded.make_sentence_with_length(6, test_output=False)
        self.assertEqual(len(sentence.split(" ")), 6)

    def test_state_size_three(self):
        for model in self._model_pairs(state_size=3):
            sentence = model.make_sentence_with_length(8, test_output=False)
            self.assertEqual(len(sentence.split(" ")), 8)


if __name__ == "__main__":
    unittest.main()
