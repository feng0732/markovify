"""
Tests for partial-observation likelihood computation.

These tests pin down the behavior requested for the feature:

* unknown positions marginalize over every chain-compatible path,
* short-query results agree with an exact ``fractions.Fraction`` oracle to
  well within 1e-12 relative error,
* genuinely possible thousand-step sequences yield finite log-likelihoods
  even when the plain probability underflows to zero,
* compiled, in-place-compiled and JSON-round-tripped chains agree with the
  uncompiled chain,
* impossible observations retain zero-probability / ``-inf`` meaning.
"""

import math
import random
import unittest
from fractions import Fraction

import markovify
from markovify.chain import Chain, BEGIN, END


def exact_partial_likelihood(chain, observations, include_end=True):
    """
    Independent exhaustive oracle using exact rational counts.

    Enumerates every compatible completion of ``observations`` (``None``
    marks an unknown position) and sums the exact path probabilities,
    optionally including the terminal ``END`` transition. Only works for
    uncompiled chains whose model maps states to raw count dicts.
    """
    model = chain.model
    state_size = chain.state_size
    total = Fraction(0)

    def visit(position, state, mass):
        nonlocal total

        if position == len(observations):
            if include_end:
                counts = model[state]
                if END not in counts:
                    return
                denom = sum(counts.values())
                total += mass * Fraction(counts[END], denom)
            else:
                total += mass
            return

        entry = model[state]
        token = observations[position]

        if token is None:
            choices = [
                (next_token, count)
                for next_token, count in entry.items()
                if next_token != END
            ]
        elif token in entry:
            choices = [(token, entry[token])]
        else:
            # Observed token has zero probability from this context.
            return

        denom = sum(entry.values())
        for next_token, count in choices:
            visit(
                position + 1,
                state[1:] + (next_token,),
                mass * Fraction(count, denom),
            )

    visit(0, (BEGIN,) * state_size, Fraction(1))
    return total


def relative_error(actual, expected):
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


class LikelihoodTestCase(unittest.TestCase):
    def assertRelClose(self, actual, expected, rel=1e-12, abs_tol=0.0):
        if expected == 0.0:
            self.assertEqual(actual, 0.0)
            return
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            msg=f"{actual!r} not within rel={rel} of {expected!r}",
        )


class ExactOracleAccuracyTest(LikelihoodTestCase):
    """DP results must match exact enumeration to <= 1e-12 relative."""

    CHAIN_CORPORA = [
        (
            1,
            [["a", "b", "c"], ["a", "b", "d"], ["x", "b", "c"]],
        ),
        (
            2,
            [
                ["the", "cat", "sat", "down"],
                ["the", "dog", "ran", "home"],
                ["a", "cat", "ran", "fast"],
                ["the", "cat", "ran", "home"],
                ["dog", "sat", "down"],
            ],
        ),
        (
            3,
            [
                ["alpha", "beta", "gamma", "delta", "epsilon"],
                ["alpha", "beta", "gamma", "zeta"],
                ["alpha", "beta", "epsilon", "delta"],
                ["omega", "beta", "gamma", "delta"],
            ],
        ),
        # Runs of differing lengths; some contexts never precede END, so
        # include_end=True can legitimately zero out particular masks.
        (
            1,
            [["a", "b", "c"], ["a", "b", "c", "d", "e"], ["x", "b"]],
        ),
    ]

    HAND_MASKS = [
        [None, "b", None],
        [None, "b"],
        ["a", None, "c"],
        ["a", "b", "c"],
        ["a", "b", "zzz"],
        ["zzz"],
        [None, None, None],
        ["x", "b", "d"],
        ["a", None],
        ["c"],
        [],
        ["the", None, "sat", None],
        ["the", "cat", None, "down"],
        [None, "cat", "sat", "down"],
        ["alpha", "beta", None, "delta", None],
        ["alpha", None, "gamma", "zeta"],
        [None, None, "gamma", "delta", "epsilon"],
        ["omega", "beta", "gamma", "delta"],
        ["a", "b"],
        ["x", "b"],
        ["the", "cat", "does", "not", "exist"],
    ]

    def test_hand_picked_masks_both_end_semantics(self):
        for state_size, corpus in self.CHAIN_CORPORA:
            chain = Chain(corpus, state_size=state_size)
            for mask in self.HAND_MASKS:
                for include_end in (True, False):
                    with self.subTest(
                        state_size=state_size,
                        mask=mask,
                        include_end=include_end,
                    ):
                        exact = exact_partial_likelihood(
                            chain, mask, include_end=include_end
                        )
                        expected = float(exact)
                        actual = chain.likelihood(mask, include_end=include_end)
                        err = relative_error(actual, expected)
                        self.assertLessEqual(
                            err,
                            1e-12,
                            msg=(
                                f"likelihood mismatch for ss={state_size} "
                                f"mask={mask} end={include_end}: "
                                f"exact={exact} expected={expected!r} "
                                f"actual={actual!r} relerr={err}"
                            ),
                        )

                        log_actual = chain.log_likelihood(mask, include_end=include_end)
                        if expected > 0.0:
                            self.assertTrue(math.isfinite(log_actual))
                            self.assertLessEqual(
                                abs(log_actual - math.log(expected)),
                                1e-9,
                            )
                        else:
                            self.assertEqual(log_actual, -math.inf)
                            self.assertEqual(actual, 0.0)

    def test_random_masks_fuzz_against_oracle(self):
        rng = random.Random(6240732)
        vocab = ["a", "b", "c", "d"]
        oov = ["q", "zz", "nope"]

        for case in range(80):
            state_size = rng.choice([1, 2, 3])
            corpus = []
            for _ in range(rng.randint(3, 7)):
                length = rng.randint(1, 6)
                corpus.append([rng.choice(vocab) for _ in range(length)])
            chain = Chain(corpus, state_size=state_size)

            mask_length = rng.randint(0, 7)
            mask = []
            for _ in range(mask_length):
                roll = rng.random()
                if roll < 0.45:
                    mask.append(None)
                elif roll < 0.85:
                    mask.append(rng.choice(vocab))
                else:
                    mask.append(rng.choice(oov))

            include_end = rng.choice([True, False])
            exact = exact_partial_likelihood(chain, mask, include_end=include_end)
            expected = float(exact)
            actual = chain.likelihood(mask, include_end=include_end)
            err = relative_error(actual, expected)
            self.assertLessEqual(
                err,
                1e-12,
                msg=(
                    f"fuzz case {case}: ss={state_size} corpus={corpus} "
                    f"mask={mask} end={include_end} exact={exact} "
                    f"actual={actual!r} relerr={err}"
                ),
            )

            log_actual = chain.log_likelihood(mask, include_end=include_end)
            if expected > 0.0:
                self.assertTrue(math.isfinite(log_actual))
            else:
                self.assertEqual(log_actual, -math.inf)

    def test_all_known_sequence_matches_direct_product(self):
        corpus = [
            ["one", "two", "three"],
            ["one", "two", "four"],
            ["five", "two", "three"],
        ]
        chain = Chain(corpus, state_size=2)
        sequence = ["one", "two", "three"]

        # Independent direct evaluation over the padded run representation.
        items = [BEGIN, BEGIN] + sequence + [END]
        expected_log = 0.0
        for i in range(len(sequence) + 1):
            state = tuple(items[i : i + 2])
            follow = items[i + 2]
            counts = chain.model[state]
            total = sum(counts.values())
            expected_log += math.log(counts[follow] / total)

        self.assertRelClose(chain.log_likelihood(sequence), expected_log, rel=1e-12)
        self.assertRelClose(
            chain.likelihood(sequence),
            math.exp(expected_log),
            rel=1e-12,
        )


class CompiledParityTest(LikelihoodTestCase):
    """Compiled, in-place compiled and JSON-reloaded chains agree."""

    def setUp(self):
        self.corpus = [
            ["the", "cat", "sat", "down"],
            ["the", "dog", "ran", "home"],
            ["a", "cat", "ran", "fast"],
            ["the", "cat", "ran", "home"],
            ["dog", "sat", "down"],
            ["the", "dog", "sat", "fast"],
        ]
        self.masks = [
            ["the", None, "sat", None],
            ["the", "cat", None, "down"],
            [None, "cat", "ran", None],
            ["the", "dog", "ran", "home"],
            ["the", "cat", "does", "not", "exist"],
            [None, None, None, None],
            ["dog", "sat", "down"],
        ]

    def _assert_same(self, reference, candidate, label):
        for mask in self.masks:
            for include_end in (True, False):
                ref_log = reference.log_likelihood(mask, include_end=include_end)
                cand_log = candidate.log_likelihood(mask, include_end=include_end)
                if ref_log == -math.inf:
                    self.assertEqual(
                        cand_log,
                        -math.inf,
                        msg=f"{label} should agree on impossible {mask}",
                    )
                    self.assertEqual(candidate.likelihood(mask), 0.0)
                else:
                    self.assertTrue(math.isfinite(cand_log))
                    self.assertLessEqual(
                        abs(cand_log - ref_log),
                        1e-12,
                        msg=(
                            f"{label} log mismatch for {mask} "
                            f"end={include_end}: {ref_log} vs {cand_log}"
                        ),
                    )
                    self.assertRelClose(
                        candidate.likelihood(mask, include_end=include_end),
                        reference.likelihood(mask, include_end=include_end),
                        rel=1e-14,
                    )

    def test_compile_returns_equivalent_chain(self):
        raw = Chain(self.corpus, state_size=2)
        compiled = raw.compile()
        self.assertTrue(compiled.compiled)
        self._assert_same(raw, compiled, "compiled copy")

    def test_compile_inplace_equivalent(self):
        raw = Chain(self.corpus, state_size=2)
        raw.compile(inplace=True)
        self.assertTrue(raw.compiled)
        self._assert_same(Chain(self.corpus, state_size=2), raw, "in-place compiled")

    def test_json_round_trips_uncompiled_and_compiled(self):
        raw = Chain(self.corpus, state_size=2)
        reloaded_raw = Chain.from_json(raw.to_json())
        self.assertFalse(reloaded_raw.compiled)
        self._assert_same(raw, reloaded_raw, "uncompiled JSON round-trip")

        compiled = raw.compile()
        reloaded_compiled = Chain.from_json(compiled.to_json())
        self.assertTrue(reloaded_compiled.compiled)
        self._assert_same(raw, reloaded_compiled, "compiled JSON round-trip")

    def test_compiled_matches_exact_oracle(self):
        raw = Chain(self.corpus, state_size=2)
        compiled = raw.compile()
        for mask in self.masks:
            exact = float(exact_partial_likelihood(raw, mask, include_end=True))
            self.assertRelClose(compiled.likelihood(mask), exact, rel=1e-12)


class LongSequenceTest(LikelihoodTestCase):
    """Thousand-step positive paths must keep a finite log-likelihood."""

    LENGTH = 1000
    STEP_DENOMINATOR = 10000

    def _deep_count_model(self):
        """
        A chain along a 1000-step path where each path transition carries
        count 1 against a dominant alternative of 9999. The true path
        probability is 10000**-1000 (~1e-4000), far below float underflow,
        but its log-likelihood is a finite ~ -9210.
        """
        length = self.LENGTH
        denom = self.STEP_DENOMINATOR
        model = {(BEGIN,): {"w0": denom}}
        sequence = [f"w{i}" for i in range(length)]
        for i in range(length):
            state = (f"w{i}",)
            if i < length - 1:
                path_next = f"w{i + 1}"
            else:
                path_next = END
            model[state] = {path_next: 1, "alt": denom - 1}
        return Chain(None, state_size=1, model=model), sequence

    def test_deep_path_log_is_finite_while_probability_underflows(self):
        chain, sequence = self._deep_count_model()
        expected_log = -self.LENGTH * math.log(self.STEP_DENOMINATOR)

        log_prob = chain.log_likelihood(sequence)
        self.assertTrue(math.isfinite(log_prob))
        self.assertLess(log_prob, -700.0)  # far below representable p
        self.assertRelClose(log_prob, expected_log, rel=1e-12)

        # The plain probability genuinely rounds to zero (underflow), but the
        # observation is NOT impossible: the log value stays finite and the
        # zero probability is only the float-rounded mass.
        self.assertEqual(chain.likelihood(sequence), 0.0)
        self.assertNotEqual(log_prob, -math.inf)

        compiled = chain.compile()
        compiled_log = compiled.log_likelihood(sequence)
        self.assertTrue(math.isfinite(compiled_log))
        self.assertRelClose(compiled_log, log_prob, rel=1e-14)
        self.assertEqual(compiled.likelihood(sequence), 0.0)

    def test_long_masked_sequence_finite_and_parity(self):
        chain, sequence = self._deep_count_model()
        masked = [
            None if index % 100 == 0 else token for index, token in enumerate(sequence)
        ]
        log_prob = chain.log_likelihood(masked)
        self.assertTrue(math.isfinite(log_prob))
        self.assertRelClose(log_prob, chain.log_likelihood(sequence), rel=1e-12)

        compiled = chain.compile()
        self.assertRelClose(compiled.log_likelihood(masked), log_prob, rel=1e-14)

    def test_thousand_word_corpus_run(self):
        # A realistic (if repetitive) 1000-word run with state_size=2.
        rng = random.Random(11)
        vocab = ["alpha", "beta", "gamma", "delta"]
        run = [rng.choice(vocab) for _ in range(self.LENGTH)]
        chain = Chain([run], state_size=2)

        log_prob = chain.log_likelihood(run)
        self.assertTrue(math.isfinite(log_prob))
        self.assertLess(log_prob, 0.0)

        # Independent product over the padded run.
        items = [BEGIN, BEGIN] + run + [END]
        expected_log = 0.0
        for i in range(len(run) + 1):
            state = tuple(items[i : i + 2])
            follow = items[i + 2]
            counts = chain.model[state]
            total = sum(counts.values())
            expected_log += math.log(counts[follow] / total)
        self.assertLess(abs(log_prob - expected_log), 1e-10)

        compiled_log = chain.compile().log_likelihood(run)
        self.assertRelClose(compiled_log, log_prob, rel=1e-14)


class InputAndApiShapeTest(LikelihoodTestCase):
    def setUp(self):
        self.corpus = [["a", "b", "c"], ["a", "b", "d"], ["x", "b", "c"]]
        self.chain = Chain(self.corpus, state_size=1)

    def test_dict_observations_match_masked_list(self):
        from_dict = self.chain.likelihood({0: "a", 2: "c"})
        from_list = self.chain.likelihood(["a", None, "c"])
        self.assertRelClose(from_dict, from_list, rel=1e-15)
        self.assertRelClose(
            self.chain.log_likelihood({0: "a", 2: "c"}),
            self.chain.log_likelihood(["a", None, "c"]),
            rel=1e-15,
        )
        # Decimal-string position keys are accepted (JSON-style).
        self.assertRelClose(
            self.chain.likelihood({"0": "a", "2": "c"}),
            from_list,
            rel=1e-15,
        )
        with self.assertRaises(TypeError):
            self.chain.likelihood({"first": "a"})
        with self.assertRaises(ValueError):
            self.chain.likelihood({-1: "a"})

    def test_placeholder_string_markers_are_wildcards(self):
        base = self.chain.likelihood(["a", None, "c"])
        for marker in ["?", "*", "_", "??", "***", "___", "<unknown>"]:
            with self.subTest(marker=marker):
                self.assertRelClose(
                    self.chain.likelihood(["a", marker, "c"]),
                    base,
                    rel=1e-15,
                )

    def test_custom_wildcards(self):
        self.assertRelClose(
            self.chain.likelihood(["a", "<gap>", "c"], wildcards=["<gap>"]),
            self.chain.likelihood(["a", None, "c"]),
            rel=1e-15,
        )

    def test_chain_rejects_raw_string_with_helpful_error(self):
        with self.assertRaises(TypeError):
            self.chain.likelihood("a ? c")

    def test_text_accepts_string_and_sequence(self):
        model = markovify.Text(
            None,
            state_size=1,
            parsed_sentences=self.corpus,
            retain_original=False,
        )
        self.assertRelClose(
            model.likelihood("a ? c"),
            self.chain.likelihood(["a", None, "c"]),
            rel=1e-15,
        )
        self.assertRelClose(
            model.log_likelihood("a * c"),
            self.chain.log_likelihood(["a", None, "c"]),
            rel=1e-15,
        )
        self.assertEqual(model.likelihood("a b zzz"), 0.0)
        self.assertEqual(model.log_likelihood("a b zzz"), -math.inf)

    def test_aliases_and_module_functions(self):
        obs = ["a", None, "c"]
        expected = self.chain.likelihood(obs)
        self.assertRelClose(self.chain.partial_likelihood(obs), expected)
        self.assertRelClose(self.chain.probability(obs), expected)
        self.assertRelClose(self.chain.observation_likelihood(obs), expected)
        self.assertRelClose(
            self.chain.partial_log_likelihood(obs),
            self.chain.log_likelihood(obs),
        )
        self.assertRelClose(
            self.chain.log_probability(obs),
            self.chain.log_likelihood(obs),
        )
        self.assertRelClose(markovify.likelihood(self.chain, obs), expected)
        self.assertRelClose(
            markovify.log_likelihood(self.chain, obs),
            self.chain.log_likelihood(obs),
        )

        text_model = markovify.Text(
            None,
            state_size=1,
            parsed_sentences=self.corpus,
            retain_original=False,
        )
        self.assertRelClose(text_model.partial_likelihood(obs), expected)
        self.assertRelClose(text_model.probability(obs), expected)
        self.assertRelClose(
            text_model.log_probability(obs),
            self.chain.log_likelihood(obs),
        )

    def test_probabilities_are_bounded_and_adding_observations_helps(self):
        rng = random.Random(99)
        for _ in range(50):
            length = rng.randint(1, 6)
            base_mask = [rng.choice([None, "a", "b", "c", "d"]) for _ in range(length)]
            p_base = self.chain.likelihood(base_mask)
            lp_base = self.chain.log_likelihood(base_mask)
            self.assertGreaterEqual(p_base, 0.0)
            self.assertLessEqual(p_base, 1.0 + 1e-12)
            if math.isfinite(lp_base):
                self.assertLessEqual(lp_base, 1e-12)

            unknown_positions = [
                i for i, token in enumerate(base_mask) if token is None
            ]
            if not unknown_positions:
                continue
            pos = rng.choice(unknown_positions)
            constrained = list(base_mask)
            constrained[pos] = rng.choice(["a", "b", "c", "x"])
            p_constrained = self.chain.likelihood(constrained)
            self.assertLessEqual(
                p_constrained,
                p_base + 1e-15,
                msg=(
                    f"adding observation increased likelihood: "
                    f"{base_mask} -> {constrained}"
                ),
            )

    def test_impossible_observations_have_zero_not_tiny(self):
        impossible_masks = [
            ["totally", "unknown", "words"],
            ["a", "b", "unseen"],
            ["x", "c"],
            ["c"],
        ]
        compiled = self.chain.compile()
        for mask in impossible_masks:
            for chain in (self.chain, compiled):
                self.assertEqual(chain.likelihood(mask), 0.0)
                self.assertEqual(chain.log_likelihood(mask), -math.inf)


if __name__ == "__main__":
    unittest.main()
