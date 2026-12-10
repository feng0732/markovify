"""
Regression tests for delimiter/word collisions.

The chain used to encode its begin/end markers as the plain strings
``"___BEGIN__"`` / ``"___END__"``.  An ordinary corpus word with either
spelling was indistinguishable from the marker: generating such a word
terminated the run early and the remainder of the training path was lost,
and transition/termination counts could merge.

These tests pin the corrected behavior: every ordinary word is retained with
its empirical counts, the true end-of-run probability stays separate, and
the guarantee holds for multi-order chains, compiled chains, JSON
export/read-back, and legacy model files.
"""

import json
import random
import unittest
from unittest import mock

import markovify
from markovify import Chain, Text, BEGIN, END
from markovify.chain import Sentinel

END_WORD = "___END__"
BEGIN_WORD = "___BEGIN__"

CORPUS = [
    ["alpha", END_WORD, "beta", "gamma"],
    ["alpha", "delta", END_WORD, "epsilon"],
    [BEGIN_WORD, "zeta", END_WORD, "eta"],
    ["alpha", END_WORD],
]

# Two runs sharing the same single begin word; the only branching before the
# poison word is the (BEGIN, "alpha") state, which makes deterministic steering
# of the two poison paths unambiguous.
BRANCH_CORPUS = CORPUS[:2]

POISON_TEXT = (
    "Alpha ___END__ beta gamma. "
    "Alpha delta ___END__ epsilon. "
    "___BEGIN__ zeta ___END__ eta. "
    "Plain alpha ___BEGIN__ end."
)


def forced_walk(chain, random_value=0.0):
    """
    Run a walk with `random.random` pinned to a constant.

    ``0.0`` always selects the first available choice at every state.  A high
    value selects the last choice at every state, so it is only used on
    corpora whose earlier states (e.g. the begin state) have a single choice.
    """
    with mock.patch("markovify.chain.random.random", return_value=random_value):
        return chain.walk()


class SentinelTokenTest(unittest.TestCase):
    def test_sentinels_are_string_compatible_but_unforgeable(self):
        # The constants remain strings so existing string idioms keep working.
        self.assertIsInstance(BEGIN, str)
        self.assertIsInstance(END, str)
        self.assertIsInstance(BEGIN, Sentinel)
        self.assertIsInstance(END, Sentinel)

        # Identity-based equality/hashing keeps a same-spelling corpus word
        # as a distinct mapping key.
        self.assertNotEqual(END, END_WORD)
        self.assertNotEqual(BEGIN, BEGIN_WORD)
        model = {END: "end-marker", END_WORD: "ordinary-word"}
        self.assertEqual(model[END], "end-marker")
        self.assertEqual(model[END_WORD], "ordinary-word")

        # The historical substring check used by the upstream test suite.
        self.assertNotIn(BEGIN, "a perfectly ordinary sentence")

    def test_package_exports_sentinels(self):
        self.assertIs(markovify.BEGIN, BEGIN)
        self.assertIs(markovify.END, END)
        self.assertIs(markovify.chain.BEGIN, BEGIN)
        self.assertIs(markovify.chain.END, END)


class CollisionPathTest(unittest.TestCase):
    def test_poison_word_and_suffix_survive_for_all_state_sizes(self):
        expected_first_path = ["alpha", END_WORD, "beta", "gamma"]
        expected_second_path = ["alpha", "delta", END_WORD, "epsilon"]
        for state_size in (1, 2, 3):
            chain = Chain(BRANCH_CORPUS, state_size=state_size)
            self.assertEqual(
                forced_walk(chain, 0.0),
                expected_first_path,
                msg=f"state_size={state_size} first branch",
            )
            self.assertEqual(
                forced_walk(chain, 0.9999),
                expected_second_path,
                msg=f"state_size={state_size} second branch",
            )

    def test_begin_spelling_word_is_also_retained(self):
        # A corpus word spelled like the legacy BEGIN marker must flow
        # through generation as an ordinary first word with its suffix.
        chain = Chain(CORPUS, state_size=2)
        with mock.patch("markovify.chain.random.random", return_value=0.9999):
            walk = chain.walk()
        self.assertEqual(walk, [BEGIN_WORD, "zeta", END_WORD, "eta"])

    def test_counts_keep_ordinary_transitions_and_termination_separate(self):
        chain = Chain(CORPUS, state_size=2)

        # Ordinary occurrences of the legacy end spelling are plain keys...
        self.assertEqual(chain.model[("alpha", END_WORD)], {"beta": 1, END: 1})
        # ("alpha", END_WORD) has one ordinary follow (beta, run 1) and one
        # genuine termination (run 4 ends on the ordinary poison word).
        self.assertEqual(chain.model[(END_WORD, "beta")], {"gamma": 1})
        self.assertEqual(chain.model[("delta", END_WORD)], {"epsilon": 1})
        self.assertEqual(chain.model[(END_WORD, "eta")], {END: 1})

        # ...while genuine run endings are counted under the sentinel.
        self.assertEqual(chain.model[("beta", "gamma")], {END: 1})
        self.assertEqual(chain.model[(END_WORD, "epsilon")], {END: 1})

        total_end = sum(options.get(END, 0) for options in chain.model.values())
        self.assertEqual(total_end, len(CORPUS))

        ordinary_end_word = sum(
            options.get(END_WORD, 0) for options in chain.model.values()
        )
        self.assertEqual(ordinary_end_word, sum(run.count(END_WORD) for run in CORPUS))

        ordinary_begin_word = sum(
            options.get(BEGIN_WORD, 0) for options in chain.model.values()
        )
        self.assertEqual(
            ordinary_begin_word, sum(run.count(BEGIN_WORD) for run in CORPUS)
        )

    def test_stochastic_walks_keep_poison_paths_and_never_leak_sentinels(self):
        chain = Chain(CORPUS, state_size=2)
        saw_poison_suffix = False
        for seed in range(120):
            random.seed(seed)
            words = chain.walk()
            self.assertTrue(all(not isinstance(w, Sentinel) for w in words))
            if END_WORD in words and "beta" in words and "gamma" in words:
                saw_poison_suffix = True
        self.assertTrue(saw_poison_suffix)


class CompiledAndJsonTest(unittest.TestCase):
    def _canonical_counts(self, chain):
        if chain.compiled:
            result = {}
            for state, (choices, cumdist) in chain.model.items():
                weights = []
                previous = 0
                for total in cumdist:
                    weights.append(total - previous)
                    previous = total
                result[state] = dict(zip(choices, weights))
            return result
        return {state: dict(options) for state, options in chain.model.items()}

    def test_compiled_chain_preserves_statistics_and_paths(self):
        raw = Chain(CORPUS, state_size=2)
        compiled = raw.compile()
        self.assertTrue(compiled.compiled)

        raw_counts = self._canonical_counts(raw)
        compiled_counts = self._canonical_counts(compiled)
        self.assertEqual(raw_counts, compiled_counts)

        self.assertEqual(
            forced_walk(compiled, 0.0), ["alpha", END_WORD, "beta", "gamma"]
        )

        branch_compiled = Chain(BRANCH_CORPUS, state_size=2).compile()
        self.assertEqual(
            forced_walk(branch_compiled, 0.9999),
            ["alpha", "delta", END_WORD, "epsilon"],
        )

        # In-place compilation and re-compilation (deep-copy path) keep working.
        inplace = Chain(CORPUS, state_size=2)
        inplace.compile(inplace=True)
        self.assertEqual(
            forced_walk(inplace, 0.0), ["alpha", END_WORD, "beta", "gamma"]
        )
        recompiled = inplace.compile()
        self.assertEqual(
            forced_walk(recompiled, 0.0), ["alpha", END_WORD, "beta", "gamma"]
        )

    def test_json_round_trip_preserves_statistics_and_paths(self):
        for state_size in (1, 2, 3):
            raw = Chain(CORPUS, state_size=state_size)
            payload = raw.to_json()
            reloaded = Chain.from_json(payload)
            self.assertEqual(reloaded.state_size, state_size)
            self.assertFalse(reloaded.compiled)
            self.assertEqual(
                self._canonical_counts(reloaded), self._canonical_counts(raw)
            )
            # Serialization is deterministic.
            self.assertEqual(reloaded.to_json(), payload)
            self.assertEqual(
                forced_walk(reloaded, 0.0),
                ["alpha", END_WORD, "beta", "gamma"],
            )

    def test_compiled_json_round_trip(self):
        compiled = Chain(CORPUS, state_size=3).compile()
        payload = compiled.to_json()
        reloaded = Chain.from_json(payload)
        self.assertTrue(reloaded.compiled)
        self.assertEqual(
            self._canonical_counts(reloaded), self._canonical_counts(compiled)
        )
        self.assertEqual(reloaded.to_json(), payload)
        self.assertEqual(
            forced_walk(reloaded, 0.0), ["alpha", END_WORD, "beta", "gamma"]
        )

    def test_legacy_list_format_is_read_and_migrated(self):
        # Exact wire format produced by markovify <= 0.9.x:
        # json.dumps(list(model.items())) with plain-string delimiters.
        legacy_json = json.dumps(
            [
                [["___BEGIN__", "___BEGIN__"], {"a": 2}],
                [["___BEGIN__", "a"], {"b": 1, "c": 1}],
                [["a", "b"], {"___END__": 1}],
                [["a", "c"], {"___END__": 1}],
            ]
        )
        chain = Chain.from_json(legacy_json)
        self.assertFalse(chain.compiled)
        self.assertEqual(chain.model[(BEGIN, BEGIN)], {"a": 2})
        self.assertEqual(chain.model[("a", "b")], {END: 1})
        self.assertTrue(all(isinstance(t, Sentinel) for t in (BEGIN, BEGIN)))
        self.assertEqual(forced_walk(chain, 0.0), ["a", "b"])

    def test_legacy_compiled_format_is_read(self):
        legacy_compiled_json = json.dumps(
            [
                [["___BEGIN__", "___BEGIN__"], [["a"], [2]]],
                [["___BEGIN__", "a"], [["b", "c"], [1, 2]]],
                [["a", "b"], [["___END__"], [1]]],
                [["a", "c"], [["___END__"], [1]]],
            ]
        )
        chain = Chain.from_json(legacy_compiled_json)
        self.assertTrue(chain.compiled)
        self.assertEqual(chain.model[("a", "b")], [[END], [1]])
        self.assertEqual(forced_walk(chain, 0.0), ["a", "b"])

    def test_legacy_text_json_is_read(self):
        legacy_chain_json = json.dumps(
            [
                [["___BEGIN__", "___BEGIN__"], {"a": 2}],
                [["___BEGIN__", "a"], {"b": 1, "c": 1}],
                [["a", "b"], {"___END__": 1}],
                [["a", "c"], {"___END__": 1}],
            ]
        )
        legacy_text_json = json.dumps(
            {
                "state_size": 2,
                "chain": legacy_chain_json,
                "parsed_sentences": [["a", "b"], ["a", "c"]],
            }
        )
        model = Text.from_json(legacy_text_json)
        sentence = model.make_sentence(test_output=False)
        self.assertIn(sentence, ("a b", "a c"))


class TextLayerTest(unittest.TestCase):
    def test_text_model_retains_poison_words_and_round_trips(self):
        model = Text(POISON_TEXT, state_size=2, well_formed=False)
        flattened = [word for run in model.parsed_sentences for word in run]
        self.assertIn(END_WORD, flattened)
        self.assertIn(BEGIN_WORD, flattened)

        reloaded = Text.from_json(model.to_json())
        random.seed(7)
        outputs = [reloaded.make_sentence(test_output=False) for _ in range(150)]
        self.assertTrue(all(isinstance(s, str) and s for s in outputs))
        self.assertTrue(any(END_WORD in s for s in outputs))
        self.assertTrue(
            any(
                END_WORD in s and ("beta gamma" in s or "epsilon" in s or "eta" in s)
                for s in outputs
            )
        )
        self.assertFalse(any("<markovify." in s for s in outputs))

    def test_compiled_text_json_round_trip(self):
        model = Text(POISON_TEXT, state_size=2, well_formed=False).compile()
        reloaded = Text.from_json(model.to_json())
        self.assertTrue(reloaded.chain.compiled)
        sentence = reloaded.make_sentence(test_output=False)
        self.assertTrue(sentence)

    def test_make_sentence_with_start_using_poison_word(self):
        model = Text(POISON_TEXT, state_size=2, well_formed=False)
        sentence = model.make_sentence_with_start(
            END_WORD, strict=False, tries=50, test_output=False
        )
        self.assertIsNotNone(sentence)
        self.assertTrue(sentence.startswith(END_WORD))


class CombinePoisonTest(unittest.TestCase):
    def test_combine_preserves_poison_statistics(self):
        a = Chain(CORPUS, state_size=2)
        b = Chain(CORPUS[:2], state_size=2)
        combined = markovify.combine([a, b])
        self.assertIsInstance(combined, Chain)
        # State ("alpha", "___END__") in `a` has an ordinary "beta" follow
        # (run 1) and a real END termination (run 4 ends on the poison word);
        # `b` contributes another ordinary "beta" count.  The two token kinds
        # must stay distinct through the merge.
        self.assertEqual(
            combined.model[("alpha", END_WORD)],
            {"beta": 2, END: 1},
        )
        self.assertEqual(
            forced_walk(combined, 0.0), ["alpha", END_WORD, "beta", "gamma"]
        )


if __name__ == "__main__":
    unittest.main()
