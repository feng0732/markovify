import random
import operator
import bisect
import json
import copy
import math

BEGIN = "___BEGIN__"
END = "___END__"

#: Tokens that mark an unobserved position in a hand-written observation
#: sequence. ``None`` is the canonical placeholder used by the Python API;
#: the string markers support query patterns written as text.
DEFAULT_WILDCARDS = frozenset(
    {
        None,
        "",
        "?",
        "*",
        "_",
        "???",
        "***",
        "___",
        "...",
        "…",
        "<unk>",
        "<UNK>",
        "<unknown>",
        "UNKNOWN",
        "None",
        "null",
    }
)


def accumulate(iterable, func=operator.add):
    """
    Cumulative calculations. (Summation, by default.)
    Via: https://docs.python.org/3/library/itertools.html#itertools.accumulate
    """
    it = iter(iterable)
    total = next(it)
    yield total
    for element in it:
        total = func(total, element)
        yield total


def compile_next(next_dict):
    words = list(next_dict.keys())
    cff = list(accumulate(next_dict.values()))
    return [words, cff]


def _logaddexp(left, right):
    """
    Stable evaluation of ``log(exp(left) + exp(right))``.

    Both arguments are log-domain masses (or ``-math.inf``). Keeping the
    larger exponent outside the logarithm avoids overflow and underflow.
    """
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    if left < right:
        left, right = right, left
    return left + math.log1p(math.exp(right - left))


def _logsumexp(values):
    """Stable ``log(sum(exp(v) for v in values))``."""
    values = list(values)
    if not values:
        return -math.inf
    maximum = max(values)
    if maximum == -math.inf:
        return -math.inf
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in values))


def _is_wildcard_token(token, extra_wildcards):
    """
    Whether an observation entry denotes an unknown position.

    ``None`` is always a wildcard. Callers may supply additional markers via
    ``wildcards`` (a single token or an iterable of tokens). A non-empty
    string consisting only of ``?``/``*``/``_`` characters (e.g. ``"??"``)
    is also treated as a placeholder.
    """
    if token is None:
        return True
    if extra_wildcards is not None:
        if isinstance(extra_wildcards, (set, frozenset, list, tuple)):
            if token in extra_wildcards:
                return True
        elif token == extra_wildcards:
            return True
    if token in DEFAULT_WILDCARDS:
        return True
    if isinstance(token, str) and token and all(char in "?*_" for char in token):
        return True
    return False


class Chain:
    """
    A Markov chain representing processes that have both beginnings and ends.
    For example: Sentences.
    """

    def __init__(self, corpus, state_size, model=None):
        """
        `corpus`: A list of lists, where each outer list is a "run"
        of the process (e.g., a single sentence), and each inner list
        contains the steps (e.g., words) in the run. If you want to simulate
        an infinite process, you can come very close by passing just one, very
        long run.

        `state_size`: An integer indicating the number of items the model
        uses to represent its state. For text generation, 2 or 3 are typical.
        """
        self.state_size = state_size
        self.model = model or self.build(corpus, self.state_size)
        self.compiled = (len(self.model) > 0) and (
            type(self.model[tuple([BEGIN] * state_size)]) == list
        )
        if not self.compiled:
            self.precompute_begin_state()

    def compile(self, inplace=False):
        if self.compiled:
            if inplace:
                return self
            return Chain(None, self.state_size, model=copy.deepcopy(self.model))
        mdict = {
            state: compile_next(next_dict) for (state, next_dict) in self.model.items()
        }
        if not inplace:
            return Chain(None, self.state_size, model=mdict)
        self.model = mdict
        self.compiled = True
        return self

    def build(self, corpus, state_size):
        """
        Build a Python representation of the Markov model. Returns a dict
        of dicts where the keys of the outer dict represent all possible states,
        and point to the inner dicts. The inner dicts represent all possibilities
        for the "next" item in the chain, along with the count of times it
        appears.
        """

        # Using a DefaultDict here would be a lot more convenient, however the memory
        # usage is far higher.
        model = {}

        for run in corpus:
            items = ([BEGIN] * state_size) + run + [END]
            for i in range(len(run) + 1):
                state = tuple(items[i : i + state_size])
                follow = items[i + state_size]
                if state not in model:
                    model[state] = {}

                if follow not in model[state]:
                    model[state][follow] = 0

                model[state][follow] += 1
        return model

    def precompute_begin_state(self):
        """
        Caches the summation calculation and available choices for BEGIN * state_size.
        Significantly speeds up chain generation on large corpora. Thanks, @schollz!
        """
        begin_state = tuple([BEGIN] * self.state_size)
        choices, cumdist = compile_next(self.model[begin_state])
        self.begin_cumdist = cumdist
        self.begin_choices = choices

    def move(self, state):
        """
        Given a state, choose the next item at random.
        """
        if self.compiled:
            choices, cumdist = self.model[state]
        elif state == tuple([BEGIN] * self.state_size):
            choices = self.begin_choices
            cumdist = self.begin_cumdist
        else:
            choices, weights = zip(*self.model[state].items())
            cumdist = list(accumulate(weights))
        r = random.random() * cumdist[-1]
        selection = choices[bisect.bisect(cumdist, r)]
        return selection

    def gen(self, init_state=None):
        """
        Starting either with a naive BEGIN state, or the provided `init_state`
        (as a tuple), return a generator that will yield successive items
        until the chain reaches the END state.
        """
        state = init_state or (BEGIN,) * self.state_size
        while True:
            next_word = self.move(state)
            if next_word == END:
                break
            yield next_word
            state = tuple(state[1:]) + (next_word,)

    def walk(self, init_state=None):
        """
        Return a list representing a single run of the Markov model, either
        starting with a naive BEGIN state, or the provided `init_state`
        (as a tuple).
        """
        return list(self.gen(init_state))

    # ------------------------------------------------------------------
    # Partial-observation likelihood
    # ------------------------------------------------------------------

    def likelihood(
        self, observations, include_end=True, wildcards=None, init_state=None
    ):
        """
        Total probability of a (possibly partially observed) sequence under
        this trained chain.

        `observations` is an ordered sequence of emitted tokens — the same
        kind of sequence returned by :meth:`walk` — with one entry per
        position. An entry of ``None`` (or another placeholder recognized by
        `wildcards` / :data:`DEFAULT_WILDCARDS`) marks an unknown position;
        the mass of *every* chain-compatible token at that position is summed
        by the forward algorithm, so all compatible paths contribute.

        A mapping of ``{position: token}`` may also be passed; omitted
        positions are treated as unknown and the sequence length is inferred
        from the largest position key.

        Because a markovify run ends with an ``END`` transition, the default
        ``include_end=True`` scores complete runs of exactly
        ``len(observations)`` words. Set ``include_end=False`` to score only
        the fixed-length word prefix (the emission steps, without the
        stopping transition).

        Observations that no path of the trained chain can produce have
        probability ``0.0``. For long sequences prefer :meth:`log_likelihood`,
        which works in log space and stays finite for genuinely possible
        thousand-step sequences. Compiled and uncompiled chains return
        identical values.
        """
        log_probability = self.log_likelihood(
            observations,
            include_end=include_end,
            wildcards=wildcards,
            init_state=init_state,
        )
        if log_probability == -math.inf:
            return 0.0
        probability = math.exp(log_probability)
        # Rounding can otherwise make a unit-mass result slightly exceed 1.
        if probability > 1.0:
            probability = 1.0
        return probability

    def log_likelihood(
        self, observations, include_end=True, wildcards=None, init_state=None
    ):
        """
        Log-domain counterpart of :meth:`likelihood`.

        The forward pass runs entirely in log space and merges paths with a
        stable log-sum-exp, so products of thousands of transition
        probabilities remain finite instead of underflowing to zero.
        Impossible observations return ``float("-inf")`` (the log of zero
        probability); this is distinct from a very small but positive
        likelihood.
        """
        obs = self._normalize_observations(observations)
        start_state = init_state or (BEGIN,) * self.state_size

        # Cached ``{next_token: log P(next_token | state)}`` tables for the
        # states visited by this query; shared across DP positions.
        log_tables = {}

        def transition_log_probs(state):
            table = log_tables.get(state)
            if table is None:
                table = self._build_log_transition_table(state)
                log_tables[state] = table
            return table

        # Forward DP: state context -> log mass of all compatible prefixes.
        dp = {start_state: 0.0}

        for token in obs:
            unknown = _is_wildcard_token(token, wildcards)
            next_dp = {}

            for state, mass in dp.items():
                try:
                    log_probs = transition_log_probs(state)
                except KeyError:
                    # A context absent from the trained model has no outgoing
                    # transitions; every path reaching it is impossible.
                    continue

                if unknown:
                    candidates = (
                        (next_token, log_prob)
                        for next_token, log_prob in log_probs.items()
                        if next_token != END
                    )
                elif token in log_probs:
                    candidates = ((token, log_probs[token]),)
                else:
                    # The observed token has zero transition probability
                    # from this context.
                    candidates = ()

                for next_token, log_prob in candidates:
                    next_state = state[1:] + (next_token,)
                    value = mass + log_prob
                    existing = next_dp.get(next_state)
                    if existing is None:
                        next_dp[next_state] = value
                    else:
                        next_dp[next_state] = _logaddexp(existing, value)

            dp = next_dp
            if not dp:
                return -math.inf

        final_values = []
        for state, mass in dp.items():
            if include_end:
                try:
                    log_probs = transition_log_probs(state)
                except KeyError:
                    continue
                end_log_prob = log_probs.get(END)
                if end_log_prob is None:
                    # This context cannot terminate a run at this length.
                    continue
                final_values.append(mass + end_log_prob)
            else:
                final_values.append(mass)

        return _logsumexp(final_values)

    @staticmethod
    def _normalize_observations(observations):
        """
        Accept a masked token sequence or a ``{position: token}`` mapping and
        return a list of observation entries (with ``None`` for unknown
        positions).
        """
        if isinstance(observations, dict):
            if not observations:
                return []
            positioned = []
            for raw_position, token in observations.items():
                if isinstance(raw_position, bool):
                    raise TypeError("observation dict keys must be integer positions")
                if isinstance(raw_position, int):
                    position = raw_position
                elif isinstance(raw_position, str) and raw_position.isdigit():
                    position = int(raw_position)
                else:
                    raise TypeError(
                        "observation dict keys must be integer positions "
                        "(or decimal strings)"
                    )
                if position < 0:
                    raise ValueError(
                        "observation position %r is negative" % raw_position
                    )
                positioned.append((position, token))
            length = max(position for position, _ in positioned) + 1
            normalized = [None] * length
            for position, token in positioned:
                normalized[position] = token
            return normalized

        if isinstance(observations, str):
            raise TypeError(
                "Chain likelihood queries require a sequence of tokens "
                "(a list/tuple with None for unknown positions, or a "
                "{position: token} mapping). For a sentence string, use "
                "markovify.Text.likelihood instead."
            )

        return list(observations)

    def _build_log_transition_table(self, state):
        """
        Build ``{next_token: log P(next_token | state)}`` for one state.

        Works for both the raw count dictionaries of uncompiled chains and
        the compiled ``[words, cumulative_counts]`` representation, so the
        likelihood is exactly invariant under compilation. Raises
        ``KeyError`` when `state` is not a key of the model.
        """
        entry = self.model[state]

        if isinstance(entry, list):
            # Compiled layout: [words, cumulative integer counts].
            words, cumulative = entry
            total = cumulative[-1]
            table = {}
            previous = 0
            for token, running_total in zip(words, cumulative):
                count = running_total - previous
                previous = running_total
                table[token] = math.log(count / total)
            return table

        # Uncompiled layout: {next_token: raw count}.
        counts = entry
        total = sum(counts.values())
        return {token: math.log(count / total) for token, count in counts.items()}

    # Descriptive aliases for the partial-observation likelihood API.
    partial_likelihood = likelihood
    partial_log_likelihood = log_likelihood
    probability = likelihood
    log_probability = log_likelihood
    log_prob = log_likelihood
    score = log_likelihood
    observation_likelihood = likelihood
    observation_log_likelihood = log_likelihood

    def to_json(self):
        """
        Dump the model as a JSON object, for loading later.
        """
        return json.dumps(list(self.model.items()))

    @classmethod
    def from_json(cls, json_thing):
        """
        Given a JSON object or JSON string that was created by `self.to_json`,
        return the corresponding markovify.Chain.
        """

        obj = json.loads(json_thing) if isinstance(json_thing, str) else json_thing

        if isinstance(obj, list):
            rehydrated = {tuple(item[0]): item[1] for item in obj}
        elif isinstance(obj, dict):
            rehydrated = obj
        else:
            raise ValueError("Object should be dict or list")

        state_size = len(list(rehydrated.keys())[0])

        inst = cls(None, state_size, rehydrated)
        return inst


def likelihood(chain, observations, **kwargs):
    """
    Functional wrapper for :meth:`Chain.likelihood`:
    ``likelihood(chain, observations)``.
    """
    return chain.likelihood(observations, **kwargs)


def log_likelihood(chain, observations, **kwargs):
    """
    Functional wrapper for :meth:`Chain.log_likelihood`:
    ``log_likelihood(chain, observations)``.
    """
    return chain.log_likelihood(observations, **kwargs)


def partial_likelihood(chain, observations, **kwargs):
    """Alias for :func:`likelihood` (partial-observation scoring)."""
    return chain.likelihood(observations, **kwargs)


def partial_log_likelihood(chain, observations, **kwargs):
    """Alias for :func:`log_likelihood` (partial-observation scoring)."""
    return chain.log_likelihood(observations, **kwargs)
