import random
import operator
import bisect
import json
import copy

BEGIN = "___BEGIN__"
END = "___END__"

# Length-conditioned DP tables are kept as exact integers while the total
# path weight stays within this many decimal digits; beyond it the tables
# switch to max-scaled floating point, whose values are always bounded
# (so long, low-probability paths neither overflow nor underflow).
EXACT_INTEGER_DIGIT_LIMIT = 40
# Scaled-float mass below this is treated as numerical noise, i.e. as an
# absent path. Far below any realistic sampling share of a viable path.
MASS_EPSILON = 1e-12

# Shared placeholder for levels with no terminating paths; reused so a
# chain with a finite maximum run length does not allocate a dict per
# unreachable level.
_EMPTY_LEVEL = {}


class UnreachableLengthError(Exception):
    """
    Raised when a chain cannot produce a run of the requested length,
    i.e. no path from the initial state reaches `END` after exactly
    that many items.
    """

    def __init__(self, length, init_state=None):
        self.length = length
        self.init_state = init_state
        message = f"No chain path of length {length} exists"
        if init_state is not None:
            message += f" from state {init_state!r}"
        super().__init__(message)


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


class _LengthLevels:
    """
    Storage for the dynamic-programming tables used by length-conditioned
    sampling. Each level is a dict of state -> path mass; early levels are
    exact integers, later ones max-scaled floats. The two representations
    are never mixed within one level, and the boundary is recorded so the
    sampler can pick exact or floating-point draws accordingly.
    """

    def __init__(self):
        self.levels = []
        self.exact_flags = []

    def append(self, level, exact):
        self.levels.append(level)
        self.exact_flags.append(exact)

    def level(self, k):
        return self.levels[k]

    def is_exact(self, k):
        return self.exact_flags[k]

    def __getitem__(self, k):
        return self.levels[k]

    def __iter__(self):
        return iter(self.levels)

    def __len__(self):
        return len(self.levels)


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
        # Indexes supporting length-conditioned sampling, all built
        # lazily and reset after an in-place recompile:
        #   `_length_levels`  one growing dynamic-programming table,
        #                     extended on demand to the largest length
        #                     requested so far on this chain
        #   `_adjacency`      per-state (next_state, item, weight) edges
        #   `_predecessors`   reverse adjacency used while building levels
        self._length_levels = None
        self._adjacency = None
        self._predecessor_cache = None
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
        self._length_levels = None
        self._adjacency = None
        self._predecessor_cache = None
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

    def _iter_transitions(self, state):
        """
        Yield (next_item, weight) pairs for every transition out of `state`,
        including one to END if it exists. Works for both compiled and
        uncompiled models, and always reports the original integer counts
        as weights (compiled cumulative-frequency tables are decoded back
        into per-transition weights), so length-conditioned sampling follows
        the same distribution either way.
        """
        if self.compiled:
            words, cumdist = self.model[state]
            previous = 0
            for word, cumulative in zip(words, cumdist):
                yield word, cumulative - previous
                previous = cumulative
        else:
            for word, weight in self.model[state].items():
                yield word, weight

    def _edges(self):
        """
        Build and cache the forward adjacency index: for each state, a list
        of `(next_state, next_item, weight)` edges, plus the weight of its
        direct edge to END (zero when none). Transition weights are the
        original integer counts in both compiled and uncompiled models.
        """
        if self._adjacency is None:
            adjacency = {}
            for state in self.model:
                edges = []
                end_weight = 0
                for next_item, weight in self._iter_transitions(state):
                    if next_item == END:
                        end_weight = weight
                        continue
                    next_state = tuple(state[1:]) + (next_item,)
                    edges.append((next_state, next_item, weight))
                adjacency[state] = (edges, end_weight)
            self._adjacency = adjacency
        return self._adjacency

    def _predecessors(self):
        """
        Build and cache a reverse adjacency map: for every reachable
        `next_state`, the list of `(state, edge_weight)` pairs whose
        transitions lead into it (excluding transitions to END). Built
        lazily on the first length-conditioned call.
        """
        if self._predecessor_cache is None:
            predecessors = {}
            for state, (edges, _) in self._edges().items():
                for next_state, _, weight in edges:
                    predecessors.setdefault(next_state, []).append((state, weight))
            self._predecessor_cache = predecessors
        return self._predecessor_cache

    def _ensure_length_levels(self, length):
        """
        Make sure the chain's dynamic-programming table covers runs of up
        to `length` items, extending the single cached table one level at a
        time if needed. Returns the `_LengthLevels` table.

        Level `k` maps each state to the total weight of the paths that
        start there and terminate at END after exactly `k` more items;
        absent states have no such path. Levels are exact integers while
        the weights stay within `EXACT_INTEGER_DIGIT_LIMIT` digits, then
        max-scaled floats for long runs, where the integer weights would
        be enormous. Scaling never changes a sampling choice because the
        scale is common to every state in the level.

        The table grows with the largest length requested and is retained
        for reuse across calls (building it is O(length * states), while a
        cached draw itself is O(length)); call `clear_length_cache` to
        release that memory.
        """
        if self._length_levels is None:
            terminal = {
                state: end_weight
                for state, (_, end_weight) in self._edges().items()
                if end_weight
            }
            self._length_levels = _LengthLevels()
            self._length_levels.append(terminal, exact=True)

        levels = self._length_levels
        predecessors = self._predecessors()
        use_exact = levels.is_exact(len(levels) - 1)

        while len(levels) <= length:
            previous = levels[-1]
            if not previous:
                # The previous level had no terminating paths, so neither
                # can any longer one. Reuse one immutable empty table up
                # to the target length; the unreachable-length check below
                # then reports the failure instead of calling max() on it.
                levels.append(_EMPTY_LEVEL, exact=use_exact)
                continue

            if use_exact:
                level = {}
                for next_state, tail_mass in previous.items():
                    for state, edge_weight in predecessors.get(next_state, ()):
                        level[state] = level.get(state, 0) + edge_weight * tail_mass
                if not level:
                    levels.append(_EMPTY_LEVEL, exact=True)
                    continue
                if len(str(max(level.values()))) <= EXACT_INTEGER_DIGIT_LIMIT:
                    levels.append(level, exact=True)
                    continue
                # First oversized level: scale it and switch to float mode.
                scale = max(level.values())
                level = {state: value / scale for state, value in level.items()}
                use_exact = False
                levels.append(level, exact=False)
                continue

            level = {}
            for next_state, tail_mass in previous.items():
                for state, edge_weight in predecessors.get(next_state, ()):
                    level[state] = level.get(state, 0.0) + edge_weight * tail_mass
            if not level:
                levels.append(_EMPTY_LEVEL, exact=False)
                continue
            # Per-level max scaling keeps every value in [0, 1], so neither
            # overflow nor underflow is possible even for extremely long
            # runs; noise below MASS_EPSILON cannot correspond to a path
            # that any draw could realistically take and is pruned.
            scale = max(level.values())
            levels.append(
                {
                    state: value / scale
                    for state, value in level.items()
                    if value / scale > MASS_EPSILON
                },
                exact=False,
            )
        return levels

    def gen_with_length(self, length, init_state=None):
        """
        Return a generator that yields exactly `length` items and then
        stops, having reached END.

        Unlike repeatedly calling `gen` until a run of the desired size
        turns up, this samples directly from the distribution of complete
        runs conditioned on their length: each terminating path of the
        requested length is chosen with its original probability under the
        trained chain. Very rare but reachable lengths therefore succeed
        on the first call instead of being lost among rejections.

        Raises `UnreachableLengthError` if no path from `init_state` (the
        naive BEGIN state by default) reaches END after exactly `length`
        items, and `TypeError` if `length` is not a non-negative integer.
        """
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("`length` must be a non-negative integer")
        if length < 0:
            raise UnreachableLengthError(length, init_state)

        state = init_state or (BEGIN,) * self.state_size
        levels = self._ensure_length_levels(length)
        if levels.level(length).get(state, 0.0) <= MASS_EPSILON:
            raise UnreachableLengthError(length, state)

        adjacency = self._edges()
        remaining = length
        while remaining > 0:
            # Weight every viable transition by the total mass of the
            # length-matching paths it opens up, so the draw is exactly
            # P(next | state, run ends in `remaining` items).
            tail_level = levels.level(remaining - 1)
            exact_level = levels.is_exact(remaining - 1)
            choices = []
            weights = []
            for next_state, next_item, weight in adjacency[state][0]:
                tail_mass = tail_level.get(next_state)
                if not tail_mass:
                    continue
                choices.append(next_item)
                weights.append(weight * tail_mass)

            cumdist = list(accumulate(weights))
            if exact_level:
                # Exact integer draw: no floating-point rounding at all.
                r = random.randrange(cumdist[-1])
            else:
                # Scaled-float draw for very long runs, whose integer
                # weights would be far too large to convert to float.
                r = random.random() * cumdist[-1]
            next_word = choices[bisect.bisect(cumdist, r)]
            yield next_word
            state = tuple(state[1:]) + (next_word,)
            remaining -= 1

        # No final END check is needed: the last transition was admitted
        # only because level 0 recorded an END edge from the new state.

    def walk_with_length(self, length, init_state=None):
        """
        Return a list of exactly `length` items representing a single run
        of the Markov model. See `gen_with_length` for the sampling
        semantics; raises `UnreachableLengthError` for lengths no run can
        have.
        """
        return list(self.gen_with_length(length, init_state))

    def clear_length_cache(self):
        """
        Release the dynamic-programming tables and adjacency indexes built
        for length-conditioned sampling. The chain's trained model itself
        is untouched; the indexes are rebuilt lazily on the next
        `walk_with_length` / `gen_with_length` call. Useful after sampling
        an unusually long run, whose table dominates the cache.
        """
        self._length_levels = None
        self._adjacency = None
        self._predecessor_cache = None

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
