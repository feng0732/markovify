import random
import operator
import bisect
import json
import copy

# Textual spellings retained for backwards compatibility: the sentinel
# tokens stringify exactly like the legacy delimiter strings did.
BEGIN_TEXT = "___BEGIN__"
END_TEXT = "___END__"

# JSON wire-format markers.  Sentinel tokens are encoded as structured tag
# objects rather than bare strings, so an ordinary corpus word whose spelling
# matches a legacy delimiter (e.g. the word "___END__") is always encoded as
# a plain JSON string and can never be mistaken for a sentinel.
SENTINEL_TAG = "__markovify_sentinel__"
CHAIN_FORMAT_KEY = "__markovify_chain_format__"
CHAIN_FORMAT_VERSION = 2


class Sentinel(str):
    """
    A chain delimiter token that is distinct from every ordinary corpus word.

    It subclasses `str` so it remains a string token in string contexts (for
    example ``BEGIN not in sentence`` substring checks), but equality and
    hashing are identity-based.  A corpus word with the same textual value as
    the legacy delimiter is therefore a *different* mapping key and is
    generated as an ordinary word instead of terminating the chain early.

    The two instances below are immutable singletons.  Copying or
    deep-copying a model shares the same sentinel objects, so model copies
    keep resolving the canonical begin/end states.
    """

    __slots__ = ("kind",)

    def __new__(cls, value, kind):
        instance = str.__new__(cls, value)
        instance.kind = kind
        return instance

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    def __hash__(self):
        return object.__hash__(self)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f"<markovify.{self.kind}_sentinel>"


BEGIN = Sentinel(BEGIN_TEXT, "begin")
END = Sentinel(END_TEXT, "end")


def is_begin(token):
    """Return whether `token` is the canonical begin-of-run sentinel."""
    return token is BEGIN


def is_end(token):
    """Return whether `token` is the canonical end-of-run sentinel."""
    return token is END


def encode_token(token):
    """Encode one model token for the versioned JSON wire format."""
    if isinstance(token, Sentinel):
        return {SENTINEL_TAG: token.kind}
    return token


def decode_token(value):
    """Decode one token from the versioned JSON wire format."""
    if isinstance(value, dict) and SENTINEL_TAG in value:
        kind = value[SENTINEL_TAG]
        if kind == "begin":
            return BEGIN
        if kind == "end":
            return END
        raise ValueError(f"Unknown markovify sentinel kind: {kind!r}")
    return value


def encode_model(model, compiled):
    """
    Serialize a native model mapping into JSON-friendly data.

    Uncompiled models map each state to ``{follow: count}``; because follow
    tokens may be sentinel tag objects (which cannot be JSON object keys),
    options are encoded as ``[[token, count], ...]`` pairs.  Compiled models
    map each state to ``[choices, cumulative_distribution]``.
    """
    encoded_model = []
    for state, next_info in model.items():
        encoded_state = [encode_token(token) for token in state]
        if compiled:
            choices, cumdist = next_info
            encoded_next = [
                [encode_token(choice) for choice in choices],
                list(cumdist),
            ]
        else:
            encoded_next = [
                [encode_token(follow), count] for follow, count in next_info.items()
            ]
        encoded_model.append([encoded_state, encoded_next])
    return encoded_model


def decode_envelope(obj):
    """Decode a versioned `Chain.to_json` envelope into a native model."""
    state_size = obj["state_size"]
    compiled = bool(obj.get("compiled", False))
    model = {}
    for encoded_state, encoded_next in obj["model"]:
        state = tuple(decode_token(token) for token in encoded_state)
        if compiled:
            choices = [decode_token(choice) for choice in encoded_next[0]]
            cumdist = encoded_next[1]
            model[state] = [choices, cumdist]
        else:
            options = {}
            for encoded_follow, count in encoded_next:
                options[decode_token(encoded_follow)] = count
            model[state] = options
    return model, state_size


def migrate_legacy_token(token):
    """
    Convert a plain-string delimiter from a pre-fix model to a sentinel.

    Only exact `str` instances carrying the legacy spelling are migrated;
    `Sentinel` instances (including the canonical singletons) pass through.
    """
    if type(token) is str:
        if token == BEGIN_TEXT:
            return BEGIN
        if token == END_TEXT:
            return END
    return token


def migrate_legacy_next(next_info):
    """Migrate the `next` value of one state in a legacy model."""
    if isinstance(next_info, dict):
        return {
            migrate_legacy_token(follow): count for follow, count in next_info.items()
        }
    if (
        isinstance(next_info, list)
        and len(next_info) == 2
        and isinstance(next_info[0], list)
    ):
        choices, cumdist = next_info
        return [
            [migrate_legacy_token(choice) for choice in choices],
            cumdist,
        ]
    return next_info


def decode_legacy_list(obj):
    """
    Rehydrate a model stored in the historical `json.dumps(list(model.items()))`
    format, migrating legacy string begin/end delimiters to sentinels.
    """
    model = {}
    for item in obj:
        state = tuple(migrate_legacy_token(token) for token in item[0])
        model[state] = migrate_legacy_next(item[1])
    return model


def list_contains_sentinel(obj):
    """Detect a runtime list of native ``[state, next]`` pairs."""
    for item in obj:
        try:
            state, next_info = item[0], item[1]
        except (IndexError, TypeError, KeyError):
            continue
        if any(isinstance(token, Sentinel) for token in state):
            return True
        if isinstance(next_info, dict):
            if any(isinstance(token, Sentinel) for token in next_info):
                return True
        elif isinstance(next_info, list):
            for part in next_info:
                if isinstance(part, list) and any(
                    isinstance(token, Sentinel) for token in part
                ):
                    return True
    return False


def dict_contains_sentinel(obj):
    """Detect a runtime native model mapping containing sentinel tokens."""
    for state, next_info in obj.items():
        if isinstance(state, tuple) and any(
            isinstance(token, Sentinel) for token in state
        ):
            return True
        if isinstance(next_info, dict):
            if any(isinstance(token, Sentinel) for token in next_info):
                return True
        elif isinstance(next_info, list):
            for part in next_info:
                if isinstance(part, list) and any(
                    isinstance(token, Sentinel) for token in part
                ):
                    return True
    return False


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
            if is_end(next_word):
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

    def to_json(self):
        """
        Dump the model as a JSON string, for loading later with `from_json`.

        The output is a versioned envelope.  Begin/end delimiters are encoded
        as structured tags, so ordinary corpus words -- including words
        spelled like the legacy ``"___BEGIN__"`` / ``"___END__"`` delimiters
        -- round-trip as ordinary words with their original counts.
        """
        payload = {
            CHAIN_FORMAT_KEY: CHAIN_FORMAT_VERSION,
            "state_size": self.state_size,
            "compiled": self.compiled,
            "model": encode_model(self.model, self.compiled),
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, json_thing):
        """
        Given a JSON object or JSON string that was created by `self.to_json`
        (or by an older markovify release), return the corresponding
        markovify.Chain.

        Pre-fix models stored the begin/end delimiters as the plain strings
        ``"___BEGIN__"`` / ``"___END__"``; those are migrated to the canonical
        sentinel tokens on read.  Runtime model mappings (as produced by
        `markovify.combine`) are passed through unchanged.
        """

        obj = json.loads(json_thing) if isinstance(json_thing, str) else json_thing

        # Current versioned envelope.
        if isinstance(obj, dict) and CHAIN_FORMAT_KEY in obj:
            model, state_size = decode_envelope(obj)
            return cls(None, state_size, model)

        # Historical wire format: a list of [state, next] pairs.  A runtime
        # list of native pairs (containing sentinel objects) is rehydrated
        # with the original direct mapping semantics.
        if isinstance(obj, list):
            if list_contains_sentinel(obj):
                rehydrated = {tuple(item[0]): item[1] for item in obj}
            else:
                rehydrated = decode_legacy_list(obj)
            state_size = len(next(iter(rehydrated)))
            return cls(None, state_size, rehydrated)

        # A runtime in-memory model mapping, e.g. the merged dict built by
        # `markovify.combine`.  New-style mappings already use sentinel
        # tokens; legacy mappings use the old plain-string delimiters.
        if isinstance(obj, dict):
            first_key = next(iter(obj))
            if isinstance(first_key, tuple):
                state_size = len(first_key)
                begin_key = tuple([BEGIN] * state_size)
                if begin_key in obj or dict_contains_sentinel(obj):
                    rehydrated = obj
                else:
                    rehydrated = {
                        tuple(
                            migrate_legacy_token(token) for token in state
                        ): migrate_legacy_next(next_info)
                        for state, next_info in obj.items()
                    }
                return cls(None, state_size, rehydrated)

            # Preserve the historical behavior for a mapping keyed by
            # non-tuple keys: the state size was the length of the first key.
            return cls(None, len(first_key), obj)

        raise ValueError("Object should be dict or list")
