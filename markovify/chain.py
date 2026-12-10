import random
import operator
import bisect
import json
import copy
import math

BEGIN = "___BEGIN__"
END = "___END__"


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


def _solve_linear(matrix, rhs):
    """
    Solve `matrix . x = rhs` for a square, nonsingular matrix, using Gaussian
    elimination with partial pivoting. Pure Python, so no extra dependencies;
    intended for the (typically small) systems arising in `expected_statistics`.
    """
    n = len(matrix)
    a = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if a[piv][col] == 0:
            raise ValueError("Matrix is singular; cannot solve linear system.")
        a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            if factor == 0:
                continue
            for c in range(col, n + 1):
                a[r][c] -= factor * a[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = a[i][n]
        for j in range(i + 1, n):
            s -= a[i][j] * x[j]
        x[i] = s / a[i][i]
    return x


# Components of at most this many states are solved with exact dense
# Gaussian elimination; larger ones use iterative sweeps.
_DENSE_SOLVE_MAX = 128
_ITERATION_TOL = 1e-12
_ITERATION_MAX = 100000


def _solve_sparse_fixed_point(unknowns, dependencies, base):
    """
    Solve the linear fixed-point system

        x(n) = base(n) + sum_{(m, c) in dependencies(n)} c * x(m)

    for `n` in `unknowns`, where `dependencies(n)` yields (m, coefficient)
    pairs with `m` also in `unknowns`, and `base(n)` folds in every constant
    and every contribution from nodes outside `unknowns`.

    The dependency graph is decomposed into strongly connected components,
    which are solved in reverse topological order (dependencies first).
    Small components are solved exactly with dense Gaussian elimination;
    larger ones use Gauss-Seidel sweeps, which always converge here because
    each component's coefficient block is a transient substochastic matrix
    (an M-matrix system), and which are capped so the computation always
    finishes. Returns a dict mapping each unknown to its value.
    """
    dep_graph = {n: [m for (m, c) in dependencies(n) if c != 0] for n in unknowns}
    components = _strongly_connected_components(unknowns, dep_graph)

    comp_of = {}
    for i, component in enumerate(components):
        for n in component:
            comp_of[n] = i
    dependents = [[] for _ in components]
    unresolved = [set() for _ in components]
    for n in unknowns:
        for m in dep_graph[n]:
            i, j = comp_of[n], comp_of[m]
            if i != j and j not in unresolved[i]:
                unresolved[i].add(j)
                dependents[j].append(i)
    ready = [i for i in range(len(components)) if not unresolved[i]]
    order = []
    while ready:
        i = ready.pop()
        order.append(i)
        for d in dependents[i]:
            unresolved[d].discard(i)
            if not unresolved[d]:
                ready.append(d)

    x = {}
    for i in order:
        component = components[i]
        k = len(component)
        index = {n: j for j, n in enumerate(component)}
        if k <= _DENSE_SOLVE_MAX:
            matrix = [[0.0] * k for _ in range(k)]
            rhs = [0.0] * k
            for n in component:
                row = index[n]
                matrix[row][row] = 1.0
                r = base(n)
                for m, c in dependencies(n):
                    if c == 0:
                        continue
                    if m in index:
                        matrix[row][index[m]] -= c
                    else:
                        r += c * x[m]
                rhs[row] = r
            if k == 1:
                x[component[0]] = rhs[0] / matrix[0][0]
            else:
                for n, value in zip(component, _solve_linear(matrix, rhs)):
                    x[n] = value
        else:
            const = {}
            local = {}
            for n in component:
                folded = base(n)
                deps = []
                for m, c in dependencies(n):
                    if c == 0:
                        continue
                    if m in index:
                        deps.append((m, c))
                    else:
                        folded += c * x[m]
                const[n] = folded
                local[n] = deps
            for n in component:
                x[n] = const[n]
            for _ in range(_ITERATION_MAX):
                max_change = 0.0
                for n in component:
                    new = const[n]
                    for m, c in local[n]:
                        new += c * x[m]
                    change = abs(new - x[n])
                    if change > max_change:
                        max_change = change
                    x[n] = new
                if max_change < _ITERATION_TOL:
                    break
            else:
                raise RuntimeError(
                    "Iterative solve did not converge after %d sweeps." % _ITERATION_MAX
                )
    return x


def _strongly_connected_components(nodes, successors):
    """
    Tarjan's algorithm (iterative, to avoid recursion limits).
    `successors` maps each node to an iterable of nodes. Returns a list of
    components, each a list of nodes.
    """
    index = {}
    lowlink = {}
    stack = []
    on_stack = set()
    components = []
    counter = [0]

    for root in nodes:
        if root in index:
            continue
        index[root] = lowlink[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack.add(root)
        call_stack = [(root, iter(successors[root]))]
        while call_stack:
            node, it = call_stack[-1]
            descended = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = lowlink[nxt] = counter[0]
                    counter[0] += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, iter(successors[nxt])))
                    descended = True
                    break
                elif nxt in on_stack:
                    if index[nxt] < lowlink[node]:
                        lowlink[node] = index[nxt]
            if descended:
                continue
            call_stack.pop()
            if call_stack:
                parent = call_stack[-1][0]
                if lowlink[node] < lowlink[parent]:
                    lowlink[parent] = lowlink[node]
            if lowlink[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(component)
    return components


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

    def _transition_probabilities(self):
        """
        Normalize the model into a dict mapping each state to a list of
        (follow, probability) pairs. Works identically for uncompiled models
        (dicts of counts) and compiled ones ([words, cumulative_weights]
        pairs), so statistics are consistent before and after `compile`.
        """
        transitions = {}
        for state, next_dict in self.model.items():
            if self.compiled:
                words, cff = next_dict
                total = cff[-1]
                follows = []
                prev = 0
                for word, cum in zip(words, cff):
                    follows.append((word, (cum - prev) / total))
                    prev = cum
            else:
                total = sum(next_dict.values())
                follows = [(word, count / total) for word, count in next_dict.items()]
            transitions[state] = follows
        return transitions

    def expected_statistics(self, init_state=None):
        """
        Compute exact expectation statistics for a run of this chain, without
        sampling. Returns a dict with:

        - "init_state": the state the run starts from.
        - "termination_probability": the probability that a run started from
          `init_state` eventually reaches END.
        - "expected_length": the expected number of items emitted before END.
          `math.inf` if the run has a positive probability of never ending.
        - "expected_word_counts": a dict mapping each item to its expected
          number of occurrences in a single run. Values are `math.inf` for
          items emitted (with positive probability) infinitely often along
          non-terminating branches.
        - "expected_state_visits": a dict mapping each state to its expected
          number of visits, including the initial state. States that can be
          visited infinitely often with positive probability map to
          `math.inf`; states unreachable from `init_state` map to 0.0.
        - "state_termination_probabilities": a dict mapping each state in the
          model to its own probability of eventually reaching END.

        When the chain contains branches that may never terminate, finite and
        infinite expectations are distinguished as described above, and the
        computation itself still finishes: it reduces to graph reachability,
        strongly-connected-component analysis, and linear solves that are
        exact for small components and iterative (with a convergence cap)
        for very large ones.

        `init_state`: the state to start from, as a tuple; defaults to the
        naive BEGIN state, matching `gen` and `walk`.
        """
        init = init_state or (BEGIN,) * self.state_size
        transitions = self._transition_probabilities()
        if init not in transitions:
            raise KeyError("init_state %r is not a state in this model" % (init,))

        # State-to-state transition probabilities, plus the probability of
        # emitting END from each state. (For models built by `build`, every
        # non-END follow lands on a state present in the model; follows
        # pointing outside the model would make `move` fail too, so they are
        # ignored here.)
        state_succ = {}
        end_prob = {}
        for state, follows in transitions.items():
            succ = {}
            prob_end = 0.0
            for follow, prob in follows:
                if prob <= 0:
                    continue
                if follow == END:
                    prob_end += prob
                else:
                    nxt = state[1:] + (follow,)
                    if nxt in transitions:
                        succ[nxt] = succ.get(nxt, 0.0) + prob
            state_succ[state] = succ
            end_prob[state] = prob_end

        all_states = list(transitions.keys())

        # Reverse adjacency, for reachability queries.
        predecessors = {state: [] for state in all_states}
        for state in all_states:
            for nxt in state_succ[state]:
                predecessors[nxt].append(state)

        def reachable_from(sources, adjacency):
            seen = set(sources)
            frontier = list(sources)
            while frontier:
                node = frontier.pop()
                for nxt in adjacency[node]:
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
            return seen

        # States that can reach END (i.e., terminate with probability > 0).
        can_end = reachable_from(
            [s for s in all_states if end_prob[s] > 0], predecessors
        )

        # Recurrent states: members of classes that contain a cycle and are
        # closed, meaning no transition leaves the class — including to END.
        # Once entered, such a class is never left and END is never reached.
        recurrent = set()
        for component in _strongly_connected_components(all_states, state_succ):
            members = set(component)
            closed = all(
                end_prob[state] == 0
                and all(nxt in members for nxt in state_succ[state])
                for state in component
            )
            if not closed:
                continue
            has_cycle = len(component) > 1 or any(
                state in state_succ[state] for state in component
            )
            if has_cycle:
                recurrent.update(members)

        # States that can reach a non-terminating closed class, and therefore
        # terminate with probability strictly less than 1.
        can_loop = reachable_from(recurrent, predecessors)

        # Termination probability for every state. States that cannot reach
        # END get 0; states that cannot reach a non-terminating class get
        # exactly 1; the rest come from an exact solve over a transient
        # (hence nonsingular) substochastic system.
        termination = {}
        for state in all_states:
            if state not in can_end:
                termination[state] = 0.0
            elif state not in can_loop:
                termination[state] = 1.0
        uncertain = [s for s in all_states if s in can_end and s in can_loop]
        if uncertain:
            uncertain_set = set(uncertain)

            def q_dependencies(state):
                return [
                    (nxt, prob)
                    for nxt, prob in state_succ[state].items()
                    if nxt in uncertain_set
                ]

            def q_base(state):
                # Successors outside `uncertain` terminate with probability
                # exactly 1 (in can_end) or exactly 0 (not in can_end).
                return end_prob[state] + sum(
                    prob
                    for nxt, prob in state_succ[state].items()
                    if nxt in can_end and nxt not in can_loop
                )

            termination.update(
                _solve_sparse_fixed_point(uncertain, q_dependencies, q_base)
            )

        # States reachable from the initial state.
        reachable = reachable_from([init], state_succ)

        # Expected number of visits per state. Transient states get finite
        # values from an exact solve; recurrent states reachable from `init`
        # are visited infinitely often with positive probability.
        visits = {}
        transient = [s for s in reachable if s not in recurrent]
        if transient:
            transient_set = set(transient)
            pred_probs = {state: [] for state in transient}
            for state in transient:
                for nxt, prob in state_succ[state].items():
                    if nxt in transient_set:
                        pred_probs[nxt].append((state, prob))

            def e_dependencies(state):
                return pred_probs[state]

            def e_base(state):
                return 1.0 if state == init else 0.0

            visits.update(_solve_sparse_fixed_point(transient, e_dependencies, e_base))
        for state in reachable:
            if state in recurrent:
                visits[state] = math.inf
        for state in all_states:
            if state not in reachable:
                visits[state] = 0.0

        # Expected occurrences per emitted item.
        word_counts = {}
        for state in reachable:
            follows = transitions[state]
            if state in recurrent:
                for follow, prob in follows:
                    if follow != END and prob > 0:
                        word_counts[follow] = math.inf
            else:
                count = visits[state]
                for follow, prob in follows:
                    if follow == END or prob <= 0:
                        continue
                    if word_counts.get(follow, 0.0) != math.inf:
                        word_counts[follow] = (
                            word_counts.get(follow, 0.0) + count * prob
                        )
        for state in all_states:
            if state not in reachable:
                for follow, prob in transitions[state]:
                    if follow != END and follow not in word_counts:
                        word_counts[follow] = 0.0

        # Expected run length: infinite exactly when a non-terminating branch
        # is reachable from the initial state; otherwise the finite sum of
        # per-visit emission probabilities.
        if init in can_loop:
            expected_length = math.inf
        else:
            expected_length = sum(
                visits[state] * (1.0 - end_prob[state]) for state in transient
            )

        return {
            "init_state": init,
            "termination_probability": termination[init],
            "expected_length": expected_length,
            "expected_word_counts": word_counts,
            "expected_state_visits": visits,
            "state_termination_probabilities": termination,
        }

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
