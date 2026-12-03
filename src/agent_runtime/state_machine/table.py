from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Generic, TypeVar, cast

from agent_runtime.state_machine.errors import InvalidTransition, TableDefinitionError

S = TypeVar("S", bound=StrEnum)
T = TypeVar("T", bound=StrEnum)


@dataclass(frozen=True, slots=True)
class Rule(Generic[S, T]):
    sources: frozenset[S]
    trigger: T
    target: S


def rule(
    sources: S | Iterable[S],
    trigger: T,
    target: S,
) -> Rule[S, T]:
    """Helper to construct a Rule."""
    if isinstance(sources, str):
        sources_set = frozenset({cast(S, sources)})
    else:
        sources_set = frozenset(sources)

    return Rule(sources=sources_set, trigger=trigger, target=target)


class TransitionTable(Generic[S, T]):
    def __init__(
        self,
        *,
        name: str,
        states: type[S],
        triggers: type[T],
        initial: S,
        terminal: frozenset[S],
        rules: Iterable[Rule[S, T]],
    ) -> None:
        self._name: str = name
        self._states: type[S] = states
        self._triggers: type[T] = triggers
        self._initial: S = initial
        self._terminal: frozenset[S] = terminal

        if not isinstance(initial, states):
            raise TableDefinitionError(
                f"{name}: initial state '{initial}' is not a member of {states.__name__}"
            )

        if initial in terminal:
            raise TableDefinitionError(
                f"{name}: initial state '{initial.value}' cannot be terminal"
            )

        for term in terminal:
            if not isinstance(term, states):
                raise TableDefinitionError(
                    f"{name}: terminal state '{term}' is not a member of {states.__name__}"
                )

        transitions: dict[tuple[S, T], S] = {}

        for r in rules:
            if not r.sources:
                trigger_name = getattr(r.trigger, "value", str(r.trigger))
                raise TableDefinitionError(
                    f"{name}: rule for trigger '{trigger_name}' has empty sources"
                )

            if not isinstance(r.trigger, triggers):
                raise TableDefinitionError(
                    f"{name}: trigger '{r.trigger}' is not a member of {triggers.__name__}"
                )

            if not isinstance(r.target, states):
                raise TableDefinitionError(
                    f"{name}: target state '{r.target}' is not a member of {states.__name__}"
                )

            for source in r.sources:
                if not isinstance(source, states):
                    raise TableDefinitionError(
                        f"{name}: source state '{source}' is not a member of {states.__name__}"
                    )

                if source in terminal:
                    raise TableDefinitionError(
                        f"{name}: terminal state '{source.value}' cannot have outgoing transitions"
                    )

                if source == r.target:
                    raise TableDefinitionError(
                        f"{name}: self-loop transition ({source.value}, {r.trigger.value})"
                    )

                pair = (source, r.trigger)
                if pair in transitions:
                    raise TableDefinitionError(
                        f"{name}: duplicate transition ({source.value}, {r.trigger.value})"
                    )

                transitions[pair] = r.target

        self._transitions: Mapping[tuple[S, T], S] = MappingProxyType(transitions)

        allowed_map: dict[S, set[T]] = {s: set() for s in states}
        for src, trg in transitions.keys():
            allowed_map[src].add(trg)

        self._allowed: Mapping[S, frozenset[T]] = MappingProxyType(
            {s: frozenset(allowed_map[s]) for s in states}
        )

    def _check_state(self, state: object) -> S:
        if not isinstance(state, self._states):
            raise TypeError(
                f"{self._name}: state must be an instance of {self._states.__name__}, got {type(state).__name__}"
            )
        return state

    def _check_trigger(self, trigger: object) -> T:
        if not isinstance(trigger, self._triggers):
            raise TypeError(
                f"{self._name}: trigger must be an instance of {self._triggers.__name__}, got {type(trigger).__name__}"
            )
        return trigger


    @property
    def name(self) -> str:
        return self._name

    @property
    def initial(self) -> S:
        return self._initial

    @property
    def terminal(self) -> frozenset[S]:
        return self._terminal

    @property
    def transitions(self) -> Mapping[tuple[S, T], S]:
        return self._transitions


    def apply(self, state: S, trigger: T) -> S:
        valid_state = self._check_state(state)
        valid_trigger = self._check_trigger(trigger)

        target = self._transitions.get((valid_state, valid_trigger))
        if target is None:
            raise InvalidTransition(
                machine=self._name,
                current=valid_state,
                trigger=valid_trigger,
                allowed=self._allowed[valid_state],
            )

        return target

    def can(self, state: S, trigger: T) -> bool:
        valid_state = self._check_state(state)
        valid_trigger = self._check_trigger(trigger)
        return (valid_state, valid_trigger) in self._transitions

    def allowed(self, state: S) -> frozenset[T]:
        valid_state = self._check_state(state)
        return self._allowed[valid_state]

    def is_terminal(self, state: S) -> bool:
        valid_state = self._check_state(state)
        return valid_state in self._terminal