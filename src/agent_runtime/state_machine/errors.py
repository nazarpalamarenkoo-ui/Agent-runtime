from collections.abc import Iterable
from enum import StrEnum


class StateMachineError(Exception):
    """Base class for all state machine errors."""


class TableDefinitionError(StateMachineError):
    pass

class IntentOpen(StateMachineError):
    """Occurs when attempting to perform a transition that is blocked by an open tool intent."""


class MissingTransitionData(StateMachineError):
    """Occurs when required contract data has not been provided to execute the transfer."""
    
class InvalidTransition(StateMachineError):
    machine: str
    current: StrEnum
    trigger: StrEnum
    allowed: frozenset[StrEnum]

    def __init__(
        self,
        *,
        machine: str,
        current: StrEnum,
        trigger: StrEnum,
        allowed: Iterable[StrEnum],
    ) -> None:
        self.machine = machine
        self.current = current
        self.trigger = trigger
        self.allowed = frozenset(allowed)

        if self.allowed:
            sorted_allowed = sorted(item.value for item in self.allowed)
            allowed_str = f"[{', '.join(sorted_allowed)}]"
        else:
            allowed_str = "none"

        message = (
            f"{machine}: trigger '{trigger.value}' is not allowed in "
            f"state '{current.value}'; allowed: {allowed_str}"
        )
        super().__init__(message)