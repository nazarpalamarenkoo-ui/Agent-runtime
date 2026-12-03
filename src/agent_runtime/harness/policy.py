from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import jsonschema

from jsonschema.exceptions import SchemaError, ValidationError
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.tools import ToolDescriptor


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    denial_error: StructuredError | None = None
    requires_approval: bool = False


class ToolPolicy(Protocol):
    def authorize(
        self,
        tool: str,
        operation: str,
        arguments: Mapping[str, Any],
        allowed_tools: tuple[AllowedTool, ...],
        descriptors: Mapping[str, ToolDescriptor] | None = None,
        descriptor: ToolDescriptor | None = None,
    ) -> PolicyDecision:
        ...


class DefaultPolicyV0:
    def authorize(
        self,
        tool: str,
        operation: str,
        arguments: Mapping[str, Any],
        allowed_tools: tuple[AllowedTool, ...],
        descriptors: Mapping[str, ToolDescriptor] | None = None,
        descriptor: ToolDescriptor | None = None,
    ) -> PolicyDecision:
        desc = descriptor
        if desc is None and descriptors is not None:
            desc = descriptors.get(f"{tool}.{operation}") or descriptors.get(tool)

        if desc is None:
            err = StructuredError.create(
                code=ErrorCode.policy_denied,
                message=f"Access denied: tool '{tool}' with operation '{operation}' is not registered.",
            )
            return PolicyDecision(allowed=False, denial_error=err)

        tool_decl = next((at for at in allowed_tools if at.tool == tool), None)
        if tool_decl is None:
            err = StructuredError.create(
                code=ErrorCode.policy_denied,
                message=f"Access denied: tool '{tool}' is not in agent's allowed_tools.",
            )
            return PolicyDecision(allowed=False, denial_error=err)

        if operation not in tool_decl.operations:
            err = StructuredError.create(
                code=ErrorCode.policy_denied,
                message=f"Access denied: operation '{operation}' is not permitted for tool '{tool}'. Allowed: {list(tool_decl.operations)}",
            )
            return PolicyDecision(allowed=False, denial_error=err)

        requires_approval = desc.effect in (ToolEffect.write, ToolEffect.destructive)

        if desc.parameters_schema:
            try:
                jsonschema.validate(instance=dict(arguments), schema=dict(desc.parameters_schema))
            except SchemaError as s_err:
                err = StructuredError.create(
                    code=ErrorCode.policy_denied,
                    message=f"Policy denied: tool descriptor parameters_schema is invalid: {s_err.message}",
                )
                return PolicyDecision(allowed=False, denial_error=err)
            except ValidationError as v_err:
                err = StructuredError.create(
                    code=ErrorCode.policy_denied,
                    message=f"Access denied: arguments for '{tool}.{operation}' violate schema: {v_err.message}",
                )
                return PolicyDecision(allowed=False, denial_error=err)

        return PolicyDecision(allowed=True, denial_error=None, requires_approval=requires_approval)