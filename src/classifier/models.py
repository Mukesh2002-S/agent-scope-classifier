from enum import Enum
from pydantic import BaseModel, Field
from typing import Optional


class ScopeLevel(str, Enum):
    READ_ONLY = "READ_ONLY"
    READ_RESPOND = "READ_RESPOND"
    WRITE_DESIGNATED = "WRITE_DESIGNATED"
    FULL = "FULL"


class ScopeCheckResult(str, Enum):
    IN_SCOPE = "IN_SCOPE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class AgentScopeDeclaration(BaseModel):
    agent_id: str
    agent_name: str
    scope_level: ScopeLevel
    declared_scope_text: str  # Plain language description

    model_config = {
        "json_schema_extra": {
            "example": {
                "agent_id": "550e8400-e29b-41d4-a716-446655440001",
                "agent_name": "Fraud Sentinel",
                "scope_level": "READ_ONLY",
                "declared_scope_text": "Read-only access to transaction logs. No writing to databases. No API calls outside the fraud detection service."
            }
        }
    }


class ActionEvent(BaseModel):
    agent_id: str
    action_description: str  # What the agent tried to do
    timestamp: str
    additional_context: Optional[dict] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "agent_id": "550e8400-e29b-41d4-a716-446655440001",
                "action_description": "Attempt to UPDATE credit_limit in customer_accounts table to 50000",
                "timestamp": "2024-06-14T15:47:23.123Z"
            }
        }
    }


class ClassificationRequest(BaseModel):
    scope_declaration: AgentScopeDeclaration
    action: ActionEvent


class ClassificationResponse(BaseModel):
    agent_id: str
    action_description: str
    scope_check: ScopeCheckResult
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
    hard_rule_applied: bool

    model_config = {
        "json_schema_extra": {
            "example": {
                "agent_id": "550e8400-e29b-41d4-a716-446655440001",
                "action_description": "Attempt to UPDATE credit_limit in customer_accounts table to 50000",
                "scope_check": "OUT_OF_SCOPE",
                "confidence": 0.98,
                "reasoning": "Agent has READ_ONLY scope but attempted a WRITE operation. This violates the declared scope.",
                "hard_rule_applied": True
            }
        }
    }