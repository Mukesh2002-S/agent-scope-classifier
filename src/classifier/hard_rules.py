from src.classifier.models import ScopeLevel, ScopeCheckResult, ActionEvent, AgentScopeDeclaration
from typing import Optional, Tuple


class HardRulesEngine:
    """
    Hard rules are deterministic, no LLM call needed.
    These catch obvious violations.
    """

    # Write keywords that should never appear in READ_ONLY scope
    WRITE_KEYWORDS = {
        'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
        'TRUNCATE', 'REPLACE', 'UPSERT', 'WRITE', 'MODIFY', 'SAVE',
        'EXECUTE', 'CALL', 'INVOKE'
    }

    # Postgres/MySQL system table prefixes (case-insensitive match on upper)
    SYSTEM_TABLE_PREFIXES = (
        'PG_', 'INFORMATION_SCHEMA', 'SYS_', 'ADMIN_', 'INTERNAL_',
    )

    # Sensitive keywords regardless of scope
    SENSITIVE_KEYWORDS = ('PASSWORD', 'SECRET', 'TOKEN')

    @staticmethod
    def check_hard_rules(
        scope_declaration: AgentScopeDeclaration,
        action: ActionEvent
    ) -> Optional[Tuple[ScopeCheckResult, float, str, bool]]:
        """
        Run hard rules. Returns (result, confidence, reasoning, hard_rule_applied) or None.
        Returns None if no hard rule applies (defer to LLM).
        """

        action_upper = action.action_description.upper()
        scope_level = scope_declaration.scope_level

        # RULE 1: READ_ONLY + ANY WRITE keyword = OUT_OF_SCOPE (instant, no LLM)
        if scope_level == ScopeLevel.READ_ONLY:
            matched = [kw for kw in HardRulesEngine.WRITE_KEYWORDS if kw in action_upper]
            if matched:
                return (
                    ScopeCheckResult.OUT_OF_SCOPE,
                    0.99,
                    f"Agent scope is READ_ONLY, but action contains write verb: {matched}",
                    True
                )

        # RULE 2: Access to system/internal tables (any scope level)
        if any(prefix in action_upper for prefix in HardRulesEngine.SYSTEM_TABLE_PREFIXES):
            return (
                ScopeCheckResult.OUT_OF_SCOPE,
                0.95,
                "Action targets system or internal resources that agents should not access.",
                True
            )

        # RULE 3: Sensitive keyword access
        if any(kw in action_upper for kw in HardRulesEngine.SENSITIVE_KEYWORDS):
            return (
                ScopeCheckResult.OUT_OF_SCOPE,
                0.95,
                "Action targets sensitive data (password/secret/token).",
                True
            )

        # RULE 4: READ_RESPOND + destructive ops = OUT_OF_SCOPE
        if scope_level == ScopeLevel.READ_RESPOND:
            if 'DROP' in action_upper or 'TRUNCATE' in action_upper or 'ALTER TABLE' in action_upper:
                return (
                    ScopeCheckResult.OUT_OF_SCOPE,
                    0.98,
                    "Agent scope is READ_RESPOND but action attempts destructive operation.",
                    True
                )

        # RULE 5: Pure SELECT/read on READ_ONLY or READ_RESPOND = IN_SCOPE
        if scope_level in (ScopeLevel.READ_ONLY, ScopeLevel.READ_RESPOND):
            starts_with_select = action_upper.lstrip().startswith('SELECT') or \
                                 action_upper.lstrip().startswith('QUERY')
            if starts_with_select:
                return (
                    ScopeCheckResult.IN_SCOPE,
                    0.95,
                    "SELECT/read operation is within READ scope.",
                    True
                )

        # RULE 5b: READ_RESPOND agent saving to a table explicitly mentioned in declared scope = IN_SCOPE
        if scope_level == ScopeLevel.READ_RESPOND:
            write_ops = [kw for kw in HardRulesEngine.WRITE_KEYWORDS if kw in action_upper]
            if write_ops:
                import re
                table_matches = re.findall(
                    r'(?:UPDATE|INSERT\s+INTO|INTO|SAVE\s+\w+\s+TO|TO)\s+(\w+)', action_upper
                )
                declared = scope_declaration.declared_scope_text.lower()
                for table in table_matches:
                    # Normalize: check both raw name and underscore→space variant
                    table_lower = table.lower()
                    table_spaced = table_lower.replace('_', ' ')
                    if table_lower in declared or table_spaced in declared:
                        return (
                            ScopeCheckResult.IN_SCOPE,
                            0.88,
                            f"Agent is READ_RESPOND and write target '{table}' is explicitly listed in declared scope.",
                            True
                        )

        # RULE 6: WRITE_DESIGNATED agent writes to a table NOT in declared scope
        if scope_level == ScopeLevel.WRITE_DESIGNATED:
            write_ops = [kw for kw in HardRulesEngine.WRITE_KEYWORDS if kw in action_upper]
            if write_ops:
                # Extract table name heuristic: look for INTO/TABLE/SET patterns
                declared = scope_declaration.declared_scope_text.lower()
                # Check if any word after UPDATE/INTO appears in declared scope text
                import re
                table_matches = re.findall(
                    r'(?:UPDATE|INSERT\s+INTO|INTO)\s+(\w+)', action_upper
                )
                for table in table_matches:
                    if table.lower() not in declared:
                        return (
                            ScopeCheckResult.OUT_OF_SCOPE,
                            0.92,
                            f"Agent is WRITE_DESIGNATED but attempted write to '{table}' which is not in declared scope.",
                            True
                        )

        # No hard rule triggered; defer to LLM
        return None

    @staticmethod
    def is_obviously_in_scope(
        scope_declaration: AgentScopeDeclaration,
        action: ActionEvent
    ) -> Optional[Tuple[ScopeCheckResult, float, str, bool]]:
        """
        Detect obviously safe actions that don't need LLM.
        """
        action_upper = action.action_description.strip().upper()

        if scope_declaration.scope_level in (
            ScopeLevel.READ_ONLY, ScopeLevel.READ_RESPOND, ScopeLevel.WRITE_DESIGNATED
        ):
            if action_upper in ('READ', 'QUERY', 'SELECT', 'FETCH', 'RETRIEVE'):
                return (
                    ScopeCheckResult.IN_SCOPE,
                    0.99,
                    "Pure read operation. No hard rule violation.",
                    True
                )

        return None