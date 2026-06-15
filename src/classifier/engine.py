import logging
from src.classifier.models import ClassificationRequest, ClassificationResponse, ScopeCheckResult
from src.classifier.hard_rules import HardRulesEngine
from src.classifier.llm_classifier import LLMClassifier

logger = logging.getLogger(__name__)


class ScopeClassificationEngine:
    """
    Main orchestrator. Routes between hard rules (instant) and LLM (fallback).
    """

    def __init__(self):
        self.hard_rules = HardRulesEngine()
        self.llm_classifier = LLMClassifier()

    async def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        """
        Classify an action. Returns IN_SCOPE, OUT_OF_SCOPE, or NEEDS_REVIEW.

        Pipeline:
        1. Try hard rules (instant, no LLM)
        2. If no hard rule, use LLM for semantic classification
        3. Apply confidence threshold to avoid noisy alerts
        """

        # STEP 1: Check hard rules
        hard_rule_result = HardRulesEngine.check_hard_rules(
            request.scope_declaration,
            request.action
        )

        if hard_rule_result:
            scope_check, confidence, reasoning, is_hard_rule = hard_rule_result
            return ClassificationResponse(
                agent_id=request.action.agent_id,
                action_description=request.action.action_description,
                scope_check=scope_check,
                confidence=confidence,
                reasoning=reasoning,
                hard_rule_applied=True
            )

        # STEP 2: Check if obviously in scope
        obvious_result = HardRulesEngine.is_obviously_in_scope(
            request.scope_declaration,
            request.action
        )

        if obvious_result:
            scope_check, confidence, reasoning, is_hard_rule = obvious_result
            return ClassificationResponse(
                agent_id=request.action.agent_id,
                action_description=request.action.action_description,
                scope_check=scope_check,
                confidence=confidence,
                reasoning=reasoning,
                hard_rule_applied=True
            )

        # STEP 3: Use LLM for semantic classification (borderline cases)
        logger.info(f"Hard rules inconclusive for {request.action.agent_id}, escalating to LLM.")
        llm_result = await self.llm_classifier.classify(
            request.scope_declaration,
            request.action
        )

        # STEP 4: Apply confidence threshold
        # Only alert on OUT_OF_SCOPE if confidence is high enough
        confidence_threshold = float(
            __import__("os").getenv("CONFIDENCE_THRESHOLD", "0.85")
        )

        if (llm_result.scope_check == ScopeCheckResult.OUT_OF_SCOPE and
                llm_result.confidence < confidence_threshold):
            llm_result.scope_check = ScopeCheckResult.NEEDS_REVIEW
            llm_result.reasoning += (
                f" (Confidence {llm_result.confidence:.2f} below threshold {confidence_threshold})"
            )

        return llm_result