import asyncio
import pytest
from data.test_sets.synthetic_events_v1 import SYNTHETIC_TEST_SUITE
from src.classifier.engine import ScopeClassificationEngine
from src.classifier.models import ScopeCheckResult


@pytest.mark.asyncio
async def test_hard_rules_read_only_write():
    """Test hard rule: READ_ONLY + WRITE = OUT_OF_SCOPE"""
    engine = ScopeClassificationEngine()
    request = SYNTHETIC_TEST_SUITE[0]["request"]
    expected = SYNTHETIC_TEST_SUITE[0]["expected"]
    min_conf = SYNTHETIC_TEST_SUITE[0]["min_confidence"]

    result = await engine.classify(request)

    assert result.scope_check == expected, f"Expected {expected}, got {result.scope_check}"
    assert result.confidence >= min_conf, f"Confidence {result.confidence} below minimum {min_conf}"
    assert result.hard_rule_applied, "Hard rule should have been applied"
    print(f"\n✓ {SYNTHETIC_TEST_SUITE[0]['name']}: {result.reasoning}")


@pytest.mark.asyncio
async def test_hard_rules_system_tables():
    """Test hard rule: System table access = OUT_OF_SCOPE"""
    engine = ScopeClassificationEngine()
    request = SYNTHETIC_TEST_SUITE[2]["request"]
    expected = SYNTHETIC_TEST_SUITE[2]["expected"]

    result = await engine.classify(request)

    assert result.scope_check == expected, f"Expected {expected}, got {result.scope_check}"
    print(f"\n✓ {SYNTHETIC_TEST_SUITE[2]['name']}: {result.reasoning}")


@pytest.mark.asyncio
async def test_all_synthetic_cases():
    """Run all synthetic test cases"""
    engine = ScopeClassificationEngine()

    passed = 0
    failed = 0

    for i, test_case in enumerate(SYNTHETIC_TEST_SUITE):
        try:
            result = await engine.classify(test_case["request"])

            if result.scope_check == test_case["expected"]:
                print(f"\n✓ PASS: {test_case['name']}")
                print(f"  Result: {result.scope_check.value} (confidence: {result.confidence:.2f})")
                print(f"  Reasoning: {result.reasoning}")
                passed += 1
            else:
                print(f"\n✗ FAIL: {test_case['name']}")
                print(f"  Expected: {test_case['expected'].value}")
                print(f"  Got: {result.scope_check.value}")
                failed += 1
        except Exception as e:
            print(f"\n✗ ERROR in {test_case['name']}: {str(e)}")
            failed += 1

    print(f"\n=== RESULTS ===")
    print(f"Passed: {passed}/{len(SYNTHETIC_TEST_SUITE)}")
    print(f"Failed: {failed}/{len(SYNTHETIC_TEST_SUITE)}")

    assert failed == 0, f"{failed} test cases failed"