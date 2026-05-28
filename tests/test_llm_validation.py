"""
TDD tests for the LLM validation experiment (Gap 1 — real LLM component).

Tests are written BEFORE implementation. All will fail (ImportError) until
run_llm_validation.py is implemented.
"""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Tests for prompt builder
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    def test_prompt_builder_returns_nonempty_string(self):
        from experiments.run_llm_validation import build_prompt
        result = build_prompt("Intuit", "companyCEO", "Brad Smith")
        assert isinstance(result, str)
        assert len(result) > 20

    def test_prompt_contains_triple_terms(self):
        from experiments.run_llm_validation import build_prompt
        result = build_prompt("Intuit", "companyCEO", "Brad Smith")
        assert "Intuit" in result
        assert "Brad Smith" in result

    def test_prompt_asks_for_float(self):
        from experiments.run_llm_validation import build_prompt
        result = build_prompt("Paris", "capitalOf", "France")
        # Prompt must instruct the model to output a float
        assert any(kw in result.lower() for kw in ("0.0", "1.0", "float", "confidence", "0 to 1", "0.0 to 1.0"))


# ---------------------------------------------------------------------------
# Tests for float response parser
# ---------------------------------------------------------------------------

class TestParseFloatResponse:
    def test_parse_float_response_handles_valid_float(self):
        from experiments.run_llm_validation import parse_float_response
        assert parse_float_response("0.85") == pytest.approx(0.85)

    def test_parse_float_response_handles_float_in_prose(self):
        from experiments.run_llm_validation import parse_float_response
        # Model often wraps the float in a sentence
        result = parse_float_response("I would rate this as 0.72 confidence.")
        assert result == pytest.approx(0.72)

    def test_parse_float_response_returns_fallback_on_garbage(self):
        from experiments.run_llm_validation import parse_float_response
        result = parse_float_response("I cannot determine this.")
        assert result == pytest.approx(0.5)

    def test_parse_float_response_clamps_to_unit_interval(self):
        from experiments.run_llm_validation import parse_float_response
        # Model may output 95 instead of 0.95 — treat as 0.95 or clamp to 1.0
        result = parse_float_response("95")
        assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# Tests for triple extraction from NELL rows
# ---------------------------------------------------------------------------

class TestExtractTripleText:
    def test_extract_readable_names_from_nell_belief_row(self):
        from experiments.run_llm_validation import extract_triple_text
        row = {
            "entity": "concept:biotechcompany:intuit",
            "relation": "concept:companyceo",
            "value": "concept:ceo:brad_smith",
            "entity_label": 'MBL-Iter%3A...',
            "value_label": '"Brad Smith" "brad smith"',
        }
        entity, relation, value = extract_triple_text(row)
        assert "intuit" in entity.lower()
        assert "brad" in value.lower() or "smith" in value.lower()
        assert len(relation) > 0

    def test_extract_readable_names_from_nell_candidate_row(self):
        from experiments.run_llm_validation import extract_triple_text
        row = {
            "entity": "concept:company:limited_brands",
            "relation": "candidate:concept:organizationleadbyperson",
            "value": "concept:ceo:leslie_wexner",
            "entity_label": '"limited brands" "Limited Brands"',
            "value_label": '"Leslie Wexner" "Leslie-Wexner"',
        }
        entity, relation, value = extract_triple_text(row)
        assert "limited" in entity.lower() or "brands" in entity.lower()
        assert "leslie" in value.lower() or "wexner" in value.lower()
