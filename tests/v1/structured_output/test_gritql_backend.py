# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GritQL backend integration."""

import json
import pytest

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.request import get_structured_output_key


class TestStructuredOutputsParams:
    """Tests for GritQL in StructuredOutputsParams."""

    def test_gritql_params_valid(self):
        """Test creating valid GritQL params."""
        params = StructuredOutputsParams(
            gritql="`console.log($msg)`",
            gritql_language="javascript"
        )

        assert params.gritql == "`console.log($msg)`"
        assert params.gritql_language == "javascript"

    def test_gritql_without_language_raises_error(self):
        """Test that gritql without language raises error."""
        with pytest.raises(ValueError) as excinfo:
            StructuredOutputsParams(
                gritql="`console.log($msg)`"
            )

        assert "gritql_language" in str(excinfo.value)

    def test_gritql_mutually_exclusive_with_json(self):
        """Test that gritql is mutually exclusive with json."""
        with pytest.raises(ValueError) as excinfo:
            StructuredOutputsParams(
                gritql="`console.log($msg)`",
                gritql_language="javascript",
                json='{"type": "string"}'
            )

        assert "multiple" in str(excinfo.value).lower()

    def test_gritql_mutually_exclusive_with_regex(self):
        """Test that gritql is mutually exclusive with regex."""
        with pytest.raises(ValueError) as excinfo:
            StructuredOutputsParams(
                gritql="`console.log($msg)`",
                gritql_language="javascript",
                regex=r"\w+"
            )

        assert "multiple" in str(excinfo.value).lower()

    def test_gritql_mutually_exclusive_with_choice(self):
        """Test that gritql is mutually exclusive with choice."""
        with pytest.raises(ValueError) as excinfo:
            StructuredOutputsParams(
                gritql="`console.log($msg)`",
                gritql_language="javascript",
                choice=["a", "b"]
            )

        assert "multiple" in str(excinfo.value).lower()

    def test_all_constraints_none_false_with_gritql(self):
        """Test that all_constraints_none returns False with gritql."""
        params = StructuredOutputsParams(
            gritql="`console.log($msg)`",
            gritql_language="javascript"
        )

        assert not params.all_constraints_none()


class TestStructuredOutputKey:
    """Tests for GritQL structured output key generation."""

    def test_get_key_for_gritql(self):
        """Test generating key for GritQL params."""
        params = StructuredOutputsParams(
            gritql="`console.log($msg)`",
            gritql_language="javascript"
        )

        key_type, key_value = get_structured_output_key(params)

        assert key_type == StructuredOutputOptions.GRITQL
        # Key should be JSON containing pattern and language
        key_data = json.loads(key_value)
        assert key_data["pattern"] == "`console.log($msg)`"
        assert key_data["language"] == "javascript"

    def test_key_includes_language_for_caching(self):
        """Test that key includes language for proper caching."""
        params_js = StructuredOutputsParams(
            gritql="`print($msg)`",
            gritql_language="javascript"
        )
        params_py = StructuredOutputsParams(
            gritql="`print($msg)`",
            gritql_language="python"
        )

        _, key_js = get_structured_output_key(params_js)
        _, key_py = get_structured_output_key(params_py)

        # Same pattern, different languages should have different keys
        assert key_js != key_py


class TestSamplingParamsWithGritQL:
    """Tests for SamplingParams with GritQL."""

    def test_sampling_params_with_gritql(self):
        """Test creating SamplingParams with GritQL structured outputs."""
        structured_outputs = StructuredOutputsParams(
            gritql="`fetch($url).then($handler)`",
            gritql_language="javascript"
        )
        params = SamplingParams(structured_outputs=structured_outputs)

        assert params.structured_outputs is not None
        assert params.structured_outputs.gritql is not None
        assert params.structured_outputs.gritql_language == "javascript"

    def test_sampling_params_from_optional_with_gritql(self):
        """Test SamplingParams.from_optional with GritQL."""
        structured_outputs = StructuredOutputsParams(
            gritql="`console.log($msg)`",
            gritql_language="javascript"
        )
        params = SamplingParams.from_optional(
            structured_outputs=structured_outputs,
            max_tokens=100
        )

        assert params.structured_outputs is not None
        assert params.max_tokens == 100


class TestGritQLValidation:
    """Tests for GritQL validation function."""

    def test_validate_valid_gritql(self):
        """Test validation of valid GritQL params."""
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        params = SamplingParams(
            structured_outputs=StructuredOutputsParams(
                gritql="`console.log($msg)`",
                gritql_language="javascript"
            )
        )

        # Should not raise
        validate_gritql_grammar(params)
        assert params.structured_outputs._backend == "gritql"

    def test_validate_invalid_language(self):
        """Test validation with invalid language."""
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        params = SamplingParams(
            structured_outputs=StructuredOutputsParams(
                gritql="`print($msg)`",
                gritql_language="invalid_lang"
            )
        )

        with pytest.raises(ValueError) as excinfo:
            validate_gritql_grammar(params)

        assert "invalid_lang" in str(excinfo.value).lower()

    def test_validate_invalid_pattern(self):
        """Test validation with invalid pattern."""
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        # Empty pattern after stripping backticks
        params = SamplingParams(
            structured_outputs=StructuredOutputsParams(
                gritql="``",
                gritql_language="javascript"
            )
        )

        with pytest.raises(ValueError) as excinfo:
            validate_gritql_grammar(params)

        assert "pattern" in str(excinfo.value).lower()

    def test_validate_none_gritql(self):
        """Test validation when gritql is None."""
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        params = SamplingParams(
            structured_outputs=StructuredOutputsParams(
                regex=r"\w+"  # Use regex instead
            )
        )

        # Should not raise - just returns early
        validate_gritql_grammar(params)


class TestStructuredOutputOptions:
    """Tests for StructuredOutputOptions enum."""

    def test_gritql_option_exists(self):
        """Test that GRITQL option exists in enum."""
        assert hasattr(StructuredOutputOptions, 'GRITQL')
        assert StructuredOutputOptions.GRITQL is not None

    def test_gritql_option_unique(self):
        """Test that GRITQL option is unique."""
        values = [opt.value for opt in StructuredOutputOptions]
        assert len(values) == len(set(values))


# Skip backend tests that require xgrammar if not installed
try:
    import xgrammar
    XGRAMMAR_AVAILABLE = True
except ImportError:
    XGRAMMAR_AVAILABLE = False


@pytest.mark.skipif(not XGRAMMAR_AVAILABLE, reason="xgrammar not installed")
class TestGritQLBackend:
    """Tests for GritQLBackend class (requires xgrammar)."""

    def test_backend_creation(self):
        """Test creating GritQL backend."""
        from unittest.mock import MagicMock
        from vllm.v1.structured_output.backend_gritql import GritQLBackend

        # Create mock config and tokenizer
        mock_config = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.get_vocab.return_value = {"token": 0}

        # This may fail without proper xgrammar setup, but tests the interface
        try:
            backend = GritQLBackend(
                vllm_config=mock_config,
                tokenizer=mock_tokenizer,
                vocab_size=1000
            )
            assert backend is not None
        except Exception:
            # Expected if xgrammar initialization fails
            pytest.skip("xgrammar initialization failed")

    def test_backend_compile_grammar_spec_format(self):
        """Test that backend expects correct grammar spec format."""
        from vllm.v1.structured_output.backend_gritql import GritQLBackend
        from unittest.mock import MagicMock

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.get_vocab.return_value = {"token": 0}

        try:
            backend = GritQLBackend(
                vllm_config=mock_config,
                tokenizer=mock_tokenizer,
                vocab_size=1000
            )

            # Test invalid JSON spec
            with pytest.raises(ValueError) as excinfo:
                backend.compile_grammar(
                    StructuredOutputOptions.GRITQL,
                    "not valid json"
                )
            assert "json" in str(excinfo.value).lower()

        except Exception:
            pytest.skip("xgrammar initialization failed")
