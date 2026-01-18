# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for GritQL backend functionality.
"""

import pytest
from unittest.mock import MagicMock, patch


class TestGritQLValidation:
    """Tests for GritQL pattern validation."""

    def test_validate_valid_pattern(self):
        """Test validating a valid GritQL pattern."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        so_params = StructuredOutputsParams(
            gritql="fetch($url).then($handler)",
            gritql_language="javascript"
        )
        params = SamplingParams(structured_outputs=so_params)

        # Should not raise
        validate_gritql_grammar(params)

        assert so_params._backend == "gritql"

    def test_validate_missing_pattern(self):
        """Test validation fails without pattern."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        # Create params without gritql but with json to satisfy __post_init__
        so_params = StructuredOutputsParams(json="{}")
        params = SamplingParams(structured_outputs=so_params)

        with pytest.raises(ValueError) as exc_info:
            validate_gritql_grammar(params)

        assert "No GritQL pattern" in str(exc_info.value)

    def test_validate_missing_language(self):
        """Test validation fails without language."""
        from vllm.sampling_params import StructuredOutputsParams

        # This should fail at __post_init__ since gritql requires language
        with pytest.raises(ValueError) as exc_info:
            StructuredOutputsParams(gritql="$name")

        assert "gritql_language" in str(exc_info.value)

    def test_validate_unsupported_language(self):
        """Test validation fails with unsupported language."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.structured_output.backend_gritql import validate_gritql_grammar

        so_params = StructuredOutputsParams(
            gritql="$name",
            gritql_language="unsupported_lang"
        )
        params = SamplingParams(structured_outputs=so_params)

        with pytest.raises(ValueError) as exc_info:
            validate_gritql_grammar(params)

        assert "Unsupported language" in str(exc_info.value)


class TestNativeGritQLValidation:
    """Tests for native GritQL pattern validation."""

    def test_validate_valid_pattern(self):
        """Test validating a valid native GritQL pattern."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.structured_output.backend_gritql_native import (
            validate_gritql_native_grammar,
        )

        so_params = StructuredOutputsParams(
            gritql="fetch($url).then($handler)",
            gritql_language="javascript",
            gritql_native=True
        )
        params = SamplingParams(structured_outputs=so_params)

        # Should not raise
        validate_gritql_native_grammar(params)

        assert so_params._backend == "gritql-native"

    def test_validate_missing_pattern(self):
        """Test validation fails without pattern."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.structured_output.backend_gritql_native import (
            validate_gritql_native_grammar,
        )

        so_params = StructuredOutputsParams(json="{}")
        params = SamplingParams(structured_outputs=so_params)

        with pytest.raises(ValueError) as exc_info:
            validate_gritql_native_grammar(params)

        assert "No GritQL pattern" in str(exc_info.value)


class TestGritQLBackend:
    """Tests for the GritQL backend (EBNF conversion)."""

    def test_backend_initialization(self):
        """Test backend can be initialized."""
        from vllm.v1.structured_output.backend_gritql import GritQLBackend

        # Create minimal mock config
        mock_config = MagicMock()
        mock_config.model_config.get_vocab_size.return_value = 32000
        mock_tokenizer = MagicMock()

        # The backend requires XgrammarBackend which needs more setup
        # This is a basic initialization test
        with patch('vllm.v1.structured_output.backend_gritql.XgrammarBackend'):
            backend = GritQLBackend(
                vllm_config=mock_config,
                tokenizer=mock_tokenizer,
                vocab_size=32000,
            )

            assert backend is not None

    def test_compile_grammar_wrong_type(self):
        """Test compile_grammar rejects wrong request types."""
        from vllm.v1.structured_output.backend_gritql import GritQLBackend
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()

        with patch('vllm.v1.structured_output.backend_gritql.XgrammarBackend'):
            backend = GritQLBackend(
                vllm_config=mock_config,
                tokenizer=mock_tokenizer,
                vocab_size=32000,
            )

            with pytest.raises(ValueError) as exc_info:
                backend.compile_grammar(
                    StructuredOutputOptions.JSON,
                    '{"pattern": "$name", "language": "javascript"}'
                )

            assert "GRITQL" in str(exc_info.value)


class TestNativeGritQLBackend:
    """Tests for the native GritQL backend."""

    def test_backend_initialization(self):
        """Test native backend can be initialized."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLBackend,
        )

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()

        backend = NativeGritQLBackend(
            vllm_config=mock_config,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        assert backend is not None

    def test_compile_grammar_wrong_type(self):
        """Test compile_grammar rejects wrong request types."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLBackend,
        )
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()

        backend = NativeGritQLBackend(
            vllm_config=mock_config,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        with pytest.raises(ValueError) as exc_info:
            backend.compile_grammar(
                StructuredOutputOptions.JSON,
                '{"pattern": "$name", "language": "javascript"}'
            )

        assert "GRITQL_NATIVE" in str(exc_info.value)

    def test_compile_valid_grammar(self):
        """Test compiling a valid grammar."""
        import json
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLBackend,
            NativeGritQLGrammar,
        )
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode = lambda tokens: "".join(
            chr(65 + t) if t < 26 else str(t) for t in tokens
        )

        backend = NativeGritQLBackend(
            vllm_config=mock_config,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        grammar_spec = json.dumps({
            "pattern": "$name",
            "language": "javascript",
            "native": True
        })

        grammar = backend.compile_grammar(
            StructuredOutputOptions.GRITQL_NATIVE,
            grammar_spec
        )

        assert isinstance(grammar, NativeGritQLGrammar)

    def test_allocate_bitmask(self):
        """Test bitmask allocation."""
        import torch
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLBackend,
        )

        mock_config = MagicMock()
        mock_tokenizer = MagicMock()

        backend = NativeGritQLBackend(
            vllm_config=mock_config,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        bitmask = backend.allocate_token_bitmask(16)

        assert isinstance(bitmask, torch.Tensor)
        assert bitmask.shape[0] == 16
        assert bitmask.dtype == torch.int32


class TestNativeGritQLGrammar:
    """Tests for the NativeGritQLGrammar class."""

    def test_grammar_creation(self):
        """Test grammar can be created."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLGrammar,
        )
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            compile_pattern,
        )

        pattern = compile_pattern("$name", "javascript")
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode = lambda tokens: "test"

        grammar = NativeGritQLGrammar(
            compiled_pattern=pattern,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        assert grammar is not None
        assert grammar.is_terminated() is False

    def test_accept_tokens(self):
        """Test accepting tokens."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLGrammar,
        )
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            compile_pattern,
        )

        pattern = compile_pattern("$name", "javascript")
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode = lambda tokens: "identifier"

        grammar = NativeGritQLGrammar(
            compiled_pattern=pattern,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        result = grammar.accept_tokens("req_1", [0, 1, 2])
        assert result is True

    def test_reset(self):
        """Test resetting grammar state."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLGrammar,
        )
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            compile_pattern,
        )

        pattern = compile_pattern("$name", "javascript")
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode = lambda tokens: "test"

        grammar = NativeGritQLGrammar(
            compiled_pattern=pattern,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        grammar.accept_tokens("req_1", [0])
        grammar.reset()

        assert grammar.is_terminated() is False

    def test_rollback(self):
        """Test rolling back grammar state."""
        from vllm.v1.structured_output.backend_gritql_native import (
            NativeGritQLGrammar,
        )
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            compile_pattern,
        )

        pattern = compile_pattern("$a + $b", "javascript")
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode = lambda tokens: "x"

        grammar = NativeGritQLGrammar(
            compiled_pattern=pattern,
            tokenizer=mock_tokenizer,
            vocab_size=32000,
        )

        grammar.accept_tokens("req_1", [0])
        grammar.accept_tokens("req_1", [1])
        grammar.rollback(1)

        # Should be able to continue after rollback
        assert grammar.is_terminated() is False
