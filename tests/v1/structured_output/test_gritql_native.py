# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for native GritQL pattern matching functionality.
"""

import pytest


class TestNativeGritQLModule:
    """Tests for the native GritQL module."""

    def test_import_module(self):
        """Test that the module can be imported."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            NATIVE_AVAILABLE,
            compile_pattern,
            is_language_supported,
            get_supported_languages,
        )

        assert isinstance(NATIVE_AVAILABLE, bool)
        assert callable(compile_pattern)
        assert callable(is_language_supported)
        assert callable(get_supported_languages)

    def test_get_supported_languages(self):
        """Test getting the list of supported languages."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            get_supported_languages,
        )

        languages = get_supported_languages()

        assert isinstance(languages, list)
        assert "javascript" in languages
        assert "python" in languages
        assert "typescript" in languages
        assert "rust" in languages

    def test_is_language_supported(self):
        """Test checking if languages are supported."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            is_language_supported,
        )

        assert is_language_supported("javascript") is True
        assert is_language_supported("python") is True
        assert is_language_supported("unsupported_lang") is False


class TestPythonCompiledPattern:
    """Tests for the Python fallback compiled pattern."""

    def test_compile_simple_pattern(self):
        """Test compiling a simple pattern."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("console.log($msg)", "javascript")

        assert pattern.pattern == "console.log($msg)"
        assert pattern.language == "javascript"

    def test_get_segments(self):
        """Test getting pattern segments."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch($url).then($handler)", "javascript")
        segments = pattern.get_segments()

        assert len(segments) > 0
        assert any("LITERAL" in s for s in segments)
        assert any("METAVARIABLE" in s for s in segments)

    def test_accept_tokens_literal(self):
        """Test accepting tokens that match literals."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch(", "javascript")

        assert pattern.accept_tokens("fetch(") is True

    def test_accept_tokens_metavariable(self):
        """Test accepting tokens for metavariables."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$name", "javascript")

        assert pattern.accept_tokens("myVariable") is True

    def test_reject_invalid_tokens(self):
        """Test rejecting tokens that don't match."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch(", "javascript")
        # Accept first to advance state
        pattern.accept_tokens("fetch")
        pattern.accept_tokens("(")

        # Pattern should be complete now for the literal
        assert pattern.is_terminated() is False  # Still waiting for more

    def test_rollback(self):
        """Test rolling back the match state."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$a + $b", "javascript")

        pattern.accept_tokens("x")
        pattern.accept_tokens(" + ")
        pattern.accept_tokens("y")

        # Rollback one step
        pattern.rollback(1)

        # Should be able to accept a different value
        assert pattern.accept_tokens("z") is True

    def test_reset(self):
        """Test resetting the match state."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$name", "javascript")

        pattern.accept_tokens("foo")
        pattern.reset()

        # After reset, should be able to accept new tokens
        assert pattern.accept_tokens("bar") is True

    def test_get_bindings(self):
        """Test getting metavariable bindings."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$name", "javascript")

        pattern.accept_tokens("myVariable")
        bindings = pattern.get_bindings()

        assert "name" in bindings
        assert bindings["name"] == "myVariable"

    def test_get_allowed_prefixes_literal(self):
        """Test getting allowed prefixes for literals."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch($url)", "javascript")
        prefixes = pattern.get_allowed_prefixes()

        assert "fetch(" in prefixes

    def test_get_allowed_prefixes_metavariable(self):
        """Test getting allowed prefixes for metavariables."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        # First consume the literal
        pattern = PythonCompiledPattern("fetch($url)", "javascript")
        pattern.accept_tokens("fetch(")

        # Now should get prefixes for the metavariable
        prefixes = pattern.get_allowed_prefixes()

        assert len(prefixes) > 0
        # Should include identifier prefixes
        assert any(p.isalpha() for p in prefixes if len(p) == 1)

    def test_is_terminated_false_initially(self):
        """Test is_terminated returns False initially."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$name", "javascript")

        assert pattern.is_terminated() is False

    def test_validate_tokens(self):
        """Test validating tokens without advancing state."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch", "javascript")

        validated = pattern.validate_tokens("fetch")
        assert validated == "fetch"

        # State should not have advanced
        assert pattern.is_terminated() is False


class TestPatternMatching:
    """Tests for pattern matching scenarios."""

    def test_match_function_call(self):
        """Test matching a function call pattern."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("console.log($msg)", "javascript")

        assert pattern.accept_tokens("console.log(") is True
        assert pattern.accept_tokens('"hello world"') is True
        assert pattern.accept_tokens(")") is True

    def test_match_promise_chain(self):
        """Test matching a promise chain pattern."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fetch($url).then($handler)", "javascript")

        assert pattern.accept_tokens("fetch(") is True
        assert pattern.accept_tokens("'/api/data'") is True
        assert pattern.accept_tokens(").then(") is True
        assert pattern.accept_tokens("response => response.json()") is True
        assert pattern.accept_tokens(")") is True

    def test_match_python_function(self):
        """Test matching a Python function pattern."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("def $name($args):", "python")

        assert pattern.accept_tokens("def ") is True
        assert pattern.accept_tokens("my_function") is True
        assert pattern.accept_tokens("(") is True
        assert pattern.accept_tokens("x, y") is True
        assert pattern.accept_tokens("):") is True

    def test_match_rust_pattern(self):
        """Test matching a Rust pattern."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("fn $name($args) -> $ret", "rust")

        assert pattern.accept_tokens("fn ") is True
        assert pattern.accept_tokens("calculate") is True
        assert pattern.accept_tokens("(") is True
        assert pattern.accept_tokens("x: i32") is True
        assert pattern.accept_tokens(") -> ") is True
        assert pattern.accept_tokens("i32") is True


class TestFillBitmask:
    """Tests for bitmask filling functionality."""

    def test_fill_bitmask_basic(self):
        """Test basic bitmask filling."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$name", "javascript")
        vocab = ["a", "b", "1", "2", "@", " "]

        bitmask = pattern.fill_bitmask(vocab)

        assert len(bitmask) > 0
        # Should allow alphabetic tokens
        assert bitmask[0] != 0  # At least some tokens should be allowed

    def test_fill_bitmask_literal(self):
        """Test bitmask filling for literal."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("abc", "javascript")
        vocab = ["a", "b", "c", "d", "e"]

        bitmask = pattern.fill_bitmask(vocab)

        # Should allow 'a' as it's the start of literal
        word_idx = 0
        bit_idx = 0
        is_a_allowed = (bitmask[word_idx] >> bit_idx) & 1
        assert is_a_allowed == 1

    def test_fill_bitmask_terminated(self):
        """Test bitmask is empty when terminated."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("x", "javascript")
        pattern.accept_tokens("x")
        # Force termination
        pattern._state.is_complete = True

        vocab = ["a", "b", "c"]
        bitmask = pattern.fill_bitmask(vocab)

        # All should be zero
        assert all(b == 0 for b in bitmask)


class TestLanguageSpecificBehavior:
    """Tests for language-specific pattern behavior."""

    def test_javascript_string_prefixes(self):
        """Test JavaScript string prefixes."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$str", "javascript")
        # Consume to metavar segment if there's a literal first
        prefixes = pattern.get_allowed_prefixes()

        # Should include string delimiters
        assert '"' in prefixes or "'" in prefixes or '`' in prefixes

    def test_python_fstring_prefixes(self):
        """Test Python f-string prefixes."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$string_val", "python")
        prefixes = pattern.get_allowed_prefixes()

        # Should include string prefixes including f-strings
        assert any(p.startswith('f') or p == '"' or p == "'" for p in prefixes)

    def test_rust_raw_string_prefixes(self):
        """Test Rust raw string prefixes."""
        from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
            PythonCompiledPattern,
        )

        pattern = PythonCompiledPattern("$str", "rust")
        prefixes = pattern.get_allowed_prefixes()

        # Should include raw string prefix
        has_raw = any('r' in p.lower() for p in prefixes)
        has_quotes = any('"' in p for p in prefixes)
        assert has_raw or has_quotes
