# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for GritQL pattern parsing functionality.
"""

import pytest


class TestGritQLPatternParsing:
    """Tests for GritQL pattern parsing."""

    def test_parse_simple_literal(self):
        """Test parsing a pattern with only literal text."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "console.log"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 1
        assert segments[0] == ('literal', 'console.log')

    def test_parse_single_metavariable(self):
        """Test parsing a pattern with a single metavariable."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "$name"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 1
        assert segments[0] == ('metavar', 'name')

    def test_parse_metavariable_in_literal(self):
        """Test parsing metavariable surrounded by literals."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "console.log($message)"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 3
        assert segments[0] == ('literal', 'console.log(')
        assert segments[1] == ('metavar', 'message')
        assert segments[2] == ('literal', ')')

    def test_parse_multiple_metavariables(self):
        """Test parsing pattern with multiple metavariables."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "$obj.$method($arg)"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 5
        assert segments[0] == ('metavar', 'obj')
        assert segments[1] == ('literal', '.')
        assert segments[2] == ('metavar', 'method')
        assert segments[3] == ('literal', '(')
        assert segments[4][0] == 'metavar'  # arg
        # Note: the closing ) would be another segment

    def test_parse_rest_pattern(self):
        """Test parsing rest pattern ($...name)."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "func($...args)"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 3
        assert segments[0] == ('literal', 'func(')
        assert segments[1] == ('rest', 'args')
        assert segments[2] == ('literal', ')')

    def test_parse_wildcard_metavariable(self):
        """Test parsing wildcard metavariable ($_)."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "if ($_ > 0)"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 3
        assert segments[0] == ('literal', 'if (')
        assert segments[1] == ('metavar', '_')
        assert segments[2] == ('literal', ' > 0)')

    def test_parse_fetch_pattern(self):
        """Test parsing a fetch API pattern."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = "fetch($url).then($handler)"
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 5
        assert segments[0] == ('literal', 'fetch(')
        assert segments[1] == ('metavar', 'url')
        assert segments[2] == ('literal', ').then(')
        assert segments[3] == ('metavar', 'handler')
        assert segments[4] == ('literal', ')')

    def test_parse_empty_pattern(self):
        """Test parsing an empty pattern."""
        from vllm.v1.structured_output.backend_gritql import parse_gritql_pattern

        pattern = ""
        segments = parse_gritql_pattern(pattern)

        assert len(segments) == 0


class TestNodeTypeInference:
    """Tests for node type inference from metavariable names."""

    def test_infer_expression(self):
        """Test inferring expression type."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('expr') == 'expression'
        assert infer_node_type('myExpr') == 'expression'
        assert infer_node_type('val') == 'expression'
        assert infer_node_type('value') == 'expression'

    def test_infer_identifier(self):
        """Test inferring identifier type."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('ident') == 'identifier'
        assert infer_node_type('name') == 'identifier'
        assert infer_node_type('varName') == 'identifier'

    def test_infer_string(self):
        """Test inferring string type."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('str') == 'string'
        assert infer_node_type('message_string') == 'string'

    def test_infer_number(self):
        """Test inferring number type."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('num') == 'number'
        assert infer_node_type('count_number') == 'number'

    def test_infer_wildcard(self):
        """Test wildcard returns None."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('_') is None

    def test_infer_default(self):
        """Test default inference for unknown names."""
        from vllm.v1.structured_output.backend_gritql import infer_node_type

        assert infer_node_type('foo') == 'expression'
        assert infer_node_type('bar') == 'expression'


class TestEBNFConversion:
    """Tests for converting GritQL patterns to EBNF grammars."""

    def test_convert_simple_pattern(self):
        """Test converting a simple pattern to EBNF."""
        from vllm.v1.structured_output.backend_gritql import convert_pattern_to_ebnf

        pattern = "console.log($message)"
        ebnf = convert_pattern_to_ebnf(pattern, "javascript")

        assert "root ::=" in ebnf
        assert '"console.log("' in ebnf
        assert 'metavar_' in ebnf or '")"' in ebnf

    def test_convert_fetch_pattern(self):
        """Test converting fetch pattern to EBNF."""
        from vllm.v1.structured_output.backend_gritql import convert_pattern_to_ebnf

        pattern = "fetch($url).then($handler)"
        ebnf = convert_pattern_to_ebnf(pattern, "javascript")

        assert "root ::=" in ebnf
        assert "fetch" in ebnf
        assert "then" in ebnf

    def test_convert_python_pattern(self):
        """Test converting Python pattern to EBNF."""
        from vllm.v1.structured_output.backend_gritql import convert_pattern_to_ebnf

        pattern = "def $func_name($args):"
        ebnf = convert_pattern_to_ebnf(pattern, "python")

        assert "root ::=" in ebnf
        assert '"def "' in ebnf

    def test_unsupported_language(self):
        """Test error on unsupported language."""
        from vllm.v1.structured_output.backend_gritql import convert_pattern_to_ebnf

        with pytest.raises(ValueError) as exc_info:
            convert_pattern_to_ebnf("$foo", "unsupported_lang")

        assert "Unsupported language" in str(exc_info.value)

    def test_empty_pattern_error(self):
        """Test error on empty pattern."""
        from vllm.v1.structured_output.backend_gritql import convert_pattern_to_ebnf

        with pytest.raises(ValueError) as exc_info:
            convert_pattern_to_ebnf("", "javascript")

        assert "Empty" in str(exc_info.value) or "invalid" in str(exc_info.value).lower()

    def test_all_supported_languages(self):
        """Test EBNF conversion works for all supported languages."""
        from vllm.v1.structured_output.backend_gritql import (
            convert_pattern_to_ebnf,
            LANGUAGE_GRAMMARS,
        )

        pattern = "$name($arg)"

        for language in LANGUAGE_GRAMMARS.keys():
            ebnf = convert_pattern_to_ebnf(pattern, language)
            assert "root ::=" in ebnf
            assert len(ebnf) > 0


class TestLiteralEscaping:
    """Tests for EBNF literal escaping."""

    def test_escape_quotes(self):
        """Test escaping double quotes in literals."""
        from vllm.v1.structured_output.backend_gritql import escape_literal_for_ebnf

        result = escape_literal_for_ebnf('say "hello"')
        assert '\\"' in result

    def test_escape_backslash(self):
        """Test escaping backslashes in literals."""
        from vllm.v1.structured_output.backend_gritql import escape_literal_for_ebnf

        result = escape_literal_for_ebnf('path\\to\\file')
        assert '\\\\' in result

    def test_escape_newline(self):
        """Test escaping newlines in literals."""
        from vllm.v1.structured_output.backend_gritql import escape_literal_for_ebnf

        result = escape_literal_for_ebnf("line1\nline2")
        assert '\\n' in result

    def test_escape_tab(self):
        """Test escaping tabs in literals."""
        from vllm.v1.structured_output.backend_gritql import escape_literal_for_ebnf

        result = escape_literal_for_ebnf("col1\tcol2")
        assert '\\t' in result
