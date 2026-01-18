# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GritQL pattern parser."""

import pytest

from vllm.v1.structured_output.gritql.parser import (
    GritQLParseError,
    GritQLPattern,
    PatternSegment,
    SegmentType,
    parse_gritql_pattern,
    validate_pattern_syntax,
    extract_metavar_context,
)


class TestParseGritQLPattern:
    """Tests for parse_gritql_pattern function."""

    def test_simple_pattern_with_backticks(self):
        """Test parsing a simple pattern wrapped in backticks."""
        pattern = parse_gritql_pattern("`console.log($msg)`")

        assert pattern.original == "`console.log($msg)`"
        assert len(pattern.segments) == 3
        assert pattern.segments[0].type == SegmentType.LITERAL
        assert pattern.segments[0].content == "console.log("
        assert pattern.segments[1].type == SegmentType.METAVAR
        assert pattern.segments[1].content == "msg"
        assert pattern.segments[2].type == SegmentType.LITERAL
        assert pattern.segments[2].content == ")"

    def test_simple_pattern_without_backticks(self):
        """Test parsing a pattern without backticks."""
        pattern = parse_gritql_pattern("console.log($msg)")

        assert len(pattern.segments) == 3
        assert pattern.segments[1].type == SegmentType.METAVAR
        assert pattern.segments[1].content == "msg"

    def test_multiple_metavariables(self):
        """Test parsing pattern with multiple metavariables."""
        pattern = parse_gritql_pattern("`fetch($url).then($handler).catch($error)`")

        # Should have: fetch( $url ).then( $handler ).catch( $error )
        assert len(pattern.segments) == 7
        assert pattern.get_metavar_names() == {"url", "handler", "error"}

    def test_anonymous_metavariable(self):
        """Test parsing pattern with anonymous metavariable $_."""
        pattern = parse_gritql_pattern("`console.log($_)`")

        assert len(pattern.segments) == 3
        assert pattern.segments[1].type == SegmentType.METAVAR
        assert pattern.segments[1].content == "_"
        assert pattern.segments[1].is_anonymous()

    def test_spread_metavariable(self):
        """Test parsing pattern with spread metavariable $...name."""
        pattern = parse_gritql_pattern("`function foo() { $...body }`")

        # Find the spread segment
        spread_segments = [s for s in pattern.segments if s.type == SegmentType.SPREAD]
        assert len(spread_segments) == 1
        assert spread_segments[0].content == "body"
        assert pattern.has_spread()

    def test_escaped_dollar(self):
        """Test that $$ is treated as literal $."""
        pattern = parse_gritql_pattern("`cost = $$100`")

        literals = pattern.get_literals()
        # $$ should be converted to single $
        assert "$" in "".join(literals)

    def test_empty_pattern_raises_error(self):
        """Test that empty pattern raises GritQLParseError."""
        with pytest.raises(GritQLParseError):
            parse_gritql_pattern("")

        with pytest.raises(GritQLParseError):
            parse_gritql_pattern("``")

    def test_whitespace_only_raises_error(self):
        """Test that whitespace-only pattern raises error."""
        with pytest.raises(GritQLParseError):
            parse_gritql_pattern("   ")

    def test_pattern_with_newlines(self):
        """Test parsing pattern with newlines."""
        pattern = parse_gritql_pattern("""`class $name {
    $...body
}`""")

        assert pattern.has_spread()
        assert "name" in pattern.get_metavar_names()

    def test_repeated_metavariable(self):
        """Test that repeated metavariable names are tracked."""
        pattern = parse_gritql_pattern("`$x + $x`")

        assert "x" in pattern.metavariables
        # Should appear twice
        assert len(pattern.metavariables["x"]) == 2

    def test_get_literals(self):
        """Test get_literals method."""
        pattern = parse_gritql_pattern("`fetch($url).then($cb)`")

        literals = pattern.get_literals()
        assert "fetch(" in literals
        assert ").then(" in literals
        assert ")" in literals

    def test_is_simple(self):
        """Test is_simple method."""
        simple = parse_gritql_pattern("`console.log($msg)`")
        assert simple.is_simple()

        complex_pattern = parse_gritql_pattern("`function() { $...body }`")
        assert not complex_pattern.is_simple()  # Has spread

    def test_iter_segments(self):
        """Test iter_segments method."""
        pattern = parse_gritql_pattern("`a($b)c`")

        segments = list(pattern.iter_segments())
        assert len(segments) == 4
        assert all(isinstance(s, PatternSegment) for s in segments)


class TestValidatePatternSyntax:
    """Tests for validate_pattern_syntax function."""

    def test_valid_pattern(self):
        """Test validation of valid pattern."""
        is_valid, error = validate_pattern_syntax("`console.log($msg)`")
        assert is_valid
        assert error is None

    def test_invalid_empty_pattern(self):
        """Test validation of empty pattern."""
        is_valid, error = validate_pattern_syntax("")
        assert not is_valid
        assert error is not None


class TestExtractMetavarContext:
    """Tests for extract_metavar_context function."""

    def test_simple_context(self):
        """Test extracting context for a simple metavariable."""
        pattern = parse_gritql_pattern("`console.log($msg)`")
        contexts = extract_metavar_context(pattern, "msg")

        assert len(contexts) == 1
        before, after = contexts[0]
        assert before == "console.log("
        assert after == ")"

    def test_multiple_occurrences(self):
        """Test extracting context for metavariable with multiple occurrences."""
        pattern = parse_gritql_pattern("`$x + $x`")
        contexts = extract_metavar_context(pattern, "x")

        assert len(contexts) == 2

    def test_nonexistent_metavar(self):
        """Test extracting context for non-existent metavariable."""
        pattern = parse_gritql_pattern("`console.log($msg)`")
        contexts = extract_metavar_context(pattern, "nonexistent")

        assert len(contexts) == 0

    def test_metavar_at_start(self):
        """Test metavariable at the start of pattern."""
        pattern = parse_gritql_pattern("`$x.method()`")
        contexts = extract_metavar_context(pattern, "x")

        assert len(contexts) == 1
        before, after = contexts[0]
        assert before is None  # No literal before
        assert after == ".method()"

    def test_metavar_at_end(self):
        """Test metavariable at the end of pattern."""
        pattern = parse_gritql_pattern("`return $value`")
        contexts = extract_metavar_context(pattern, "value")

        assert len(contexts) == 1
        before, after = contexts[0]
        assert before == "return "
        assert after is None  # No literal after


class TestPatternSegment:
    """Tests for PatternSegment class."""

    def test_is_anonymous(self):
        """Test is_anonymous method."""
        anon = PatternSegment(type=SegmentType.METAVAR, content="_", position=0)
        assert anon.is_anonymous()

        named = PatternSegment(type=SegmentType.METAVAR, content="msg", position=0)
        assert not named.is_anonymous()

        literal = PatternSegment(type=SegmentType.LITERAL, content="_", position=0)
        assert not literal.is_anonymous()  # Literals are never anonymous


class TestComplexPatterns:
    """Tests for complex real-world patterns."""

    def test_method_chain(self):
        """Test method chain pattern."""
        pattern = parse_gritql_pattern(
            "`$promise.then($success).catch($failure).finally($cleanup)`"
        )

        assert len(pattern.get_metavar_names()) == 4
        assert "promise" in pattern.get_metavar_names()
        assert "success" in pattern.get_metavar_names()
        assert "failure" in pattern.get_metavar_names()
        assert "cleanup" in pattern.get_metavar_names()

    def test_class_definition(self):
        """Test class definition pattern."""
        pattern = parse_gritql_pattern(
            "`class $name extends $parent { $...body }`"
        )

        assert "name" in pattern.get_metavar_names()
        assert "parent" in pattern.get_metavar_names()
        assert "body" in pattern.metavariables
        assert pattern.has_spread()

    def test_function_with_params(self):
        """Test function definition pattern."""
        pattern = parse_gritql_pattern(
            "`function $name($params) { $...body }`"
        )

        assert "name" in pattern.get_metavar_names()
        assert "params" in pattern.get_metavar_names()
        assert pattern.has_spread()

    def test_jsx_element(self):
        """Test JSX element pattern."""
        pattern = parse_gritql_pattern(
            "`<$Component $...props>$...children</$Component>`"
        )

        assert "Component" in pattern.metavariables
        # Component should appear twice (opening and closing tag)
        assert len(pattern.metavariables["Component"]) == 2

    def test_python_decorator(self):
        """Test Python decorator pattern."""
        pattern = parse_gritql_pattern(
            "`@$decorator\ndef $name($params):\n    $...body`"
        )

        assert "decorator" in pattern.get_metavar_names()
        assert "name" in pattern.get_metavar_names()
        assert "params" in pattern.get_metavar_names()
        assert pattern.has_spread()

    def test_sql_query(self):
        """Test SQL query pattern."""
        pattern = parse_gritql_pattern(
            "`SELECT $columns FROM $table WHERE $condition`"
        )

        assert "columns" in pattern.get_metavar_names()
        assert "table" in pattern.get_metavar_names()
        assert "condition" in pattern.get_metavar_names()
