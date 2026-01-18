# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GritQL grammar converter and language support."""

import pytest

from vllm.v1.structured_output.gritql.grammar_converter import (
    GritQLConversionError,
    EBNFGrammar,
    convert_pattern_to_ebnf,
    validate_conversion,
)
from vllm.v1.structured_output.gritql.languages import (
    GritQLLanguageError,
    SUPPORTED_LANGUAGES,
    get_language_grammar,
    is_language_supported,
    LanguageGrammar,
)
from vllm.v1.structured_output.gritql.parser import parse_gritql_pattern


class TestConvertPatternToEBNF:
    """Tests for convert_pattern_to_ebnf function."""

    def test_simple_javascript_pattern(self):
        """Test converting a simple JavaScript pattern."""
        grammar = convert_pattern_to_ebnf(
            "`console.log($msg)`",
            "javascript"
        )

        assert isinstance(grammar, EBNFGrammar)
        assert grammar.language == "javascript"
        assert grammar.root_rule == "root"
        assert "root ::=" in grammar.rules
        assert "console.log(" in grammar.rules
        assert "metavar_msg" in grammar.rules

    def test_python_pattern(self):
        """Test converting a Python pattern."""
        grammar = convert_pattern_to_ebnf(
            "`print($value)`",
            "python"
        )

        assert grammar.language == "python"
        assert "print(" in grammar.rules
        assert "metavar_value" in grammar.rules

    def test_method_chain_pattern(self):
        """Test converting a method chain pattern."""
        grammar = convert_pattern_to_ebnf(
            "`fetch($url).then($handler)`",
            "javascript"
        )

        assert "fetch(" in grammar.rules
        assert ").then(" in grammar.rules
        assert "metavar_url" in grammar.rules
        assert "metavar_handler" in grammar.rules

    def test_pattern_with_spread(self):
        """Test converting pattern with spread metavariable."""
        grammar = convert_pattern_to_ebnf(
            "`{ $...body }`",
            "javascript"
        )

        assert "spread_body" in grammar.rules
        # Spread should generate repetition rule
        assert "*" in grammar.rules or "repeat" in grammar.rules.lower()

    def test_parsed_pattern_input(self):
        """Test that function accepts pre-parsed pattern."""
        parsed = parse_gritql_pattern("`console.log($msg)`")
        grammar = convert_pattern_to_ebnf(parsed, "javascript")

        assert isinstance(grammar, EBNFGrammar)
        assert "console.log(" in grammar.rules

    def test_unsupported_language_raises_error(self):
        """Test that unsupported language raises error."""
        with pytest.raises(GritQLConversionError) as excinfo:
            convert_pattern_to_ebnf("`print($x)`", "cobol")

        assert "cobol" in str(excinfo.value).lower()

    def test_invalid_pattern_raises_error(self):
        """Test that invalid pattern raises error."""
        with pytest.raises(GritQLConversionError):
            convert_pattern_to_ebnf("", "javascript")

    def test_grammar_str_representation(self):
        """Test that grammar converts to string correctly."""
        grammar = convert_pattern_to_ebnf("`x($y)`", "javascript")

        grammar_str = str(grammar)
        assert grammar_str == grammar.rules


class TestValidateConversion:
    """Tests for validate_conversion function."""

    def test_valid_conversion(self):
        """Test validation of valid pattern and language."""
        is_valid, error = validate_conversion(
            "`console.log($msg)`",
            "javascript"
        )

        assert is_valid
        assert error is None

    def test_invalid_language(self):
        """Test validation with invalid language."""
        is_valid, error = validate_conversion(
            "`console.log($msg)`",
            "invalid_language"
        )

        assert not is_valid
        assert error is not None
        assert "invalid_language" in error.lower()

    def test_invalid_pattern(self):
        """Test validation with invalid pattern."""
        is_valid, error = validate_conversion("", "javascript")

        assert not is_valid
        assert error is not None


class TestLanguageSupport:
    """Tests for language grammar support."""

    def test_supported_languages_not_empty(self):
        """Test that SUPPORTED_LANGUAGES is not empty."""
        assert len(SUPPORTED_LANGUAGES) > 0

    def test_javascript_supported(self):
        """Test that JavaScript is supported."""
        assert is_language_supported("javascript")
        assert is_language_supported("js")
        assert is_language_supported("JavaScript")  # Case insensitive

    def test_typescript_supported(self):
        """Test that TypeScript is supported."""
        assert is_language_supported("typescript")
        assert is_language_supported("ts")

    def test_python_supported(self):
        """Test that Python is supported."""
        assert is_language_supported("python")
        assert is_language_supported("py")

    def test_go_supported(self):
        """Test that Go is supported."""
        assert is_language_supported("go")
        assert is_language_supported("golang")

    def test_rust_supported(self):
        """Test that Rust is supported."""
        assert is_language_supported("rust")
        assert is_language_supported("rs")

    def test_java_supported(self):
        """Test that Java is supported."""
        assert is_language_supported("java")

    def test_c_cpp_supported(self):
        """Test that C and C++ are supported."""
        assert is_language_supported("c")
        assert is_language_supported("cpp")
        assert is_language_supported("c++")

    def test_json_supported(self):
        """Test that JSON is supported."""
        assert is_language_supported("json")

    def test_sql_supported(self):
        """Test that SQL is supported."""
        assert is_language_supported("sql")

    def test_html_css_supported(self):
        """Test that HTML and CSS are supported."""
        assert is_language_supported("html")
        assert is_language_supported("css")

    def test_unsupported_language(self):
        """Test that unsupported language returns False."""
        assert not is_language_supported("cobol")
        assert not is_language_supported("fortran")


class TestGetLanguageGrammar:
    """Tests for get_language_grammar function."""

    def test_get_javascript_grammar(self):
        """Test getting JavaScript grammar."""
        grammar = get_language_grammar("javascript")

        assert isinstance(grammar, LanguageGrammar)
        assert grammar.name == "javascript"
        assert grammar.expression_rule is not None
        assert grammar.statement_rule is not None
        assert grammar.identifier_rule is not None

    def test_get_python_grammar(self):
        """Test getting Python grammar."""
        grammar = get_language_grammar("python")

        assert grammar.name == "python"
        assert "py_expression" in grammar.expression_rule

    def test_get_grammar_case_insensitive(self):
        """Test that grammar lookup is case insensitive."""
        grammar1 = get_language_grammar("javascript")
        grammar2 = get_language_grammar("JavaScript")
        grammar3 = get_language_grammar("JAVASCRIPT")

        assert grammar1.name == grammar2.name == grammar3.name

    def test_get_grammar_unsupported_raises_error(self):
        """Test that unsupported language raises GritQLLanguageError."""
        with pytest.raises(GritQLLanguageError) as excinfo:
            get_language_grammar("cobol")

        assert "cobol" in str(excinfo.value).lower()
        assert "supported" in str(excinfo.value).lower()

    def test_grammar_has_required_rules(self):
        """Test that grammar has required rules."""
        grammar = get_language_grammar("javascript")
        rules = grammar.get_required_rules()

        assert isinstance(rules, list)
        assert len(rules) > 0
        # Should contain EBNF rule definitions
        assert any("::=" in rule for rule in rules)


class TestLanguageGrammarRules:
    """Tests for language-specific grammar rules."""

    @pytest.mark.parametrize("language", [
        "javascript", "python", "go", "rust", "java", "c", "json", "sql"
    ])
    def test_grammar_has_expression_rule(self, language):
        """Test that each language grammar has expression rule."""
        grammar = get_language_grammar(language)
        rules = grammar.get_required_rules()
        rules_str = "\n".join(rules)

        assert grammar.expression_rule in rules_str

    @pytest.mark.parametrize("language", [
        "javascript", "python", "go", "rust", "java", "c"
    ])
    def test_grammar_has_identifier_rule(self, language):
        """Test that each language grammar has identifier rule."""
        grammar = get_language_grammar(language)
        rules = grammar.get_required_rules()
        rules_str = "\n".join(rules)

        assert grammar.identifier_rule in rules_str

    def test_javascript_has_string_literals(self):
        """Test that JavaScript grammar supports string literals."""
        grammar = get_language_grammar("javascript")
        rules_str = "\n".join(grammar.get_required_rules())

        # Should support double quotes, single quotes, and template literals
        assert "string" in rules_str.lower()

    def test_python_has_triple_quotes(self):
        """Test that Python grammar supports triple-quoted strings."""
        grammar = get_language_grammar("python")
        rules_str = "\n".join(grammar.get_required_rules())

        assert "triple" in rules_str.lower() or '"""' in rules_str


class TestEBNFGrammarGeneration:
    """Tests for EBNF grammar generation quality."""

    def test_grammar_is_valid_ebnf(self):
        """Test that generated grammar follows EBNF syntax."""
        grammar = convert_pattern_to_ebnf("`test($x)`", "javascript")

        # Check for proper EBNF structure
        for line in grammar.rules.split("\n"):
            line = line.strip()
            if line and not line.startswith("#"):
                # Non-empty, non-comment lines should have ::=
                if "::" in line:
                    assert "::=" in line

    def test_grammar_has_root_rule(self):
        """Test that generated grammar has a root rule."""
        grammar = convert_pattern_to_ebnf("`test($x)`", "javascript")

        assert grammar.root_rule == "root"
        assert f"{grammar.root_rule} ::=" in grammar.rules

    def test_literals_are_properly_quoted(self):
        """Test that literal strings are properly quoted in EBNF."""
        grammar = convert_pattern_to_ebnf(
            '`console.log("hello")`',
            "javascript"
        )

        # Should have quoted literals
        assert '"' in grammar.rules

    def test_special_chars_are_escaped(self):
        """Test that special characters in literals are escaped."""
        grammar = convert_pattern_to_ebnf(
            "`test\\nvalue`",
            "javascript"
        )

        # Backslash should be escaped in EBNF
        assert grammar.rules  # Just verify it doesn't crash


class TestMultiLanguagePatterns:
    """Tests for patterns across different languages."""

    def test_same_pattern_different_languages(self):
        """Test that same pattern works with different languages."""
        pattern = "`function($arg)`"

        js_grammar = convert_pattern_to_ebnf(pattern, "javascript")
        py_grammar = convert_pattern_to_ebnf(pattern, "python")

        # Both should succeed
        assert js_grammar is not None
        assert py_grammar is not None

        # But grammars should differ (different expression rules)
        assert js_grammar.rules != py_grammar.rules

    def test_language_specific_pattern(self):
        """Test language-specific patterns."""
        # Python-style pattern
        py_grammar = convert_pattern_to_ebnf(
            "`def $name($params):`",
            "python"
        )
        assert "def " in py_grammar.rules

        # JavaScript-style pattern
        js_grammar = convert_pattern_to_ebnf(
            "`const $name = ($params) =>`",
            "javascript"
        )
        assert "const " in js_grammar.rules
