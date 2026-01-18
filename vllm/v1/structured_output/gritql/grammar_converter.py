# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Convert GritQL patterns to EBNF grammars for constrained generation.

This module transforms parsed GritQL patterns into EBNF grammar rules that
can be processed by existing structured output backends (xgrammar, guidance).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.structured_output.gritql.parser import (
    GritQLPattern,
    PatternSegment,
    SegmentType,
    parse_gritql_pattern,
)
from vllm.v1.structured_output.gritql.languages import (
    get_language_grammar,
    get_expression_rule,
    get_statement_rule,
    get_identifier_rule,
    LanguageGrammar,
)

if TYPE_CHECKING:
    pass


class GritQLConversionError(Exception):
    """Raised when a GritQL pattern cannot be converted to EBNF."""
    pass


@dataclass
class EBNFGrammar:
    """Generated EBNF grammar from a GritQL pattern."""
    rules: str
    """The complete EBNF grammar as a string"""
    root_rule: str
    """Name of the root rule"""
    language: str
    """Target language the grammar is for"""
    pattern: str
    """Original GritQL pattern"""

    def __str__(self) -> str:
        return self.rules


def _escape_ebnf_literal(text: str) -> str:
    """
    Escape a literal string for use in EBNF.

    EBNF literals are typically quoted with double quotes, so we need to
    escape any internal double quotes and backslashes.
    """
    # Escape backslashes first, then quotes
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _escape_char_for_ebnf(char: str) -> str:
    """Escape a single character for EBNF character class."""
    if char == '"':
        return '\\"'
    if char == "\\":
        return "\\\\"
    if char == "\n":
        return "\\n"
    if char == "\r":
        return "\\r"
    if char == "\t":
        return "\\t"
    return char


def _generate_literal_rule(literal: str, rule_name: str) -> str:
    """
    Generate an EBNF rule for a literal string.

    For simple strings, we generate a direct literal match.
    For strings with special characters, we may need character-level rules.
    """
    # Check if literal contains characters that need special handling
    if all(c.isprintable() and c not in '"\\\n\r\t' for c in literal):
        # Simple case: just quote the literal
        return f'{rule_name} ::= {_escape_ebnf_literal(literal)}'

    # Complex case: build character sequence
    char_rules = []
    for i, char in enumerate(literal):
        escaped = _escape_char_for_ebnf(char)
        char_rules.append(f'"{escaped}"')

    return f'{rule_name} ::= {" ".join(char_rules)}'


def _infer_metavar_type(
    pattern: GritQLPattern,
    var_name: str,
    language_grammar: LanguageGrammar
) -> str:
    """
    Infer the grammatical type of a metavariable based on context.

    This examines the surrounding literals to determine what kind of
    language construct the metavariable should match.

    Returns the EBNF rule name to use for this metavariable.
    """
    from vllm.v1.structured_output.gritql.parser import extract_metavar_context

    contexts = extract_metavar_context(pattern, var_name)
    if not contexts:
        # Default to expression
        return get_expression_rule(language_grammar)

    # Analyze the first occurrence's context
    before, after = contexts[0]

    # Heuristics for determining type
    if before is not None:
        before_stripped = before.rstrip()

        # Function call argument context: func($arg) or func($arg,
        if before_stripped.endswith("(") or before_stripped.endswith(","):
            return get_expression_rule(language_grammar)

        # Assignment context: $var =
        if after and after.lstrip().startswith("="):
            return get_identifier_rule(language_grammar)

        # Property access context: .$prop or ["$prop"]
        if before_stripped.endswith("."):
            return get_identifier_rule(language_grammar)

        # Method chain context: .method($arg)
        if "." in before_stripped:
            return get_expression_rule(language_grammar)

        # Class body or function body: { $body }
        if before_stripped.endswith("{"):
            return get_statement_rule(language_grammar)

    # Default to expression (most flexible)
    return get_expression_rule(language_grammar)


def _generate_metavar_rule(
    var_name: str,
    rule_name: str,
    pattern: GritQLPattern,
    language_grammar: LanguageGrammar
) -> tuple[str, list[str]]:
    """
    Generate EBNF rule(s) for a metavariable.

    Returns:
        Tuple of (main_rule, additional_rules) where additional_rules
        are any helper rules needed.
    """
    # Infer the type of construct this metavar should match
    type_rule = _infer_metavar_type(pattern, var_name, language_grammar)

    # Reference the language grammar's rule
    main_rule = f'{rule_name} ::= {type_rule}'

    return main_rule, []


def _generate_spread_rule(
    var_name: str,
    rule_name: str,
    pattern: GritQLPattern,
    language_grammar: LanguageGrammar
) -> tuple[str, list[str]]:
    """
    Generate EBNF rule(s) for a spread metavariable ($...name).

    Spread variables match zero or more items, typically statements or
    list elements.
    """
    # For spread, we allow zero or more of the inferred type
    type_rule = _infer_metavar_type(pattern, var_name, language_grammar)

    # Create a repetition rule
    main_rule = f'{rule_name} ::= ({type_rule})*'

    return main_rule, []


def convert_pattern_to_ebnf(
    pattern: str | GritQLPattern,
    language: str
) -> EBNFGrammar:
    """
    Convert a GritQL pattern to an EBNF grammar.

    Args:
        pattern: GritQL pattern string or parsed pattern.
        language: Target programming language (e.g., 'javascript', 'python').

    Returns:
        EBNFGrammar with the generated grammar rules.

    Raises:
        GritQLConversionError: If the pattern cannot be converted.

    Example:
        >>> grammar = convert_pattern_to_ebnf(
        ...     "`console.log($msg)`",
        ...     "javascript"
        ... )
        >>> print(grammar)
        root ::= lit_0 metavar_msg lit_1
        lit_0 ::= "console.log("
        metavar_msg ::= expression
        lit_1 ::= ")"
        ...
    """
    # Parse pattern if needed
    if isinstance(pattern, str):
        try:
            parsed = parse_gritql_pattern(pattern)
        except Exception as e:
            raise GritQLConversionError(f"Failed to parse pattern: {e}") from e
    else:
        parsed = pattern

    # Get language grammar
    try:
        lang_grammar = get_language_grammar(language)
    except Exception as e:
        raise GritQLConversionError(
            f"Unsupported language '{language}': {e}"
        ) from e

    # Generate rules
    rules: list[str] = []
    root_parts: list[str] = []
    additional_rules: list[str] = []

    # Track used rule names for uniqueness
    literal_count = 0
    metavar_rules: dict[str, str] = {}  # var_name -> rule_name

    for segment in parsed.segments:
        if segment.type == SegmentType.LITERAL:
            # Generate literal rule
            rule_name = f"lit_{literal_count}"
            literal_count += 1

            rule = _generate_literal_rule(segment.content, rule_name)
            rules.append(rule)
            root_parts.append(rule_name)

        elif segment.type == SegmentType.METAVAR:
            # Generate metavariable rule (reuse if same name)
            var_name = segment.content
            if var_name == "_":
                # Anonymous metavar gets unique rule each time
                rule_name = f"anon_{len(metavar_rules)}"
            elif var_name in metavar_rules:
                # Reuse existing rule
                root_parts.append(metavar_rules[var_name])
                continue
            else:
                rule_name = f"metavar_{var_name}"
                metavar_rules[var_name] = rule_name

            rule, extra = _generate_metavar_rule(
                var_name, rule_name, parsed, lang_grammar
            )
            rules.append(rule)
            additional_rules.extend(extra)
            root_parts.append(rule_name)

        elif segment.type == SegmentType.SPREAD:
            # Generate spread rule
            var_name = segment.content
            rule_name = f"spread_{var_name}"

            if var_name not in metavar_rules:
                metavar_rules[var_name] = rule_name
                rule, extra = _generate_spread_rule(
                    var_name, rule_name, parsed, lang_grammar
                )
                rules.append(rule)
                additional_rules.extend(extra)

            root_parts.append(metavar_rules[var_name])

    # Build root rule
    root_rule_name = "root"
    root_rule = f'{root_rule_name} ::= {" ".join(root_parts)}'

    # Combine all rules
    all_rules = [root_rule] + rules + additional_rules

    # Add language grammar rules
    lang_rules = lang_grammar.get_required_rules()
    all_rules.extend(lang_rules)

    grammar_str = "\n\n".join(all_rules)

    return EBNFGrammar(
        rules=grammar_str,
        root_rule=root_rule_name,
        language=language,
        pattern=parsed.original
    )


def validate_conversion(pattern: str, language: str) -> tuple[bool, str | None]:
    """
    Validate that a pattern can be converted to EBNF.

    Args:
        pattern: GritQL pattern string.
        language: Target programming language.

    Returns:
        Tuple of (is_valid, error_message).
        error_message is None if valid.
    """
    try:
        convert_pattern_to_ebnf(pattern, language)
        return True, None
    except GritQLConversionError as e:
        return False, str(e)
    except Exception as e:
        return False, f"Unexpected error: {e}"
