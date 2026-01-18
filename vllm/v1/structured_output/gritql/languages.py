# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Language grammar definitions for GritQL structured outputs.

This module provides simplified EBNF grammar rules for different programming
languages. These rules define what constitutes valid expressions, statements,
identifiers, etc. in each language.

The grammars are intentionally simplified to balance flexibility with
constraint strength. Full language grammars would be too restrictive.
"""

from dataclasses import dataclass, field
from typing import Callable


class GritQLLanguageError(Exception):
    """Raised when an unsupported language is requested."""
    pass


@dataclass
class LanguageGrammar:
    """Grammar definition for a programming language."""
    name: str
    """Language name (lowercase)"""
    expression_rule: str
    """Name of the rule for expressions"""
    statement_rule: str
    """Name of the rule for statements"""
    identifier_rule: str
    """Name of the rule for identifiers"""
    literal_rule: str
    """Name of the rule for literals"""
    rules: list[str] = field(default_factory=list)
    """EBNF grammar rules"""

    def get_required_rules(self) -> list[str]:
        """Get the EBNF rules needed for this language."""
        return self.rules.copy()


def get_expression_rule(grammar: LanguageGrammar) -> str:
    """Get the expression rule name for a language grammar."""
    return grammar.expression_rule


def get_statement_rule(grammar: LanguageGrammar) -> str:
    """Get the statement rule name for a language grammar."""
    return grammar.statement_rule


def get_identifier_rule(grammar: LanguageGrammar) -> str:
    """Get the identifier rule name for a language grammar."""
    return grammar.identifier_rule


# =============================================================================
# Language Grammar Definitions
# =============================================================================

# Common character classes used across languages
_COMMON_RULES = [
    # Whitespace
    'ws ::= [ \\t\\n\\r]*',
    'ws_required ::= [ \\t\\n\\r]+',

    # Basic characters
    'letter ::= [a-zA-Z]',
    'digit ::= [0-9]',
    'hex_digit ::= [0-9a-fA-F]',
]

# -----------------------------------------------------------------------------
# JavaScript / TypeScript
# -----------------------------------------------------------------------------

_JS_RULES = _COMMON_RULES + [
    # Identifiers
    'js_identifier_start ::= [a-zA-Z_$]',
    'js_identifier_char ::= [a-zA-Z0-9_$]',
    'js_identifier ::= js_identifier_start js_identifier_char*',

    # Literals
    'js_string_double ::= "\\"" [^"\\\\]* "\\""',
    'js_string_single ::= "\'" [^\'\\\\]* "\'"',
    'js_string_template ::= "`" [^`]* "`"',
    'js_string ::= js_string_double | js_string_single | js_string_template',
    'js_number ::= "-"? digit+ ("." digit+)? ([eE] [+-]? digit+)?',
    'js_boolean ::= "true" | "false"',
    'js_null ::= "null" | "undefined"',
    'js_literal ::= js_string | js_number | js_boolean | js_null',

    # Simple expression (non-recursive for safety)
    'js_primary ::= js_literal | js_identifier | "(" ws js_expression ws ")"',
    'js_member_access ::= "." js_identifier | "[" ws js_expression ws "]"',
    'js_call_args ::= "(" ws (js_expression (ws "," ws js_expression)*)? ws ")"',
    'js_postfix ::= js_primary (js_member_access | js_call_args)*',
    'js_unary_op ::= "!" | "~" | "-" | "+" | "typeof " | "void " | "delete "',
    'js_unary ::= js_unary_op* js_postfix',
    'js_binary_op ::= "+" | "-" | "*" | "/" | "%" | "&&" | "||" | "??" | '
                     '"==" | "!=" | "===" | "!==" | "<" | ">" | "<=" | ">="',
    'js_expression ::= js_unary (ws js_binary_op ws js_unary)*',

    # Statements
    'js_var_decl ::= ("var" | "let" | "const") ws_required js_identifier '
                    '(ws "=" ws js_expression)?',
    'js_return ::= "return" (ws_required js_expression)?',
    'js_statement ::= js_var_decl | js_return | js_expression',
]

JAVASCRIPT_GRAMMAR = LanguageGrammar(
    name="javascript",
    expression_rule="js_expression",
    statement_rule="js_statement",
    identifier_rule="js_identifier",
    literal_rule="js_literal",
    rules=_JS_RULES,
)

TYPESCRIPT_GRAMMAR = LanguageGrammar(
    name="typescript",
    expression_rule="js_expression",
    statement_rule="js_statement",
    identifier_rule="js_identifier",
    literal_rule="js_literal",
    rules=_JS_RULES,  # TypeScript extends JavaScript syntax
)

# -----------------------------------------------------------------------------
# Python
# -----------------------------------------------------------------------------

_PYTHON_RULES = _COMMON_RULES + [
    # Identifiers
    'py_identifier_start ::= [a-zA-Z_]',
    'py_identifier_char ::= [a-zA-Z0-9_]',
    'py_identifier ::= py_identifier_start py_identifier_char*',

    # Literals
    'py_string_double ::= "\\"" [^"\\\\]* "\\""',
    'py_string_single ::= "\'" [^\'\\\\]* "\'"',
    'py_string_triple_double ::= "\\"\\"\\""  [^"]*  "\\"\\"\\""',
    'py_string_triple_single ::= "\'\'\'" [^\']* "\'\'\'"',
    'py_string ::= py_string_triple_double | py_string_triple_single | '
                  'py_string_double | py_string_single',
    'py_number ::= "-"? digit+ ("." digit+)? ([eE] [+-]? digit+)?',
    'py_boolean ::= "True" | "False"',
    'py_none ::= "None"',
    'py_literal ::= py_string | py_number | py_boolean | py_none',

    # Expressions
    'py_primary ::= py_literal | py_identifier | "(" ws py_expression ws ")"',
    'py_member_access ::= "." py_identifier | "[" ws py_expression ws "]"',
    'py_call_args ::= "(" ws (py_expression (ws "," ws py_expression)*)? ws ")"',
    'py_postfix ::= py_primary (py_member_access | py_call_args)*',
    'py_unary_op ::= "not " | "-" | "+" | "~"',
    'py_unary ::= py_unary_op* py_postfix',
    'py_binary_op ::= "+" | "-" | "*" | "/" | "//" | "%" | "**" | '
                     '"and" | "or" | "==" | "!=" | "<" | ">" | "<=" | ">=" | '
                     '"in" | "not in" | "is" | "is not"',
    'py_expression ::= py_unary (ws py_binary_op ws py_unary)*',

    # Statements
    'py_assignment ::= py_identifier ws "=" ws py_expression',
    'py_return ::= "return" (ws_required py_expression)?',
    'py_pass ::= "pass"',
    'py_statement ::= py_assignment | py_return | py_pass | py_expression',
]

PYTHON_GRAMMAR = LanguageGrammar(
    name="python",
    expression_rule="py_expression",
    statement_rule="py_statement",
    identifier_rule="py_identifier",
    literal_rule="py_literal",
    rules=_PYTHON_RULES,
)

# -----------------------------------------------------------------------------
# Go
# -----------------------------------------------------------------------------

_GO_RULES = _COMMON_RULES + [
    # Identifiers
    'go_identifier_start ::= [a-zA-Z_]',
    'go_identifier_char ::= [a-zA-Z0-9_]',
    'go_identifier ::= go_identifier_start go_identifier_char*',

    # Literals
    'go_string ::= "\\"" [^"\\\\]* "\\""',
    'go_raw_string ::= "`" [^`]* "`"',
    'go_number ::= "-"? digit+ ("." digit+)?',
    'go_boolean ::= "true" | "false"',
    'go_nil ::= "nil"',
    'go_literal ::= go_string | go_raw_string | go_number | go_boolean | go_nil',

    # Expressions
    'go_primary ::= go_literal | go_identifier | "(" ws go_expression ws ")"',
    'go_member_access ::= "." go_identifier | "[" ws go_expression ws "]"',
    'go_call_args ::= "(" ws (go_expression (ws "," ws go_expression)*)? ws ")"',
    'go_postfix ::= go_primary (go_member_access | go_call_args)*',
    'go_unary_op ::= "!" | "-" | "+" | "*" | "&" | "^"',
    'go_unary ::= go_unary_op* go_postfix',
    'go_binary_op ::= "+" | "-" | "*" | "/" | "%" | '
                     '"&&" | "||" | "==" | "!=" | "<" | ">" | "<=" | ">="',
    'go_expression ::= go_unary (ws go_binary_op ws go_unary)*',

    # Statements
    'go_short_var ::= go_identifier ws ":=" ws go_expression',
    'go_assignment ::= go_identifier ws "=" ws go_expression',
    'go_return ::= "return" (ws_required go_expression)?',
    'go_statement ::= go_short_var | go_assignment | go_return | go_expression',
]

GO_GRAMMAR = LanguageGrammar(
    name="go",
    expression_rule="go_expression",
    statement_rule="go_statement",
    identifier_rule="go_identifier",
    literal_rule="go_literal",
    rules=_GO_RULES,
)

# -----------------------------------------------------------------------------
# Rust
# -----------------------------------------------------------------------------

_RUST_RULES = _COMMON_RULES + [
    # Identifiers
    'rust_identifier_start ::= [a-zA-Z_]',
    'rust_identifier_char ::= [a-zA-Z0-9_]',
    'rust_identifier ::= rust_identifier_start rust_identifier_char*',

    # Literals
    'rust_string ::= "\\"" [^"\\\\]* "\\""',
    'rust_raw_string ::= "r\\"" [^"]* "\\""',
    'rust_char ::= "\'" [^\'\\\\] "\'"',
    'rust_number ::= "-"? digit+ ("." digit+)? ("_" digit+)* '
                    '([iuf] ("8" | "16" | "32" | "64" | "128" | "size"))?',
    'rust_boolean ::= "true" | "false"',
    'rust_literal ::= rust_string | rust_raw_string | rust_char | '
                     'rust_number | rust_boolean',

    # Expressions
    'rust_primary ::= rust_literal | rust_identifier | '
                     '"(" ws rust_expression ws ")"',
    'rust_member_access ::= "." rust_identifier | "[" ws rust_expression ws "]"',
    'rust_call_args ::= "(" ws (rust_expression (ws "," ws rust_expression)*)? '
                       'ws ")"',
    'rust_postfix ::= rust_primary (rust_member_access | rust_call_args | '
                     '"?" | ".await")*',
    'rust_unary_op ::= "!" | "-" | "*" | "&" | "&mut "',
    'rust_unary ::= rust_unary_op* rust_postfix',
    'rust_binary_op ::= "+" | "-" | "*" | "/" | "%" | '
                       '"&&" | "||" | "==" | "!=" | "<" | ">" | "<=" | ">="',
    'rust_expression ::= rust_unary (ws rust_binary_op ws rust_unary)*',

    # Statements
    'rust_let ::= "let" ws_required ("mut" ws_required)? rust_identifier '
                 '(ws "=" ws rust_expression)?',
    'rust_return ::= "return" (ws_required rust_expression)?',
    'rust_statement ::= rust_let | rust_return | rust_expression',
]

RUST_GRAMMAR = LanguageGrammar(
    name="rust",
    expression_rule="rust_expression",
    statement_rule="rust_statement",
    identifier_rule="rust_identifier",
    literal_rule="rust_literal",
    rules=_RUST_RULES,
)

# -----------------------------------------------------------------------------
# Java
# -----------------------------------------------------------------------------

_JAVA_RULES = _COMMON_RULES + [
    # Identifiers
    'java_identifier_start ::= [a-zA-Z_$]',
    'java_identifier_char ::= [a-zA-Z0-9_$]',
    'java_identifier ::= java_identifier_start java_identifier_char*',

    # Literals
    'java_string ::= "\\"" [^"\\\\]* "\\""',
    'java_char ::= "\'" [^\'\\\\] "\'"',
    'java_number ::= "-"? digit+ ("." digit+)? ([eE] [+-]? digit+)? '
                    '([lLfFdD])?',
    'java_boolean ::= "true" | "false"',
    'java_null ::= "null"',
    'java_literal ::= java_string | java_char | java_number | '
                     'java_boolean | java_null',

    # Expressions
    'java_primary ::= java_literal | java_identifier | '
                     '"(" ws java_expression ws ")"',
    'java_member_access ::= "." java_identifier | "[" ws java_expression ws "]"',
    'java_call_args ::= "(" ws (java_expression (ws "," ws java_expression)*)? '
                       'ws ")"',
    'java_postfix ::= java_primary (java_member_access | java_call_args)*',
    'java_unary_op ::= "!" | "~" | "-" | "+" | "++" | "--"',
    'java_unary ::= java_unary_op* java_postfix',
    'java_binary_op ::= "+" | "-" | "*" | "/" | "%" | '
                       '"&&" | "||" | "==" | "!=" | "<" | ">" | "<=" | ">="',
    'java_expression ::= java_unary (ws java_binary_op ws java_unary)*',

    # Statements
    'java_type ::= java_identifier ("<" java_type ("," ws java_type)* ">")? '
                  '("[]")*',
    'java_var_decl ::= java_type ws_required java_identifier '
                      '(ws "=" ws java_expression)?',
    'java_return ::= "return" (ws_required java_expression)?',
    'java_statement ::= java_var_decl | java_return | java_expression',
]

JAVA_GRAMMAR = LanguageGrammar(
    name="java",
    expression_rule="java_expression",
    statement_rule="java_statement",
    identifier_rule="java_identifier",
    literal_rule="java_literal",
    rules=_JAVA_RULES,
)

# -----------------------------------------------------------------------------
# C / C++
# -----------------------------------------------------------------------------

_C_RULES = _COMMON_RULES + [
    # Identifiers
    'c_identifier_start ::= [a-zA-Z_]',
    'c_identifier_char ::= [a-zA-Z0-9_]',
    'c_identifier ::= c_identifier_start c_identifier_char*',

    # Literals
    'c_string ::= "\\"" [^"\\\\]* "\\""',
    'c_char ::= "\'" [^\'\\\\] "\'"',
    'c_number ::= "-"? digit+ ("." digit+)? ([eE] [+-]? digit+)? '
                 '([uUlLfF])*',
    'c_literal ::= c_string | c_char | c_number | "NULL"',

    # Expressions
    'c_primary ::= c_literal | c_identifier | "(" ws c_expression ws ")"',
    'c_member_access ::= "." c_identifier | "->" c_identifier | '
                        '"[" ws c_expression ws "]"',
    'c_call_args ::= "(" ws (c_expression (ws "," ws c_expression)*)? ws ")"',
    'c_postfix ::= c_primary (c_member_access | c_call_args | "++" | "--")*',
    'c_unary_op ::= "!" | "~" | "-" | "+" | "*" | "&" | "++" | "--" | '
                   '"sizeof"',
    'c_unary ::= c_unary_op* c_postfix',
    'c_binary_op ::= "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | '
                    '"&&" | "||" | "&" | "|" | "^" | '
                    '"==" | "!=" | "<" | ">" | "<=" | ">="',
    'c_expression ::= c_unary (ws c_binary_op ws c_unary)*',

    # Statements
    'c_type ::= ("const" ws_required)? c_identifier ("*")*',
    'c_var_decl ::= c_type ws_required c_identifier '
                   '(ws "=" ws c_expression)?',
    'c_return ::= "return" (ws_required c_expression)?',
    'c_statement ::= c_var_decl | c_return | c_expression',
]

C_GRAMMAR = LanguageGrammar(
    name="c",
    expression_rule="c_expression",
    statement_rule="c_statement",
    identifier_rule="c_identifier",
    literal_rule="c_literal",
    rules=_C_RULES,
)

CPP_GRAMMAR = LanguageGrammar(
    name="cpp",
    expression_rule="c_expression",
    statement_rule="c_statement",
    identifier_rule="c_identifier",
    literal_rule="c_literal",
    rules=_C_RULES,  # C++ extends C syntax (simplified)
)

# -----------------------------------------------------------------------------
# JSON
# -----------------------------------------------------------------------------

_JSON_RULES = _COMMON_RULES + [
    # JSON values
    'json_string ::= "\\"" [^"\\\\]* "\\""',
    'json_number ::= "-"? digit+ ("." digit+)? ([eE] [+-]? digit+)?',
    'json_boolean ::= "true" | "false"',
    'json_null ::= "null"',
    'json_array ::= "[" ws (json_value (ws "," ws json_value)*)? ws "]"',
    'json_object ::= "{" ws (json_string ws ":" ws json_value '
                   '(ws "," ws json_string ws ":" ws json_value)*)? ws "}"',
    'json_value ::= json_string | json_number | json_boolean | '
                   'json_null | json_array | json_object',
]

JSON_GRAMMAR = LanguageGrammar(
    name="json",
    expression_rule="json_value",
    statement_rule="json_value",
    identifier_rule="json_string",
    literal_rule="json_value",
    rules=_JSON_RULES,
)

# -----------------------------------------------------------------------------
# YAML
# -----------------------------------------------------------------------------

_YAML_RULES = _COMMON_RULES + [
    # YAML basics (simplified)
    'yaml_string ::= [^\\n:,\\[\\]{}#]+',
    'yaml_quoted_string ::= "\\"" [^"\\\\]* "\\""',
    'yaml_number ::= "-"? digit+ ("." digit+)?',
    'yaml_boolean ::= "true" | "false" | "yes" | "no"',
    'yaml_null ::= "null" | "~"',
    'yaml_scalar ::= yaml_quoted_string | yaml_number | yaml_boolean | '
                    'yaml_null | yaml_string',
    'yaml_value ::= yaml_scalar',
]

YAML_GRAMMAR = LanguageGrammar(
    name="yaml",
    expression_rule="yaml_value",
    statement_rule="yaml_value",
    identifier_rule="yaml_string",
    literal_rule="yaml_scalar",
    rules=_YAML_RULES,
)

# -----------------------------------------------------------------------------
# SQL
# -----------------------------------------------------------------------------

_SQL_RULES = _COMMON_RULES + [
    # SQL identifiers
    'sql_identifier ::= [a-zA-Z_][a-zA-Z0-9_]*',
    'sql_quoted_identifier ::= "\\"" [^"]* "\\""',

    # SQL literals
    'sql_string ::= "\'" [^\']* "\'"',
    'sql_number ::= "-"? digit+ ("." digit+)?',
    'sql_null ::= "NULL"',
    'sql_literal ::= sql_string | sql_number | sql_null',

    # SQL expressions (simplified)
    'sql_column_ref ::= (sql_identifier ".")? sql_identifier',
    'sql_primary ::= sql_literal | sql_column_ref | "(" ws sql_expression ws ")"',
    'sql_binary_op ::= "+" | "-" | "*" | "/" | "=" | "<>" | "!=" | '
                      '"<" | ">" | "<=" | ">=" | "AND" | "OR" | "LIKE"',
    'sql_expression ::= sql_primary (ws sql_binary_op ws sql_primary)*',

    # SQL clauses
    'sql_select_item ::= sql_expression (ws_required "AS" ws_required '
                        'sql_identifier)?',
    'sql_select_list ::= sql_select_item (ws "," ws sql_select_item)*',
    'sql_from_clause ::= "FROM" ws_required sql_identifier '
                        '(ws_required sql_identifier)?',
    'sql_where_clause ::= "WHERE" ws_required sql_expression',
    'sql_statement ::= "SELECT" ws_required sql_select_list ws_required '
                      'sql_from_clause (ws_required sql_where_clause)?',
]

SQL_GRAMMAR = LanguageGrammar(
    name="sql",
    expression_rule="sql_expression",
    statement_rule="sql_statement",
    identifier_rule="sql_identifier",
    literal_rule="sql_literal",
    rules=_SQL_RULES,
)

# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------

_HTML_RULES = _COMMON_RULES + [
    # HTML basics
    'html_tag_name ::= [a-zA-Z][a-zA-Z0-9]*',
    'html_attr_name ::= [a-zA-Z_:][a-zA-Z0-9_:\\-\\.]*',
    'html_attr_value ::= "\\"" [^"]* "\\""',
    'html_attribute ::= html_attr_name (ws "=" ws html_attr_value)?',
    'html_attributes ::= (ws_required html_attribute)*',
    'html_text ::= [^<>]+',
    'html_element ::= "<" html_tag_name html_attributes ws ">" '
                     '(html_text | html_element)* "</" html_tag_name ">" | '
                     '"<" html_tag_name html_attributes ws "/>"',
]

HTML_GRAMMAR = LanguageGrammar(
    name="html",
    expression_rule="html_element",
    statement_rule="html_element",
    identifier_rule="html_tag_name",
    literal_rule="html_text",
    rules=_HTML_RULES,
)

# -----------------------------------------------------------------------------
# CSS
# -----------------------------------------------------------------------------

_CSS_RULES = _COMMON_RULES + [
    # CSS basics
    'css_identifier ::= [a-zA-Z_\\-][a-zA-Z0-9_\\-]*',
    'css_class ::= "." css_identifier',
    'css_id ::= "#" css_identifier',
    'css_element ::= css_identifier',
    'css_selector ::= (css_class | css_id | css_element)+',
    'css_property ::= css_identifier',
    'css_value ::= [^;{}]+',
    'css_declaration ::= css_property ws ":" ws css_value',
    'css_declarations ::= css_declaration (ws ";" ws css_declaration)* ";"?',
    'css_rule ::= css_selector ws "{" ws css_declarations ws "}"',
]

CSS_GRAMMAR = LanguageGrammar(
    name="css",
    expression_rule="css_value",
    statement_rule="css_rule",
    identifier_rule="css_identifier",
    literal_rule="css_value",
    rules=_CSS_RULES,
)

# =============================================================================
# Language Registry
# =============================================================================

_LANGUAGE_GRAMMARS: dict[str, LanguageGrammar] = {
    "javascript": JAVASCRIPT_GRAMMAR,
    "js": JAVASCRIPT_GRAMMAR,
    "typescript": TYPESCRIPT_GRAMMAR,
    "ts": TYPESCRIPT_GRAMMAR,
    "python": PYTHON_GRAMMAR,
    "py": PYTHON_GRAMMAR,
    "go": GO_GRAMMAR,
    "golang": GO_GRAMMAR,
    "rust": RUST_GRAMMAR,
    "rs": RUST_GRAMMAR,
    "java": JAVA_GRAMMAR,
    "c": C_GRAMMAR,
    "cpp": CPP_GRAMMAR,
    "c++": CPP_GRAMMAR,
    "json": JSON_GRAMMAR,
    "yaml": YAML_GRAMMAR,
    "yml": YAML_GRAMMAR,
    "sql": SQL_GRAMMAR,
    "html": HTML_GRAMMAR,
    "css": CSS_GRAMMAR,
}

SUPPORTED_LANGUAGES = frozenset(_LANGUAGE_GRAMMARS.keys())


def get_language_grammar(language: str) -> LanguageGrammar:
    """
    Get the grammar definition for a programming language.

    Args:
        language: Language name (case-insensitive).

    Returns:
        LanguageGrammar for the specified language.

    Raises:
        GritQLLanguageError: If the language is not supported.
    """
    lang_lower = language.lower()
    if lang_lower not in _LANGUAGE_GRAMMARS:
        supported = ", ".join(sorted(set(
            g.name for g in _LANGUAGE_GRAMMARS.values()
        )))
        raise GritQLLanguageError(
            f"Unsupported language: '{language}'. "
            f"Supported languages: {supported}"
        )
    return _LANGUAGE_GRAMMARS[lang_lower]


def is_language_supported(language: str) -> bool:
    """Check if a language is supported."""
    return language.lower() in _LANGUAGE_GRAMMARS


def register_language_grammar(
    name: str,
    grammar: LanguageGrammar,
    aliases: list[str] | None = None
) -> None:
    """
    Register a custom language grammar.

    Args:
        name: Primary language name.
        grammar: Grammar definition.
        aliases: Optional list of alternative names.
    """
    _LANGUAGE_GRAMMARS[name.lower()] = grammar
    if aliases:
        for alias in aliases:
            _LANGUAGE_GRAMMARS[alias.lower()] = grammar
