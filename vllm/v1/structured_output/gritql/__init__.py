# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
GritQL structured outputs support for vLLM.

This module provides AST-aware code generation constraints using GritQL patterns.
GritQL patterns are converted to EBNF grammars that can be processed by existing
structured output backends (xgrammar, guidance).

Example usage:
    structured_outputs = StructuredOutputsParams(
        gritql="`fetch($url).then($handler)`",
        gritql_language="javascript"
    )
"""

from vllm.v1.structured_output.gritql.parser import (
    GritQLPattern,
    GritQLParseError,
    parse_gritql_pattern,
)
from vllm.v1.structured_output.gritql.grammar_converter import (
    convert_pattern_to_ebnf,
    GritQLConversionError,
)
from vllm.v1.structured_output.gritql.languages import (
    SUPPORTED_LANGUAGES,
    get_language_grammar,
    GritQLLanguageError,
)

__all__ = [
    "GritQLPattern",
    "GritQLParseError",
    "parse_gritql_pattern",
    "convert_pattern_to_ebnf",
    "GritQLConversionError",
    "SUPPORTED_LANGUAGES",
    "get_language_grammar",
    "GritQLLanguageError",
]
