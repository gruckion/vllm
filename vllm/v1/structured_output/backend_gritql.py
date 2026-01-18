# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
GritQL Backend for vLLM Structured Outputs (EBNF Conversion).

This backend provides AST-aware code generation constraints by converting
GritQL patterns to EBNF grammars that can be processed by the xgrammar backend.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.v1.structured_output.backend_types import (
    StructuredOutputBackend,
    StructuredOutputGrammar,
    StructuredOutputOptions,
)
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers import TokenizerLike

logger = init_logger(__name__)


# Supported languages and their EBNF grammar rules
LANGUAGE_GRAMMARS: dict[str, dict[str, str]] = {
    "javascript": {
        "identifier": r'[a-zA-Z_$][a-zA-Z0-9_$]*',
        "string": r'"[^"]*"|\'[^\']*\'|`[^`]*`',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?',
        "expression": r'[a-zA-Z_$][a-zA-Z0-9_$]*(\.[a-zA-Z_$][a-zA-Z0-9_$]*|\([^)]*\)|\[[^\]]*\])*',
        "statement": r'[^;{}\n]+[;\n]?',
        "function_call": r'[a-zA-Z_$][a-zA-Z0-9_$]*\([^)]*\)',
        "property": r'\.[a-zA-Z_$][a-zA-Z0-9_$]*',
    },
    "typescript": {
        "identifier": r'[a-zA-Z_$][a-zA-Z0-9_$]*',
        "string": r'"[^"]*"|\'[^\']*\'|`[^`]*`',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?',
        "expression": r'[a-zA-Z_$][a-zA-Z0-9_$]*(\.[a-zA-Z_$][a-zA-Z0-9_$]*|\([^)]*\)|\[[^\]]*\])*',
        "statement": r'[^;{}\n]+[;\n]?',
        "type": r'[a-zA-Z_][a-zA-Z0-9_]*(<[^>]+>)?(\[\])?',
    },
    "python": {
        "identifier": r'[a-zA-Z_][a-zA-Z0-9_]*',
        "string": r'f?"[^"]*"|f?\'[^\']*\'|"""[^"]*"""|\'\'\'[^\']*\'\'\'',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?',
        "expression": r'[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*|\([^)]*\)|\[[^\]]*\])*',
        "statement": r'[^\n:]+:?\n?',
        "decorator": r'@[a-zA-Z_][a-zA-Z0-9_]*(\([^)]*\))?',
    },
    "rust": {
        "identifier": r'[a-zA-Z_][a-zA-Z0-9_]*',
        "string": r'"[^"]*"|r#"[^"]*"#',
        "number": r'-?[0-9]+(_[0-9]+)*(\.[0-9]+)?([eE][+-]?[0-9]+)?',
        "expression": r'[a-zA-Z_][a-zA-Z0-9_]*(::|\.|->)[a-zA-Z_][a-zA-Z0-9_]*|\([^)]*\)',
        "statement": r'[^;{}\n]+[;\n]?',
        "type": r'[a-zA-Z_][a-zA-Z0-9_]*(<[^>]+>)?',
    },
    "go": {
        "identifier": r'[a-zA-Z_][a-zA-Z0-9_]*',
        "string": r'"[^"]*"|`[^`]*`',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?',
        "expression": r'[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*|\([^)]*\)|\[[^\]]*\])*',
        "statement": r'[^\n{}\n]+\n?',
    },
    "java": {
        "identifier": r'[a-zA-Z_$][a-zA-Z0-9_$]*',
        "string": r'"[^"]*"',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?[fFdDlL]?',
        "expression": r'[a-zA-Z_$][a-zA-Z0-9_$]*(\.[a-zA-Z_$][a-zA-Z0-9_$]*|\([^)]*\)|\[[^\]]*\])*',
        "statement": r'[^;{}\n]+[;\n]?',
    },
    "c": {
        "identifier": r'[a-zA-Z_][a-zA-Z0-9_]*',
        "string": r'"[^"]*"',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?[fFlL]?',
        "expression": r'[a-zA-Z_][a-zA-Z0-9_]*(->|\.|)[a-zA-Z_][a-zA-Z0-9_]*|\([^)]*\)',
        "statement": r'[^;{}\n]+[;\n]?',
    },
    "cpp": {
        "identifier": r'[a-zA-Z_][a-zA-Z0-9_]*',
        "string": r'"[^"]*"|R"[^)]*\([^)]*\)[^"]*"',
        "number": r'-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?[fFlL]?',
        "expression": r'[a-zA-Z_][a-zA-Z0-9_]*(::|\.|->)[a-zA-Z_][a-zA-Z0-9_]*|\([^)]*\)',
        "statement": r'[^;{}\n]+[;\n]?',
    },
}


def parse_gritql_pattern(pattern: str) -> list[tuple[str, str | None]]:
    """
    Parse a GritQL pattern into segments.

    Returns a list of tuples where each tuple is (segment_type, value).
    segment_type is 'literal', 'metavar', or 'rest'.
    """
    segments = []
    i = 0

    while i < len(pattern):
        if pattern[i] == '$':
            # Check for rest pattern ($...name)
            if pattern[i:i+4].startswith('$...'):
                i += 4
                name = ""
                while i < len(pattern) and (pattern[i].isalnum() or pattern[i] == '_'):
                    name += pattern[i]
                    i += 1
                segments.append(('rest', name))
            else:
                # Regular metavariable
                i += 1
                name = ""
                while i < len(pattern) and (pattern[i].isalnum() or pattern[i] == '_'):
                    name += pattern[i]
                    i += 1
                segments.append(('metavar', name))
        else:
            # Collect literal text
            literal = ""
            while i < len(pattern) and pattern[i] != '$':
                literal += pattern[i]
                i += 1
            if literal:
                segments.append(('literal', literal))

    return segments


def infer_node_type(name: str) -> str | None:
    """Infer the expected node type from a metavariable name."""
    name_lower = name.lower()
    if name == '_':
        return None  # Wildcard
    if 'expr' in name_lower or 'val' in name_lower:
        return 'expression'
    if 'stmt' in name_lower or 'statement' in name_lower:
        return 'statement'
    if 'ident' in name_lower or 'name' in name_lower:
        return 'identifier'
    if 'str' in name_lower or 'string' in name_lower:
        return 'string'
    if 'num' in name_lower or 'number' in name_lower:
        return 'number'
    if 'func' in name_lower or 'fn' in name_lower:
        return 'function_call'
    if 'prop' in name_lower or 'attr' in name_lower:
        return 'property'
    if 'type' in name_lower:
        return 'type'
    return 'expression'  # Default to expression


def escape_literal_for_ebnf(literal: str) -> str:
    """Escape a literal string for use in EBNF grammar."""
    escaped = literal.replace('\\', '\\\\')
    escaped = escaped.replace('"', '\\"')
    escaped = escaped.replace('\n', '\\n')
    escaped = escaped.replace('\t', '\\t')
    return f'"{escaped}"'


def convert_pattern_to_ebnf(pattern: str, language: str) -> str:
    """
    Convert a GritQL pattern to an EBNF grammar.

    Args:
        pattern: The GritQL pattern string.
        language: The target programming language.

    Returns:
        An EBNF grammar string.
    """
    if language not in LANGUAGE_GRAMMARS:
        raise ValueError(
            f"Unsupported language '{language}'. "
            f"Supported: {list(LANGUAGE_GRAMMARS.keys())}"
        )

    lang_grammar = LANGUAGE_GRAMMARS[language]
    segments = parse_gritql_pattern(pattern)

    if not segments:
        raise ValueError(f"Empty or invalid pattern: {pattern}")

    # Build EBNF rules
    rules = []
    rule_parts = []

    for i, (seg_type, value) in enumerate(segments):
        if seg_type == 'literal':
            rule_parts.append(escape_literal_for_ebnf(value))
        elif seg_type == 'metavar':
            node_type = infer_node_type(value)
            if node_type and node_type in lang_grammar:
                # Use language-specific rule
                rule_name = f"metavar_{i}"
                rule_regex = lang_grammar[node_type]
                rules.append(f'{rule_name} ::= /{rule_regex}/')
                rule_parts.append(rule_name)
            else:
                # Generic expression
                rule_name = f"metavar_{i}"
                rule_regex = lang_grammar.get('expression', r'[^\s]+')
                rules.append(f'{rule_name} ::= /{rule_regex}/')
                rule_parts.append(rule_name)
        elif seg_type == 'rest':
            # Rest pattern matches zero or more items
            rule_name = f"rest_{i}"
            rule_regex = r'.*'  # Match anything
            rules.append(f'{rule_name} ::= /{rule_regex}/')
            rule_parts.append(rule_name)

    # Create the main rule
    main_rule = "root ::= " + " ".join(rule_parts)
    rules.insert(0, main_rule)

    return "\n".join(rules)


class GritQLGrammar(StructuredOutputGrammar):
    """
    Request-level grammar wrapper for GritQL patterns.

    This wraps an underlying xgrammar/guidance grammar that was compiled
    from the EBNF representation of the GritQL pattern.
    """

    def __init__(self, underlying_grammar: StructuredOutputGrammar):
        self._grammar = underlying_grammar

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        return self._grammar.accept_tokens(request_id, tokens)

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        return self._grammar.validate_tokens(tokens)

    def rollback(self, num_tokens: int) -> None:
        self._grammar.rollback(num_tokens)

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        self._grammar.fill_bitmask(bitmask, batch_index)

    def is_terminated(self) -> bool:
        return self._grammar.is_terminated()

    def reset(self) -> None:
        self._grammar.reset()


@dataclass
class GritQLBackend(StructuredOutputBackend):
    """
    Engine-level backend for GritQL structured outputs using EBNF conversion.

    This backend converts GritQL patterns to EBNF grammars and uses
    the xgrammar backend for token constraint generation.
    """

    vllm_config: "VllmConfig"
    tokenizer: "TokenizerLike"
    vocab_size: int

    def __post_init__(self):
        """Initialize the underlying xgrammar backend."""
        self._xgrammar_backend = XgrammarBackend(
            vllm_config=self.vllm_config,
            tokenizer=self.tokenizer,
            vocab_size=self.vocab_size,
        )
        logger.info("GritQL backend initialized with xgrammar for EBNF processing")

    def compile_grammar(
        self,
        request_type: StructuredOutputOptions,
        grammar_spec: str
    ) -> StructuredOutputGrammar:
        """
        Compile a GritQL pattern into a structured output grammar.

        Args:
            request_type: The type of structured output request.
            grammar_spec: JSON string containing pattern and language.

        Returns:
            A compiled GritQLGrammar wrapping the xgrammar result.
        """
        if request_type != StructuredOutputOptions.GRITQL:
            raise ValueError(
                f"GritQLBackend only supports GRITQL, got {request_type}"
            )

        # Parse the grammar spec
        spec = json.loads(grammar_spec)
        pattern = spec["pattern"]
        language = spec["language"]

        # Convert GritQL pattern to EBNF
        ebnf_grammar = convert_pattern_to_ebnf(pattern, language)

        # Compile using xgrammar backend
        underlying = self._xgrammar_backend.compile_grammar(
            StructuredOutputOptions.GRAMMAR,
            ebnf_grammar
        )

        return GritQLGrammar(underlying)

    def allocate_token_bitmask(self, max_num_seqs: int) -> torch.Tensor:
        """Delegate to xgrammar backend."""
        return self._xgrammar_backend.allocate_token_bitmask(max_num_seqs)

    def destroy(self) -> None:
        """Clean up resources."""
        self._xgrammar_backend.destroy()


def validate_gritql_grammar(params: "SamplingParams") -> None:
    """
    Validate a GritQL pattern for structured outputs.

    This function is called during request processing to validate
    the GritQL pattern before grammar compilation.

    Args:
        params: The sampling parameters containing structured outputs config.

    Raises:
        ValueError: If the pattern or language is invalid.
    """
    so_params = params.structured_outputs
    if so_params is None or so_params.gritql is None:
        raise ValueError("No GritQL pattern specified")

    pattern = so_params.gritql
    language = so_params.gritql_language

    if not language:
        raise ValueError("gritql_language is required for GritQL")

    if language not in LANGUAGE_GRAMMARS:
        raise ValueError(
            f"Unsupported language '{language}' for GritQL. "
            f"Supported languages: {list(LANGUAGE_GRAMMARS.keys())}"
        )

    # Try to parse and convert the pattern to validate it
    try:
        segments = parse_gritql_pattern(pattern)
        if not segments:
            raise ValueError(f"Pattern '{pattern}' produced no segments")

        # Try converting to EBNF
        ebnf = convert_pattern_to_ebnf(pattern, language)
        if not ebnf:
            raise ValueError(f"Failed to convert pattern '{pattern}' to EBNF")
    except Exception as e:
        raise ValueError(
            f"Invalid GritQL pattern '{pattern}': {e}"
        ) from e

    # Set the backend
    so_params._backend = "gritql"
