# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Native GritQL pattern matching for vLLM structured outputs.

This module provides AST-aware code generation constraints using GritQL patterns.
When the Rust extension is available, it uses native pattern matching for
optimal performance. Otherwise, it falls back to a pure Python implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

# Try to import the native Rust module
try:
    from ._gritql_native import (
        CompiledPattern as NativeCompiledPattern,
        compile_pattern as native_compile_pattern,
        is_language_supported as native_is_language_supported,
        get_supported_languages as native_get_supported_languages,
    )
    NATIVE_AVAILABLE = True
except ImportError:
    NATIVE_AVAILABLE = False
    NativeCompiledPattern = None
    native_compile_pattern = None
    native_is_language_supported = None
    native_get_supported_languages = None

if TYPE_CHECKING:
    pass


class SegmentType(Enum):
    """Type of pattern segment."""
    LITERAL = auto()
    METAVARIABLE = auto()
    REST_PATTERN = auto()
    OPTIONAL = auto()


@dataclass
class PatternSegment:
    """A segment in the parsed pattern."""
    segment_type: SegmentType
    value: str
    node_type: str | None = None


@dataclass
class MatchState:
    """State of pattern matching during generation."""
    position: int = 0
    segment_index: int = 0
    bindings: dict[str, str] = field(default_factory=dict)
    is_complete: bool = False
    is_failed: bool = False
    history: list[tuple[int, int, dict[str, str]]] = field(default_factory=list)


class PythonCompiledPattern:
    """Pure Python implementation of compiled pattern matching."""

    def __init__(self, pattern: str, language: str):
        self._pattern = pattern
        self._language = language
        self._segments = self._parse_pattern(pattern)
        self._state = MatchState()

    @property
    def pattern(self) -> str:
        return self._pattern

    @property
    def language(self) -> str:
        return self._language

    def _parse_pattern(self, pattern: str) -> list[PatternSegment]:
        """Parse a GritQL pattern into segments."""
        segments = []
        current_literal = ""
        i = 0

        while i < len(pattern):
            ch = pattern[i]

            if ch == '$':
                # Save current literal if any
                if current_literal:
                    segments.append(PatternSegment(
                        segment_type=SegmentType.LITERAL,
                        value=current_literal
                    ))
                    current_literal = ""

                # Check for rest pattern ($...name)
                if pattern[i:i+4].startswith('$...'):
                    i += 4
                    name = ""
                    while i < len(pattern) and (pattern[i].isalnum()
                                                 or pattern[i] == '_'):
                        name += pattern[i]
                        i += 1
                    segments.append(PatternSegment(
                        segment_type=SegmentType.REST_PATTERN,
                        value=name
                    ))
                else:
                    # Regular metavariable
                    i += 1
                    name = ""
                    while i < len(pattern) and (pattern[i].isalnum()
                                                 or pattern[i] == '_'):
                        name += pattern[i]
                        i += 1
                    segments.append(PatternSegment(
                        segment_type=SegmentType.METAVARIABLE,
                        value=name,
                        node_type=self._infer_node_type(name)
                    ))
            else:
                current_literal += ch
                i += 1

        # Save remaining literal
        if current_literal:
            segments.append(PatternSegment(
                segment_type=SegmentType.LITERAL,
                value=current_literal
            ))

        return segments

    def _infer_node_type(self, name: str) -> str | None:
        """Infer node type from metavariable name conventions."""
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
            return 'function'
        if 'arg' in name_lower or 'param' in name_lower:
            return 'argument'
        return None

    def accept_tokens(self, text: str) -> bool:
        """Accept tokens and advance the match state."""
        if self._state.is_failed or self._state.is_complete:
            return False

        # Save state for rollback
        self._state.history.append((
            self._state.position,
            self._state.segment_index,
            dict(self._state.bindings)
        ))

        return self._try_match_text(text)

    def _try_match_text(self, text: str) -> bool:
        """Try to match text against the current segment."""
        if self._state.segment_index >= len(self._segments):
            self._state.is_complete = True
            return True

        segment = self._segments[self._state.segment_index]

        if segment.segment_type == SegmentType.LITERAL:
            remaining = segment.value[self._state.position:]
            if remaining.startswith(text) or text.startswith(remaining):
                self._state.position += len(text)
                if self._state.position >= len(segment.value):
                    self._state.segment_index += 1
                    self._state.position = 0
                return True
            else:
                self._state.is_failed = True
                return False

        elif segment.segment_type == SegmentType.METAVARIABLE:
            # Accept if text is valid code for this language
            if self._is_valid_code_fragment(text, segment.node_type):
                if segment.value not in self._state.bindings:
                    self._state.bindings[segment.value] = ""
                self._state.bindings[segment.value] += text

                # Check if we should move to next segment
                if self._state.segment_index + 1 < len(self._segments):
                    next_seg = self._segments[self._state.segment_index + 1]
                    if next_seg.segment_type == SegmentType.LITERAL:
                        if text.endswith(next_seg.value[:1]):
                            self._state.segment_index += 1
                            self._state.position = 1
                return True
            else:
                self._state.is_failed = True
                return False

        elif segment.segment_type == SegmentType.REST_PATTERN:
            if segment.value not in self._state.bindings:
                self._state.bindings[segment.value] = ""
            self._state.bindings[segment.value] += text
            return True

        return False

    def _is_valid_code_fragment(
        self,
        text: str,
        expected_type: str | None
    ) -> bool:
        """Check if text is a valid code fragment for the language."""
        if not text:
            return True

        # Language-specific valid characters
        valid_chars = {
            "javascript": set("abcdefghijklmnopqrstuvwxyz"
                              "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                              "0123456789._[](){}:;,\"'`+-*/%=<>!&|?@#$^~\\ \n\t"),
            "typescript": set("abcdefghijklmnopqrstuvwxyz"
                              "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                              "0123456789._[](){}:;<>,\"'`+-*/%=!&|?@#$^~\\ \n\t"),
            "python": set("abcdefghijklmnopqrstuvwxyz"
                          "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                          "0123456789._[](){}:,\"'+-*/%=<>!&|@#\\ \n\t"),
            "rust": set("abcdefghijklmnopqrstuvwxyz"
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                        "0123456789._[](){}:;<>,\"'+-*/%=!&|?@#$^~\\ \n\t"),
            "go": set("abcdefghijklmnopqrstuvwxyz"
                      "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      "0123456789._[](){}:,\"'+-*/%=<>!&|^~\\ \n\t"),
        }

        lang_chars = valid_chars.get(
            self._language,
            set("abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789._[](){}:;<>,\"'+-*/%=!&|?@#$^~\\ \n\t")
        )

        return all(c in lang_chars for c in text)

    def validate_tokens(self, text: str) -> str:
        """Validate tokens without advancing state."""
        if self._state.is_failed or self._state.is_complete:
            return ""

        # Try matching character by character
        accepted = ""
        for ch in text:
            test_text = accepted + ch
            if self._would_match(test_text):
                accepted += ch
            else:
                break

        return accepted

    def _would_match(self, text: str) -> bool:
        """Check if text would match without advancing state."""
        if self._state.segment_index >= len(self._segments):
            return False

        segment = self._segments[self._state.segment_index]

        if segment.segment_type == SegmentType.LITERAL:
            remaining = segment.value[self._state.position:]
            return remaining.startswith(text) or text.startswith(remaining)

        elif segment.segment_type == SegmentType.METAVARIABLE:
            return self._is_valid_code_fragment(text, segment.node_type)

        elif segment.segment_type == SegmentType.REST_PATTERN:
            return True

        return False

    def rollback(self, steps: int) -> None:
        """Rollback the match state by a number of steps."""
        for _ in range(steps):
            if self._state.history:
                pos, seg_idx, bindings = self._state.history.pop()
                self._state.position = pos
                self._state.segment_index = seg_idx
                self._state.bindings = bindings
                self._state.is_failed = False
                self._state.is_complete = False
            else:
                break

    def is_terminated(self) -> bool:
        """Check if the pattern matching is complete."""
        return self._state.is_complete or self._state.is_failed

    def reset(self) -> None:
        """Reset the match state."""
        self._state = MatchState()

    def get_bindings(self) -> dict[str, str]:
        """Get current metavariable bindings."""
        return dict(self._state.bindings)

    def get_allowed_prefixes(self, max_prefixes: int = 100) -> list[str]:
        """Get allowed token prefixes for the current state."""
        if self._state.is_complete or self._state.is_failed:
            return []

        if self._state.segment_index >= len(self._segments):
            return []

        segment = self._segments[self._state.segment_index]

        if segment.segment_type == SegmentType.LITERAL:
            remaining = segment.value[self._state.position:]
            return [remaining] if remaining else []

        elif segment.segment_type == SegmentType.METAVARIABLE:
            return self._get_prefixes_for_type(
                segment.node_type,
                max_prefixes
            )

        elif segment.segment_type == SegmentType.REST_PATTERN:
            return self._get_general_prefixes(max_prefixes)

        return []

    def _get_prefixes_for_type(
        self,
        node_type: str | None,
        max_prefixes: int
    ) -> list[str]:
        """Get allowed prefixes based on expected node type."""
        if node_type == 'identifier':
            return self._get_identifier_prefixes()[:max_prefixes]
        elif node_type == 'string':
            return self._get_string_prefixes()[:max_prefixes]
        elif node_type == 'number':
            return self._get_number_prefixes()[:max_prefixes]
        elif node_type == 'expression':
            return self._get_expression_prefixes()[:max_prefixes]
        elif node_type == 'statement':
            return self._get_statement_prefixes()[:max_prefixes]
        else:
            return self._get_general_prefixes(max_prefixes)

    def _get_identifier_prefixes(self) -> list[str]:
        """Get common identifier prefixes."""
        prefixes = [chr(c) for c in range(ord('a'), ord('z') + 1)]
        prefixes += [chr(c) for c in range(ord('A'), ord('Z') + 1)]
        prefixes.append('_')
        if self._language == 'python':
            prefixes.extend(['self', 'cls', '__'])
        elif self._language in ('javascript', 'typescript'):
            prefixes.extend(['this', 'async', 'await'])
        return prefixes

    def _get_string_prefixes(self) -> list[str]:
        """Get string literal prefixes."""
        if self._language == 'python':
            return ['"', "'", 'f"', "f'", 'r"', "r'", '"""', "'''"]
        elif self._language in ('javascript', 'typescript'):
            return ['"', "'", '`']
        elif self._language == 'rust':
            return ['"', 'r"', 'r#"']
        else:
            return ['"', "'"]

    def _get_number_prefixes(self) -> list[str]:
        """Get number literal prefixes."""
        return ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
                '0x', '0b', '0o', '.']

    def _get_expression_prefixes(self) -> list[str]:
        """Get expression prefixes."""
        prefixes = self._get_identifier_prefixes()
        prefixes.extend(self._get_string_prefixes())
        prefixes.extend(self._get_number_prefixes())
        prefixes.extend(['(', '[', '{', '!', '-', '+'])
        if self._language in ('javascript', 'typescript'):
            prefixes.extend(['async ', 'await ', 'new ', 'typeof '])
        elif self._language == 'python':
            prefixes.extend(['lambda ', 'not ', 'yield '])
        elif self._language == 'rust':
            prefixes.extend(['&', '*', 'Box::', 'move |'])
        return prefixes

    def _get_statement_prefixes(self) -> list[str]:
        """Get statement prefixes."""
        if self._language == 'python':
            return ['if ', 'for ', 'while ', 'def ', 'class ', 'return ',
                    'import ', 'from ', 'try:', 'with ', 'raise ',
                    'assert ', 'pass', 'break', 'continue']
        elif self._language in ('javascript', 'typescript'):
            return ['if ', 'for ', 'while ', 'function ', 'const ',
                    'let ', 'var ', 'return ', 'import ', 'export ',
                    'async ', 'try {', 'throw ', 'class ']
        elif self._language == 'rust':
            return ['if ', 'for ', 'while ', 'fn ', 'let ', 'const ',
                    'return ', 'use ', 'struct ', 'impl ', 'match ',
                    'pub ', 'mod ']
        elif self._language == 'go':
            return ['if ', 'for ', 'func ', 'var ', 'const ',
                    'return ', 'import ', 'type ', 'struct ', 'switch ']
        else:
            return self._get_general_prefixes(20)

    def _get_general_prefixes(self, max_count: int = 100) -> list[str]:
        """Get general code prefixes."""
        prefixes = [chr(c) for c in range(ord('a'), ord('z') + 1)]
        prefixes += [chr(c) for c in range(ord('A'), ord('Z') + 1)]
        prefixes += [chr(c) for c in range(ord('0'), ord('9') + 1)]
        prefixes.extend(['_', '"', "'", '(', ')', '[', ']', '{', '}',
                         '.', ',', ':', ';', ' ', '\n'])
        return prefixes[:max_count]

    def fill_bitmask(self, vocab_tokens: list[str]) -> list[int]:
        """Fill a bitmask indicating which tokens are allowed."""
        num_tokens = len(vocab_tokens)
        bitmask_size = (num_tokens + 31) // 32
        bitmask = [0] * bitmask_size

        if self._state.is_complete or self._state.is_failed:
            return bitmask

        if self._state.segment_index >= len(self._segments):
            return bitmask

        # For each token, check if it could continue a valid match
        for idx, token in enumerate(vocab_tokens):
            if self._would_match(token):
                word_idx = idx // 32
                bit_idx = idx % 32
                bitmask[word_idx] |= (1 << bit_idx)

        return bitmask

    def get_segments(self) -> list[str]:
        """Get the segments of the pattern."""
        return [f"{seg.segment_type.name}:{seg.value}" for seg in self._segments]


# Choose implementation based on availability
if NATIVE_AVAILABLE:
    CompiledPattern = NativeCompiledPattern
    compile_pattern = native_compile_pattern
    is_language_supported = native_is_language_supported
    get_supported_languages = native_get_supported_languages
else:
    CompiledPattern = PythonCompiledPattern

    def compile_pattern(pattern: str, language: str) -> PythonCompiledPattern:
        """Compile a GritQL pattern."""
        return PythonCompiledPattern(pattern, language)

    def is_language_supported(language: str) -> bool:
        """Check if a language is supported."""
        return language in {
            "javascript", "typescript", "python", "rust",
            "go", "java", "c", "cpp", "json", "yaml",
            "sql", "html", "css"
        }

    def get_supported_languages() -> list[str]:
        """Get list of supported languages."""
        return [
            "javascript", "typescript", "python", "rust",
            "go", "java", "c", "cpp", "json", "yaml",
            "sql", "html", "css"
        ]


__all__ = [
    "CompiledPattern",
    "compile_pattern",
    "is_language_supported",
    "get_supported_languages",
    "NATIVE_AVAILABLE",
]
