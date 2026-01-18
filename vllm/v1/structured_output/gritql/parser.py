# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
GritQL pattern parser for extracting literals and metavariables.

This module parses GritQL-style code patterns and extracts:
- Literal segments (fixed text that must appear in output)
- Metavariable positions ($name, $_, $...rest)
- Pattern structure for grammar generation
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator
import re


class GritQLParseError(Exception):
    """Raised when a GritQL pattern cannot be parsed."""
    pass


class SegmentType(Enum):
    """Type of segment in a parsed GritQL pattern."""
    LITERAL = auto()  # Fixed text that must appear
    METAVAR = auto()  # Single metavariable ($name or $_)
    SPREAD = auto()   # Spread metavariable ($...rest)


@dataclass
class PatternSegment:
    """A segment of a parsed GritQL pattern."""
    type: SegmentType
    content: str
    """For LITERAL: the literal text
       For METAVAR/SPREAD: the variable name (without $ prefix)"""
    position: int
    """Start position in original pattern"""

    def is_anonymous(self) -> bool:
        """Check if this is an anonymous metavariable ($_)."""
        return self.type == SegmentType.METAVAR and self.content == "_"


@dataclass
class GritQLPattern:
    """Parsed GritQL pattern with extracted segments."""
    original: str
    """The original pattern string (with or without backticks)"""
    segments: list[PatternSegment] = field(default_factory=list)
    """Ordered list of pattern segments"""
    metavariables: dict[str, list[int]] = field(default_factory=dict)
    """Map from metavariable name to list of segment indices"""

    def __post_init__(self):
        # Build metavariable index
        for i, seg in enumerate(self.segments):
            if seg.type in (SegmentType.METAVAR, SegmentType.SPREAD):
                if seg.content not in self.metavariables:
                    self.metavariables[seg.content] = []
                self.metavariables[seg.content].append(i)

    def get_literals(self) -> list[str]:
        """Get all literal segments in order."""
        return [seg.content for seg in self.segments
                if seg.type == SegmentType.LITERAL]

    def get_metavar_names(self) -> set[str]:
        """Get unique metavariable names (excluding $_)."""
        return {name for name in self.metavariables.keys() if name != "_"}

    def iter_segments(self) -> Iterator[PatternSegment]:
        """Iterate over segments in order."""
        yield from self.segments

    def has_spread(self) -> bool:
        """Check if pattern contains spread metavariables."""
        return any(seg.type == SegmentType.SPREAD for seg in self.segments)

    def is_simple(self) -> bool:
        """Check if this is a simple pattern (no spread, no nested structures)."""
        return not self.has_spread() and len(self.segments) <= 10


# Regex patterns for parsing
_METAVAR_PATTERN = re.compile(r'\$(\.\.\.)?([\w_]+|\$)')
_BACKTICK_PATTERN = re.compile(r'^`(.+)`$', re.DOTALL)


def _strip_backticks(pattern: str) -> str:
    """Remove surrounding backticks if present."""
    pattern = pattern.strip()
    match = _BACKTICK_PATTERN.match(pattern)
    if match:
        return match.group(1)
    return pattern


def _tokenize_pattern(pattern: str) -> list[tuple[SegmentType, str, int]]:
    """
    Tokenize a GritQL pattern into segments.

    Returns list of (type, content, position) tuples.
    """
    tokens: list[tuple[SegmentType, str, int]] = []
    pos = 0

    while pos < len(pattern):
        # Try to match a metavariable
        match = _METAVAR_PATTERN.match(pattern, pos)
        if match:
            spread_prefix = match.group(1)  # "..." or None
            var_name = match.group(2)

            # Handle $$ as literal $
            if var_name == "$":
                tokens.append((SegmentType.LITERAL, "$", pos))
            elif spread_prefix:
                # Spread metavariable: $...name
                tokens.append((SegmentType.SPREAD, var_name, pos))
            else:
                # Regular metavariable: $name or $_
                tokens.append((SegmentType.METAVAR, var_name, pos))

            pos = match.end()
        else:
            # Find next metavariable or end of pattern
            next_meta = _METAVAR_PATTERN.search(pattern, pos)
            end_pos = next_meta.start() if next_meta else len(pattern)

            # Extract literal segment
            literal = pattern[pos:end_pos]
            if literal:
                tokens.append((SegmentType.LITERAL, literal, pos))

            pos = end_pos

    return tokens


def _merge_adjacent_literals(
    tokens: list[tuple[SegmentType, str, int]]
) -> list[tuple[SegmentType, str, int]]:
    """Merge adjacent literal segments."""
    if not tokens:
        return tokens

    merged: list[tuple[SegmentType, str, int]] = []

    for token in tokens:
        if (merged and
            merged[-1][0] == SegmentType.LITERAL and
            token[0] == SegmentType.LITERAL):
            # Merge with previous literal
            prev_type, prev_content, prev_pos = merged[-1]
            merged[-1] = (prev_type, prev_content + token[1], prev_pos)
        else:
            merged.append(token)

    return merged


def parse_gritql_pattern(pattern: str) -> GritQLPattern:
    """
    Parse a GritQL pattern string into a structured representation.

    Args:
        pattern: GritQL pattern, optionally wrapped in backticks.
                 Examples:
                 - `console.log($msg)`
                 - `fetch($url).then($handler)`
                 - `class $name { $...body }`

    Returns:
        GritQLPattern with extracted segments and metavariable info.

    Raises:
        GritQLParseError: If the pattern is invalid.

    Example:
        >>> pattern = parse_gritql_pattern("`console.log($msg)`")
        >>> pattern.get_literals()
        ['console.log(', ')']
        >>> pattern.get_metavar_names()
        {'msg'}
    """
    if not pattern or not pattern.strip():
        raise GritQLParseError("Pattern cannot be empty")

    # Strip backticks if present
    inner_pattern = _strip_backticks(pattern)

    if not inner_pattern:
        raise GritQLParseError("Pattern cannot be empty after removing backticks")

    # Tokenize the pattern
    tokens = _tokenize_pattern(inner_pattern)

    # Merge adjacent literals
    tokens = _merge_adjacent_literals(tokens)

    # Convert to PatternSegment objects
    segments = [
        PatternSegment(type=seg_type, content=content, position=pos)
        for seg_type, content, pos in tokens
    ]

    # Validate pattern structure
    if not segments:
        raise GritQLParseError("Pattern must contain at least one segment")

    # Check for unbalanced structures in literals
    _validate_balanced_structures(segments)

    return GritQLPattern(original=pattern, segments=segments)


def _validate_balanced_structures(segments: list[PatternSegment]) -> None:
    """
    Validate that brackets/parens in literal segments are balanced.

    This is a basic check - full validation happens during grammar conversion.
    """
    # Combine all literals
    full_literal = "".join(
        seg.content for seg in segments if seg.type == SegmentType.LITERAL
    )

    # Track bracket balance
    brackets = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []

    # Skip string literals and comments for balance checking
    in_string = False
    string_char = None
    i = 0

    while i < len(full_literal):
        char = full_literal[i]

        # Handle string literals
        if char in ('"', "'", "`") and (i == 0 or full_literal[i-1] != "\\"):
            if not in_string:
                in_string = True
                string_char = char
            elif char == string_char:
                in_string = False
                string_char = None
            i += 1
            continue

        if in_string:
            i += 1
            continue

        # Check brackets
        if char in brackets:
            stack.append(brackets[char])
        elif char in brackets.values():
            if not stack:
                # Unbalanced closing bracket - might be completed by metavar
                pass
            elif stack[-1] == char:
                stack.pop()
            # else: mismatched bracket, but might be valid with metavars

        i += 1

    # Note: We don't raise an error for unbalanced brackets because
    # metavariables might complete them. The full validation happens
    # during grammar conversion.


def validate_pattern_syntax(pattern: str) -> tuple[bool, str | None]:
    """
    Validate a GritQL pattern without fully parsing it.

    Args:
        pattern: The pattern to validate.

    Returns:
        Tuple of (is_valid, error_message).
        error_message is None if valid.
    """
    try:
        parse_gritql_pattern(pattern)
        return True, None
    except GritQLParseError as e:
        return False, str(e)


def extract_metavar_context(
    pattern: GritQLPattern,
    var_name: str
) -> list[tuple[str | None, str | None]]:
    """
    Extract the context (surrounding literals) for a metavariable.

    Args:
        pattern: Parsed GritQL pattern.
        var_name: Name of the metavariable (without $).

    Returns:
        List of (before_literal, after_literal) tuples for each occurrence.
        None values indicate pattern boundary.
    """
    if var_name not in pattern.metavariables:
        return []

    contexts: list[tuple[str | None, str | None]] = []

    for seg_idx in pattern.metavariables[var_name]:
        # Find preceding literal
        before: str | None = None
        for i in range(seg_idx - 1, -1, -1):
            if pattern.segments[i].type == SegmentType.LITERAL:
                before = pattern.segments[i].content
                break

        # Find following literal
        after: str | None = None
        for i in range(seg_idx + 1, len(pattern.segments)):
            if pattern.segments[i].type == SegmentType.LITERAL:
                after = pattern.segments[i].content
                break

        contexts.append((before, after))

    return contexts
