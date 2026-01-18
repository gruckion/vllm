# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
GritQL backend for structured outputs.

This backend converts GritQL patterns to EBNF grammars and delegates
the actual constrained decoding to the xgrammar backend.

Approach A: GritQL → EBNF Grammar Conversion
- Parse GritQL pattern
- Convert to EBNF grammar using language-specific rules
- Compile with xgrammar for efficient token mask generation
"""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.v1.structured_output.backend_types import (
    StructuredOutputBackend,
    StructuredOutputGrammar,
    StructuredOutputOptions,
)
from vllm.v1.structured_output.gritql import (
    GritQLParseError,
    GritQLConversionError,
    GritQLLanguageError,
    parse_gritql_pattern,
    convert_pattern_to_ebnf,
    SUPPORTED_LANGUAGES,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers import TokenizerLike

logger = init_logger(__name__)

# Try to import xgrammar for the underlying grammar compilation
try:
    import xgrammar as xgr
    XGRAMMAR_AVAILABLE = True
except ImportError:
    XGRAMMAR_AVAILABLE = False
    xgr = None


class GritQLGrammar(StructuredOutputGrammar):
    """
    GritQL grammar wrapper that delegates to xgrammar.

    This class wraps an xgrammar GrammarMatcher and provides the
    StructuredOutputGrammar interface for vLLM's structured output system.
    """

    def __init__(
        self,
        matcher: "xgr.GrammarMatcher",
        pattern: str,
        language: str,
        ebnf_grammar: str,
    ):
        """
        Initialize the GritQL grammar.

        Args:
            matcher: xgrammar GrammarMatcher for token mask generation.
            pattern: Original GritQL pattern string.
            language: Target programming language.
            ebnf_grammar: Generated EBNF grammar string.
        """
        self.matcher = matcher
        self.pattern = pattern
        self.language = language
        self.ebnf_grammar = ebnf_grammar
        self._num_processed_tokens = 0

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        """
        Accept tokens and advance the grammar state.

        Args:
            request_id: Request identifier (unused, for interface compatibility).
            tokens: List of token IDs to accept.

        Returns:
            True if all tokens were accepted, False otherwise.
        """
        for token in tokens:
            if not self.matcher.accept_token(token):
                return False
            self._num_processed_tokens += 1
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        """
        Validate tokens without advancing state.

        Args:
            tokens: List of token IDs to validate.

        Returns:
            Prefix of tokens that are valid.
        """
        accepted: list[int] = []
        # Save current state
        initial_tokens = self._num_processed_tokens

        for token in tokens:
            if self.matcher.accept_token(token):
                accepted.append(token)
                self._num_processed_tokens += 1
            else:
                break

        # Rollback to initial state
        if len(accepted) > 0:
            self.rollback(len(accepted))

        return accepted

    def rollback(self, num_tokens: int) -> None:
        """
        Rollback grammar state by the specified number of tokens.

        Args:
            num_tokens: Number of tokens to rollback.
        """
        if num_tokens > 0:
            self.matcher.rollback(num_tokens)
            self._num_processed_tokens -= num_tokens

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        """
        Fill the token bitmask for the current grammar state.

        Args:
            bitmask: Token bitmask tensor to fill.
            batch_index: Index in the batch for this grammar.
        """
        self.matcher.fill_next_token_bitmask(bitmask, batch_index)

    def is_terminated(self) -> bool:
        """Check if the grammar has reached a terminal state."""
        return self.matcher.is_terminated()

    def reset(self) -> None:
        """Reset the grammar to initial state."""
        self.matcher.reset()
        self._num_processed_tokens = 0


@dataclass
class GritQLBackend(StructuredOutputBackend):
    """
    GritQL backend for structured outputs using EBNF conversion.

    This backend:
    1. Parses GritQL patterns
    2. Converts them to EBNF grammars with language-specific rules
    3. Compiles the grammar using xgrammar
    4. Provides token masks for constrained generation
    """

    vllm_config: "VllmConfig"
    tokenizer: "TokenizerLike"
    vocab_size: int

    def __post_init__(self):
        """Initialize the xgrammar compiler."""
        if not XGRAMMAR_AVAILABLE:
            raise ImportError(
                "xgrammar is required for GritQL structured outputs. "
                "Install it with: pip install xgrammar"
            )

        # Get tokenizer info for xgrammar
        try:
            self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                self.tokenizer,
                vocab_size=self.vocab_size
            )
        except Exception as e:
            logger.warning(
                "Failed to create TokenizerInfo from HuggingFace tokenizer: %s. "
                "Falling back to vocabulary-based initialization.", e
            )
            # Fallback: create from vocabulary
            if hasattr(self.tokenizer, 'get_vocab'):
                vocab = self.tokenizer.get_vocab()
            else:
                vocab = {
                    self.tokenizer.decode([i]): i
                    for i in range(self.vocab_size)
                }
            self.tokenizer_info = xgr.TokenizerInfo(
                encoded_vocab=list(vocab.keys())
            )

        # Create grammar compiler with caching
        cache_limit = 128 * 1024 * 1024  # 128 MB cache
        self.compiler = xgr.GrammarCompiler(
            self.tokenizer_info,
            cache_enabled=True,
            cache_limit_bytes=cache_limit
        )

        logger.info(
            "GritQL backend initialized with xgrammar. "
            "Supported languages: %s",
            ", ".join(sorted(set(
                lang for lang in SUPPORTED_LANGUAGES
                if not lang.endswith('++')  # Skip aliases
            )))
        )

    def compile_grammar(
        self,
        request_type: StructuredOutputOptions,
        grammar_spec: str
    ) -> GritQLGrammar:
        """
        Compile a GritQL pattern into a grammar for constrained decoding.

        Args:
            request_type: Should be StructuredOutputOptions.GRITQL.
            grammar_spec: JSON string containing pattern and language.

        Returns:
            GritQLGrammar ready for token mask generation.

        Raises:
            ValueError: If the request type is not GRITQL.
            GritQLParseError: If the pattern is invalid.
            GritQLConversionError: If conversion to EBNF fails.
        """
        if request_type != StructuredOutputOptions.GRITQL:
            raise ValueError(
                f"GritQLBackend only handles GRITQL requests, got {request_type}"
            )

        # Parse the grammar spec (JSON with pattern and language)
        try:
            spec = json.loads(grammar_spec)
            pattern = spec["pattern"]
            language = spec["language"]
        except (json.JSONDecodeError, KeyError) as e:
            raise ValueError(
                f"Invalid GritQL grammar spec. Expected JSON with 'pattern' "
                f"and 'language' keys: {e}"
            ) from e

        # Convert GritQL pattern to EBNF
        try:
            ebnf_grammar = convert_pattern_to_ebnf(pattern, language)
        except (GritQLParseError, GritQLConversionError, GritQLLanguageError) as e:
            raise GritQLConversionError(
                f"Failed to convert GritQL pattern to EBNF: {e}"
            ) from e

        # Compile the EBNF grammar with xgrammar
        try:
            compiled = self.compiler.compile_grammar(ebnf_grammar.rules)
        except Exception as e:
            logger.error(
                "Failed to compile EBNF grammar with xgrammar. "
                "Pattern: %s, Language: %s, EBNF:\n%s",
                pattern, language, ebnf_grammar.rules
            )
            raise GritQLConversionError(
                f"Failed to compile generated EBNF with xgrammar: {e}"
            ) from e

        # Create grammar matcher
        matcher = xgr.GrammarMatcher(compiled)

        return GritQLGrammar(
            matcher=matcher,
            pattern=pattern,
            language=language,
            ebnf_grammar=ebnf_grammar.rules
        )

    def allocate_token_bitmask(self, max_num_seqs: int) -> torch.Tensor:
        """
        Allocate a token bitmask tensor.

        Args:
            max_num_seqs: Maximum number of sequences in a batch.

        Returns:
            Tensor for storing token bitmasks.
        """
        return xgr.allocate_token_bitmask(max_num_seqs, self.tokenizer_info)

    def destroy(self) -> None:
        """Clean up resources."""
        # xgrammar handles its own cleanup
        pass


def validate_gritql_grammar(params: "SamplingParams") -> None:
    """
    Validate a GritQL pattern can be used for structured outputs.

    Args:
        params: SamplingParams containing gritql and gritql_language.

    Raises:
        ValueError: If the pattern or language is invalid.
    """
    from vllm.sampling_params import SamplingParams

    so_params = params.structured_outputs
    if so_params is None or so_params.gritql is None:
        return

    pattern = so_params.gritql
    language = so_params.gritql_language

    if language is None:
        raise ValueError(
            "gritql_language must be specified when using gritql constraint"
        )

    # Check language support
    if language.lower() not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(set(
            lang for lang in SUPPORTED_LANGUAGES
            if not lang.endswith('++')
        )))
        raise ValueError(
            f"Unsupported GritQL language: '{language}'. "
            f"Supported: {supported}"
        )

    # Try to parse the pattern
    try:
        parsed = parse_gritql_pattern(pattern)
    except GritQLParseError as e:
        raise ValueError(f"Invalid GritQL pattern: {e}") from e

    # Try to convert to EBNF
    try:
        convert_pattern_to_ebnf(parsed, language)
    except GritQLConversionError as e:
        raise ValueError(f"Cannot convert GritQL pattern to grammar: {e}") from e

    # Set the backend to gritql
    so_params._backend = "gritql"


def create_gritql_backend(
    vllm_config: "VllmConfig",
    tokenizer: "TokenizerLike",
    vocab_size: int
) -> GritQLBackend:
    """
    Factory function to create a GritQL backend.

    Args:
        vllm_config: vLLM configuration.
        tokenizer: Tokenizer for the model.
        vocab_size: Vocabulary size.

    Returns:
        Configured GritQLBackend instance.
    """
    return GritQLBackend(
        vllm_config=vllm_config,
        tokenizer=tokenizer,
        vocab_size=vocab_size
    )
