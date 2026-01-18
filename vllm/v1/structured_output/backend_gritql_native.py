# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Native GritQL Backend for vLLM Structured Outputs.

This backend provides AST-aware code generation constraints using native
GritQL pattern matching. It uses Rust bindings (via PyO3) for optimal
performance when available, falling back to a pure Python implementation.
"""

from __future__ import annotations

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

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers import TokenizerLike

# Import native GritQL module
try:
    from vllm.v1.structured_output.gritql_native import (
        CompiledPattern,
        compile_pattern,
        is_language_supported,
        get_supported_languages,
        NATIVE_AVAILABLE,
    )
except ImportError:
    # If the module structure doesn't exist yet, try direct import
    from vllm.v1.structured_output.gritql_native.python.vllm.v1.structured_output.gritql_native import (
        CompiledPattern,
        compile_pattern,
        is_language_supported,
        get_supported_languages,
        NATIVE_AVAILABLE,
    )


logger = init_logger(__name__)


class NativeGritQLGrammar(StructuredOutputGrammar):
    """
    Request-level grammar for native GritQL pattern matching.

    This grammar uses the compiled GritQL pattern to constrain token
    generation based on AST-aware pattern matching.
    """

    def __init__(
        self,
        compiled_pattern: CompiledPattern,
        tokenizer: "TokenizerLike",
        vocab_size: int,
    ):
        self.compiled_pattern = compiled_pattern
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self._terminated = False
        self._vocab_tokens: list[str] | None = None
        self._bitmask_cache: dict[int, list[int]] = {}

    def _get_vocab_tokens(self) -> list[str]:
        """Get vocabulary tokens for bitmask generation."""
        if self._vocab_tokens is None:
            self._vocab_tokens = []
            for token_id in range(self.vocab_size):
                try:
                    token = self.tokenizer.decode([token_id])
                    self._vocab_tokens.append(token)
                except Exception:
                    self._vocab_tokens.append("")
        return self._vocab_tokens

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        """
        Accept tokens and advance the grammar state.

        Args:
            request_id: The unique identifier for the request.
            tokens: A list of token IDs to evaluate.

        Returns:
            True if the tokens are accepted, False otherwise.
        """
        if self._terminated:
            return False

        # Decode tokens to text
        try:
            text = self.tokenizer.decode(tokens)
        except Exception:
            return False

        # Accept tokens through the compiled pattern
        accepted = self.compiled_pattern.accept_tokens(text)

        # Check if pattern matching is complete
        if self.compiled_pattern.is_terminated():
            self._terminated = True

        return accepted

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        """
        Validate tokens without advancing the grammar state.

        Args:
            tokens: A list of token IDs to validate.

        Returns:
            A list of accepted token IDs (prefix of input).
        """
        if self._terminated:
            return []

        accepted_tokens = []
        for i, token_id in enumerate(tokens):
            try:
                text = self.tokenizer.decode([token_id])
                validated = self.compiled_pattern.validate_tokens(text)
                if validated:
                    accepted_tokens.append(token_id)
                else:
                    break
            except Exception:
                break

        return accepted_tokens

    def rollback(self, num_tokens: int) -> None:
        """
        Roll back the grammar state by a specified number of tokens.

        Args:
            num_tokens: The number of tokens to roll back.
        """
        self.compiled_pattern.rollback(num_tokens)
        self._terminated = False
        self._bitmask_cache.clear()

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        """
        Fill the bitmask for a specific batch index.

        Args:
            bitmask: The bitmask tensor to fill.
            batch_index: The index in the bitmask to fill.
        """
        if self._terminated:
            # No tokens allowed when terminated
            bitmask[batch_index].fill_(0)
            return

        # Get the bitmask from the compiled pattern
        vocab_tokens = self._get_vocab_tokens()
        pattern_bitmask = self.compiled_pattern.fill_bitmask(vocab_tokens)

        # Convert to tensor and fill
        # The bitmask format is int32 packed bits
        bitmask_tensor = torch.tensor(
            pattern_bitmask,
            dtype=torch.int32,
            device=bitmask.device
        )

        # Ensure bitmask fits
        min_len = min(len(pattern_bitmask), bitmask.shape[1])
        bitmask[batch_index, :min_len] = bitmask_tensor[:min_len]

    def is_terminated(self) -> bool:
        """
        Check if the grammar matching is complete.

        Returns:
            True if complete, False otherwise.
        """
        return self._terminated or self.compiled_pattern.is_terminated()

    def reset(self) -> None:
        """Reset the grammar state."""
        self.compiled_pattern.reset()
        self._terminated = False
        self._bitmask_cache.clear()


@dataclass
class NativeGritQLBackend(StructuredOutputBackend):
    """
    Engine-level backend for native GritQL structured outputs.

    This backend uses native GritQL pattern matching (with Rust bindings
    when available) for AST-aware code generation constraints.
    """

    vllm_config: "VllmConfig"
    tokenizer: "TokenizerLike"
    vocab_size: int

    def __post_init__(self):
        """Initialize the backend."""
        if NATIVE_AVAILABLE:
            logger.info("Using native GritQL backend with Rust bindings")
        else:
            logger.info("Using native GritQL backend with Python fallback")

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
            A compiled NativeGritQLGrammar.
        """
        if request_type != StructuredOutputOptions.GRITQL_NATIVE:
            raise ValueError(
                f"NativeGritQLBackend only supports GRITQL_NATIVE, "
                f"got {request_type}"
            )

        # Parse the grammar spec
        spec = json.loads(grammar_spec)
        pattern = spec["pattern"]
        language = spec["language"]

        # Validate language
        if not is_language_supported(language):
            supported = get_supported_languages()
            raise ValueError(
                f"Unsupported language '{language}'. "
                f"Supported languages: {supported}"
            )

        # Compile the pattern
        compiled = compile_pattern(pattern, language)

        return NativeGritQLGrammar(
            compiled_pattern=compiled,
            tokenizer=self.tokenizer,
            vocab_size=self.vocab_size,
        )

    def allocate_token_bitmask(self, max_num_seqs: int) -> torch.Tensor:
        """
        Allocate a token bitmask for the specified maximum number of sequences.

        Args:
            max_num_seqs: The maximum number of sequences.

        Returns:
            A tensor for the bitmask.
        """
        # Calculate bitmask size (packed int32)
        bitmask_width = (self.vocab_size + 31) // 32
        return torch.zeros(
            (max_num_seqs, bitmask_width),
            dtype=torch.int32,
            device="cpu"
        )

    def destroy(self) -> None:
        """Clean up resources."""
        pass


def validate_gritql_native_grammar(params: "SamplingParams") -> None:
    """
    Validate a native GritQL pattern for structured outputs.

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
        raise ValueError("gritql_language is required for native GritQL")

    if not is_language_supported(language):
        supported = get_supported_languages()
        raise ValueError(
            f"Unsupported language '{language}' for native GritQL. "
            f"Supported languages: {supported}"
        )

    # Try to compile the pattern to validate it
    try:
        compiled = compile_pattern(pattern, language)
        # Quick validation - check that it parses
        segments = compiled.get_segments()
        if not segments:
            raise ValueError(f"Pattern '{pattern}' produced no segments")
    except Exception as e:
        raise ValueError(
            f"Invalid GritQL pattern '{pattern}': {e}"
        ) from e

    # Set the backend
    so_params._backend = "gritql-native"
