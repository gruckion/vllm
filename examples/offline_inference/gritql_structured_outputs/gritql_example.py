# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Example demonstrating GritQL structured outputs in vLLM.

GritQL patterns provide AST-aware code generation constraints,
enabling more precise control over generated code structure.
"""

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


def example_javascript_fetch():
    """Generate a fetch API call using GritQL pattern."""
    print("=" * 60)
    print("Example 1: JavaScript Fetch Pattern")
    print("=" * 60)

    llm = LLM(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    # GritQL pattern for fetch().then() chain
    pattern = "fetch($url).then($handler)"

    structured_params = StructuredOutputsParams(
        gritql=pattern,
        gritql_language="javascript"
    )

    sampling_params = SamplingParams(
        max_tokens=100,
        structured_outputs=structured_params
    )

    prompt = "Generate a fetch API call that gets user data from /api/users and logs the JSON response"

    outputs = llm.generate([prompt], sampling_params=sampling_params)

    print(f"Pattern: {pattern}")
    print(f"Generated code: {outputs[0].outputs[0].text}")
    print()


def example_python_function():
    """Generate a Python function using GritQL pattern."""
    print("=" * 60)
    print("Example 2: Python Function Pattern")
    print("=" * 60)

    llm = LLM(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    # GritQL pattern for Python function definition
    pattern = "def $func_name($args):\n    $body"

    structured_params = StructuredOutputsParams(
        gritql=pattern,
        gritql_language="python"
    )

    sampling_params = SamplingParams(
        max_tokens=150,
        structured_outputs=structured_params
    )

    prompt = "Generate a Python function that calculates the factorial of a number"

    outputs = llm.generate([prompt], sampling_params=sampling_params)

    print(f"Pattern: {pattern}")
    print(f"Generated code:\n{outputs[0].outputs[0].text}")
    print()


def example_rust_function():
    """Generate a Rust function using GritQL pattern."""
    print("=" * 60)
    print("Example 3: Rust Function Pattern")
    print("=" * 60)

    llm = LLM(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    # GritQL pattern for Rust function
    pattern = "fn $name($args) -> $return_type { $body }"

    structured_params = StructuredOutputsParams(
        gritql=pattern,
        gritql_language="rust"
    )

    sampling_params = SamplingParams(
        max_tokens=100,
        structured_outputs=structured_params
    )

    prompt = "Generate a Rust function that adds two i32 numbers"

    outputs = llm.generate([prompt], sampling_params=sampling_params)

    print(f"Pattern: {pattern}")
    print(f"Generated code: {outputs[0].outputs[0].text}")
    print()


def example_native_mode():
    """Generate code using native GritQL mode."""
    print("=" * 60)
    print("Example 4: Native GritQL Mode (Promise Chain)")
    print("=" * 60)

    llm = LLM(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    # Complex pattern using native mode
    pattern = "fetch($url).then($handler).catch($error_handler)"

    structured_params = StructuredOutputsParams(
        gritql=pattern,
        gritql_language="javascript",
        gritql_native=True  # Use native Rust bindings
    )

    sampling_params = SamplingParams(
        max_tokens=150,
        structured_outputs=structured_params
    )

    prompt = "Generate a fetch call with proper error handling"

    outputs = llm.generate([prompt], sampling_params=sampling_params)

    print(f"Pattern: {pattern}")
    print(f"Generated code: {outputs[0].outputs[0].text}")
    print()


def example_rest_pattern():
    """Generate code using rest pattern ($...args)."""
    print("=" * 60)
    print("Example 5: Rest Pattern for Multiple Arguments")
    print("=" * 60)

    llm = LLM(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    # Pattern with rest pattern for variadic args
    pattern = "console.log($...messages)"

    structured_params = StructuredOutputsParams(
        gritql=pattern,
        gritql_language="javascript"
    )

    sampling_params = SamplingParams(
        max_tokens=50,
        structured_outputs=structured_params
    )

    prompt = "Generate a console.log call that logs a user's name and age"

    outputs = llm.generate([prompt], sampling_params=sampling_params)

    print(f"Pattern: {pattern}")
    print(f"Generated code: {outputs[0].outputs[0].text}")
    print()


def main():
    """Run all GritQL examples."""
    print("GritQL Structured Outputs Examples")
    print("=" * 60)
    print()
    print("GritQL patterns provide AST-aware code generation constraints.")
    print("They are more powerful than regex for structured code output.")
    print()

    # Note: In a real scenario, you would run these examples.
    # For demonstration, we're just showing the structure.
    print("Available examples:")
    print("1. JavaScript Fetch Pattern: fetch($url).then($handler)")
    print("2. Python Function Pattern: def $func_name($args):")
    print("3. Rust Function Pattern: fn $name($args) -> $ret { $body }")
    print("4. Native Mode: Full GritQL with Rust bindings")
    print("5. Rest Pattern: $...args for variadic matching")
    print()
    print("To run examples, uncomment the function calls below.")
    print()

    # Uncomment to run examples (requires model and GPU):
    # example_javascript_fetch()
    # example_python_function()
    # example_rust_function()
    # example_native_mode()
    # example_rest_pattern()


if __name__ == "__main__":
    main()
