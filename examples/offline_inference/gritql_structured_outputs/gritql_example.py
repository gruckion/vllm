# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Example of using GritQL patterns for structured code generation.

GritQL allows you to constrain LLM output to match AST-aware code patterns,
ensuring the generated code follows a specific structure while allowing
flexibility in the details.

Usage:
    python gritql_example.py

Requirements:
    - vllm
    - xgrammar
"""

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


def javascript_fetch_example(llm: LLM):
    """Generate a fetch call with promise chain."""
    print("\n" + "=" * 60)
    print("JavaScript Fetch Pattern Example")
    print("=" * 60)

    # Pattern: fetch($url).then($handler).catch($error)
    # This ensures the output is a fetch call with then/catch handlers
    structured_outputs = StructuredOutputsParams(
        gritql="`fetch($url).then($handler).catch($error)`",
        gritql_language="javascript"
    )
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs,
        max_tokens=200,
        temperature=0.7
    )

    prompt = """Write a JavaScript fetch call to get user data from /api/users.
Include error handling with .catch().

Code:"""

    outputs = llm.generate([prompt], sampling_params)
    print(f"Prompt: {prompt}")
    print(f"Generated: {outputs[0].outputs[0].text}")


def python_class_example(llm: LLM):
    """Generate a Python class definition."""
    print("\n" + "=" * 60)
    print("Python Class Pattern Example")
    print("=" * 60)

    # Pattern: class with __init__ method
    structured_outputs = StructuredOutputsParams(
        gritql="`class $name:\n    def __init__(self, $params):\n        $body`",
        gritql_language="python"
    )
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs,
        max_tokens=300,
        temperature=0.7
    )

    prompt = """Write a Python class for a User model with name and email attributes.

Code:"""

    outputs = llm.generate([prompt], sampling_params)
    print(f"Prompt: {prompt}")
    print(f"Generated: {outputs[0].outputs[0].text}")


def console_log_example(llm: LLM):
    """Generate console.log statements."""
    print("\n" + "=" * 60)
    print("Console.log Pattern Example")
    print("=" * 60)

    # Simple pattern: console.log($message)
    structured_outputs = StructuredOutputsParams(
        gritql="`console.log($message)`",
        gritql_language="javascript"
    )
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs,
        max_tokens=100,
        temperature=0.7
    )

    prompt = """Write a console.log statement that logs a greeting message.

Code:"""

    outputs = llm.generate([prompt], sampling_params)
    print(f"Prompt: {prompt}")
    print(f"Generated: {outputs[0].outputs[0].text}")


def sql_select_example(llm: LLM):
    """Generate a SQL SELECT query."""
    print("\n" + "=" * 60)
    print("SQL SELECT Pattern Example")
    print("=" * 60)

    # Pattern: SELECT columns FROM table WHERE condition
    structured_outputs = StructuredOutputsParams(
        gritql="`SELECT $columns FROM $table WHERE $condition`",
        gritql_language="sql"
    )
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs,
        max_tokens=150,
        temperature=0.7
    )

    prompt = """Write a SQL query to get all users who are over 18 years old.

Query:"""

    outputs = llm.generate([prompt], sampling_params)
    print(f"Prompt: {prompt}")
    print(f"Generated: {outputs[0].outputs[0].text}")


def go_function_example(llm: LLM):
    """Generate a Go function."""
    print("\n" + "=" * 60)
    print("Go Function Pattern Example")
    print("=" * 60)

    # Pattern: func name(params) returns { body }
    structured_outputs = StructuredOutputsParams(
        gritql="`func $name($params) $return { $body }`",
        gritql_language="go"
    )
    sampling_params = SamplingParams(
        structured_outputs=structured_outputs,
        max_tokens=200,
        temperature=0.7
    )

    prompt = """Write a Go function that adds two integers.

Code:"""

    outputs = llm.generate([prompt], sampling_params)
    print(f"Prompt: {prompt}")
    print(f"Generated: {outputs[0].outputs[0].text}")


def main():
    """Run all GritQL examples."""
    print("GritQL Structured Outputs Examples")
    print("=" * 60)
    print("\nThis example demonstrates how to use GritQL patterns to")
    print("constrain LLM output to match specific code structures.")
    print("\nLoading model...")

    # Initialize the LLM
    # Using a small model for demonstration
    llm = LLM(
        model="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        # Enable structured outputs backend
        structured_outputs_config={
            "backend": "gritql"
        }
    )

    # Run examples
    try:
        console_log_example(llm)
    except Exception as e:
        print(f"Console.log example failed: {e}")

    try:
        javascript_fetch_example(llm)
    except Exception as e:
        print(f"JavaScript fetch example failed: {e}")

    try:
        python_class_example(llm)
    except Exception as e:
        print(f"Python class example failed: {e}")

    try:
        sql_select_example(llm)
    except Exception as e:
        print(f"SQL SELECT example failed: {e}")

    try:
        go_function_example(llm)
    except Exception as e:
        print(f"Go function example failed: {e}")

    print("\n" + "=" * 60)
    print("Examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
