# GritQL Structured Outputs Analysis for vLLM

## Questions Explored

1. How does GritQL compare to Regex?
2. Why is GritQL more suitable than Regex and for what use cases?
3. Research how structured outputs work in vLLM for regex.
4. Compare and contrast how GritQL can be used compared to Regex in the vLLM codebase as a new type of structured output interface.
5. Plan out in full a complete implementation for GritQL structured outputs in vLLM and carefully identify the full todo list of work needed to achieve full GritQL structured outputs implementation.

---

# GritQL vs Regex: Comprehensive Analysis

## 1. Fundamental Differences

| Aspect | Regex | GritQL |
|--------|-------|--------|
| **Matching model** | Character-by-character, linear | AST node-by-node, hierarchical |
| **Structure awareness** | None (treats code as text) | Full AST awareness |
| **Whitespace handling** | Must be explicitly matched | Automatically ignored (structural matching) |
| **Language awareness** | None | Multi-language support via tree-sitter |
| **Composability** | Limited (backreferences, lookahead) | Rich (`where`, `within`, `contains`, `and`, `or`) |
| **Capture groups** | Numbered `\1`, `\2` or named `(?P<name>)` | Named metavariables `$name` |
| **Rewriting** | Search/replace with captured groups | First-class `=>` rewrite operator |

## 2. Why GritQL is More Suitable Than Regex

### Problem: Regex fails on code structure

```javascript
// Try to match console.log calls with regex
regex: /console\.log\([^)]*\)/

// FAILS on:
console.log(foo(bar))     // Nested parens
console.log("hello)")     // String containing paren
console.log(`template
multiline`)                // Multiline
console.log(/* comment */ x)  // Comments
```

### Solution: GritQL understands structure

```grit
`console.log($args)`   # Matches ALL of the above correctly
```

### Use Cases Where GritQL Excels

| Use Case | Regex Approach | GritQL Approach |
|----------|----------------|-----------------|
| **Match function call** | `/func\([^)]*\)/` (broken for nested) | `` `func($args)` `` |
| **Match method chain** | Nearly impossible | `` `$obj.method1().method2()` `` |
| **Match class definition** | Very complex regex | `` `class $name { $body }` `` |
| **Conditional matching** | Not possible | `` `$x` where { $x <: contains `async` } `` |
| **Context-aware matching** | Not possible | `` `$x` where { $x <: within `try { $_ }` } `` |

---

## 3. How Regex Structured Outputs Work in vLLM

Based on research, here's the flow:

```
┌─────────────────────────────────────────────────────────────────┐
│                    REGEX STRUCTURED OUTPUTS                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. User provides regex: r"\w+@\w+\.com"                        │
│                    ↓                                             │
│  2. Backend converts regex to DFA (Deterministic Finite         │
│     Automaton) with states and transitions                      │
│                    ↓                                             │
│  3. Each token is mapped to character sequences                 │
│                    ↓                                             │
│  4. For each DFA state, compute which tokens lead to            │
│     valid next states → create BITMASK                          │
│                    ↓                                             │
│  5. Apply bitmask to logits: disallowed tokens → -inf           │
│                    ↓                                             │
│  6. Sample from masked distribution                             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Key Implementation Files

| File | Purpose |
|------|---------|
| `sampling_params.py:34-74` | `StructuredOutputsParams` with `regex` field |
| `backend_types.py:19-26` | `StructuredOutputOptions.REGEX` enum |
| `request.py:79-80` | Extract regex from params |
| `backend_xgrammar.py:112-113` | `compiler.compile_regex(grammar_spec)` |
| `backend_outlines.py:63` | `oc.Index(regex_string, vocabulary)` |
| `__init__.py:188-284` | `grammar_bitmask()` - generate token masks |
| `structured_outputs.py:70-100` | Triton kernel to apply masks |

### Detailed Implementation Flow

#### Architecture Overview

**Main Flow: API Request → Validation → Grammar Compilation → Token Masking → Constrained Decoding**

```
User Request (SamplingParams with regex)
    ↓
Input Processor Validation (_validate_structured_output)
    ↓
Backend Selection (xgrammar/guidance/outlines/lm-format-enforcer)
    ↓
StructuredOutputManager.grammar_init() - Compile Grammar
    ↓
Scheduler.get_grammar_bitmask() - Generate Token Masks
    ↓
GPU Worker applies_grammar_bitmask() - Constrain Logits
    ↓
Constrained Decoding
```

#### Backend Implementations

**XGrammar Backend** (`backend_xgrammar.py`):
- Lines 86-91: Initializes `xgr.GrammarCompiler` with tokenizer info and caching
- Lines 112-113: For REGEX type: `ctx = self.compiler.compile_regex(grammar_spec)`
- Uses xgrammar's C++ backend to convert regex to DFA

**Outlines Backend** (`backend_outlines.py`):
- Lines 56-66: `_compile_index()` - Creates `oc.Index` from regex pattern
- Line 63: `index = oc.Index(regex_string, vocabulary.inner)`
- Uses LRU cache for performance

**Guidance Backend** (`backend_guidance.py`):
- Lines 243-281: For REGEX type: `llguidance.grammar_from("regex", grammar_spec)`
- Creates `llguidance.LLMatcher` with serialized grammar

**LM-Format-Enforcer Backend** (`backend_lm_format_enforcer.py`):
- Lines 108-109: For REGEX: `character_level_parser = lmformatenforcer.RegexParser(grammar_spec)`
- Creates `TokenEnforcer` with parser

#### Token Mask Generation

**File: `vllm/v1/structured_output/__init__.py`** - `StructuredOutputManager` class

Lines 188-284 - `grammar_bitmask()` method:

- **Token Mask Allocation**: Each backend allocates a bitmask tensor with shape `(batch_size, (vocab_size + 31) // 32)` for 32-bit packing
- **Bitmask Filling**: Parallel filling for large batch sizes using ThreadPoolExecutor
- **Individual Backend Filling**: `grammar.fill_bitmask(self._grammar_bitmask, index)`

#### GPU Application

**File: `vllm/v1/worker/gpu/structured_outputs.py`**

- Triton kernel `_apply_grammar_bitmask_kernel` unpacks 32-bit bitmask
- Sets logits to `-inf` for disallowed tokens

---

## 4. GritQL vs Regex as Structured Output Interface

### The Conceptual Challenge

| Aspect | Regex in vLLM | GritQL Challenge |
|--------|---------------|------------------|
| **Direction** | Constrains generation (forward) | Designed for matching existing code |
| **State machine** | DFA - O(1) state transitions | AST parser - context-dependent |
| **Token mapping** | Character → token direct | Token → AST node complex |
| **Termination** | Regex accepting state | Valid AST with pattern match |

### Bridging the Gap: GritQL for Generation

GritQL can constrain generation by:

1. **Pattern Templates**: The fixed parts of a GritQL pattern become constraints
2. **Metavariables as Holes**: `$variable` positions are freely generated
3. **Tree-sitter Grammar**: Ensures syntactic validity

```grit
# Pattern: `winston.log($msg)`
#
# Constrains output to:
#   - Must start with "winston.log("
#   - Must contain valid expression for $msg
#   - Must end with ")"
```

### Comparison Table

| Feature | Regex Structured Output | GritQL Structured Output (Proposed) |
|---------|------------------------|-------------------------------------|
| **Constraint type** | Character patterns | Code patterns (AST-aware) |
| **FSM type** | DFA from regex | PDA from tree-sitter + pattern constraints |
| **Token masking** | Direct character→token | Token→AST validity + pattern match |
| **Example** | `r"\w+@\w+\.com"` | `` `fetch($url).then($handler)` `` |
| **Output guarantee** | Matches regex | Valid syntax + matches pattern |
| **Complexity** | O(n) with DFA states | O(n) with parser states × pattern states |

---

## 5. Complete Implementation Plan for GritQL Structured Outputs

### Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                     GRITQL STRUCTURED OUTPUTS ARCHITECTURE                │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  User Request                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ structured_outputs: {                                                │ │
│  │   gritql: "`fetch($url).then($callback)`",                          │ │
│  │   language: "javascript"                                             │ │
│  │ }                                                                    │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │              GritQLBackend.compile_grammar()                         │ │
│  │  1. Parse GritQL pattern with grit-pattern-matcher                  │ │
│  │  2. Extract fixed literals and metavariable positions               │ │
│  │  3. Get tree-sitter grammar for target language                     │ │
│  │  4. Build constrained grammar: literals + language syntax           │ │
│  │  5. Compile to FSM (via xgrammar or custom)                         │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │              GritQLGrammar (FSM State Machine)                       │ │
│  │  - States: (parser_state, pattern_position, in_metavar)             │ │
│  │  - Transitions: valid tokens that maintain pattern + syntax         │ │
│  │  - fill_bitmask(): compute allowed tokens for next position         │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │              Token Bitmask Generation                                │ │
│  │  For each position, allow tokens that:                               │ │
│  │  1. Match fixed literal (if in literal segment)                     │ │
│  │  2. Are syntactically valid (if in metavariable)                    │ │
│  │  3. Lead to valid pattern completion                                 │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │              Constrained Decoding (existing vLLM infra)              │ │
│  │  - Apply bitmask to logits                                           │ │
│  │  - Sample from valid tokens only                                     │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

### Implementation Strategy: Two Approaches

#### Approach A: GritQL → EBNF Grammar Conversion (Recommended)

Convert GritQL patterns to EBNF grammars that existing backends can process.

**Pros:**
- Reuses existing xgrammar/guidance infrastructure
- Lower complexity
- Faster to implement

**Cons:**
- May lose some GritQL expressiveness
- Complex patterns harder to convert

#### Approach B: Native GritQL Backend

Build a full GritQL backend using the grit-pattern-matcher crate.

**Pros:**
- Full GritQL expressiveness
- Direct pattern matching during generation

**Cons:**
- Much higher complexity
- Requires Rust/Python bindings
- Longer implementation time

---

## 6. Detailed Implementation Todo List

### PHASE 1: FOUNDATION (Core Infrastructure)

#### 1.1 Add GritQL option to StructuredOutputsParams
**File: `vllm/sampling_params.py`**

- [ ] Add `gritql: str | None = None` field to StructuredOutputsParams
- [ ] Add `gritql_language: str | None = None` for target language
- [ ] Update `__post_init__` validation to include gritql
- [ ] Update `all_constraints_none()` method

#### 1.2 Add GRITQL to StructuredOutputOptions enum
**File: `vllm/v1/structured_output/backend_types.py`**

- [ ] Add `GRITQL = enum.auto()` to StructuredOutputOptions

#### 1.3 Update request key extraction
**File: `vllm/v1/structured_output/request.py`**

- [ ] Add gritql case to `get_structured_output_key()`
- [ ] Include language in key for caching

---

### PHASE 2: GRITQL PATTERN PARSER

#### 2.1 Create GritQL pattern parser module
**Files:**
- `vllm/v1/structured_output/gritql/__init__.py`
- `vllm/v1/structured_output/gritql/parser.py`

- [ ] Define `GritQLPattern` dataclass
- [ ] Parse GritQL snippet patterns (backtick syntax)
- [ ] Extract literal segments (fixed text)
- [ ] Extract metavariable positions (`$name`, `$_`)
- [ ] Handle nested patterns

#### 2.2 Build pattern-to-grammar converter
**File: `vllm/v1/structured_output/gritql/grammar_converter.py`**

- [ ] Convert literal segments to terminal rules
- [ ] Map metavariables to language-specific non-terminals
- [ ] Generate EBNF grammar from pattern structure
- [ ] Handle common metavariable types:
  - `$_` (any single node)
  - `$name` (named capture)
  - `$...rest` (spread/rest patterns)

---

### PHASE 3: LANGUAGE GRAMMAR INTEGRATION

#### 3.1 Create language grammar registry
**File: `vllm/v1/structured_output/gritql/languages.py`**

- [ ] Define supported languages enum
- [ ] Map languages to tree-sitter grammar names
- [ ] Store simplified EBNF grammars for each language
- [ ] Define common AST node types per language (expression, statement, identifier, literal, etc.)

#### 3.2 Create grammar subset extractor
**File: `vllm/v1/structured_output/gritql/grammar_subset.py`**

- [ ] Extract minimal grammar needed for pattern
- [ ] Prune unused rules
- [ ] Optimize for token mask computation

---

### PHASE 4: GRITQL BACKEND IMPLEMENTATION

#### 4.1 Create GritQLBackend class
**File: `vllm/v1/structured_output/backend_gritql.py`**

- [ ] Inherit from `StructuredOutputBackend`
- [ ] Implement `__post_init__` with grammar compiler setup
- [ ] Implement `compile_grammar()`:
  - Parse GritQL pattern
  - Get language grammar
  - Convert to constrained EBNF
  - Compile with xgrammar/guidance
- [ ] Implement `allocate_token_bitmask()`
- [ ] Implement `destroy()`

#### 4.2 Create GritQLGrammar class
**File: `vllm/v1/structured_output/backend_gritql.py`**

- [ ] Inherit from `StructuredOutputGrammar`
- [ ] Implement `accept_tokens()` - advance FSM state
- [ ] Implement `validate_tokens()` - check without advancing
- [ ] Implement `rollback()` - revert state
- [ ] Implement `fill_bitmask()` - compute allowed tokens
- [ ] Implement `is_terminated()` - check completion
- [ ] Implement `reset()`

#### 4.3 Create validation function
**File: `vllm/v1/structured_output/backend_gritql.py`**

- [ ] Implement `validate_gritql_grammar()`
- [ ] Check pattern syntax validity
- [ ] Check language support
- [ ] Check pattern convertibility to grammar

---

### PHASE 5: INTEGRATION WITH VLLM

#### 5.1 Register GritQL backend
**File: `vllm/v1/structured_output/__init__.py`**

- [ ] Import `GritQLBackend`
- [ ] Add to backend selection logic
- [ ] Handle auto-selection for gritql requests

#### 5.2 Update input processor validation
**File: `vllm/v1/engine/input_processor.py`**

- [ ] Add gritql validation branch in `_validate_structured_output()`
- [ ] Call `validate_gritql_grammar()`
- [ ] Handle fallback logic

#### 5.3 Update config
**File: `vllm/config/structured_outputs.py`**

- [ ] Add "gritql" to `StructuredOutputsBackend` literal type
- [ ] Add any gritql-specific config options

---

### PHASE 6: API LAYER

#### 6.1 Update OpenAI-compatible API
**File: `vllm/entrypoints/openai/protocol.py`**

- [ ] Add gritql field to `ChatCompletionRequest` extra_body
- [ ] Add `gritql_language` field
- [ ] Update request parsing

#### 6.2 Update serving logic
**File: `vllm/entrypoints/openai/serving_chat.py`**

- [ ] Handle gritql in structured_outputs parsing
- [ ] Pass through to `SamplingParams`

---

### PHASE 7: TESTING

#### 7.1 Unit tests for GritQL parser
**File: `tests/v1/structured_output/test_gritql_parser.py`**

- [ ] Test simple patterns: `` `console.log($msg)` ``
- [ ] Test nested patterns: `` `$a.then($b).catch($c)` ``
- [ ] Test metavariable extraction
- [ ] Test literal segment extraction

#### 7.2 Unit tests for grammar conversion
**File: `tests/v1/structured_output/test_gritql_grammar.py`**

- [ ] Test EBNF generation
- [ ] Test language grammar integration
- [ ] Test pattern compilation

#### 7.3 Integration tests
**File: `tests/v1/structured_output/test_gritql_integration.py`**

- [ ] Test end-to-end generation with GritQL constraints
- [ ] Test multiple languages (JS, Python, Go, etc.)
- [ ] Test with different models
- [ ] Test streaming

#### 7.4 Add example scripts
**Files:**
- `examples/offline_inference/gritql_structured_outputs.py`
- `examples/online_serving/gritql_structured_outputs.py`

- [ ] Offline inference example
- [ ] Online serving example
- [ ] Multiple language examples

---

### PHASE 8: DOCUMENTATION

#### 8.1 Update structured outputs documentation
**File: `docs/features/structured_outputs.md`**

- [ ] Add GritQL section
- [ ] Document supported patterns
- [ ] Document language support
- [ ] Add examples
- [ ] Document limitations

#### 8.2 Add API documentation
**File: `docs/serving/openai_compatible_server.md`**

- [ ] Document gritql parameter
- [ ] Document gritql_language parameter

---

### PHASE 9: ADVANCED FEATURES (Future)

#### 9.1 Where clause support
- [ ] Parse where clauses: `` `$x` where { $x <: r"pattern" } ``
- [ ] Convert conditions to additional grammar constraints
- [ ] Support `contains`, `within`, `not`, `and`, `or`

#### 9.2 Rewrite pattern support
- [ ] Use right side of `=>` as generation template
- [ ] Map captured metavariables to output positions

#### 9.3 Native GritQL backend (Rust bindings)
- [ ] Create Python bindings for grit-pattern-matcher
- [ ] Use native pattern matching during generation
- [ ] Full tree-sitter incremental parsing

---

## File Change Summary

| Phase | Files to Create | Files to Modify |
|-------|-----------------|-----------------|
| 1 | - | `sampling_params.py`, `backend_types.py`, `request.py` |
| 2 | `gritql/__init__.py`, `gritql/parser.py`, `gritql/grammar_converter.py` | - |
| 3 | `gritql/languages.py`, `gritql/grammar_subset.py` | - |
| 4 | `backend_gritql.py` | - |
| 5 | - | `__init__.py`, `input_processor.py`, `config/structured_outputs.py` |
| 6 | - | `openai/protocol.py`, `openai/serving_chat.py` |
| 7 | `test_gritql_*.py`, `gritql_structured_outputs.py` examples | - |
| 8 | - | `structured_outputs.md`, `openai_compatible_server.md` |

---

## Estimated Complexity

| Phase | Complexity | Effort |
|-------|------------|--------|
| Phase 1: Foundation | Low | 1-2 days |
| Phase 2: Pattern Parser | Medium | 3-5 days |
| Phase 3: Language Grammars | High | 5-7 days |
| Phase 4: Backend | High | 5-7 days |
| Phase 5: Integration | Medium | 2-3 days |
| Phase 6: API Layer | Low | 1-2 days |
| Phase 7: Testing | Medium | 3-5 days |
| Phase 8: Documentation | Low | 1-2 days |
| **Total** | | **21-33 days** |

---

## Example Usage (Proposed API)

### Offline Inference

```python
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

llm = LLM(model="Qwen/Qwen2.5-Coder-7B-Instruct")

# Constrain output to match GritQL pattern
structured_outputs = StructuredOutputsParams(
    gritql="`fetch($url).then($handler).catch($error)`",
    gritql_language="javascript"
)
sampling_params = SamplingParams(structured_outputs=structured_outputs)

outputs = llm.generate(
    "Write a fetch call to get user data from /api/users",
    sampling_params=sampling_params
)
# Output guaranteed to be: fetch(<url>).then(<handler>).catch(<error>)
```

### Online Serving

```python
response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a Python class for a User model"}],
    extra_body={
        "structured_outputs": {
            "gritql": "`class $name:\n    def __init__(self, $params):\n        $body`",
            "gritql_language": "python"
        }
    }
)
```

---

## References

- [GritQL GitHub](https://github.com/biomejs/gritql)
- [Grit Documentation](https://docs.grit.io/)
- [Biome GritQL Reference](https://biomejs.dev/reference/gritql/)
- [vLLM Structured Outputs Documentation](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- [XGrammar](https://github.com/mlc-ai/xgrammar)
- [Guidance](https://github.com/guidance-ai/llguidance)
- [Outlines](https://github.com/outlines-dev/outlines)
