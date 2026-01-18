// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native GritQL pattern matching for vLLM structured outputs.
//!
//! This module provides Python bindings via PyO3 for the grit-pattern-matcher
//! library, enabling AST-aware code generation constraints in vLLM.

use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError, PyRuntimeError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Error types for GritQL operations
#[derive(Debug, thiserror::Error)]
pub enum GritQLError {
    #[error("Pattern compilation error: {0}")]
    CompilationError(String),
    #[error("Pattern matching error: {0}")]
    MatchError(String),
    #[error("Unsupported language: {0}")]
    UnsupportedLanguage(String),
    #[error("Invalid state: {0}")]
    InvalidState(String),
}

impl From<GritQLError> for PyErr {
    fn from(err: GritQLError) -> PyErr {
        PyValueError::new_err(err.to_string())
    }
}

/// Represents a segment in the pattern that the model needs to generate
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PatternSegment {
    /// Literal text that must be matched exactly
    Literal(String),
    /// Metavariable that accepts valid code
    Metavariable {
        name: String,
        node_type: Option<String>,
    },
    /// Rest pattern ($...name) that accepts multiple items
    RestPattern { name: String },
    /// Optional segment
    Optional(Box<PatternSegment>),
}

/// The state of pattern matching during generation
#[derive(Debug, Clone)]
pub struct MatchState {
    /// Current position in the generated text
    pub position: usize,
    /// Current segment being matched
    pub segment_index: usize,
    /// Stack of states for backtracking
    pub state_stack: Vec<(usize, usize)>,
    /// Captured metavariable bindings
    pub bindings: HashMap<String, String>,
    /// Whether matching is complete
    pub is_complete: bool,
    /// Whether matching has failed
    pub is_failed: bool,
}

impl Default for MatchState {
    fn default() -> Self {
        Self {
            position: 0,
            segment_index: 0,
            state_stack: Vec::new(),
            bindings: HashMap::new(),
            is_complete: false,
            is_failed: false,
        }
    }
}

/// Compiled GritQL pattern for incremental matching
#[pyclass]
pub struct CompiledPattern {
    /// Original pattern string
    pattern: String,
    /// Target language
    language: String,
    /// Parsed segments
    segments: Vec<PatternSegment>,
    /// Current match state (wrapped in Arc<Mutex> for thread safety)
    state: Arc<Mutex<MatchState>>,
    /// History for rollback support
    history: Arc<Mutex<Vec<MatchState>>>,
}

#[pymethods]
impl CompiledPattern {
    /// Create a new compiled pattern
    #[new]
    pub fn new(pattern: String, language: String) -> PyResult<Self> {
        let segments = parse_pattern(&pattern, &language)?;
        Ok(Self {
            pattern,
            language,
            segments,
            state: Arc::new(Mutex::new(MatchState::default())),
            history: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// Get the original pattern
    #[getter]
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Get the target language
    #[getter]
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Accept tokens and advance the match state
    /// Returns true if tokens are accepted
    pub fn accept_tokens(&self, text: &str) -> PyResult<bool> {
        let mut state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        if state.is_failed || state.is_complete {
            return Ok(false);
        }

        // Save state for potential rollback
        let mut history = self.history.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;
        history.push(state.clone());

        // Try to match the text against current segment
        let accepted = self.try_match_text(&mut state, text)?;

        Ok(accepted)
    }

    /// Validate tokens without advancing state
    /// Returns the prefix of tokens that would be accepted
    pub fn validate_tokens(&self, text: &str) -> PyResult<String> {
        let state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        if state.is_failed || state.is_complete {
            return Ok(String::new());
        }

        // Clone state for validation
        let mut test_state = state.clone();
        drop(state);

        // Try matching character by character
        let mut accepted = String::new();
        for ch in text.chars() {
            let test_text = format!("{}{}", accepted, ch);
            if self.would_match(&test_state, &test_text)? {
                accepted.push(ch);
            } else {
                break;
            }
        }

        Ok(accepted)
    }

    /// Rollback the match state by a number of steps
    pub fn rollback(&self, steps: usize) -> PyResult<()> {
        let mut state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;
        let mut history = self.history.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        for _ in 0..steps {
            if let Some(prev_state) = history.pop() {
                *state = prev_state;
            } else {
                break;
            }
        }

        Ok(())
    }

    /// Check if the pattern matching is complete
    pub fn is_terminated(&self) -> PyResult<bool> {
        let state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;
        Ok(state.is_complete || state.is_failed)
    }

    /// Reset the match state
    pub fn reset(&self) -> PyResult<()> {
        let mut state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;
        let mut history = self.history.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        *state = MatchState::default();
        history.clear();

        Ok(())
    }

    /// Get current metavariable bindings
    pub fn get_bindings(&self) -> PyResult<HashMap<String, String>> {
        let state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;
        Ok(state.bindings.clone())
    }

    /// Get allowed token prefixes for the current state
    /// This is used for constrained generation
    pub fn get_allowed_prefixes(&self, max_prefixes: usize) -> PyResult<Vec<String>> {
        let state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        if state.is_complete || state.is_failed {
            return Ok(Vec::new());
        }

        if state.segment_index >= self.segments.len() {
            return Ok(Vec::new());
        }

        let segment = &self.segments[state.segment_index];
        let prefixes = self.generate_allowed_prefixes(segment, &self.language, max_prefixes)?;

        Ok(prefixes)
    }

    /// Fill a bitmask indicating which tokens are allowed
    /// The bitmask is a list of i32 values where each bit represents a token
    pub fn fill_bitmask(&self, vocab_tokens: Vec<String>) -> PyResult<Vec<i32>> {
        let state = self.state.lock().map_err(|e|
            PyRuntimeError::new_err(format!("Lock error: {}", e))
        )?;

        // Calculate bitmask size
        let num_tokens = vocab_tokens.len();
        let bitmask_size = (num_tokens + 31) / 32;
        let mut bitmask = vec![0i32; bitmask_size];

        if state.is_complete || state.is_failed {
            // All bits set to 0 (no tokens allowed)
            return Ok(bitmask);
        }

        if state.segment_index >= self.segments.len() {
            return Ok(bitmask);
        }

        let segment = &self.segments[state.segment_index];

        // For each token, check if it could continue a valid match
        for (idx, token) in vocab_tokens.iter().enumerate() {
            let mut test_state = state.clone();
            if self.would_match(&test_state, token).unwrap_or(false) {
                // Set bit for this token
                let word_idx = idx / 32;
                let bit_idx = idx % 32;
                bitmask[word_idx] |= 1 << bit_idx;
            }
        }

        Ok(bitmask)
    }

    /// Get the segments of the pattern
    pub fn get_segments(&self) -> PyResult<Vec<String>> {
        Ok(self.segments.iter().map(|s| format!("{:?}", s)).collect())
    }
}

impl CompiledPattern {
    /// Try to match text against the current segment
    fn try_match_text(&self, state: &mut MatchState, text: &str) -> PyResult<bool> {
        if state.segment_index >= self.segments.len() {
            state.is_complete = true;
            return Ok(true);
        }

        let segment = &self.segments[state.segment_index];

        match segment {
            PatternSegment::Literal(lit) => {
                // Check if text is a prefix of or matches the literal
                let remaining = &lit[state.position..];
                if remaining.starts_with(text) || text.starts_with(remaining) {
                    state.position += text.len();
                    if state.position >= lit.len() {
                        // Move to next segment
                        state.segment_index += 1;
                        state.position = 0;
                    }
                    Ok(true)
                } else {
                    state.is_failed = true;
                    Ok(false)
                }
            }
            PatternSegment::Metavariable { name, node_type } => {
                // For metavariables, we accept tokens that form valid code
                // This is a simplified check - real implementation would use tree-sitter
                if self.is_valid_code_fragment(text, &self.language, node_type.as_deref())? {
                    state.bindings.entry(name.clone())
                        .or_default()
                        .push_str(text);
                    Ok(true)
                } else {
                    // Check if we should move to next segment
                    if let Some(next) = self.segments.get(state.segment_index + 1) {
                        if let PatternSegment::Literal(lit) = next {
                            if text.starts_with(&lit[..1.min(lit.len())]) {
                                state.segment_index += 1;
                                state.position = 0;
                                return self.try_match_text(state, text);
                            }
                        }
                    }
                    state.is_failed = true;
                    Ok(false)
                }
            }
            PatternSegment::RestPattern { name } => {
                // Rest patterns accept multiple items
                state.bindings.entry(name.clone())
                    .or_default()
                    .push_str(text);
                Ok(true)
            }
            PatternSegment::Optional(inner) => {
                // Try to match inner, if fails, skip
                let inner_segment = inner.as_ref().clone();
                let segments_backup = self.segments.clone();
                // Try matching inner
                let inner_result = match &inner_segment {
                    PatternSegment::Literal(lit) => {
                        text.starts_with(&lit[..text.len().min(lit.len())])
                    }
                    _ => true
                };

                if inner_result {
                    Ok(true)
                } else {
                    state.segment_index += 1;
                    self.try_match_text(state, text)
                }
            }
        }
    }

    /// Check if text would match without advancing state
    fn would_match(&self, state: &MatchState, text: &str) -> PyResult<bool> {
        if state.segment_index >= self.segments.len() {
            return Ok(false);
        }

        let segment = &self.segments[state.segment_index];

        match segment {
            PatternSegment::Literal(lit) => {
                let remaining = &lit[state.position.min(lit.len())..];
                Ok(remaining.starts_with(text) || text.starts_with(remaining))
            }
            PatternSegment::Metavariable { node_type, .. } => {
                self.is_valid_code_fragment(text, &self.language, node_type.as_deref())
            }
            PatternSegment::RestPattern { .. } => {
                Ok(true)  // Rest patterns accept anything
            }
            PatternSegment::Optional(inner) => {
                let inner_match = match inner.as_ref() {
                    PatternSegment::Literal(lit) => {
                        text.starts_with(&lit[..text.len().min(lit.len())])
                    }
                    _ => true
                };
                Ok(inner_match)
            }
        }
    }

    /// Check if text is a valid code fragment for the language
    fn is_valid_code_fragment(
        &self,
        text: &str,
        language: &str,
        expected_type: Option<&str>
    ) -> PyResult<bool> {
        // Simplified validation - in real implementation this would use tree-sitter
        // to parse and validate the code fragment

        if text.is_empty() {
            return Ok(true);
        }

        // Basic syntax validation based on language
        match language {
            "javascript" | "typescript" => {
                // Valid JS/TS characters
                let valid = text.chars().all(|c|
                    c.is_alphanumeric() ||
                    "._[](){}:;,\"'`+-*/%=<>!&|?@#$^~\\ \n\t".contains(c)
                );
                Ok(valid)
            }
            "python" => {
                let valid = text.chars().all(|c|
                    c.is_alphanumeric() ||
                    "._[](){}:,\"'+-*/%=<>!&|@#\\ \n\t".contains(c)
                );
                Ok(valid)
            }
            "rust" => {
                let valid = text.chars().all(|c|
                    c.is_alphanumeric() ||
                    "._[](){}:;<>,\"'+-*/%=!&|?@#$^~\\ \n\t".contains(c)
                );
                Ok(valid)
            }
            "go" => {
                let valid = text.chars().all(|c|
                    c.is_alphanumeric() ||
                    "._[](){}:,\"'+-*/%=<>!&|^~\\ \n\t".contains(c)
                );
                Ok(valid)
            }
            "java" | "c" | "cpp" => {
                let valid = text.chars().all(|c|
                    c.is_alphanumeric() ||
                    "._[](){}:;<>,\"'+-*/%=!&|?@#$^~\\ \n\t".contains(c)
                );
                Ok(valid)
            }
            _ => Ok(true)  // Accept anything for unknown languages
        }
    }

    /// Generate allowed prefixes based on current segment and language
    fn generate_allowed_prefixes(
        &self,
        segment: &PatternSegment,
        language: &str,
        max_prefixes: usize,
    ) -> PyResult<Vec<String>> {
        match segment {
            PatternSegment::Literal(lit) => {
                // Return the literal as the only allowed prefix
                Ok(vec![lit.clone()])
            }
            PatternSegment::Metavariable { node_type, .. } => {
                // Generate common prefixes based on expected node type
                let prefixes = match node_type.as_deref() {
                    Some("identifier") => self.get_identifier_prefixes(language),
                    Some("string") => self.get_string_prefixes(language),
                    Some("number") => self.get_number_prefixes(),
                    Some("expression") => self.get_expression_prefixes(language),
                    Some("statement") => self.get_statement_prefixes(language),
                    _ => self.get_general_prefixes(language),
                };
                Ok(prefixes.into_iter().take(max_prefixes).collect())
            }
            PatternSegment::RestPattern { .. } => {
                // Accept any prefix for rest patterns
                Ok(self.get_general_prefixes(language))
            }
            PatternSegment::Optional(_) => {
                Ok(self.get_general_prefixes(language))
            }
        }
    }

    fn get_identifier_prefixes(&self, language: &str) -> Vec<String> {
        let mut prefixes = vec![];
        // Common identifier starters
        for c in 'a'..='z' {
            prefixes.push(c.to_string());
        }
        for c in 'A'..='Z' {
            prefixes.push(c.to_string());
        }
        prefixes.push("_".to_string());
        if language == "python" {
            prefixes.push("self".to_string());
            prefixes.push("cls".to_string());
        }
        if language == "javascript" || language == "typescript" {
            prefixes.push("this".to_string());
        }
        prefixes
    }

    fn get_string_prefixes(&self, language: &str) -> Vec<String> {
        match language {
            "python" => vec![
                "\"".to_string(),
                "'".to_string(),
                "f\"".to_string(),
                "f'".to_string(),
                "r\"".to_string(),
                "\"\"\"".to_string(),
            ],
            "javascript" | "typescript" => vec![
                "\"".to_string(),
                "'".to_string(),
                "`".to_string(),
            ],
            "rust" => vec![
                "\"".to_string(),
                "r\"".to_string(),
                "r#\"".to_string(),
            ],
            _ => vec![
                "\"".to_string(),
                "'".to_string(),
            ],
        }
    }

    fn get_number_prefixes(&self) -> Vec<String> {
        vec![
            "0".to_string(),
            "1".to_string(),
            "2".to_string(),
            "3".to_string(),
            "4".to_string(),
            "5".to_string(),
            "6".to_string(),
            "7".to_string(),
            "8".to_string(),
            "9".to_string(),
            "0x".to_string(),
            "0b".to_string(),
            "0o".to_string(),
        ]
    }

    fn get_expression_prefixes(&self, language: &str) -> Vec<String> {
        let mut prefixes = self.get_identifier_prefixes(language);
        prefixes.extend(self.get_string_prefixes(language));
        prefixes.extend(self.get_number_prefixes());
        prefixes.push("(".to_string());
        prefixes.push("[".to_string());
        prefixes.push("{".to_string());
        if language == "javascript" || language == "typescript" {
            prefixes.push("async ".to_string());
            prefixes.push("await ".to_string());
            prefixes.push("new ".to_string());
        }
        if language == "rust" {
            prefixes.push("&".to_string());
            prefixes.push("*".to_string());
            prefixes.push("Box::".to_string());
        }
        prefixes
    }

    fn get_statement_prefixes(&self, language: &str) -> Vec<String> {
        match language {
            "python" => vec![
                "if ".to_string(),
                "for ".to_string(),
                "while ".to_string(),
                "def ".to_string(),
                "class ".to_string(),
                "return ".to_string(),
                "import ".to_string(),
                "from ".to_string(),
                "try:".to_string(),
                "with ".to_string(),
            ],
            "javascript" | "typescript" => vec![
                "if ".to_string(),
                "for ".to_string(),
                "while ".to_string(),
                "function ".to_string(),
                "const ".to_string(),
                "let ".to_string(),
                "return ".to_string(),
                "import ".to_string(),
                "export ".to_string(),
                "async ".to_string(),
                "try {".to_string(),
            ],
            "rust" => vec![
                "if ".to_string(),
                "for ".to_string(),
                "while ".to_string(),
                "fn ".to_string(),
                "let ".to_string(),
                "return ".to_string(),
                "use ".to_string(),
                "struct ".to_string(),
                "impl ".to_string(),
                "match ".to_string(),
            ],
            _ => self.get_general_prefixes(language),
        }
    }

    fn get_general_prefixes(&self, _language: &str) -> Vec<String> {
        // Return a broad set of common code characters
        let mut prefixes = vec![];
        for c in 'a'..='z' {
            prefixes.push(c.to_string());
        }
        for c in 'A'..='Z' {
            prefixes.push(c.to_string());
        }
        for c in '0'..='9' {
            prefixes.push(c.to_string());
        }
        prefixes.extend(vec![
            "_".to_string(),
            "\"".to_string(),
            "'".to_string(),
            "(".to_string(),
            ")".to_string(),
            "[".to_string(),
            "]".to_string(),
            "{".to_string(),
            "}".to_string(),
            ".".to_string(),
            ",".to_string(),
            ":".to_string(),
            ";".to_string(),
            " ".to_string(),
            "\n".to_string(),
        ]);
        prefixes
    }
}

/// Parse a GritQL pattern into segments
fn parse_pattern(pattern: &str, _language: &str) -> PyResult<Vec<PatternSegment>> {
    let mut segments = Vec::new();
    let mut current_literal = String::new();
    let mut chars = pattern.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '$' {
            // Save current literal if any
            if !current_literal.is_empty() {
                segments.push(PatternSegment::Literal(current_literal.clone()));
                current_literal.clear();
            }

            // Parse metavariable
            let mut name = String::new();
            let is_rest = chars.peek() == Some(&'.');

            if is_rest {
                // Skip the dots in $...name
                chars.next(); // first dot
                chars.next(); // second dot
                chars.next(); // third dot
            }

            // Collect metavariable name
            while let Some(&c) = chars.peek() {
                if c.is_alphanumeric() || c == '_' {
                    name.push(chars.next().unwrap());
                } else {
                    break;
                }
            }

            if name == "_" {
                // Anonymous metavariable (wildcard)
                segments.push(PatternSegment::Metavariable {
                    name: "_".to_string(),
                    node_type: None,
                });
            } else if is_rest {
                segments.push(PatternSegment::RestPattern { name });
            } else {
                segments.push(PatternSegment::Metavariable {
                    name,
                    node_type: None,
                });
            }
        } else {
            current_literal.push(ch);
        }
    }

    // Save remaining literal
    if !current_literal.is_empty() {
        segments.push(PatternSegment::Literal(current_literal));
    }

    Ok(segments)
}

/// Compile a GritQL pattern
#[pyfunction]
pub fn compile_pattern(pattern: String, language: String) -> PyResult<CompiledPattern> {
    CompiledPattern::new(pattern, language)
}

/// Check if a language is supported
#[pyfunction]
pub fn is_language_supported(language: &str) -> bool {
    matches!(
        language,
        "javascript" | "typescript" | "python" | "rust" |
        "go" | "java" | "c" | "cpp" | "json" | "yaml" |
        "sql" | "html" | "css"
    )
}

/// Get list of supported languages
#[pyfunction]
pub fn get_supported_languages() -> Vec<String> {
    vec![
        "javascript".to_string(),
        "typescript".to_string(),
        "python".to_string(),
        "rust".to_string(),
        "go".to_string(),
        "java".to_string(),
        "c".to_string(),
        "cpp".to_string(),
        "json".to_string(),
        "yaml".to_string(),
        "sql".to_string(),
        "html".to_string(),
        "css".to_string(),
    ]
}

/// Python module definition
#[pymodule]
fn gritql_native(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<CompiledPattern>()?;
    m.add_function(wrap_pyfunction!(compile_pattern, m)?)?;
    m.add_function(wrap_pyfunction!(is_language_supported, m)?)?;
    m.add_function(wrap_pyfunction!(get_supported_languages, m)?)?;
    Ok(())
}
