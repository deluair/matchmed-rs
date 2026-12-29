//! Error types and result alias for `matchmed-core`.

use std::fmt;

/// Convenience result alias returning [`MatchmedError`].
pub type Result<T> = std::result::Result<T, MatchmedError>;

/// Exhaustive error enum for all `matchmed-core` operations.
///
/// Library code never calls `unwrap()` or `expect()`; all invalid inputs,
/// numerical singularities, convergence limits, and I/O failures surface
/// through this error type.
#[derive(Debug, Clone, PartialEq)]
pub enum MatchmedError {
    /// Market or dataset contains zero usable elements where at least one is required.
    EmptyMarket {
        /// Human-readable explanation of why the input is empty.
        reason: String,
    },
    /// An agent identifier is outside `[0, bound)`.
    InvalidAgentId {
        /// Agent category (e.g. `"doctor"`, `"hospital"`, `"couple"`, `"patient"`).
        kind: &'static str,
        /// Offending identifier value.
        id: usize,
        /// Exclusive upper bound (`num_doctors`, `num_hospitals`, etc.).
        bound: usize,
    },
    /// A preference or priority list contains a repeated entry, violating strict preferences.
    DuplicatePreference {
        /// Owning side (e.g. `"doctor"`, `"hospital"`, `"couple"`, `"patient"`).
        owner_kind: &'static str,
        /// Owning agent identifier.
        owner_id: usize,
        /// Duplicate target identifier (or pair index).
        target_id: usize,
    },
    /// A doctor appears in more than one couple or in both singles and couples.
    DuplicateCoupleMember {
        /// Conflicting doctor identifier.
        doctor_id: usize,
    },
    /// A couple entry is malformed (e.g. self-paired couple or `(None, None)` preference entry).
    InvalidCoupleSpec {
        /// Couple identifier.
        couple_id: usize,
        /// Description of the structural violation.
        message: String,
    },
    /// A configuration parameter violates its mathematical domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Description of the constraint violated.
        message: String,
    },
    /// Two vectors, matrices, or market objects have incompatible dimensions.
    DimensionMismatch {
        /// Expected dimension specification.
        expected: String,
        /// Observed dimension specification.
        actual: String,
    },
    /// Linear system or normal-equation matrix is singular or numerically rank-deficient.
    SingularMatrix {
        /// Pivot column index where singularity occurred.
        pivot_index: usize,
        /// Absolute magnitude of the offending pivot.
        pivot_abs: f64,
    },
    /// Iterative algorithm exceeded its configured step or restart cap without stabilizing.
    NonConvergence {
        /// Algorithm name.
        algorithm: &'static str,
        /// Maximum permitted iterations/steps.
        max_steps: usize,
    },
    /// A state cycle was encountered during Roth-Peranson couples resolution.
    CycleDetected {
        /// Number of chain steps executed before detecting the cycle.
        steps: usize,
        /// Number of deterministic restarts attempted.
        restarts: usize,
    },
    /// Underlying filesystem or stream I/O failure.
    IoError(String),
    /// Malformed CSV, JSON, or numeric text input.
    ParseError {
        /// 1-indexed line number where parsing failed (0 if not line-scoped).
        line: usize,
        /// 1-indexed column or field index (0 if not column-scoped).
        column: usize,
        /// Detailed parse failure message.
        message: String,
    },
    /// Placeholder error for staged module entrypoints not yet wired.
    NotImplemented {
        /// Name of the staged algorithm or routine.
        feature: &'static str,
    },
}

impl fmt::Display for MatchmedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMarket { reason } => write!(f, "empty market: {reason}"),
            Self::InvalidAgentId { kind, id, bound } => {
                write!(f, "invalid {kind} id {id}: must be < {bound}")
            }
            Self::DuplicatePreference {
                owner_kind,
                owner_id,
                target_id,
            } => write!(
                f,
                "duplicate preference target {target_id} in {owner_kind} {owner_id} list"
            ),
            Self::DuplicateCoupleMember { doctor_id } => {
                write!(f, "doctor {doctor_id} assigned to multiple roles/couples")
            }
            Self::InvalidCoupleSpec { couple_id, message } => {
                write!(f, "invalid couple {couple_id} specification: {message}")
            }
            Self::InvalidParameter { name, message } => {
                write!(f, "invalid parameter `{name}`: {message}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::SingularMatrix {
                pivot_index,
                pivot_abs,
            } => write!(
                f,
                "singular matrix at pivot column {pivot_index} (|pivot| = {pivot_abs:.3e})"
            ),
            Self::NonConvergence {
                algorithm,
                max_steps,
            } => write!(
                f,
                "algorithm `{algorithm}` failed to converge within {max_steps} steps"
            ),
            Self::CycleDetected { steps, restarts } => write!(
                f,
                "preference cycle detected after {steps} steps ({restarts} restarts)"
            ),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::ParseError {
                line,
                column,
                message,
            } => write!(f, "parse error at line {line}, column {column}: {message}"),
            Self::NotImplemented { feature } => {
                write!(f, "feature `{feature}` is not yet implemented")
            }
        }
    }
}

impl std::error::Error for MatchmedError {}

impl From<std::io::Error> for MatchmedError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
