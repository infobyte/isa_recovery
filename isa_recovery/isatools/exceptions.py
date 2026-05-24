"""Custom exceptions for the ISA Recovery System."""


class ISAToolsError(Exception):
    """Base exception for all isatools errors."""


class ParseError(ISAToolsError):
    """Error parsing input files (objdump, binary, etc.)."""


class ValidationError(ISAToolsError):
    """Data validation failure."""


class OutOfBoundsError(ISAToolsError):
    """Access beyond data boundaries."""


class DuplicateEntryError(ISAToolsError):
    """Attempted to add an entry with an ID that already exists."""


class EntryNotFoundError(ISAToolsError):
    """Referenced entry does not exist."""


class InsufficientDataError(ISAToolsError):
    """Not enough data samples for meaningful analysis."""


class SleighCompilationError(ISAToolsError):
    """SLEIGH specification failed to compile."""


class GhidraTimeoutError(ISAToolsError):
    """Ghidra headless analysis timed out."""


class GhidraImportError(ISAToolsError):
    """Ghidra installation not found or not importable."""


class ConflictError(ISAToolsError):
    """Conflicting ISA entries detected."""


class KnowledgeConsistencyError(ISAToolsError):
    """Knowledge base consistency check failed."""
