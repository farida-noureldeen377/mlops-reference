class ConfigError(ValueError):
    """Raised when a configuration file is missing required fields or has invalid values."""


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when a model artifact directory or required artifact file is missing."""


class DriftError(RuntimeError):
    """Raised when drift computation fails due to invalid inputs (e.g. column mismatch)."""
