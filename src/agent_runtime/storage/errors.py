class StorageError(Exception):
    """Base exception for all storage subsystem errors."""


class DatabaseCorrupted(StorageError):
    """Raised when the database is corrupted or contains an invalid application_id."""


class DatabaseTooNew(StorageError):
    """Raised when the database schema version is newer than supported by this runtime build."""


class WriterBusy(StorageError):
    """Raised when acquiring the SingleWriter transaction lock times out."""


class NestedTransactionError(StorageError):
    """Raised when a nested transaction attempt is detected in SingleWriter."""


class ConcurrentModification(StorageError):
    """Raised when an optimistic concurrency check fails because the record was updated concurrently."""


class NotFound(StorageError):
    """Raised when a requested database entity (Run, NodeExecution, etc.) is not found."""