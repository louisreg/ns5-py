"""NS5-PY: High-performance Python 3 Neuroshare format reader.

The package focuses on fast, low-overhead reads of NS5/NEV data through
memory-mapped I/O and vectorized NumPy operations.
"""

__version__ = "1.0.0"
__author__ = "Louis Regnacq"
__license__ = "GPL-3.0-only"

# Core API
from .nsfile import NSFile, FileInfo
from .nsentity import (
    Entity,
    AnalogEntity,
    NeuralEntity,
    EventEntity,
    SegmentEntity,
    EntityType,
    EntityInfo,
    EventInfo,
    SegmentInfo,
    AnalogInfo,
    NeuralInfo,
)
from .nsexceptions import NeuroshareError, NSReturnTypes
from .nsparser import (
    NSParser,
    NevParser,
    Nsx21Parser,
    Nsx22Parser,
    ParserFactory,
)

__all__ = [
    # Main classes
    "NSFile",
    "Entity",
    "AnalogEntity",
    "NeuralEntity",
    "EventEntity",
    "SegmentEntity",
    # Enums and types
    "EntityType",
    "NSReturnTypes",
    # Named tuples
    "FileInfo",
    "EntityInfo",
    "EventInfo",
    "SegmentInfo",
    "AnalogInfo",
    "NeuralInfo",
    # Exceptions
    "NeuroshareError",
    # Parsers
    "NSParser",
    "NevParser",
    "Nsx21Parser",
    "Nsx22Parser",
    "ParserFactory",
]


def open_ns5_file(
    filename: str,
    proc_single: bool = False,
    use_mmap: bool = False,
    lazy_load: bool = True,
) -> NSFile:
    """Convenience function to open a Neuroshare format file.

    Args:
        filename: Path to NS5, NS6, NEV, or NSx file
        proc_single: If True, only load specified file
        use_mmap: If True, use memory-mapped I/O
        lazy_load: If True, delay data loading

    Returns:
        NSFile instance

    Example:
        >>> with open_ns5_file("recording.ns5") as ns_file:
        ...     info = ns_file.get_file_info()
        ...     print(f"File has {info.entity_count} channels")
    """
    return NSFile(
        filename,
        proc_single=proc_single,
        use_mmap=use_mmap,
        lazy_load=lazy_load,
    )
