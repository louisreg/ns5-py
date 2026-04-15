"""Collection of Error classes and return values replicating Neuroshare API.

Throughout the ns5_py code, exceptions are raised when functions fail.
Exceptions will always be of type NeuroshareError, with error codes
consistent with the Neuroshare API specification.

This module is compatible with Python 3.8+
"""


class NSReturnTypes:
    """Neuroshare standard return values and error codes."""

    NS_OK = 0  # Success (exceptions not raised on success)
    NS_LIBERROR = -1  # Library error
    NS_TYPEERROR = -2  # Type error
    NS_FILEERROR = -3  # File error
    NS_BADFILE = -4  # Bad file
    NS_BADENTITY = -5  # Bad entity
    NS_BADSOURCE = -6  # Bad source
    NS_BADINDEX = -7  # Bad index
    NS_MEMORYERROR = -8  # Memory error
    NS_NODATA = -9  # No data


class NeuroshareError(Exception):
    """Exception class for raising Neuroshare API errors.

    Attributes:
        error_code: Error code from NSReturnTypes
        message: Human-readable error message
    """

    def __init__(self, error_code: int, message: str):
        """Initialize NeuroshareError.

        Args:
            error_code: Error code from NSReturnTypes
            message: Error message string
        """
        self.error_code = error_code
        self.message = message
        super().__init__(f"[Error {error_code}] {message}")
