class ReverseIEError(Exception):
    """Base error for expected ReverseIE failures."""


class ConfigurationError(ReverseIEError):
    pass


class DataError(ReverseIEError):
    pass


class GenerationError(ReverseIEError):
    pass


class ProviderError(GenerationError):
    pass


class ProviderTransientError(ProviderError):
    """A provider failure that exhausted bounded retries."""


class ProviderFatalError(ProviderError):
    """A process-level provider failure; it must not become sample rejection."""


class ProviderBillingError(ProviderFatalError):
    pass


class ProviderConfigurationError(ProviderFatalError):
    pass


class ValidationError(ReverseIEError):
    pass


class TraceError(ReverseIEError):
    pass
