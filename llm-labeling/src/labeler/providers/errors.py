"""Provider errors that tell the runner what to do next."""


class ProviderError(RuntimeError):
    """Transient problem (5xx, network, repeated per-minute limit): the runner retries with backoff."""


class QuotaExhausted(ProviderError):
    """Daily quota is used up on EVERY key: stop now, resume after the quota resets."""


class FatalProviderError(ProviderError):
    """Bad key / model name / unsupported region: retrying cannot help, stop now."""


class BlockedError(ProviderError):
    """The answer was blocked or empty (e.g. safety filter). Not retried: the same input will be blocked again."""
