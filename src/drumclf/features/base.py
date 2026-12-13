import hashlib
import json


class Extractor:
    """Features of a single file. spec() is saved into the model so classify can restore
    the same preprocessing. If the extraction code itself changes, bump version."""

    name = ""
    version = 1

    def params(self):
        return {}

    def spec(self):
        return {"name": self.name, "version": self.version, **self.params()}

    def key(self):
        """Cache name: changes with the version and with any parameter."""
        digest = hashlib.md5(json.dumps(self.spec(), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.name}_v{self.version}_{digest}"

    def __call__(self, path):
        """-> np.ndarray of shape (dim,)"""
        raise NotImplementedError
