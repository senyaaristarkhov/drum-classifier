import hashlib
import json


class Extractor:
    """Признаки одного файла. spec() сохраняется в модель, и по нему classify восстанавливает
    ту же предобработку. Если меняется сам код извлечения — увеличь version."""

    name = ""
    version = 1

    def params(self):
        return {}

    def spec(self):
        return {"name": self.name, "version": self.version, **self.params()}

    def key(self):
        """Имя кэша: меняется вместе с версией и любым параметром."""
        digest = hashlib.md5(json.dumps(self.spec(), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.name}_v{self.version}_{digest}"

    def __call__(self, path):
        """-> np.ndarray формы (dim,)"""
        raise NotImplementedError
