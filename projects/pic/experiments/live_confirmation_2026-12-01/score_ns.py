"""Run the sealed scorer with NumPy scalar support at the JSON write boundary."""

from functools import partial
import json
from types import SimpleNamespace
from unittest.mock import patch

import score


class NativeScalars(json.JSONEncoder):
    def default(self, value):
        if isinstance(value, score.np.generic):
            return value.item()
        return super().default(value)


_write_sealed = score.write
_writer = SimpleNamespace(
    dump=partial(json.dump, cls=NativeScalars),
    dumps=partial(json.dumps, cls=NativeScalars),
)


def write(path, data):
    with patch.object(score, 'json', _writer):
        _write_sealed(path, data)


def main():
    with patch.object(score, 'write', write):
        score.main()


if __name__ == '__main__':
    main()
