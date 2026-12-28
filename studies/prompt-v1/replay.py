"""Replay validation choices in v3. Run each arm separately in its own process."""
import sys
from pathlib import Path

from methods import register, study, read


def replay(group):
    root = Path(__file__).resolve().parent
    register()

    def measure(key, step, config):
        folder = root / "arms" / key / str(step)
        settings = read(folder / "configs.json")
        assert settings == {"model": config}
        return {name.removeprefix("model_"): entry
                for name, entry in read(folder / "validation.json").items()}

    return study(group, measure)


if __name__ == "__main__":
    group = sys.argv[1]
    assert group in read(Path(__file__).with_name("protocol.json"))["instructions"]
    replay(group)
