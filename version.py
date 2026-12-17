"""Print iminuit version."""

import tomllib
from pathlib import PurePath

with open(PurePath(__file__).parent / "pyproject.toml", "rb") as f:
    version = tomllib.load(f)["project"]["version"]

if __name__ == "__main__":
    print(version)
