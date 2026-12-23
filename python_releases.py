"""Get the latest Python release which is online."""

import gzip
import re
import urllib.request
from html.parser import HTMLParser


class PythonVersionParser(HTMLParser):
    """Specialized HTMLParser to get Python version number."""

    def __init__(self):
        super().__init__()
        self.versions = set()
        self.found_version = False

    def handle_starttag(self, tag, attrs):
        """Look for the right tag and store result in an attribute."""
        if tag == "a":
            for attr in attrs:
                if attr[0] == "href" and "/downloads/release/python-" in attr[1]:
                    self.found_version = True
                    return

    def handle_data(self, data):
        """Extract Python version from entry."""
        if self.found_version:
            self.found_version = False
            # negative lookahead excludes pre-releases like "3.15.0rc2"
            match = re.search(r"Python (\d+)\.(\d+)\.(\d+)(?!\w)", data)
            if match:
                major = int(match.group(1))
                minor = int(match.group(2))
                bugfix = int(match.group(3))
                self.versions.add((major, minor, bugfix))


def versions():
    """Get all Python release versions."""
    req = urllib.request.Request("https://www.python.org/downloads/")
    req.add_header("Accept-Encoding", "gzip")

    with urllib.request.urlopen(req, timeout=10) as response:
        raw = response.read()
        if response.info().get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        html = raw.decode("utf-8")

    parser = PythonVersionParser()
    parser.feed(html)

    return parser.versions


def latest():
    """Return version of latest Python release."""
    return max(versions())


def latest_str():
    """Return 'major.minor' string of the latest Python release."""
    major, minor, _ = latest()
    return f"{major}.{minor}"


def main():
    """Print all discovered release versions."""
    for x in sorted(versions()):
        print(x)


if __name__ == "__main__":
    main()
