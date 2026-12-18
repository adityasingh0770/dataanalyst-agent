"""Console output that cannot crash the program.

On Windows the console encoding is often cp1252 or cp437, which cannot represent
characters the model likes to use (the rupee sign, curly quotes, em dashes).
A single print() of such text would raise UnicodeEncodeError mid-answer, so
unencodable characters are replaced instead.
"""
import sys


def make_console_safe() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass  # not a text stream that supports reconfigure (e.g. captured by a test)
