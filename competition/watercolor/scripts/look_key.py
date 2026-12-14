"""The name a rewrite request's picture is filed under (scripts/look_groups.py writes it, scripts/grpo_picture.py
reads it): a hash of the request's own words from the asked sentence to the renderer's notes, as they read after the
tokenizer has taken them apart and put them together again. Each first try has its own picture, and nothing in a
request names it but these words."""
import hashlib
import re

LOOKED = re.compile(r"(Paint [^\n]*\nYour first try:\n.*?)\nThe picture your first try painted:", re.S)


def key_of(text):
    """The key of the rewrite request in `text` (a rendered or decoded request), None when it holds none."""
    found = LOOKED.findall(text)
    return hashlib.sha256(found[-1].encode()).hexdigest() if found else None
