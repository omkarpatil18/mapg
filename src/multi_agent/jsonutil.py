"""Lenient JSON parsing for agent replies. Open models often add a trailing comma, a // comment or text around the
object; strict json.loads then fails and the whole step is lost. Same rule for every agent and query."""
import json
import re


def loads_lenient(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    s = text[text.find("{"): text.rfind("}") + 1] if "{" in text else text
    s = re.sub(r'(?m)^\s*//.*$', "", s)            # whole-line // comments
    s = re.sub(r",\s*([}\]])", r"\1", s)            # trailing commas
    return json.loads(s)
