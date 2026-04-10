'''
This code has the preprocessing pipeline. It removes noise, lowercase and special whitespaces from the text.
Keep it simple and efficient, as over preprocessing would destroy the signal in the address strings
'''
import re

def clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[\n\r\t]", "", text)
    text = re.sub(r"[^a-z0-9\s\-/]", "", text)
    return re.sub(r"\s+", " ", text).strip()