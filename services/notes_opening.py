"""Source checks shared by NCERT publication and lesson compilation."""
import re


def context_first(text):
    """Recognise scene-setting, even when it arrived in a definition field."""
    return bool(re.match(
        r"(?i)^(?:imagine|suppose|consider|observe|notice|picture|think (?:of|about)|"
        r"for (?:example|instance)|example|historically|in (?:the year )?\d{3,4}\b|"
        r"once upon|what if|have you|put|place|take|when you|look at|given|calculate|find)\b", text.strip()
    )) or "?" in text.split(". ", 1)[0] or bool(re.match(r"^[^.!?]*[→⇌]", text)) or (
        "=" in text and not re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{2,}", text)
    )


def definition_sentence(text):
    return not context_first(text) and bool(re.search(
        r"(?i)\b(?:is defined as|refers to|is called|means|describes|states that|"
        r"studies|denotes|(?:is|are)(?=\s+\w)|consists of|has degree)\b", text
    ))


def has_foundation(definition, explanation, key_points):
    # An example, misconception or symbolic formula alone cannot introduce a new skill.
    if isinstance(definition, str) and definition.strip() and not context_first(definition):
        return True
    return any(definition_sentence(text) for text in [explanation, *(key_points if isinstance(key_points, list) else [])]
               if isinstance(text, str))
