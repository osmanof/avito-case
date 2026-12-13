"""Candidate strings are always untouched substrings of messages."""
import re
from dataclasses import dataclass

NUMBER = re.compile(r'(?<!\d)\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?')
SUFFIX = re.compile(r'\s*(?:тыс(?:яч[аиу]?)?\.?|млн\.?|миллион(?:а|ов)?|[кk](?![а-яa-z])|руб(?:лей|ля|ль)?\.?|₽|р\.(?!\w)|[$€])', re.I)
BID = re.compile(r'заб[еи]р|отда|предл|готов|куп|возьм|бюджет|ски[нд]|за\s+\d', re.I)
MONEY = re.compile(r'цен|руб|торг|отда|заб[еи]р|предл|готов|миним|максим|бюджет|прод|куп|ски[нд]|за\s+\d|тыс|млн|₽', re.I)

@dataclass
class Candidate:
    text: str
    priority: int
    number: str = ''


def generate(payload):
    found = {}
    for message in payload:
        text = message['text']
        for m in NUMBER.finditer(text):
            end = m.end()
            endings = [end]
            while True:
                suffix = SUFFIX.match(text, end)
                if not suffix:
                    break
                end = suffix.end()
                endings.append(end)
            monetary = len(endings) > 1 or bool(MONEY.search(text))
            priority = (1 if message['side'] else (0 if BID.search(text) else 3)) if monetary else 5
            for e in endings:
                value = text[m.start():e]
                item = Candidate(value, priority, m.group())
                if value not in found or priority < found[value].priority:
                    found[value] = item
    found['NONE'] = Candidate('NONE', 4)
    return list(found.values())


def training_candidates(payload, target, max_negatives=5):
    candidates = generate(payload)
    if target != 'NONE' and not any(c.text == target for c in candidates):
        if any(target in m['text'] for m in payload):
            candidates.append(Candidate(target, 0))
    positive = [c for c in candidates if c.text == target]
    # Missing/nonextractive annotations cannot be fabricated into the dialogue.
    if not positive:
        return []
    digits = NUMBER.search(target)
    number = digits.group() if digits else None
    def rank(c):
        if number and c.number == number:
            return 2
        return c.priority
    negatives = sorted((c for c in candidates if c.text != target), key=rank)
    return positive + negatives[:max_negatives]
