"""Turn printed receipt numbers into JSON numbers. Ambiguous text returns None."""

import re

_NUM = re.compile(r"\d[\d.,]*")
_CLEAN = re.compile(r"(?i)rp\.?|idr|[@()\[\]=:*\s]")


def _number(s: str) -> int | float | None:
    s = s.rstrip(".,")
    parts = re.split(r"[.,]", s)
    if any(not p.isdigit() for p in parts):
        return None
    if len(parts) == 1:
        return int(s)
    head, last = parts[:-1], parts[-1]
    # 60.000 and 1,234,567 are thousands; 9.500,00 and 48982.68 have decimals.
    if len(last) == 3 and len(head[0]) <= 3 and all(len(p) == 3 for p in head[1:]):
        return int("".join(parts))
    if len(last) in (1, 2) and all(len(p) == 3 for p in head[1:]):
        value = float("".join(head) + "." + last)
        return int(value) if value.is_integer() else value
    return None


def parse_amount(text: str) -> int | float | None:
    """'Rp. 56.000' -> 56000, '9.500,00' -> 9500, '-2 600' -> 2600, '10%' -> None.

    The sign is dropped: discounts are stored as positive amounts.
    """
    if "%" in text:
        return None
    s = _CLEAN.sub("", text).strip("-+")
    return _number(s) if _NUM.fullmatch(s) else None


def parse_quantity(text: str) -> int | float | None:
    """'1X' -> 1, '1.00xITEMs' -> 1, '(2' -> 2, '0.5' -> 0.5."""
    m = re.match(r"[\s(x@]*(\d+(?:[.,]\d+)?)\s*(?:x|pcs?|items?)*[\s).,:]*$", text, re.I)
    if not m:
        return None
    value = float(m.group(1).replace(",", "."))
    return int(value) if value.is_integer() else value


def norm_name(text: str) -> str:
    return " ".join(text.split()).casefold()
