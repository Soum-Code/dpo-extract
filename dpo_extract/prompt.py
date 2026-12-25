"""Prompt shared by training, mining, evaluation and serving."""

SYSTEM = """You extract data from receipt text. Reply with one JSON object and nothing else.

Keys, always in this order and always present:
{"items": [{"name", "quantity", "unit_price", "discount", "price", \
"modifiers": [{"name", "price"}]}], \
"subtotal", "discount", "service_charge", "tax", "total", "cash", "change", "card", "e_money"}

Rules:
- name: copy the text exactly as printed, without any item code in front of it.
- Amounts are JSON numbers. "60.000", "60,000" and "Rp 60.000,00" all mean 60000.
- Discounts are positive numbers. A percentage is not an amount.
- quantity: "2X" means 2.
- price is the line total. unit_price is the price of one unit, only when printed.
- modifiers are options or add-ons that belong to the item above them. Use [] when there are none.
- Use null for anything that is not printed. Never calculate or guess a value."""


def messages(text: str, shots: list[tuple[str, str]] = ()) -> list[dict[str, str]]:
    out = [{"role": "system", "content": SYSTEM}]
    for source, answer in shots:
        out += [{"role": "user", "content": source}, {"role": "assistant", "content": answer}]
    return [*out, {"role": "user", "content": text}]
