"""Synthetic training receipts: sample a gold Receipt, then render it as noisy OCR-like text.

Run: $env:PYTHONPATH="."; python scripts/build_synth.py
"""

import json
import random
from pathlib import Path

from dpo_extract.schema import Item, Modifier, Receipt
from scripts.build_cord import unrecoverable

SEED = 42
SIZES = {"sft": 3000, "mine": 1000}

# (heads, sft tails, mine tails). Tails never overlap, so neither do the two name pools.
MENU = [
    (
        "Nasi Goreng|Mie Goreng|Ayam|Ikan|Sate|Soto|Bakso|Tahu|Bihun|Kwetiau|Sop|Udang|Cumi",
        "Rempah|Kampung Asri|Bumbu Ruji|Sambal Matah|Lada Hitam|Saus Padang|Kemangi|Teri Medan",
        "Cabe Ijo|Mentega|Asam Manis|Kecombrang|Bakar Madu|Rica Rica|Daun Jeruk|Tiram",
    ),
    (
        "Es Teh|Kopi|Jus|Es Kopi|Teh|Latte|Milkshake|Soda|Smoothie",
        "Melati|Gula Aren|Sirsak|Pandan|Leci Segar|Klasik|Kelapa Muda",
        "Serai|Mangga Harum|Karamel|Jeruk Nipis|Taro|Rosella|Kayu Manis",
    ),
    (
        "Roti|Donat|Pastry|Kue|Puding|Pisang|Croissant|Bolu",
        "Keju Lumer|Coklat Kacang|Srikaya|Abon Sapi|Kismis|Ketan Hitam",
        "Green Tea|Vanila|Sosis Mayo|Kacang Merah|Blueberry|Gula Halus",
    ),
    (
        "Paket|Set|Bento|Ricebowl|Burger|Pasta|Salad",
        "Hemat|Juara|Nusantara|Ayam Krispi|Sapi Lada|Tuna",
        "Kenyang|Spesial Chef|Keluarga|Dori Sambal|Jamur Keju|Salmon",
    ),
]
SIZE_TAGS = ["(L)", "(R)", "(M)", "Jumbo", "Mini", "(Ice)", "(Hot)", "6PCS", "600ML"]
MODS = {
    "sft": "Pedas|Less Sugar|Extra Keju|No Ice|Level 2|Sambal Pisah|Extra Shot|Telur Dadar|"
    "Tanpa Bawang|Oat Milk|Kuah Pisah|Large|Grass Jelly|Kurang Manis",
    "mine": "Sedang|Normal Sugar|Extra Telur|Less Ice|Level 5|Kecap Manis|Boba|Keju Parut|"
    "Tanpa Sayur|Soy Milk|Bungkus|Medium|Nata De Coco|Tidak Pedas",
}
# Item line layouts. "|" splits lines. q quantity, n name, u unit price, p line total.
LAYOUTS = {
    "sft": ["q n p", "qx n p", "n qx p", "n p", "n|q x u p", "n|q u p", "qx @u|n p", "q n|p"],
    # Layouts without a unit price are repeated to keep unit_price from dominating.
    "mine": ["n q p", "n xq p"] * 3
    + ["n|qx @ u p", "n q u p", "q n @u p", "n|@u xq p", "q n @ u|p"],
}
SHARED = ["q n p", "n p", "n|p"]

TOTAL = ["Total", "TOTAL", "Grand Total", "GRAND TOTAL", "Total.", "Total Bayar", "TOTAL SALES"]
SUBTOTAL = ["Subtotal", "SUBTOTAL", "Sub Total", "SUB TOTAL", "SubTotal:", "SUBTTL", "Sub-Total"]
TAX = ["Tax", "TAX", "PB1", "PB 1", "PPN", "Pajak", "Pajak Resto", "PB1:", "Restaurant Tax"]
SERVICE = ["Service", "Service Charge", "SERVICE CH", "SVC", "SVC CHG", "SC", "Servis"]
DISCOUNT = ["Discount", "Disc", "DISKON", "Diskon", "Potongan", "DISCOUNT"]
CASH = ["Cash", "CASH", "TUNAI", "Tunai", "Tendered:", "CASH IDR", "Bayar Tunai", "Pay Cash"]
CHANGE = ["Change", "CHANGE", "CHANGE DUE", "Kembali", "Kembalian", "KEMBALI", "Change:"]
CARD = ["DEBIT", "Debit Card", "BCA DEBIT", "EDC BCA", "EDC MANDIRI", "VISA", "Master"]
CARD += ["CREDIT CARD", "CARD", "Kartu Debit", "DEBIT BRI"]
EMONEY = ["GoPay", "GOPAY", "OVO", "DANA", "ShopeePay", "LinkAja", "QRIS", "T-CASH"]
EMONEY += ["Go-Pay static QR"]


def pool(split: str) -> list[str]:
    col = 1 if split == "sft" else 2
    return [f"{h} {t}" for row in MENU for h in row[0].split("|") for t in row[col].split("|")]


def ocr_noise(rng: random.Random, name: str) -> str:
    """One character-level OCR slip. The result is what gets printed and what gold holds."""
    swaps = {"O": "0", "o": "0", "l": "1", "I": "l", "E": "F", "e": "c", "S": "5", "a": "o"}
    spots = [i for i, c in enumerate(name) if c in swaps]
    kind = rng.random()
    if kind < 0.6 and spots:
        i = rng.choice(spots)
        return name[:i] + swaps[name[i]] + name[i + 1 :]
    inner = [i for i in range(1, len(name) - 1) if name[i - 1].isalpha() and name[i + 1].isalpha()]
    if not inner:
        return name
    i = rng.choice(inner)
    return name[:i] + ("" if name[i] == " " or kind < 0.8 else name[i] * 2) + name[i + 1 :]


class Style:
    """One receipt's number format and capitalisation, with rare slips."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.kind = rng.choices(["dot", "comma", "plain", "dot00", "comma00"], [35, 40, 10, 7, 8])[
            0
        ]
        self.rp = rng.choice(["Rp ", "Rp", "Rp. "]) if rng.random() < 0.14 else ""
        self.case = rng.choices([str.upper, str, str.lower], [45, 52, 3])[0]

    def num(self, value: int, money: bool = False) -> str:
        kind = self.kind
        if self.rng.random() < 0.02:
            kind = self.rng.choice(["dot", "comma"])
        text = f"{value:,}" if kind.startswith("comma") else f"{value:,}".replace(",", ".")
        if kind == "plain":
            text = str(value)
        if kind.endswith("00"):
            text += ".00" if kind == "comma00" else ",00"
        return (self.rp if money else "") + text


def sample_items(rng: random.Random, names: list[str], mods: list[str], style: Style) -> list[dict]:
    count = rng.choices(range(1, 9), [27, 24, 19, 13, 8, 5, 2, 2])[0]
    mod_rate = rng.choices([0, 0.35, 0.8], [68, 22, 10])[0]
    disc_rate = rng.choice([0.4, 1.0]) if rng.random() < 0.11 else 0
    percent = rng.choice([10, 20, 30, 40, 50])
    marker = rng.choice(["- ", "+", "+ ", "* ", "", "", "=*{}*=", "** "])
    priced_mods = rng.random() < 0.45
    items: list[dict] = []
    for _ in range(count):
        if items and rng.random() < 0.09:
            prev = rng.choice(items)
            name, unit = prev["name"], prev["unit"]
        else:
            name = rng.choice(names)
            if rng.random() < 0.18:
                name += " " + rng.choice(SIZE_TAGS)
            name = style.case(name)
            if rng.random() < 0.08:
                name = ocr_noise(rng, name)
            unit = rng.choice([rng.randrange(3, 90) * 1000, rng.randrange(8, 180) * 500])
            if rng.random() < 0.04:
                unit = rng.randrange(5000, 90000)
        qty = rng.choices([1, 2, 3, 4, 5, 6, 10], [72, 16, 6, 2, 2, 1, 1])[0]
        sub = []
        if rng.random() < mod_rate:
            for mod in rng.sample(mods, rng.choices([1, 2, 3, 4], [42, 33, 18, 7])[0]):
                mod = style.case(mod)
                mod = marker.format(mod) if "{}" in marker else marker + mod
                price = None
                if priced_mods and rng.random() < 0.7:
                    price = rng.choice([0, 2000, 3000, 4000, 5000, 7500, 10000])
                sub.append({"name": mod, "price": price})
        off = None
        if rng.random() < disc_rate:
            off = unit * qty * percent // 100
        items.append(
            {
                "name": name,
                "unit": unit,
                "qty": qty,
                "price": unit * qty,
                "discount": off,
                "percent": percent,
                "modifiers": sub,
            }
        )
    return items


def render_items(
    rng: random.Random, split: str, items: list[dict], style: Style
) -> tuple[list[str], list[Item]]:
    layout = rng.choice(SHARED if rng.random() < 0.15 else LAYOUTS[split])
    indent = rng.choice(["", "", "  ", "   "])
    codes = rng.random() < 0.06
    disc_style = rng.choice(["two", "percent", "plain"])
    disc_label = rng.choice(["Disc", "Diskon", "DISC ITEM", "Disc item", "Offer disc"])
    can_wrap = not any(i["modifiers"] for i in items) and layout.startswith("n|")
    can_wrap = can_wrap and rng.random() < 0.15
    qty_mods = layout.startswith("q") and rng.random() < 0.3
    inline_code = rng.randrange(1000, 9000) if rng.random() < 0.05 else 0

    lines: list[str] = []
    gold: list[Item] = []
    for k, item in enumerate(items):
        name = item["name"]  # a code in front of it is printed but is not part of the name
        printed = f"{inline_code + k}- {name}" if inline_code else name
        words = name.split()
        if can_wrap and len(words) > 2:
            printed = printed.removesuffix(" " + words[-1]) + "\n" + words[-1]
        values = {
            "q": str(item["qty"]),
            "u": style.num(item["unit"]),
            "p": style.num(item["price"]),
            "n": printed,
        }
        if codes:
            lines.append(str(rng.randrange(10**7, 10**13)))
        for row in layout.split("|"):
            out = []
            for token in row.split():
                key = next((c for c in token if c in values), None)
                out.append(token.replace(key, values[key], 1) if key else token)
            lines.append(" ".join(out))
        for mod in item["modifiers"]:
            # An unmarked, unindented priced modifier would read as one more item.
            bare = mod["price"] is not None and mod["name"][0].isalnum()
            pad = indent or ("  " if bare else "")
            line = pad + ("1 " if qty_mods else "") + mod["name"]
            if mod["price"] is not None:
                line += " " + style.num(mod["price"])
            lines.append(line)
        if item["discount"] is not None:
            amount = "-" + style.num(item["discount"])
            if disc_style == "two":
                lines += [f"{disc_label} -{item['percent']}%", f"AMOUNT {amount}"]
            elif disc_style == "percent":
                lines.append(f"{disc_label} {item['percent']}% {amount}")
            else:
                lines.append(f"{disc_label} {amount}")
        gold.append(
            Item(
                name=name,
                quantity=item["qty"] if "q" in layout else None,
                unit_price=item["unit"] if "u" in layout else None,
                discount=item["discount"],
                price=item["price"],
                modifiers=[Modifier(**m) for m in item["modifiers"]],
            )
        )
    return lines, gold


def render_totals(
    rng: random.Random, items: list[dict], style: Style
) -> tuple[list[str], dict[str, int | None]]:
    """The lines under the items. A gold field is filled only where its line is printed."""
    gold: dict[str, int | None] = dict.fromkeys(f for f in Receipt.model_fields if f != "items")
    lines: list[str] = []

    def put(field: str, label: str, value: int, shown: str = "") -> None:
        gold[field] = value
        text = shown or style.num(value, money=True)
        if rng.random() < 0.03:
            lines.extend([label, text])
        else:
            lines.append(f"{label} {text}")

    gross = sum(i["price"] + sum(m["price"] or 0 for m in i["modifiers"]) for i in items)
    item_off = sum(i["discount"] or 0 for i in items)
    summary = bool(item_off) and rng.random() < 0.35
    subtotal = gross if summary else gross - item_off
    percent = 0
    off = item_off if summary else 0
    receipt_off = 0
    if not summary and rng.random() < 0.15:
        percent = rng.choice([0, 0, 5, 10, 15, 20])
        flat = min(rng.choice([2000, 5000, 10000, 15000, 20000]), subtotal // 2 // 500 * 500)
        receipt_off = subtotal * percent // 100 if percent else flat
        off = receipt_off
    base = gross - item_off - receipt_off
    service_rate = rng.choice([3, 5, 6, 7.5, 10]) if rng.random() < 0.21 else 0
    tax_rate = rng.choice([10, 10, 11]) if rng.random() < (0.85 if service_rate else 0.28) else 0
    service = round(base * service_rate / 100)
    tax = round((base + service) * tax_rate / 100)
    total = base + service + tax
    charges = bool(service_rate or tax_rate or off)
    rounding = 0
    if charges and total % 100 and rng.random() < 0.4:
        rounding = round(total / 100) * 100 - total
        total += rounding

    # A receipt discount sits under the subtotal, so it cannot be read as an item discount.
    has_total = charges or rng.random() > 0.05
    show_sub = off > 0 or rng.random() < (0.93 if charges else 0.45 if has_total else 0)
    total_label = rng.choice(TOTAL)
    used = {total_label.casefold()}
    if show_sub:
        label = rng.choice(SUBTOTAL)
        if charges and rng.random() < 0.09:
            label, total_label = "TOTAL", rng.choice(["GRAND TOTAL", "Grand Total", "TOTAL DUE"])
        elif rng.random() < 0.07:
            label = f"ITEMS: {sum(i['qty'] for i in items)}"
        if len(items) > 2 and rng.random() < 0.06:
            cut = rng.randrange(1, subtotal // 500 or 2) * 500
            if 0 < cut < subtotal:
                lines += [f"FOOD {style.num(subtotal - cut)}", f"BEVERAGE {style.num(cut)}"]
        used.add(label.casefold())
        put("subtotal", label, subtotal)
    if off:
        label = "Total Discount" if summary else rng.choice(DISCOUNT)
        if percent:
            label += rng.choice([f" {percent}%", f" ({percent}%)"])
        sign = rng.choice(["-", "-", ""])
        shown = f"({style.num(off)})" if rng.random() < 0.06 else sign + style.num(off)
        put("discount", label, off, shown)
    elif show_sub and rng.random() < 0.05:
        put("discount", rng.choice(DISCOUNT), 0)

    def rated(labels: list[str], rate: float) -> str:
        suffix = ["", "", f" {rate:g}%", f" ({rate:g}%)"]
        return rng.choice(labels) + rng.choice(suffix)

    charge_lines = []
    if service_rate:
        charge_lines.append(("service_charge", rated(SERVICE, service_rate), service))
    elif tax_rate and rng.random() < 0.05:
        charge_lines.append(("service_charge", rng.choice(SERVICE), 0))
    if tax_rate:
        charge_lines.append(("tax", rated(TAX, tax_rate), tax))
        if rng.random() < 0.08:
            lines.append(f"DPP {style.num(base)}")
    if rng.random() < 0.1:
        charge_lines.reverse()
    for field, label, value in charge_lines:
        put(field, label, value)
    if rounding:
        shown = ("-" if rounding < 0 else "") + style.num(abs(rounding))
        lines.append(f"{rng.choice(['Rounding', 'Pembulatan', 'ROUNDING'])} {shown}")
    if has_total:
        put("total", total_label, total)
    if not tax_rate and rng.random() < 0.03:
        lines.append(rng.choice(["Harga sudah termasuk PB1 10%", "Prices include 11% PPN"]))

    pay = rng.choices(["cash", "card", "e_money", "none"], [56, 20, 17, 7])[0]
    if pay == "cash":
        step = rng.choice([1000, 5000, 10000, 50000, 100000])
        cash = total if rng.random() < 0.18 else (total // step + 1) * step
        show_cash = rng.random() < 0.95
        show_change = rng.random() < (0.93 if cash > total else 0.4)
        label, back = rng.choice(CASH), rng.choice(CHANGE)
        if show_cash and show_change and rng.random() < 0.05:
            gold["cash"], gold["change"] = cash, cash - total
            lines.append(f"{label} {style.num(cash)} {back} {style.num(cash - total)}")
        else:
            if show_cash:
                put("cash", label, cash)
            if show_change:
                put("change", back, cash - total)
    elif pay != "none":
        put(pay, rng.choice(CARD if pay == "card" else EMONEY), total)
        if pay == "card" and rng.random() < 0.15:
            lines.append(rng.choice(["Card No", "No. Kartu"]) + f" ****{rng.randrange(1000, 9999)}")
        if rng.random() < 0.15:
            put("change", rng.choice(CHANGE), 0)
    if has_total and rng.random() < 0.09:
        again = rng.choice([t for t in TOTAL if t.casefold() not in used])
        lines.append(f"{again} {style.num(total, money=True)}")
    return lines, gold


def receipt(split: str, index: int, names: list[str], mods: list[str]) -> dict:
    rng = random.Random(f"{SEED}-{split}-{index}")
    style = Style(rng)
    items = sample_items(rng, names, mods, style)
    body, gold_items = render_items(rng, split, items, style)
    foot, totals = render_totals(rng, items, style)

    head = []
    if rng.random() < 0.1:
        shop = rng.choice(["WARUNG", "RM", "KEDAI", "DEPOT", "Cafe"])
        head.append(f"{shop} {rng.choice(['SARI RASA', 'BU TINI', 'Lestari', 'Pojok Kita'])}")
        if rng.random() < 0.5:
            head.append(f"Jl. {rng.choice(['Melati', 'Anggrek', 'Cendana'])} No. {index % 90 + 1}")
    if rng.random() < 0.1:
        head.append(f"{rng.choice(['Table', 'Meja', 'No.', 'Bill#'])} {rng.randrange(1, 400)}")
    if rng.random() < 0.06:
        head.append(
            f"{rng.randrange(1, 29):02}/{rng.randrange(1, 13):02}/2024 {index % 12 + 10}:15"
        )
    if rng.random() < 0.13:
        n, q = len(items), sum(i["qty"] for i in items)
        count = [f"Total Item: {n}", f"Total Qty {q}", f"{n} item(s)", f"Jumlah Item {q}"]
        foot.insert(0, rng.choice(count))
    if rng.random() < 0.05:
        points = rng.choice(["Poin didapat", "Points earned", "Saldo Poin"])
        foot.append(f"{points} {rng.randrange(1, 900)}")
    if rng.random() < 0.04:
        foot.append(rng.choice(["Terima Kasih", "THANK YOU", "Selamat Menikmati"]))

    text = "\n".join(head + body + foot)
    gold = Receipt(items=gold_items, **totals)
    assert not (missing := unrecoverable(gold, text)), (split, index, missing, text)
    return {"id": f"synth-{split}-{index}", "text": text, "gold": gold.model_dump()}


def generate(split: str, count: int) -> list[dict]:
    names = pool(split)
    mods = MODS[split].split("|")
    return [receipt(split, i, names, mods) for i in range(count)]


def main() -> None:
    for split, count in SIZES.items():
        with Path(f"data/synth_{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in generate(split, count))
        print(split, count)


if __name__ == "__main__":
    main()
