"""Target schema. Every key is required and null means "not printed on the receipt"."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Amount = int | FiniteFloat
Name = Annotated[str, Field(min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Modifier(_Strict):
    name: Name
    price: Amount | None


class Item(_Strict):
    name: Name
    quantity: Amount | None
    unit_price: Amount | None
    discount: Amount | None
    price: Amount | None
    modifiers: list[Modifier]


class Receipt(_Strict):
    items: list[Item]
    subtotal: Amount | None
    discount: Amount | None
    service_charge: Amount | None
    tax: Amount | None
    total: Amount | None
    cash: Amount | None
    change: Amount | None
    card: Amount | None
    e_money: Amount | None


ITEM_FIELDS = ("name", "quantity", "unit_price", "discount", "price")
TOTAL_FIELDS = tuple(f for f in Receipt.model_fields if f != "items")


def dumps(receipt: Receipt) -> str:
    """The one serialisation used for SFT targets and for DPO chosen and rejected."""
    return receipt.model_dump_json()
