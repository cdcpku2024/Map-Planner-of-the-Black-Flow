from dataclasses import dataclass
from typing import Optional

from .state import Part, PartKind, make_part


@dataclass
class ShelfItem:
    part: Part
    price: int
    sold: bool = False


class Shop:
    def __init__(self, config, shelf_kinds=None, power_stock: Optional[int] = None):
        self.config = config
        self.power_price = config["shop"]["power_price"]
        self.power_stock = (
            config["shop"]["power_stock_per_shop"] if power_stock is None else power_stock
        )
        self.shelf = [self._make_item(kind) for kind in (shelf_kinds or [])]
        self.visited = False

    def _make_item(self, kind) -> ShelfItem:
        kind = PartKind(kind)
        return ShelfItem(
            part=make_part(kind, self.config),
            price=self.config["shop"]["prices"][kind.value],
        )

    def enter(self) -> None:
        self.visited = True

    def buy_power(self, state, n: int = 1) -> int:
        affordable = state.silver // self.power_price
        count = max(0, min(n, self.power_stock, affordable))
        state.silver -= count * self.power_price
        state.power += count
        self.power_stock -= count
        return count

    def sell_part(self, state, index: int) -> int:
        part = state.bag.parts[index]
        if part.is_natural:
            price = part.valuation
        else:
            price = self.config["shop"]["sell_prices"][part.kind.value]
        state.bag.discard(index)
        state.silver += price
        return price

    def buy_part(self, state, shelf_index: int, discard_index: Optional[int] = None) -> bool:
        item = self.shelf[shelf_index]
        if item.sold or item.price > state.silver:
            return False
        if state.bag.is_full:
            if discard_index is None:
                return False
            state.bag.discard(discard_index)
        state.silver -= item.price
        item.sold = True
        state.bag.add(item.part)
        return True
