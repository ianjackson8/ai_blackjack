'''
A guest's screen at a Terminal Casino table (GAME_SPEC §3.9): render_view(view, width, height) draws
what one remote seat can see, from its view alone, with the host's own card art, chips and seat panels.

Pure: no game objects, files, clocks or randomness, and only Rich (through bj_tui), never torch or
numpy. The guest's machine imports this just to draw. The view format is in the README.
'''
from __future__ import annotations

from typing import List, Optional

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from bj_tui import FELT, RichUI, badge, hand_label, money, render_cards, side_bet_line

RANK_NAMES = {"J": "Jack", "Q": "Queen", "K": "King", "A": "Ace"}
SUIT_NAMES = {"♥": "Hearts", "♦": "Diamonds", "♣": "Clubs", "♠": "Spades"}
HIDDEN = "??"

# view phase -> the table phase the drawing code knows
PHASES = {"bet": "betting", "side_bet": "betting", "betting": "betting",
          "insurance": "playing", "play": "playing", "dealer": "dealer", "results": "results"}


class _Card:
    '''A card rebuilt from its label ("10♥", "K♠"); "??" is the face-down hole card.'''

    def __init__(self, label: str):
        self.hidden = label == HIDDEN
        rank, suit = (label[:-1], label[-1]) if not self.hidden and len(label) >= 2 else ("2", "♠")
        self.rank = RANK_NAMES.get(rank, rank)
        self.suit = SUIT_NAMES.get(suit, "Spades")
        if self.rank == "Ace":
            self.values = (1, 11)
        elif self.rank in ("Jack", "Queen", "King"):
            self.values = (10,)
        else:
            try:
                self.values = (int(self.rank),)
            except ValueError:
                self.values = (0,)


class _Hand:
    def __init__(self, info: dict):
        self.cards = [_Card(str(c)) for c in info.get("cards") or []]
        self.doubled = bool(info.get("doubled"))
        self.split = bool(info.get("split"))
        self.result = info.get("result")
        self.side_bets, self.side_results = {}, {}
        for key, bet in (info.get("side_bets") or {}).items():
            bet = bet if isinstance(bet, dict) else {"bet": bet}
            self.side_bets[key] = bet.get("bet", 0)
            if "result" in bet:   # settled on the deal: (name, pays, won) or None when it lost
                self.side_results[key] = (bet["result"], 0, bet.get("won", 0)) if bet["result"] else None

    def calculate_value(self) -> int:
        hard = sum(min(c.values) for c in self.cards)
        soft = any(c.rank == "Ace" for c in self.cards) and hard + 10 <= 21
        return hard + 10 if soft else hard

    def is_blackjack(self) -> bool:
        return len(self.cards) == 2 and self.calculate_value() == 21

    def is_natural(self) -> bool:
        return self.is_blackjack() and not self.split

    def is_busted(self) -> bool:
        return self.calculate_value() > 21

    def num_cards(self) -> int:
        return len(self.cards)


class _Seat:
    '''A seat rebuilt from its view entry, shaped like the game's Player for the drawing code.'''

    def __init__(self, info: dict, you: bool = False):
        self.name = str(info.get("name") or "?")
        self.kind = info.get("kind", "human")
        self.is_you = you
        self.balance = info.get("balance") or 0
        self.hands = [_Hand(h) for h in info.get("hands") or []] or [_Hand({})]
        self.hand_bets = [h.get("bet", 0) for h in info.get("hands") or []]
        self.current_bet = info.get("bet") or 0
        self.results = [h.result for h in self.hands if h.result]
        self.insurance_bet = info.get("insurance") or 0
        self.round_start_balance = self.balance - (info.get("net") or 0)
        if self.kind in ("ai", "person"):
            self.remote_id = self.name     # drawn as a remote seat (magenta)


class _GuestTable(RichUI):
    '''The host's table drawing (RichUI._table and friends), without a terminal, keys or animation.'''

    def __init__(self, view: dict):     # deliberately not RichUI.__init__: nothing live here
        self.view = view
        self.animate = False
        self._chips_seen = {}
        me = dict(view.get("player") or {})
        me.setdefault("kind", "ai")
        seats = [_Seat(s) for s in view.get("seats") or []]
        self.me = _Seat(me, you=True)
        at = max(0, min(len(seats), int(view.get("seat_index") or 0)))
        seats.insert(at, self.me)

        dealer_info = view.get("dealer") or {}
        self.dealer = _Seat({"name": "Dealer", "hands": [{"cards": dealer_info.get("cards") or []}]})
        self.dealer.total = dealer_info.get("total")

        phase = PHASES.get(view.get("phase"), "playing")
        if any(s.results for s in seats):
            phase = "results"
        self.game = _Game(phase, self.dealer, seats)

        turn = view.get("turn") or {}
        self.active_player, self.active_hand = None, None
        if turn.get("seat") == "Dealer":
            self.active_player = self.dealer
        elif turn.get("you"):
            self.active_player, self.active_hand = self.me, turn.get("hand")
        elif turn.get("seat"):
            self.active_player = next((s for s in seats if s.name == turn["seat"] and not s.is_you), None)
            self.active_hand = turn.get("hand")
        if self.active_player is self.me and self.active_hand is None:
            self.active_hand = me.get("hand")

    def _dealer_panel(self, width: int, reveal: bool, compact: bool):
        hand = self.dealer.hands[0]
        active = self.active_player is self.dealer
        if not hand.cards:
            body, status = Text("Waiting for bets…", "grey62 italic"), Text("")
        else:
            hide = hand.cards[0].hidden
            body = render_cards(hand.cards, width, hide_first=hide, compact=compact)
            status = Text()
            if hide:
                if len(hand.cards) >= 2:
                    status.append(f"Showing {max(hand.cards[1].values)}", "bold")
            else:
                status.append(hand_label(hand), "bold")
                if hand.is_blackjack():
                    status.append("  ").append_text(badge("blackjack"))
                elif hand.is_busted():
                    status.append("  ").append_text(badge("busted"))
        return Panel(Group(Align.center(body), Align.center(status)), title="[bold]Dealer[/]",
                     subtitle="[grey62]stands on 17[/]", border_style="gold1" if active else "grey50",
                     box=box.ROUNDED, style=f"on {FELT}")

    def status_line(self, width: int) -> Text:
        '''Round, table and shoe, and whose turn it is: one line above the felt.'''
        view = self.view
        table = view.get("table") or {}
        shoe = view.get("shoe") or {}
        left = Text(no_wrap=True, overflow="ellipsis")
        left.append(f"Round {view.get('round', '?')}", "bold")
        if table.get("name"):
            lo, hi = table.get("min_bet"), table.get("max_bet")
            limits = f" {money(lo or 0)}–{money(hi)}" if hi is not None else f" {money(lo or 0)}+"
            left.append("  ·  ").append(str(table["name"]), "gold1").append(limits, "gold1")
        if shoe.get("size"):
            left.append("  ·  ").append(f"Shoe {shoe.get('cards_left', '?')}/{shoe['size']}", "grey70")
        right = self.turn_text()
        grid = Table.grid(expand=True)
        grid.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
        grid.add_column(no_wrap=True, justify="right")
        grid.add_row(left, right)
        return grid

    def turn_text(self) -> Text:
        phase = self.game.phase
        active = self.active_player
        if phase == "results":
            net = self.view.get("player", {}).get("net")
            if net is None:
                return Text("Round over", "grey70")
            return Text("You " + ("break even" if not net else f"{'win' if net > 0 else 'lose'} {money(abs(net))}"),
                        "bold green" if net > 0 else "bold red" if net < 0 else "grey70")
        if active is self.dealer:
            return Text("Dealer's turn", "bold gold1")
        if active is self.me:
            return Text("Your turn", "bold gold1")
        if active is not None:
            return Text(f"{active.name}'s turn", "magenta" if hasattr(active, "remote_id") else "green3")
        return Text("Place your bets" if phase == "betting" else "", "grey70")


class _Game:
    def __init__(self, phase: str, dealer, seats: List[_Seat]):
        self.phase, self.dealer, self.seats = phase, dealer, seats


def _height(renderable, width: int) -> int:
    console = Console(width=width, file=_Null(), color_system=None, legacy_windows=False, force_terminal=False)
    return len(console.render_lines(renderable, console.options.update(width=width), pad=False))


class _Null:
    def write(self, _):
        return 0

    def flush(self):
        pass


TIGHT_COL_W = 30    # narrowest seat column in the tight layout


def _tight(table: _GuestTable, width: int):
    '''The small-screen layout: the dealer on one line, then each seat as a few lines (one per hand),
    laid out in as many columns as fit.'''
    phase = table.game.phase
    dealer = table.dealer.hands[0]
    hidden = bool(dealer.cards and dealer.cards[0].hidden)
    line = Text("Dealer  ", "bold gold1" if table.active_player is table.dealer else "bold")
    if dealer.cards:
        line.append_text(render_cards(dealer.cards, width, hide_first=hidden, compact=True))
        if not hidden:
            line.append(f"  {hand_label(dealer)}", "bold")
            if dealer.is_busted():
                line.append("  ").append_text(badge("busted"))
            elif dealer.is_blackjack():
                line.append("  ").append_text(badge("blackjack"))
        elif len(dealer.cards) >= 2:
            line.append(f"  showing {max(dealer.cards[1].values)}", "grey70")
    else:
        line.append("waiting for bets…", "grey62 italic")
    parts = [Align.center(line)]

    seats = table.game.seats
    inner = width - 4
    cols = max(1, min(len(seats), inner // TIGHT_COL_W))
    col_w = inner // cols - 1
    blocks = [_tight_seat(table, seat, col_w, phase) for seat in seats]
    grid = Table.grid(padding=(0, 1, 0, 0))
    for _ in range(cols):
        grid.add_column(width=col_w)
    for r in range(0, len(blocks), cols):
        row = blocks[r:r + cols]
        grid.add_row(*(row + [""] * (cols - len(row))))
    parts.append(grid)
    return Panel(Group(*parts), box=box.ROUNDED, border_style="green4", style=f"on {FELT}", padding=(0, 1))


def _tight_seat(table: _GuestTable, seat: _Seat, width: int, phase: str):
    active = table.active_player is seat
    remote = hasattr(seat, "remote_id")
    style = "bold gold1" if active else "bold white" if seat.is_you else "magenta" if remote else "green3"
    head = Text(no_wrap=True, overflow="ellipsis")
    head.append("▸ " if seat.is_you else "▶ " if active else "  ", style)
    head.append(seat.name, style + (" underline" if seat.is_you else ""))
    head.append(f" {money(seat.balance)}", "green")
    if phase == "results" and seat.current_bet:
        delta = seat.balance - seat.round_start_balance
        head.append(" even" if not delta else f" {'+' if delta > 0 else '-'}{money(abs(delta))}",
                    "grey70" if not delta else "bold green" if delta > 0 else "bold red")
    lines = [head]
    if not seat.current_bet and phase != "betting":
        lines.append(Text("    sitting out", "grey50 italic"))
    elif not seat.hands[0].cards:
        bets = " + ".join(money(b) for b in seat.hand_bets) if seat.hand_bets else ""
        lines.append(Text(f"    bet {bets}" if bets else "    placing bet…" if active else "",
                          "bold" if bets else "grey62 italic"))
        for hand in seat.hands:
            side = side_bet_line(hand, width=width - 4)
            if side is not None:
                lines.append(Text("    ") + side)
    else:
        for i, hand in enumerate(seat.hands):
            on = active and phase == "playing" and table.active_hand in (None, i)
            row = Text(no_wrap=True, overflow="ellipsis")
            row.append("  ▶ " if on else "    ", "bold gold1")
            row.append_text(render_cards(hand.cards, width, compact=True))
            row.append(f" {hand_label(hand)}", "bold")
            bet = seat.hand_bets[i] if i < len(seat.hand_bets) else 0
            row.append(f" {money(bet)}", "gold1" if hand.doubled else "grey70")
            result = hand.result if phase == "results" else ("busted" if hand.is_busted() else
                                                              "blackjack" if hand.is_natural() else None)
            if result:
                row.append(" ").append_text(badge(result))
            lines.append(row)
            side = side_bet_line(hand, width=width - 4)
            if side is not None:
                lines.append(Text("    ") + side)
    for line in lines:
        line.no_wrap, line.overflow = True, "ellipsis"
    return Group(*lines)


def render_view(view: dict, width: int, height: int):
    '''One seat's table from its view: the dealer, every seat, the guest's own seat in heavy white.'''
    table = _GuestTable(view if isinstance(view, dict) else {})
    status = table.status_line(width)
    room = max(1, height - 1)
    felt = table._table(width, room)
    if _height(felt, width) > room:
        felt = table._table(width, 0)          # compact cards
    if _height(felt, width) > room:
        felt = _tight(table, width)
    out = Group(status, felt)
    if _height(out, width) > height:           # still too tall: keep the top, which has the dealer and you
        lines = Console(width=width, file=_Null(), legacy_windows=False).render_lines(out, pad=False)[:height]
        return _Lines(lines)
    return out


class _Lines:
    '''Pre-rendered rows of segments, cut to fit.'''

    def __init__(self, lines):
        self.lines = lines

    def __rich_console__(self, console, options):
        from rich.segment import Segment
        for i, line in enumerate(self.lines):
            yield from line
            if i < len(self.lines) - 1:
                yield Segment.line()
