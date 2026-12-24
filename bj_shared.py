'''
Shared tables for Terminal Casino 2.0 (GAME_SPEC §3.10): one Blackjack table that several people and
Claude players sit at, run by the casino's House in a thread.

The game itself is the usual BlackjackGame; what changes is who it talks to:

- SeatScreen   one per person: the same full-screen RichUI as solo play, drawn on that person's own
               console, from their own seat (their hands highlighted, their prompt, their side panel).
- SharedUI     the game's `ui`. Its blocking calls (pause, a decision, betting) run the table's event
               loop over house.next_event(), so keys, joins, leaves and the close are handled wherever
               the game happens to be waiting. Every screen is drawn from this one thread.
- SharedGame   the table rules for many people: everyone bets at once (any seat can deal, and it deals
               itself AUTO_DEAL_S after the first bet), each person decides on their own clock, every
               round is settled through house.settle, and people come and go between rounds.

Nothing here touches stdin, stdout, termios or signals, and nothing about a table lives at module level:
several tables can run at once in one process.
'''

from __future__ import annotations

import json
import math
import time
from collections import deque
from types import SimpleNamespace
from typing import Dict, List, Optional

from rich.console import Group
from rich.live import Live
from rich.text import Text

import play_blackjack as pb
from bj_tui import BaseUI, RichUI, _key_matches, esc, key_value_table, money

DECISION_S = 60.0       # each person's clock for a move; then the safe one (stand, no insurance)
AUTO_DEAL_S = 10.0      # the table deals itself this long after the first bet
RESULTS_S = 4.0         # how long the results stay up before the next round's betting
FRAME_S = 1 / 30        # most often one person's screen is redrawn
LOG_KEEP = 300

SHARED_KEYS = [
    ("H  S  D  P", "Hit, stand, double, split (on your turn)"),
    ("Digits  ↵", "Type a bet; Enter takes the amount shown"),
    ("D", "Deal now, once someone has bet (betting only)"),
    ("Tab", "Scores / table talk (wide screens)"),
    ("Esc  Q", "Leave the table (after this round if you're in it)"),
    ("?", "This screen; any key closes it"),
]


class TableClosed(Exception):
    '''The casino is closing the table.'''


class NobodySeated(Exception):
    '''Everyone left during betting: start over when someone sits down.'''


class Clock:
    '''A person's decision clock; shown as "thinking… 42s" on the other screens (bj_tui.thinking).'''

    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds

    @property
    def seconds_left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())


class SeatPlayer(pb.Player):
    '''A person at a shared table. Their money is seat.balance; bets come off it on paper until the
    round is settled.'''

    def __init__(self, seat):
        super().__init__(seat.label, float(seat.balance))
        self.seat = seat
        self.leaving = False        # stands up at the end of this round
        self.ticket = None          # their decision clock while it's their move


def _seat_remote(seat):
    player = pb.RemoteBot(seat.remote)
    player.seat = seat
    player.leaving = False
    return player


class SeatScreen(RichUI):
    '''One person's screen: the solo RichUI, drawn on their own console and from their seat.'''

    def __init__(self, seat, game):
        super().__init__(console=seat.console)
        self.seat = seat
        self.game = game
        self.entry: Optional[SimpleNamespace] = None    # the input open on this screen, if any
        self._dirty_flag = True
        self._last_draw = 0.0
        self._live_view: Optional[Live] = None

    @property
    def player(self):
        return self.you

    def header_you(self):
        return self.you if self.you is not None else SimpleNamespace(name=self.seat.label, balance=self.seat.balance)

    def start(self) -> None:
        self._live_view = Live(get_renderable=self._render, console=self.console, screen=True,
                               auto_refresh=False, redirect_stdout=False, redirect_stderr=False)
        self._live_view.start()
        self._live = self._live_view        # RichUI checks _live before animating

    def stop(self) -> None:
        if self._live_view is not None:
            try:
                self._live_view.stop()
            except Exception:
                pass
            self._live_view = None
            self._live = None

    def refresh(self) -> None:
        self._dirty_flag = True

    def draw(self, now: float) -> None:
        if self._live_view is None or now - self._last_draw < FRAME_S:
            return
        animating = now < max(self._anim_until, self._chip_anim_until)
        if not (self._dirty_flag or animating or self._held_log):
            return
        self._dirty_flag = False
        self._last_draw = now
        try:
            self._live_view.refresh()
        except Exception:            # a screen must never stop the table; try again next frame
            self._dirty_flag = True

    def _header(self):
        you, self.you = self.you, self.header_you()
        try:
            return super()._header()
        finally:
            self.you = you

    # the input line in the footer
    def open_entry(self, kind: str, prompt: str, options=(), default: Optional[str] = None,
                   hotkeys: Optional[dict] = None) -> SimpleNamespace:
        self.entry = SimpleNamespace(kind=kind, prompt=prompt, options=list(options), default=default,
                                     hotkeys=hotkeys or {}, answer=None)
        self._prompt, self._options, self._default = prompt, list(options) if kind == "choose" else (), default
        self._buffer = "" if kind == "ask" else None
        self._placeholder = default or "" if kind == "ask" else ""
        self.refresh()
        return self.entry

    def close_entry(self) -> None:
        self.entry = None
        self._prompt, self._options, self._default, self._buffer, self._placeholder = None, (), None, None, ""
        self.refresh()

    def show_note(self, text: Optional[str], options=()) -> None:
        '''A line in the footer with nothing to answer (waiting for others, watching this round).'''
        if self.entry is not None:
            return
        if (self._prompt, list(self._options)) != (text, list(options)):
            self._prompt, self._options, self._buffer = text, list(options), None
            self.refresh()

    def set_prompt_text(self, text: str) -> None:
        if self._prompt != text:
            self._prompt = text
            self.refresh()


class SharedUI(BaseUI):
    '''The game's ui at a shared table: broadcasts the table log, and runs the event loop while the game
    waits.'''

    interactive = True

    def __init__(self, house):
        super().__init__()
        self.house = house
        self.screens: Dict[str, SeatScreen] = {}
        self.history: deque = deque(maxlen=LOG_KEEP)
        self.animate = True
        self._second = 0
        self._chat_at = 0.0

    def attach(self, game) -> None:
        self.game = game

    # output
    def add_screen(self, screen: SeatScreen) -> None:
        screen.animate = self.animate
        for line in self.history:
            screen._log.append(line)
        screen.active_player, screen.active_hand = self.active_player, self.active_hand
        self.screens[screen.seat.id] = screen
        screen.start()

    def drop_screen(self, seat) -> None:
        screen = self.screens.pop(seat.id, None)
        if screen is not None:
            screen.stop()

    def log(self, message: str) -> None:
        self.history.append(message)
        for screen in self.screens.values():
            screen.log(message)

    def error(self, message: str) -> None:
        seat = getattr(self.active_player, "seat", None)
        screen = self.screens.get(seat.id) if seat is not None else None
        if screen is not None:
            screen.error(message)

    def set_active(self, player=None, hand_index: Optional[int] = None) -> None:
        self.active_player, self.active_hand = player, hand_index
        for screen in self.screens.values():
            screen.active_player, screen.active_hand = player, hand_index
            screen.refresh()

    def refresh(self) -> None:
        for screen in self.screens.values():
            screen.refresh()

    def pause(self, seconds: float, skippable: bool = False) -> bool:
        for screen in self.screens.values():
            screen._register_new_cards()
            screen.refresh()
        end = time.monotonic() + (seconds or 0)
        end = max([end] + [s._anim_until for s in self.screens.values()])   # let a hit animation finish
        while time.monotonic() < end:
            self.pump(min(0.05, max(0.0, end - time.monotonic())))
        return False

    def poll_key(self, seconds: float) -> Optional[str]:
        self.pump(seconds)
        return None

    # never asked for at a shared table (each seat's input goes through SharedGame), but safe if called
    def choose(self, prompt, options, default=None):
        return default if default is not None else options[0][1]

    def ask(self, prompt, default="", hotkeys=None):
        return default

    def wait_key(self, prompt=""):
        pass

    def show_info(self, title, renderable):
        pass

    def stop(self) -> None:
        for seat_id in list(self.screens):
            self.screens.pop(seat_id).stop()

    # the event loop
    def pump(self, timeout: float = 0.05) -> None:
        '''Handle what's happened at the table (for up to `timeout` s), then run clocks and draw.'''
        ev = self.house.next_event(timeout)
        handled = 0
        while ev is not None:
            self.game.on_event(ev)
            handled += 1
            if handled >= 50:
                break
            ev = self.house.next_event(0)
        self.tick()

    def tick(self) -> None:
        now = time.monotonic()
        if int(now) != self._second:            # countdowns move once a second
            self._second = int(now)
            self.game.on_second()
        if now - self._chat_at > 0.5:
            self._chat_at = now
            self.game._pump_chat()
        for screen in list(self.screens.values()):
            screen.draw(now)


class SharedGame(pb.BlackjackGame):
    '''Blackjack for everyone at a shared table. See the module docstring.'''

    def __init__(self, table: dict, house, settings: dict):
        self.house = house
        self.order: List[pb.Player] = []        # seats in the order they sat down: the play order
        self.by_seat: Dict[str, pb.Player] = {}
        self.pending: list = []                 # sat down mid-round: dealt in next round
        self.betting_open = False
        self.deal_now = False
        self.waiting_text: Optional[str] = None
        ui = SharedUI(house)
        ui.animate = bool(settings.get("animate_cards", True))
        super().__init__(
            num_decks=settings['num_decks'], player_names=[], bot_info=[], starting_balance=0,
            log_file=None, deal_delay=settings['deal_delay'],
            allow_double_after_split=settings.get('allow_double_after_split', True),
            split_limit=settings.get('split_limit', 1), allow_insurance=settings.get('allow_insurance', True),
            ui=ui, remote=house.remote, **pb.table_options(settings))
        ui.attach(self)
        self.plugin_mode = True
        self.log_enabled = False
        self.default_bet = settings.get("default_bet", 10)
        self.table_name = table.get("name") or "Blackjack"
        self.min_bet = float(table["min_bet"]) if table.get("min_bet") is not None else None
        self.max_bet = float(table["max_bet"]) if table.get("max_bet") is not None else None

    @property
    def seats(self) -> List[pb.Player]:
        return list(self.order)

    @property
    def screens(self) -> Dict[str, SeatScreen]:
        return self.raw_ui.screens

    def screen_of(self, player) -> Optional[SeatScreen]:
        seat = getattr(player, "seat", None)
        return self.screens.get(seat.id) if seat is not None else None

    def push_views(self) -> None:
        pass            # §3.9 live views are retired: people have their own screens now

    # ---- seats ----

    def on_join(self, seat) -> None:
        if seat.is_person and seat.console is not None:
            self.raw_ui.add_screen(SeatScreen(seat, self))
        if self.betting_open:
            self._seat(seat)
        else:
            self.pending.append(seat)
            self.raw_ui.log(f"[{'green3' if seat.is_person else 'magenta'}]{esc(seat.label)}[/] "
                            f"[grey62]joins the table — dealt in next round[/]")
            screen = self.screens.get(seat.id)
            if screen is not None:
                screen.show_note("[grey70]You're watching this round — you'll be dealt in at the next one.[/]")

    def _seat(self, seat) -> pb.Player:
        player = SeatPlayer(seat) if seat.is_person else _seat_remote(seat)
        player.balance = float(seat.balance)
        player.reset_for_new_round()
        self.order.append(player)
        (self.players if seat.is_person else self.remotes).append(player)
        self.by_seat[seat.id] = player
        self.balance_history.setdefault(player.name, [player.balance])
        screen = self.screens.get(seat.id)
        if screen is not None:
            screen.you = player
            screen.show_note(None)
        self.raw_ui.log(f"[{'green3' if seat.is_person else 'magenta'}]{esc(player.name)}[/] sits down "
                        f"with {money(player.balance)}")
        return player

    def _release(self, seat, reason: str) -> None:
        self.raw_ui.drop_screen(seat)
        if seat in self.pending:
            self.pending.remove(seat)
        try:
            self.house.release(seat, reason)
        except Exception:
            pass

    def _unseat(self, player, reason: str = "left the table") -> None:
        '''Take a player off the table. Anything still on paper (bets for a round not dealt) is simply
        never settled, so it comes back to them.'''
        player.leaving = True
        for group in (self.order, self.players, self.remotes):
            if player in group:
                group.remove(player)
        self.by_seat.pop(player.seat.id, None)
        if self.raw_ui.active_player is player:
            self.raw_ui.set_active(None)
        self.raw_ui.log(f"{self._styled(player)} stands up with {money(player.seat.balance)}"
                        + (f" [grey62]({esc(reason)})[/]" if reason not in ("left the table", "") else ""))
        if not player.seat.released:
            self._release(player.seat, reason)

    def _live(self, player) -> bool:
        '''Has money riding on a hand that isn't decided yet.'''
        return self.phase in ("playing", "dealer") and player.current_bet > 0

    def request_leave(self, player, by_key: bool = False) -> None:
        if player is None:
            return
        if not self._live(player):
            self._unseat(player)
            return
        if by_key and player.leaving and not player.seat.leaving:
            player.leaving = False                       # Esc again: changed their mind
            if hasattr(self.house, "hold"):
                try:
                    self.house.hold(player.seat, False)
                except Exception:
                    pass
            screen = self.screen_of(player)
            if screen is not None:
                screen.show_note(None)
            self.raw_ui.log(f"{self._styled(player)} [grey62]is staying[/]")
            return
        player.leaving = True
        if hasattr(self.house, "hold"):                  # casino 2.0: wait for the hand to be settled
            try:
                self.house.hold(player.seat)
            except Exception:
                pass
        self.raw_ui.log(f"{self._styled(player)} [grey62]stands their hand and leaves after this round[/]")
        screen = self.screen_of(player)
        if screen is not None:
            screen.close_entry()
            screen.show_note("[grey70]Leaving after this round[/] — your hand stands.", [(("esc",), "stay", "Stay")])

    def on_leave(self, seat) -> None:
        player = self.by_seat.get(seat.id)
        if player is None:                               # watching, or never got a seat
            self._release(seat, "left the table")
            return
        if seat.gone and self._live(player):
            # their session is gone: let it go now; the hand stands and is still settled (house.settle)
            player.leaving = True
            self.raw_ui.log(f"{self._styled(player)} [grey62]has gone — their hand stands[/]")
            self._release(seat, "left the table")
            return
        self.request_leave(player)

    # ---- events ----

    def on_event(self, ev) -> None:
        if ev.kind == "close":
            raise TableClosed()
        seat = ev.seat
        if seat is None:
            return
        if ev.kind == "join":
            self.on_join(seat)
        elif ev.kind == "leave":
            self.on_leave(seat)
        elif ev.kind == "resize":
            screen = self.screens.get(seat.id)
            if screen is not None:
                screen.refresh()
        elif ev.kind == "key":
            self.on_key(seat, ev.key)

    def on_key(self, seat, key: str) -> None:
        screen = self.screens.get(seat.id)
        if screen is None or key is None:
            return
        player = self.by_seat.get(seat.id)
        screen._flash = None
        screen.refresh()
        if screen._overlay is not None:                  # any key closes the rules
            screen.clear_overlay()
            return
        if key == "tab":
            screen._cycle_side()
            return
        if key == "?":
            screen.set_overlay("Rules & Keys", Group(
                Text("Table rules", "bold gold1"), key_value_table(self.rules()),
                Text(""), Text("Keys", "bold gold1"), key_value_table(SHARED_KEYS)))
            return
        entry = screen.entry
        if entry is not None and entry.kind == "choose":
            low = key.lower() if len(key) == 1 else key
            if key == "enter" and entry.default is not None:
                entry.answer = entry.default
                return
            for keys, value, _ in entry.options:
                if _key_matches(low, keys):
                    entry.answer = value
                    return
            if low in ("esc", "q"):
                self.request_leave(player, by_key=True)
            return
        if entry is not None and entry.kind == "ask":
            if key in entry.hotkeys and not (key == "esc" and screen._buffer):
                entry.answer = entry.hotkeys[key]       # Esc only once the typed text is cleared
            elif key.lower() == "d" and "d" in entry.hotkeys:
                entry.answer = entry.hotkeys["d"]
            elif key.lower() == "q" and not screen._buffer:
                entry.answer = "/leave"
            elif key == "enter":
                entry.answer = screen._buffer.strip() or (entry.default or "")
            elif key == "backspace":
                screen._buffer = screen._buffer[:-1]
            elif key == "esc":
                screen._buffer = ""
            elif len(key) == 1 and (key.isdigit() or key == "."):
                screen._buffer += key               # amounts only: there are no /commands here
            return
        low = key.lower() if len(key) == 1 else key
        if low == "d" and self.betting_open:
            self.ask_deal(player)
        elif low in ("esc", "q") and player is not None:
            self.request_leave(player, by_key=True)
        elif low in ("esc", "q") and player is None:
            self._release(seat, "left the table")

    def ask_deal(self, player) -> None:
        if any(p.current_bet for p in self.order):
            self.deal_now = True
        elif player is not None:
            screen = self.screen_of(player)
            if screen is not None:
                screen.error("Nobody has bet yet.")

    def on_second(self) -> None:
        for player in self.order:
            if getattr(player, "ticket", None) is not None:
                self.raw_ui.refresh()                     # countdowns on everyone's screen
                return

    # ---- a round ----

    def remote_round_boundary(self) -> None:
        '''Between rounds: stand up whoever is leaving or out of chips, seat whoever joined, sync wallets.'''
        floor = self.min_bet if self.min_bet is not None else 0.01
        for player in list(self.order):
            if player.leaving or player.seat.leaving or player.seat.released:
                self._unseat(player)
            elif player.seat.balance < floor:
                self.raw_ui.log(f"{self._styled(player)} [yellow]is out of chips[/]")
                self._unseat(player, "out of chips")
        while True:
            for seat in list(self.pending):
                self.pending.remove(seat)
                if not seat.released and not seat.leaving:
                    if seat.balance < floor:
                        self._release(seat, "out of chips")
                    else:
                        self._seat(seat)
            if self.order:
                break
            self.waiting_text = "Waiting for players…"
            self.raw_ui.pump(0.1)                        # nobody here: the House closes an empty table
        for player in self.order:
            player.balance = float(player.seat.balance)
            player.leaving = False
        self._pump_chat()

    def collect_bets(self) -> None:
        '''Everyone bets at once. Any seated person can deal (D) once someone has bet; the table deals
        itself AUTO_DEAL_S after the first bet, or as soon as everyone is done.'''
        self.betting_open, self.deal_now = True, False
        forms: Dict[str, _BetForm] = {}
        first_bet = None
        try:
            while True:
                for player in self.order:
                    if player.seat.id not in forms:
                        forms[player.seat.id] = _BetForm(self, player)
                for seat_id in list(forms):
                    if seat_id not in self.by_seat:
                        forms.pop(seat_id).close()
                for form in forms.values():
                    form.advance()
                if not self.order:
                    raise NobodySeated()
                anyone = any(p.current_bet for p in self.order)
                if anyone and first_bet is None:
                    first_bet = time.monotonic()
                done = all(f.done for f in forms.values())
                if anyone and (done or self.deal_now or time.monotonic() - first_bet >= AUTO_DEAL_S):
                    break
                if done and not anyone:
                    self.raw_ui.log("[grey62]Nobody bet — bets are open again[/]")
                    for form in forms.values():
                        form.close()
                    forms.clear()
                    self.raw_ui.pause(1.0)
                    continue
                left = AUTO_DEAL_S - (time.monotonic() - first_bet) if first_bet is not None else None
                self.waiting_text = ("Place your bets" if left is None
                                     else f"Place your bets · dealing in {max(0, math.ceil(left))}s · D deals now")
                for form in forms.values():
                    form.show_status()
                self.raw_ui.pump(0.05)
        finally:
            self.betting_open = False
            self.waiting_text = None
            for form in forms.values():
                form.close()
            for screen in self.screens.values():
                screen.show_note(None)

    def human_choose(self, player, prompt: str, options: list) -> str:
        return self._decide(player, "choose", prompt, options, None, "stand", "stands")

    def human_ask(self, player, prompt: str, default: str) -> str:
        answer = self._decide(player, "ask", prompt, (), default, "0", "skips insurance",
                              hotkeys={"esc": "/leave", "q": "/leave"})
        if answer.startswith("/"):
            self.request_leave(player, by_key=True)
            return "0"
        return answer

    def _decide(self, player, kind, prompt, options, default, safe, safe_text, hotkeys=None) -> str:
        '''One person's move, on their own screen and their own clock; the safe move when it runs out,
        when they leave, or when their session is gone.'''
        screen = self.screen_of(player)
        if player.leaving or screen is None or player.seat.released:
            return safe
        clock = player.ticket = Clock(DECISION_S)
        entry = screen.open_entry(kind, prompt, options, default, hotkeys)
        self.raw_ui.set_active(player, self.raw_ui.active_hand)
        try:
            while entry.answer is None:
                if player.leaving or player.seat.released or screen.entry is not entry:
                    return safe
                left = clock.seconds_left
                if left <= 0:
                    self.ui.log(f"{self._styled(player)} ran out of time — {safe_text}")
                    return safe
                screen.set_prompt_text(f"{prompt}  [bold magenta]{math.ceil(left)}s[/]")
                self.raw_ui.pump(0.05)
            return entry.answer
        finally:
            player.ticket = None
            if screen.entry is entry:
                screen.close_entry()

    def _remote_decide(self, seat, view: dict, options: list, default: dict) -> dict:
        '''A Claude player's move (§3.6), keeping the table running while they think.'''
        if seat.leaving or seat.seat.released:
            return default
        try:
            ticket = self.remote.ask(seat.remote_id, view, options, default)
        except Exception as e:
            self.raw_ui.log(f"[magenta]{esc(seat.name)}[/] [grey62]can't be asked ({esc(e)}) — "
                            f"{self._label(options, default)}[/]")
            return default
        seat.ticket = ticket
        self.ui.set_active(seat)
        try:
            while not ticket.done():
                if seat.leaving or seat.seat.released:
                    _cancel(ticket)
                    return default
                self.raw_ui.pump(0.05)
        finally:
            seat.ticket = None
        return self._ticket_answer(seat, ticket, options, default)

    def _ticket_answer(self, seat, ticket, options, default) -> dict:
        answer = ticket.answer if isinstance(getattr(ticket, "answer", None), dict) else default
        if getattr(ticket, "timed_out", False):
            self.ui.log(f"{self._styled(seat)} ran out of time — {self._label(options, default)}")
        return answer if self._legal(answer, options) else default

    def settle_remotes(self) -> None:
        '''Every seat with money in this round, people and Claude players alike: one house.settle each,
        main bets, doubles, splits, insurance and side bets together.'''
        for player in list(self.order):
            if not player.current_bet:
                continue
            net = pb.cents(player.balance - player.round_start_balance)
            try:
                self.house.settle(player.seat, net, self.round_note(player))
            except ValueError as e:
                self.raw_ui.log(f"[red]Couldn't settle {esc(player.name)}: {esc(e)}[/]")

    def award(self, player, trophies: List[str]) -> None:
        try:
            self.house.award(player.seat, trophies)
        except Exception:
            pass

    def _round_loop(self) -> None:
        while True:
            try:
                self.play_round()
            except NobodySeated:
                self.game_num -= 1
                continue
            end = time.monotonic() + RESULTS_S
            while time.monotonic() < end:
                self.raw_ui.pump(0.05)

    def play(self) -> None:
        try:
            self._round_loop()
        except TableClosed:
            pass

    def close_table(self) -> None:
        '''The casino is closing (or the game stopped): settle what's decided and release everyone.
        Mid-round, the hands can't be finished, so only the side bets (settled on the deal) count;
        the main bets come back.'''
        mid_round = self.phase in ("playing", "dealer")
        for player in list(self.order):
            if mid_round and player.current_bet:
                net = 0.0
                for hand in player.hands:
                    for key, stake in hand.side_bets.items():
                        if key in hand.side_results:
                            result = hand.side_results[key]
                            net += result[2] if result else -stake
                net = pb.cents(net)
                if net:
                    try:
                        self.house.settle(player.seat, net, "side bets; the table closed mid-round")
                    except ValueError:
                        pass
            self._release(player.seat, "the table closed")
        self.order.clear()
        self.by_seat.clear()
        for seat in list(self.pending):
            self._release(seat, "the table closed")
        for seat in list(self.house.seats):
            self._release(seat, "the table closed")
        self.raw_ui.stop()


def _cancel(ticket) -> None:
    cancel = getattr(ticket, "cancel", None)
    if cancel is not None:
        try:
            cancel()
        except Exception:
            pass


class _BetForm:
    '''One seat's betting dialog (BlackjackGame._human_bet_steps / _remote_bet_steps), run a step at a
    time so every seat can bet at once.'''

    def __init__(self, game: SharedGame, player):
        self.game, self.player = game, player
        self.remote = isinstance(player, pb.RemoteBot)
        self.steps = game._remote_bet_steps(player) if self.remote else game._human_bet_steps(player)
        self.started = False
        self.done = False
        self.waiting = None          # ("ask", entry) or ("remote", ticket, options, default)

    @property
    def screen(self) -> Optional[SeatScreen]:
        return self.game.screen_of(self.player)

    def advance(self) -> None:
        game = self.game
        while not self.done:
            reply = None
            if self.waiting is not None:
                reply = self._poll()
                if reply is None:
                    return
                self.waiting = None
            elif self.started and not self.remote and self.screen is None:
                self.close()             # a person without a screen can't bet
                return
            try:
                step = self.steps.send(reply) if self.started else next(self.steps)
                self.started = True
            except StopIteration:
                self.started = True
                self._finish()
                return
            kind = step[0]
            if kind == "ask":
                _, prompt, suggested = step
                screen = self.screen
                if screen is None:
                    self.close()
                    return
                entry = screen.open_entry("ask", f"{prompt}  [grey62]D deal · Esc leave · ? rules[/]",
                                          default=pb.amount_text(suggested),
                                          hotkeys={"esc": "/leave", "d": "/deal"})
                self.waiting = ("ask", entry)
            elif kind == "command":
                name = step[1].split()[0].lower() if step[1].split() else ""
                if name in ("leave", "exit", "quit"):
                    game.request_leave(self.player, by_key=True)
                    return
                if name == "deal":
                    game.ask_deal(self.player)
                elif self.screen is not None:
                    self.screen.error(f"/{name} isn't available at a shared table." if name else "Type an amount.")
            elif kind == "error":
                if self.screen is not None:
                    self.screen.error(step[1])
            elif kind == "remote":
                _, seat, view, options, default = step
                try:
                    ticket = game.remote.ask(seat.remote_id, view, options, default)
                except Exception:
                    ticket = None
                if ticket is None:
                    self.waiting = ("given", default)
                else:
                    seat.ticket = ticket
                    self.waiting = ("remote", ticket, options, default)

    def _poll(self):
        kind = self.waiting[0]
        if kind == "given":
            return self.waiting[1]
        if kind == "ask":
            entry = self.waiting[1]
            if entry.answer is None:
                return None
            if self.screen is not None and self.screen.entry is entry:
                self.screen.close_entry()
            return entry.answer
        _, ticket, options, default = self.waiting
        if self.player.leaving or self.player.seat.released:
            _cancel(ticket)
            self.player.ticket = None
            return default
        if not ticket.done():
            return None
        self.player.ticket = None
        return self.game._ticket_answer(self.player, ticket, options, default)

    def _finish(self) -> None:
        self.done = True
        self.waiting = None
        if self.screen is not None:
            self.screen.close_entry()

    def show_status(self) -> None:
        screen = self.screen
        if screen is None or not self.done:
            return
        if self.player.current_bet:
            screen.show_note("[grey70]You're in — waiting for the others…[/]", [("d", "deal", "Deal now")])
        else:
            screen.show_note("[grey62]Sitting out this round[/]", [("d", "deal", "Deal now")])

    def close(self) -> None:
        '''Betting is over (the deal), or this seat left: stop where the dialog is.'''
        if self.waiting is not None and self.waiting[0] == "remote":
            _cancel(self.waiting[1])
        self.player.ticket = None
        self.waiting = None
        try:
            self.steps.close()           # hands already bet on still play (see _human_bet_steps)
        except Exception:
            pass
        self.done = True
        screen = self.screen
        if screen is not None and screen.entry is not None:
            screen.close_entry()


def load_settings(table: Optional[dict]) -> dict:
    '''This folder's game_settings.json with the table's rules on top. Read only; nothing is changed.'''
    with open(pb.SETTINGS_FILE, "r") as file:
        settings = json.load(file)
    return pb.apply_table_rules(settings, (table or {}).get("rules") or {})


def run_shared(table: dict, house) -> None:
    '''One shared table (GAME_SPEC §3.10), until the House closes it.'''
    game = SharedGame(table or {}, house, load_settings(table))
    try:
        game.play()
    finally:
        game.close_table()
