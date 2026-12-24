#!myenv/bin/python3.12
'''
Play blackjack in terminal

Author: Ian Jackson
Version v5.6.0
'''

import math
import random
import os
import sys
import json
import argparse
import torch

import numpy as np
import torch.nn as nn
import torch.optim as optim

from collections import deque
from itertools import count as _counter
from typing import List, Optional, Union
from datetime import datetime
from pathlib import Path

from bj_sidebets import SIDE_BETS, paytable, side_bet_limits
from bj_counter import BASE_EDGE, bet_units, load_counter, make_tracker, save_counter, train_counter, evaluate_counter
from bj_strategy import basic_strategy
from bj_trophies import TROPHY_NAMES, new_state as new_trophy_state, round_trophies
from bj_tui import (HeadlessUI, RichUI, card_markup, card_text, edit_settings, esc, hand_label, hand_total,
                    key_value_table, money, signed_money, stats_table)

#== Global Variables ==#
SHOW_OUTPUT = True
LOG_GAME = True
SHOW_GRAPH = True
DEFAULT_BET = 10
TRAIN_MODE = False
GOD_MODE = False
# Set while running inside Terminal Casino (see play_as_plugin / plugin.py). The casino owns the
# player's money, so commands that create or persist it are off, and leaving returns to the lobby.
PLUGIN_MODE = False

NULL_UI = HeadlessUI(verbose=False)

# Every file the game reads or writes lives next to this file, wherever it's launched from
# (Terminal Casino runs games from its own directory).
HERE = Path(__file__).resolve().parent
SETTINGS_FILE = str(HERE / 'game_settings.json')
MODELS_DIR = HERE / "models"
SAVES_DIR = HERE / "saves"
LOGS_DIR = HERE / "logs"
DEAL_BUDGET_S = 1.2    # longest the initial deal takes, however many hands are out
SIDE_BET_BEAT_S = 0.3  # then a beat to see the side bets settle (deal + beat stays under ~1.5 s)
MAX_HANDS = 3          # most hands (spots) one player can play at once
BOT_STRATEGIES = ["by the books", "default", "ai-nn", "counter", "counter-hilo"]

# Fields shown in the in-game settings editor (bots are edited separately)
SETTINGS_FIELDS = [
    {"key": "num_decks", "label": "Decks in shoe", "kind": "int", "min": 1, "desc": "Number of 52-card decks"},
    {"key": "init_balance", "label": "Starting balance", "kind": "money", "min": 1, "desc": "New players and bots start with this"},
    {"key": "default_bet", "label": "Default bet", "kind": "money", "min": 1, "desc": "Bots always bet this; your first suggested bet"},
    {"key": "deal_delay", "label": "Deal delay", "kind": "seconds", "min": 0, "desc": "Pause between cards (0 = instant)"},
    {"key": "animate_cards", "label": "Hit animation", "kind": "bool", "desc": "Hit cards slide in face down, then flip"},
    {"key": "allow_insurance", "label": "Insurance", "kind": "bool", "desc": "Offer insurance when the dealer shows an Ace"},
    {"key": "allow_double_after_split", "label": "Double after split", "kind": "bool", "desc": "Allow doubling down on split hands"},
    {"key": "split_limit", "label": "Split limit", "kind": "split_limit", "min": -1, "desc": "Max splits per hand (-1 = unlimited)"},
    {"key": "max_hands", "label": "Hands per player", "kind": "int", "min": 1, "max": MAX_HANDS, "default": 1,
     "desc": f"Play up to this many hands at once (1-{MAX_HANDS})"},
    {"key": "perfect_pairs", "label": "Perfect Pairs", "kind": "bool", "default": False,
     "desc": "Side bet: first two cards a pair, pays 6:1 to 25:1"},
    {"key": "perfect_pairs_min", "label": "Perfect Pairs min", "kind": "money", "min": 1, "default": 1,
     "desc": "Smallest Perfect Pairs bet per hand"},
    {"key": "perfect_pairs_max", "label": "Perfect Pairs max", "kind": "money", "min": 1, "default": 100,
     "desc": "Largest Perfect Pairs bet per hand"},
    {"key": "twenty_one_plus_three", "label": "21+3", "kind": "bool", "default": False,
     "desc": "Side bet: your two cards + dealer up card as a poker hand, 5:1 to 100:1"},
    {"key": "twenty_one_plus_three_min", "label": "21+3 min", "kind": "money", "min": 1, "default": 1,
     "desc": "Smallest 21+3 bet per hand"},
    {"key": "twenty_one_plus_three_max", "label": "21+3 max", "kind": "money", "min": 1, "default": 100,
     "desc": "Largest 21+3 bet per hand"},
    {"key": "log_game", "label": "Log games", "kind": "bool", "desc": "Write every hand to logs/"},
    {"key": "show_graph", "label": "Balance graph", "kind": "bool", "desc": "Plot balances on exit (needs Log games)"},
    {"key": "show_output", "label": "Show table in --train", "kind": "bool", "desc": "Off = fast one-line progress"},
    {"key": "counter.max_spread", "label": "Counter bet spread", "kind": "int", "min": 1, "default": 8,
     "desc": "Most a counter bot bets, in units of default bet"},
    {"key": "train_param.rounds", "label": "Training rounds", "kind": "int", "min": 1, "default": 60000,
     "desc": "How many rounds --train plays"},
]

COMMANDS = [
    ("/help", "Show this message"),
    ("/exit", "Quit the game"),
    ("/stats", "Show win/loss statistics"),
    ("/graph", "Show balance graph"),
    ("/editbalance [player] [balance]", "Edit a player's balance"),
    ("/showbalance", "Show all balances"),
    ("/shuffle", "Reshuffle the deck"),
    ("/save [name]", "Save the game"),
    ("/load [name]", "Info on loading a save"),
]
PLUGIN_COMMANDS = [
    ("/help  or  ?", "Show this message"),
    ("/leave  or  Esc", "Leave the table and return to the casino"),
    ("/stats", "Show win/loss statistics"),
    ("/showbalance", "Show all balances"),
    ("/shuffle", "Reshuffle the deck"),
]
CASINO_DISABLED = {"editbalance", "godmode", "save", "load", "graph"}


class LeaveTable(Exception):
    '''Raised from deep inside a round (plugin mode) to leave the table.'''


class QuitGame(Exception):
    '''Standalone /exit: the game has been wrapped up; main() ends the program.'''

#== Classes ==#

class Card:
    def __init__(self, rank: str, suit: str):
        self.rank = rank
        self.suit = suit
        self.values = self._assign_value(rank)

    def _assign_value(self, rank: str) -> tuple:
        if rank in ["Jack", "King", "Queen"]:
            return (10,)
        elif rank == "Ace":
            return (1, 11)
        else:
            return (int(rank),)

    def __repr__(self) -> str:
        return f"{self.rank} of {self.suit}"


HILO = {"2": 1, "3": 1, "4": 1, "5": 1, "6": 1, "10": -1, "Jack": -1, "Queen": -1, "King": -1, "Ace": -1}


_SHOE_IDS = _counter(1)


class Shoe:
    def __init__(self, num_decks: int = 1):
        self.num_decks = num_decks
        self.shuffle_id = next(_SHOE_IDS)   # changes on every fresh shoe, so counters know to reset
        self.cards = self._generate_shoe()
        self.running_count = 0   # Hi-Lo count of every card drawn since the shuffle
        self.shuffle()

    def _generate_shoe(self) -> List[Card]:
        suits = ['Hearts', 'Diamonds', 'Clubs', 'Spades']
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'Jack', 'Queen', 'King', 'Ace']
        shoe = []
        for _ in range(self.num_decks):
            for suit in suits:
                for rank in ranks:
                    shoe.append(Card(rank, suit))
        return shoe

    def shuffle(self) -> None:
        random.shuffle(self.cards)

    def draw_card(self) -> Card:
        if not self.cards:
            # ran dry mid-round (small shoe, lots of splits/hits): refill rather than crash
            self.cards = self._generate_shoe()
            self.running_count = 0
            self.shuffle_id = next(_SHOE_IDS)
            self.shuffle()
        card = self.cards.pop()
        self.running_count += HILO.get(card.rank, 0)
        return card

    def true_count(self) -> float:
        '''Running count per remaining deck — positive means the shoe is rich in tens and aces.'''
        return self.running_count / max(len(self.cards) / 52, 0.5)

    def penetration(self) -> float:
        '''Fraction of the shoe dealt so far.'''
        return 1 - len(self.cards) / (self.num_decks * 52)

    def __len__(self) -> int:
        return len(self.cards)


class Hand:
    def __init__(self, hand: list[Card] = None, spot: int = 0, split: bool = False):
        self.cards = [] if hand is None else hand
        self.spot = spot            # which betting spot (multi-hand) this hand was dealt to
        self.split = split          # came from a split: 21 isn't a natural, DAS rules apply
        self.doubled = False
        self.soft_double = False    # doubled while soft (for the Soft Touch trophy)
        self.side_bets: dict = {}   # side bet key -> stake (see bj_sidebets.SIDE_BETS)
        self.side_results: dict = {}  # side bet key -> (outcome name, pays N:1, amount won) or None

    def add_card(self, card: Card):
        self.cards.append(card)

    def calculate_value(self) -> int:
        values = [0]
        for card in self.cards:
            new_values = []
            for val in values:
                for card_val in card.values:
                    new_values.append(val + card_val)
            values = list(set(new_values))
        valid_values = [v for v in values if v <= 21]
        return max(valid_values) if valid_values else min(values)

    def is_blackjack(self) -> bool:
        return len(self.cards) == 2 and self.calculate_value() == 21

    def is_natural(self) -> bool:
        '''A blackjack that pays 3:2: two-card 21 on a hand that wasn't split.'''
        return self.is_blackjack() and not self.split

    def is_busted(self) -> bool:
        return self.calculate_value() > 21

    def num_cards(self) -> int:
        return len(self.cards)

    def __repr__(self) -> str:
        cards_str = ", ".join(str(card) for card in self.cards)
        return f"[{cards_str}] | Value: {self.calculate_value()}"


def cents(amount) -> float:
    '''Money rounded to the cent. Float sums drift (96.49 - 80 == 16.489999999999995), so every
    balance and every money comparison goes through this.'''
    value = round(float(amount), 2)
    return int(value) if value.is_integer() else value


def amount_text(amount) -> str:
    '''An amount as the player would type it: 25, 16.49, 12345.5 (never "1.23457e+04").'''
    return f"{cents(amount):.2f}".rstrip("0").rstrip(".")


class Player:
    @property
    def balance(self):
        return self._balance

    @balance.setter
    def balance(self, value) -> None:
        self._balance = cents(value)   # every +=, -= and sync lands on whole cents

    def __init__(self, name: str, balance: int):
        self.name = name
        self.balance = balance
        self.hands = [Hand()]
        self.current_bet = 0
        self.hand_bets = []
        self.actions = []
        self.results = []
        self.insurance_bet = 0
        self.last_bet = 0
        self.last_bets: List[float] = []   # last round's bet on each hand (multi-hand)
        self.last_side: dict = {}          # last side bet amounts, offered again as the default
        self.round_start_balance = balance
        self.stats = {"win": 0, "lose": 0, "push": 0, "bust": 0, "blackjack": 0}
        self.side_stats = {"bets": 0, "wins": 0, "net": 0.0}   # Perfect Pairs / 21+3, all hands
        # what a bot was thinking this round, for the UI's "Bot Brains" panel
        self.brain = {"bet": None, "plays": []}
        # game trophies earned this visit (Terminal Casino, GAME_SPEC §3.8) and the streaks behind them
        self.trophies: List[str] = []
        self.trophy_state = new_trophy_state()

    def log_action(self, action: str, dealer_visible_card: str, hand: Hand = None):
        hand = hand if hand is not None else self.hands[-1]
        self.actions.append({
            "action": action,
            "hand": self.hands.index(hand) if hand in self.hands else len(self.hands) - 1,
            "player_hand": [str(card) for card in hand.cards],
            "hand_value": hand.calculate_value(),
            "dealer_visible_card": dealer_visible_card
        })

    def place_bet(self, amount: int) -> None:
        self.place_bets([amount])

    def place_bets(self, amounts: List[float]) -> None:
        '''One bet per spot (multi-hand plays several); each spot gets its own hand.'''
        if not amounts or any(a <= 0 for a in amounts):
            raise ValueError("Bet amount must be greater than zero.")
        if cents(sum(amounts)) > self.balance:
            raise ValueError("Bet amount exceeds available balance.")
        self.hands = [Hand(spot=i) for i in range(len(amounts))]
        self.hand_bets = list(amounts)
        self.current_bet = sum(amounts)
        self.balance -= sum(amounts)

    def hand_stake(self, hand_index: int):
        '''The bet riding on one hand (doubling included).'''
        return self.hand_bets[hand_index] if hand_index < len(self.hand_bets) else self.current_bet

    def splits_on(self, spot: int) -> int:
        '''How many times the hand on this spot has been split.'''
        return sum(1 for h in self.hands if h.spot == spot) - 1

    def side_bets_staked(self) -> float:
        '''Side bets placed this round that haven't been settled yet.'''
        return sum(amount for h in self.hands for key, amount in h.side_bets.items() if key not in h.side_results)

    def hit(self, card: Card) -> None:
        self.hands[-1].add_card(card)

    def stand(self) -> None:
        pass

    def split(self, hand_index: int = 0) -> None:
        current_hand = self.hands[hand_index]
        if len(current_hand.cards) != 2 or current_hand.cards[0].rank != current_hand.cards[1].rank:
            raise ValueError("Cannot split: hand must have exactly two cards of the same rank.")
        stake = self.hand_stake(hand_index)
        if stake > self.balance:
            raise ValueError(f"Insufficient balance to split (need ${stake} for second hand).")
        self.balance -= stake
        card1, card2 = current_hand.cards
        # the first hand keeps its (already settled) side bets so they stay on show
        current_hand.cards = [card1]
        current_hand.split = True
        new_hand = Hand([card2], spot=current_hand.spot, split=True)
        self.hands.insert(hand_index + 1, new_hand)
        self.hand_bets.insert(hand_index + 1, stake)

    def double_down(self, card: Card, hand: Hand = None, hand_index: int = None):
        if hand is None:
            hand = self.hands[-1]
        if hand.num_cards() != 2:
            raise ValueError("Cannot double down after a hit.")
        if hand_index is None:
            hand_index = len(self.hands) - 1
        bet = self.hand_bets[hand_index] if self.hand_bets else self.current_bet
        if bet > self.balance:
            raise ValueError("Insufficient balance to double down.")
        self.balance -= bet
        self.hand_bets[hand_index] = bet * 2
        hand.doubled = True
        hand.add_card(card)

    def reset_for_new_round(self):
        self.round_start_balance = self.balance
        self.brain = {"bet": None, "plays": []}
        self.hands = [Hand()]
        self.current_bet = 0
        self.hand_bets = []
        self.actions = []
        self.results = []
        self.insurance_bet = 0

    def __repr__(self) -> str:
        # BUG: always shows? set to nothing for now
        return f""


class Bot(Player):
    def __init__(self, name: str, balance: int, strategy: str):
        super().__init__(name, balance)
        self.strategy = strategy

    def play_turn(self, shoe: Shoe, dealer_visible_card: str, deal_delay: int, ui=None):
        ui = ui or NULL_UI
        name = f"[cyan]{esc(self.name)}[/]"
        for i, hand in enumerate(self.hands):
            ui.set_active(self, i)
            ui.pause(deal_delay / 2)
            while not hand.is_blackjack() and not hand.is_busted():
                action = self.make_decision(dealer_visible_card, hand)
                self.brain["plays"].append({
                    "hand": hand_label(hand), "up": dealer_visible_card.split(" ")[0], "action": action,
                    "why": "hits 16 or less" if self.strategy == "default" else "book table"})

                if action == "hit":
                    card = shoe.draw_card()
                    hand.add_card(card)
                    ui.log(f"{name} hits → {card_markup(card)}  ({hand_label(hand)})")
                    ui.pause(deal_delay)
                elif action == "stand":
                    ui.log(f"{name} stands on {hand_label(hand)}")
                    ui.pause(deal_delay / 2)
                    break
                elif action == "double":
                    if (float(self.balance) >= float(self.current_bet)) and (hand.num_cards() == 2):
                        bet = self.hand_bets[0] if self.hand_bets else self.current_bet
                        self.balance -= bet
                        self.hand_bets[0] = bet * 2
                        hand.doubled = True
                        card = shoe.draw_card()
                        hand.add_card(card)
                        ui.log(f"{name} [gold1]doubles[/] → {card_markup(card)}  ({hand_label(hand)})")
                        ui.pause(deal_delay)
                        break
                    else:
                        card = shoe.draw_card()
                        hand.add_card(card)
                        reason = "after hitting" if hand.num_cards() > 3 else "— low balance"
                        ui.log(f"{name} can't double {reason}, hits → {card_markup(card)}  ({hand_label(hand)})")
                        ui.pause(deal_delay)
                else:
                    ui.log(f"[red]{name}: invalid action {esc(action)}[/]")
                    break
            if hand.is_busted():
                ui.log(f"{name} [red]busts[/] with {hand.calculate_value()}")

    def make_decision(self, dealer_visible_card: str, hand: Hand) -> str:
        DECISION_TABLE_BTB = {
            2: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "double", 11: "double", 12: "hit", 13: "stand", 14: "stand",
                15: "stand", 16: "stand", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            3: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "double",
                10: "double", 11: "double", 12: "hit", 13: "stand", 14: "stand",
                15: "stand", 16: "stand", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            4: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "double",
                10: "double", 11: "double", 12: "stand", 13: "stand", 14: "stand",
                15: "stand", 16: "stand", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            5: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "double",
                10: "double", 11: "double", 12: "stand", 13: "stand", 14: "stand",
                15: "stand", 16: "stand", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            6: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "double",
                10: "double", 11: "double", 12: "stand", 13: "stand", 14: "stand",
                15: "stand", 16: "stand", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            7: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "double", 11: "double", 12: "hit", 13: "hit", 14: "hit",
                15: "hit", 16: "hit", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            8: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "double", 11: "double", 12: "hit", 13: "hit", 14: "hit",
                15: "hit", 16: "hit", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            9: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "double", 11: "double", 12: "hit", 13: "hit", 14: "hit",
                15: "hit", 16: "hit", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            10: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "hit", 11: "double", 12: "hit", 13: "hit", 14: "hit",
                15: "hit", 16: "hit", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
            11: {
                4: "hit", 5: "hit", 6: "hit", 7: "hit", 8: "hit", 9: "hit",
                10: "hit", 11: "hit", 12: "hit", 13: "hit", 14: "hit",
                15: "hit", 16: "hit", 17: "stand", 18: "stand", 19: "stand",
                20: "stand", 21: "stand"
            },
        }

        if self.strategy == "default":
            hand_value = hand.calculate_value()
            return "hit" if hand_value <= 16 else "stand"

        elif self.strategy == "by the books":
            dealer_value = get_card_value(dealer_visible_card)
            hand_value = hand.calculate_value()
            if dealer_value not in DECISION_TABLE_BTB or hand_value not in DECISION_TABLE_BTB[dealer_value]:
                return "stand"
            return DECISION_TABLE_BTB[dealer_value][hand_value]

        else:
            raise ValueError(f"Invalid bot strategy: {self.strategy}.")


COUNTER_MODEL_PATH = str(MODELS_DIR / "card_counter_lstm.pth")
# strategy name -> how the bot tracks the shoe ("counter" is the LSTM; the others are for comparison)
COUNTER_TRACKERS = {"counter": "lstm", "counter-hilo": "hi-lo", "counter-perfect": "perfect", "counter-flat": "flat"}


class CounterBot(Bot):
    '''
    Plays perfect basic strategy (including splits) and sizes bets from a card-count tracker.
    With strategy "counter" the tracker is the LSTM in bj_counter.py; it watches every card that
    becomes visible and its predicted shoe composition is turned into an edge estimate.
    '''

    def __init__(self, name: str, balance: int, strategy: str = "counter", num_decks: int = 6,
                 model=None, das: bool = True, split_limit: int = -1, max_spread: int = 8):
        super().__init__(name, balance, strategy)
        kind = COUNTER_TRACKERS.get(strategy, "lstm")
        self.missing_model = kind == "lstm" and model is None
        if self.missing_model:
            kind = "flat"
        self.tracker_kind = kind
        self.tracker = make_tracker(kind, num_decks, model)
        self.das = das
        self.split_limit = split_limit
        self.max_spread = max_spread
        self.last_edge = BASE_EDGE
        self._shoe_id = None

    def _sync(self, shoe: Shoe) -> None:
        if shoe.shuffle_id != self._shoe_id:
            self.tracker.reset(shoe.num_decks)
            self._shoe_id = shoe.shuffle_id

    def choose_bet(self, shoe: Shoe, base_bet) -> float:
        self._sync(shoe)
        self.last_edge = self.tracker.edge()
        units = 1 if self.tracker_kind == "flat" else bet_units(self.last_edge, self.max_spread)
        bet = min(units * base_bet, self.balance)
        share = self.tracker.share if self.tracker_kind == "lstm" else self.tracker._exact_share()
        self.brain["bet"] = {
            "kind": "counter", "tracker": self.tracker_kind, "tc": self.tracker.true_count(),
            "real_tc": self.tracker.exact_true_count() if self.tracker_kind == "lstm" else None,
            "edge": self.last_edge, "units": units, "max": self.max_spread, "bet": bet,
            "high_share": float(share[8:].sum()),     # tens + aces still in the shoe
        }
        return bet

    def observe(self, ranks: List[str], shoe: Shoe) -> None:
        '''Called after each round with every card that was shown.'''
        self._sync(shoe)
        self.tracker.observe(ranks)

    def count_summary(self) -> str:
        '''Short markup line for the seat panel.'''
        if self.tracker_kind == "flat":
            return "[grey50]no model — run --train-counter[/]" if self.missing_model else "[grey50]flat betting[/]"
        return f"TC {self.tracker.true_count():+.1f} · edge {self.tracker.edge() * 100:+.1f}%"

    def bet_note(self) -> str:
        '''Extra detail for the log when the bot raises its bet.'''
        note = f"edge {self.last_edge * 100:+.2f}%"
        if self.tracker_kind == "lstm":
            note += f" · LSTM count {self.tracker.true_count():+.1f} / real {self.tracker.exact_true_count():+.1f}"
        return note

    def play_turn(self, shoe: Shoe, dealer_visible_card: str, deal_delay: int, ui=None):
        ui = ui or NULL_UI
        name = f"[cyan]{esc(self.name)}[/]"
        up = dealer_visible_card.split(" ")[0]
        i = 0
        while i < len(self.hands):
            hand = self.hands[i]
            ui.set_active(self, i)
            ui.pause(deal_delay / 2)
            while not hand.is_busted() and hand.calculate_value() < 21:
                stake = self.hand_bets[i] if i < len(self.hand_bets) else self.current_bet
                two = hand.num_cards() == 2
                can_double = two and self.balance >= stake and (len(self.hands) == 1 or self.das)
                can_split = (two and hand.cards[0].rank == hand.cards[1].rank and self.balance >= self.current_bet
                             and (self.split_limit == -1 or len(self.hands) <= self.split_limit))
                action = basic_strategy([c.rank for c in hand.cards], up, can_double, can_split, self.das)
                self.brain["plays"].append({"hand": hand_label(hand), "up": up, "action": action,
                                            "why": "basic strategy"})

                if action == "split":
                    rank = hand.cards[0].rank
                    self.split(i)
                    ui.log(f"{name} [gold1]splits[/] a pair of {esc(rank)}s")
                    for j in (i, i + 1):
                        self.hands[j].add_card(shoe.draw_card())
                        ui.pause(deal_delay)
                    hand = self.hands[i]
                elif action == "hit":
                    card = shoe.draw_card()
                    hand.add_card(card)
                    ui.log(f"{name} hits → {card_markup(card)}  ({hand_label(hand)})")
                    ui.pause(deal_delay)
                elif action == "double":
                    self.double_down(shoe.draw_card(), hand, i)
                    ui.log(f"{name} [gold1]doubles[/] → {card_markup(hand.cards[-1])}  ({hand_label(hand)})")
                    ui.pause(deal_delay)
                    break
                else:
                    ui.log(f"{name} stands on {hand_label(hand)}")
                    ui.pause(deal_delay / 2)
                    break
            if hand.is_busted():
                ui.log(f"{name} [red]busts[/] with {hand.calculate_value()}")
            i += 1


class RemoteBot(Player):
    '''
    A remote player's seat (Terminal Casino, GAME_SPEC §3.6): a Claude session playing through the
    casino. Its decisions come from remote.ask; its balance mirrors RemotePlayer.balance at the start
    of each round, bets come off it on paper, and the round's net goes back through remote.settle.
    One hand per remote player (no multi-hand), but it can split.
    '''

    def __init__(self, remote_player):
        super().__init__(str(remote_player.label), float(remote_player.balance))
        self.remote_player = remote_player
        self.remote_id = remote_player.id
        self.kind = getattr(remote_player, "kind", "ai")   # "ai" or "person" (casino 1.4)
        self.ticket = None          # the open decision, for the "thinking… 12s" countdown


class _TableTalk:
    '''
    Wraps the UI so every Table Talk line also goes to the remote players (remote.event), and each
    one, like each change of turn, refreshes their live views (remote.update, GAME_SPEC §3.9).
    '''

    def __init__(self, ui, remote, on_change=None):
        self._ui, self._remote = ui, remote
        self._on_change = on_change or (lambda: None)

    def __getattr__(self, name):
        return getattr(self._ui, name)

    def log(self, message: str) -> None:
        self._ui.log(message)
        try:
            from rich.text import Text
            self._remote.event(Text.from_markup(message).plain)
        except Exception:   # a bad line must never stop the game
            pass
        self._on_change()

    def set_active(self, player=None, hand_index=None) -> None:
        before = (self._ui.active_player, self._ui.active_hand)
        if player is not None and player is before[0] and hand_index is None:
            hand_index = before[1]          # asking a remote player keeps the hand they're on
        self._ui.set_active(player, hand_index)
        if (player, hand_index) != before:
            self._on_change()


class BlackjackGame:
    def __init__(self, num_decks: int, player_names: List[str], bot_info: List[dict], starting_balance: int, log_file: str,
                 deal_delay: int, allow_double_after_split: bool = True, split_limit: int = 1,
                 allow_insurance: bool = True, save_data: dict = None, ui=None, counter_max_spread: int = 8,
                 max_hands: int = 1, side_bets: Optional[dict] = None, remote=None):
        self.ui = ui or NULL_UI
        # Terminal Casino remote players (GAME_SPEC §3.6); None = play exactly as before
        self.remote = remote
        self.remotes: List[RemoteBot] = []
        self.raw_ui = self.ui                    # logs that shouldn't be echoed to remote players
        if remote is not None:
            self.ui = _TableTalk(self.ui, remote, self.push_views)
            self.raw_ui.on_idle = self._pump_chat   # show chat while the human is at a prompt
        # humans may play up to max_hands spots at once; bots always play one
        self.max_hands = max(1, min(MAX_HANDS, int(max_hands)))
        # side bets on offer: key (see bj_sidebets.SIDE_BETS) -> (min, max) stake per hand
        self.side_bets = {k: v for k, v in (side_bets or {}).items() if k in SIDE_BETS}
        self.num_decks = num_decks
        self.shoe = Shoe(num_decks)
        self.shoe.shuffle()
        self.dealer = Player("Dealer", balance=0)
        self.deal_delay = deal_delay
        self.allow_double_after_split = allow_double_after_split
        self.split_limit = split_limit if split_limit != 0 else 1
        self.allow_insurance = allow_insurance
        self.phase = "betting"
        self.plugin_mode = PLUGIN_MODE
        # Terminal Casino table (plugin mode only): name and betting limits; None = no limit
        self.table_name: Optional[str] = None
        self.min_bet: Optional[float] = None
        self.max_bet: Optional[float] = None
        self.leave_reason: Optional[str] = None
        # read once here, so a game never depends on module globals another table might change
        self.default_bet = DEFAULT_BET
        self.log_enabled = LOG_GAME

        saved_player_balances = {}
        saved_bot_balances = {}
        saved_bot_epsilons = {}
        if save_data:
            for p in save_data.get("players", []):
                saved_player_balances[p["name"]] = p["balance"]
            for b in save_data.get("bots", []):
                saved_bot_balances[b["name"]] = b["balance"]
                if "epsilon" in b:
                    saved_bot_epsilons[b["name"]] = b["epsilon"]

        self.players = [Player(name, saved_player_balances.get(name, starting_balance)) for name in player_names]

        self.counter_model = None
        if any(b.get('strategy') == 'counter' for b in bot_info):
            try:
                self.counter_model = load_counter(COUNTER_MODEL_PATH)
                self.ui.log(f"[grey50]Card-counter LSTM loaded from {rel(COUNTER_MODEL_PATH)}[/]")
            except (FileNotFoundError, ValueError):
                self.ui.log("[yellow]No card-counter model yet — counter bots bet flat. "
                            "Train one with: python3 play_blackjack.py --train-counter[/]")

        self.bots = []
        for bot in bot_info:
            bal = saved_bot_balances.get(bot['name'], starting_balance)
            if bot.get('strategy') == 'ai-nn':
                self.bots.append(TrainableBot(bot['name'], bal))
            elif bot.get('strategy', '') in COUNTER_TRACKERS:
                self.bots.append(CounterBot(bot['name'], bal, bot['strategy'], num_decks=num_decks,
                                            model=self.counter_model, das=allow_double_after_split,
                                            split_limit=self.split_limit, max_spread=counter_max_spread))
            else:
                self.bots.append(Bot(bot['name'], bal, bot['strategy']))

        self.log_file = log_file
        self.log_entries = []
        self.starting_balance = starting_balance
        self.train_until = None
        self.round_data = {}
        self.game_num = save_data["rounds_played"] if save_data else 0

        self.balance_history = dict(save_data.get("balance_history", {})) if save_data else {}
        for seat in self.players + self.bots:
            # seats new since the save (e.g. a bot added in settings) start a fresh history
            self.balance_history.setdefault(seat.name, [seat.balance])

        MODELS_DIR.mkdir(exist_ok=True)

        for bot in self.bots:
            if isinstance(bot, TrainableBot):
                try:
                    bot_name = bot.name.replace(" ", "_")
                    additional_data = bot.load(model_path(bot.name), log=self.ui.log)
                    bot.epsilon = saved_bot_epsilons.get(bot.name, additional_data.get("epsilon", 1.0))
                except FileNotFoundError:
                    self.ui.log(f"[cyan]No saved model for {esc(bot.name)} — starting fresh.[/]")
                    bot.epsilon = saved_bot_epsilons.get(bot.name, 1.0)
                except ValueError:
                    self.ui.log(f"[yellow]{esc(bot.name)}'s saved model is an older version — starting fresh "
                                f"(it will be overwritten on exit).[/]")
                    bot.epsilon = 1.0

    @property
    def seats(self) -> List[Player]:
        return self.players + self.remotes + self.bots

    def setup_round(self) -> None:
        for player in self.seats:
            player.reset_for_new_round()
        self.dealer.reset_for_new_round()
        self.round_data = {}
        self.game_num += 1
        self.phase = "betting"

    def deal_cards(self) -> None:
        global GOD_MODE
        self.phase = "playing"
        in_play = [p for p in self.seats if p.current_bet > 0]
        # a routine beat (spec §5.5): however many hands are out, the whole deal fits in DEAL_BUDGET_S
        cards = 2 * (sum(len(p.hands) for p in in_play) + 1)
        delay = min(self.deal_delay, 0.25, DEAL_BUDGET_S / cards)
        for player in in_play:
            if GOD_MODE and type(player) is Player:
                for hand in player.hands:
                    hand.cards = [Card("Ace", "Hearts"), Card("King", "Hearts")]
        # deal like a real table: one card to each hand, round twice, dealer last
        for _ in range(2):
            for player in in_play:
                if GOD_MODE and type(player) is Player:
                    continue
                for hand in player.hands:
                    hand.add_card(self.shoe.draw_card())
                    self.push_views()
                    if self.ui.pause(delay, skippable=True):
                        delay = 0                   # any key deals the rest at once
            self.dealer.hit(self.shoe.draw_card())
            self.push_views()
            if self.ui.pause(delay, skippable=True):
                delay = 0

    def settle_side_bets(self) -> None:
        '''Side bets are decided by the deal alone, so they're paid (or taken) before anyone acts.'''
        up = self.dealer.hands[0].cards[1]
        for player in self.players + self.remotes:
            for i, hand in enumerate(player.hands):
                for key, stake in hand.side_bets.items():
                    info = SIDE_BETS[key]
                    outcome = info["settle"](hand, up)
                    where = f" hand {i + 1}" if len(player.hands) > 1 else ""
                    who = f"{self._styled(player)}{where}"
                    player.side_stats["bets"] += 1
                    if outcome:
                        name, pays = outcome
                        won = stake * pays
                        player.balance += stake + won
                        player.side_stats["wins"] += 1
                        player.side_stats["net"] += won
                        hand.side_results[key] = (name, pays, won)
                        self.ui.log(f"{who} {info['label']}: [bold gold1]{name}[/] pays {pays}:1 "
                                    f"[green]+{money(won)}[/]")
                    else:
                        player.side_stats["net"] -= stake
                        hand.side_results[key] = None
                        self.ui.log(f"{who} {info['label']} loses [red]-{money(stake)}[/]")
        if any(h.side_bets for p in self.players + self.remotes for h in p.hands):
            self.ui.pause(min(self.deal_delay / 2, SIDE_BET_BEAT_S), skippable=True)   # a beat to see the results

    def display_table(self) -> None:
        self.ui.set_active(None)

    def _action_options(self, player: Player, hand: Hand, hand_index: int) -> list:
        options = [("h1", "hit", "Hit"), ("s2", "stand", "Stand")]
        bet = player.hand_stake(hand_index)
        two_cards = hand.num_cards() == 2
        if two_cards and bet <= player.balance and (not hand.split or self.allow_double_after_split):
            options.append(("d3", "double", "Double"))
        if two_cards and hand.cards[0].rank == hand.cards[1].rank and bet <= player.balance \
                and self._can_split(player, hand):
            options.append(("p4", "split", "Split"))
        return options

    def _can_split(self, player: Player, hand: Hand) -> bool:
        '''Split limit, counted per spot (each multi-hand spot has its own allowance).'''
        return self.split_limit == -1 or player.splits_on(hand.spot) < self.split_limit

    def player_turn(self, player: Player) -> None:
        '''A human's turn, or a remote player's (their choices come from remote.ask).'''
        dealer_visible_card = str(self.dealer.hands[0].cards[1])
        name = self._styled(player)

        hand_index = 0
        while hand_index < len(player.hands):
            hand = player.hands[hand_index]

            while True:
                self.ui.set_active(player, hand_index)
                if hand.is_natural():
                    self.ui.log(f"{name} has [bold gold1]Blackjack![/]")
                    self.ui.pause(self.deal_delay / 2)
                    break
                elif hand.is_busted():
                    self.ui.log(f"{name} [red]busts[/] with {hand.calculate_value()}")
                    self.ui.pause(self.deal_delay / 2)
                    break
                elif hand.calculate_value() == 21:
                    self.ui.log(f"{name} stands on 21")
                    player.log_action("stand", dealer_visible_card, hand)
                    break

                where = f" · hand {hand_index + 1}/{len(player.hands)}" if len(player.hands) > 1 else ""
                prompt = f"[bold]{esc(player.name)}[/]{where} — [bold]{hand_label(hand)}[/] vs dealer {card_markup(self.dealer.hands[0].cards[1])}"
                options = self._action_options(player, hand, hand_index)
                if isinstance(player, RemoteBot):
                    action = self._remote_decide(
                        player, self.remote_view(player, "play", hand_index),
                        [{"action": value, "label": label} for _, value, label in options],
                        {"action": "stand"})["action"]
                else:
                    action = self.human_choose(player, prompt, options)

                if action == "hit":
                    card = self.shoe.draw_card()
                    hand.add_card(card)
                    self.ui.log(f"{name} hits → {card_markup(card)}  ({hand_label(hand)})")
                    self.ui.pause(self.deal_delay)
                    player.log_action("hit", dealer_visible_card, hand)
                elif action == "stand":
                    self.ui.log(f"{name} stands on {hand_label(hand)}")
                    player.log_action("stand", dealer_visible_card, hand)
                    break
                elif action == "double":
                    if hand.split and not self.allow_double_after_split:
                        self.ui.error("Cannot double down after splitting (disabled in settings).")
                    else:
                        try:
                            # check before drawing, or a refused double throws a card away (#34)
                            if hand.num_cards() != 2:
                                raise ValueError("Cannot double down after a hit.")
                            if player.hand_stake(hand_index) > player.balance:
                                raise ValueError("Insufficient balance to double down.")
                            hand.soft_double = hand_total(hand)[1]
                            player.double_down(self.shoe.draw_card(), hand, hand_index)
                            player.log_action("double", dealer_visible_card, hand)
                        except ValueError as e:
                            self.ui.error(str(e))
                            continue
                        self.ui.log(f"{name} [gold1]doubles[/] → {card_markup(hand.cards[-1])}  ({hand_label(hand)})")
                        self.ui.pause(self.deal_delay)
                        if hand.is_busted():
                            self.ui.log(f"{name} [red]busts[/] with {hand.calculate_value()}")
                        break
                elif action == "split":
                    if self._can_split(player, hand):
                        try:
                            player.split(hand_index)
                            player.log_action("split", dealer_visible_card, hand)
                        except ValueError as e:
                            self.ui.error(str(e))
                            continue
                        self.ui.log(f"{name} [gold1]splits[/] a pair of {esc(player.hands[hand_index].cards[0].rank)}s")
                        self.ui.pause(self.deal_delay / 2)
                        player.hands[hand_index].add_card(self.shoe.draw_card())
                        self.push_views()
                        self.ui.pause(self.deal_delay)
                        player.hands[hand_index + 1].add_card(self.shoe.draw_card())
                        self.push_views()
                        self.ui.pause(self.deal_delay)
                        hand = player.hands[hand_index]
                    else:
                        self.ui.error(f"Cannot split: split limit of {self.split_limit} reached.")
                else:
                    self.ui.error("Invalid action.")

            hand_index += 1

    def dealer_turn(self) -> None:
        self.phase = "dealer"
        hand = self.dealer.hands[0]
        self.ui.set_active(self.dealer)
        self.ui.log(f"Dealer reveals {card_markup(hand.cards[0])}  ({hand_label(hand)})")
        self.ui.pause(self.deal_delay)
        while hand.calculate_value() < 17:
            card = self.shoe.draw_card()
            hand.add_card(card)
            self.ui.log(f"Dealer hits → {card_markup(card)}  ({hand_label(hand)})")
            self.ui.pause(self.deal_delay)
        if hand.is_busted():
            self.ui.log("[bold red]Dealer busts![/]")
        else:
            self.ui.log(f"Dealer stands on {hand.calculate_value()}")

    def offer_insurance(self) -> None:
        for seat in self.remotes:
            amount = sum(seat.hand_bets) / 2
            if not seat.current_bet or amount <= 0 or amount > seat.balance:
                continue
            answer = self._remote_decide(
                seat, self.remote_view(seat, "insurance"),
                [{"action": "insurance", "label": f"Insurance {money(amount)}", "max_payout": amount * 2},
                 {"action": "no_insurance", "label": "No insurance"}],
                {"action": "no_insurance"})
            if answer["action"] == "insurance":
                seat.insurance_bet = amount
                seat.balance -= amount
                self.ui.log(f"{self._styled(seat)} takes insurance for {money(amount)}")
        for player in self.players:
            if player.current_bet == 0:
                continue
            max_insurance = sum(player.hand_bets) / 2
            self.ui.set_active(player)
            while True:
                raw = self.human_ask(
                    player, f"[bold]{esc(player.name)}[/] — dealer shows an Ace. Insurance? (up to {money(max_insurance)}, 0 to skip)",
                    "0")
                try:
                    amount = float(raw)
                except ValueError:
                    self.ui.error("Enter a number.")
                    continue
                if amount < 0 or amount > max_insurance:
                    self.ui.error(f"Insurance must be between $0 and {money(max_insurance)}.")
                    continue
                if amount > player.balance:
                    self.ui.error("Insufficient balance.")
                    continue
                player.insurance_bet = amount
                player.balance -= amount
                if amount > 0:
                    self.ui.log(f"[green3]{esc(player.name)}[/] takes insurance for {money(amount)}")
                break

    def determine_winner(self, player: Player) -> None:
        name = f"[bold]{esc(player.name)}[/]"
        # Resolve insurance before main hand
        if player.insurance_bet > 0:
            if self.dealer.hands[0].is_blackjack():
                player.balance += player.insurance_bet * 3  # stake back + 2:1
                self.ui.log(f"{name} insurance pays [green]+{money(player.insurance_bet * 2)}[/]")
            else:
                self.ui.log(f"{name} insurance loses [red]-{money(player.insurance_bet)}[/]")

        dealer_value = self.dealer.hands[0].calculate_value()
        dealer_blackjack = self.dealer.hands[0].is_blackjack()
        multi = len(player.hands) > 1

        for i, hand in enumerate(player.hands):
            name = f"[bold]{esc(player.name)}[/]" + (f" H{i + 1}" if multi else "")
            bet = player.hand_stake(i)
            player_value = hand.calculate_value()
            if hand.is_busted():
                self.ui.log(f"{name} {player_value} · [red]bust -{money(bet)}[/]")
                player.results.append("busted")
                player.stats["bust"] += 1
            elif hand.is_natural() and dealer_blackjack:
                player.balance += bet
                self.ui.log(f"{name} blackjack vs dealer blackjack · [grey70]push[/]")
                player.results.append("push")
                player.stats["push"] += 1
            elif hand.is_natural():   # 21 after a split is just 21
                winnings = bet * 2.5
                player.balance += winnings
                self.ui.log(f"{name} {player_value} · [bold gold1]blackjack +{money(bet * 1.5)}[/]")
                player.results.append("blackjack")
                player.stats["blackjack"] += 1
            elif dealer_blackjack:                      # dealer's natural beats any other 21
                self.ui.log(f"{name} {player_value} · [red]lose -{money(bet)}[/] to dealer blackjack")
                player.results.append("lose")
                player.stats["lose"] += 1
            elif dealer_value > 21 or player_value > dealer_value:
                winnings = bet * 2
                player.balance += winnings
                self.ui.log(f"{name} {player_value} · [green]win +{money(bet)}[/]")
                player.results.append("win")
                player.stats["win"] += 1
            elif player_value == dealer_value:
                player.balance += bet
                self.ui.log(f"{name} {player_value} · [grey70]push[/]")
                player.results.append("push")
                player.stats["push"] += 1
            else:
                self.ui.log(f"{name} {player_value} · [red]lose -{money(bet)}[/]")
                player.results.append("lose")
                player.stats["lose"] += 1

    def collect_bets(self) -> None:
        '''Everyone's bets for the round, one seat after another (a shared table takes them all at once).'''
        for player in self.seats:
            self.collect_bet(player)

    def collect_bet(self, player: Player) -> None:
        if isinstance(player, RemoteBot):
            self._run_steps(self._remote_bet_steps(player))
            return
        if isinstance(player, TrainableBot):
            bet = player.choose_bet(self.shoe, self.default_bet)
            if float(bet) > 0:
                player.place_bet(bet)
                if bet != self.default_bet:
                    self.ui.log(f"[cyan]{esc(player.name)}[/] bets {money(bet)}  "
                                f"[grey50]true count {self.shoe.true_count():+.1f}[/]")
            return
        if isinstance(player, CounterBot):
            bet = player.choose_bet(self.shoe, self.default_bet)
            if float(bet) > 0:
                player.place_bet(bet)
                if bet != self.default_bet:
                    self.ui.log(f"[cyan]{esc(player.name)}[/] bets {money(bet)}  "
                                f"[grey50]{player.bet_note()}[/]")
            return
        if isinstance(player, Bot):
            bet = min(self.default_bet, player.balance)
            if float(bet) > 0:
                player.place_bet(bet)
            return

        self.ui.set_active(player)
        self._run_steps(self._human_bet_steps(player))

    # A betting dialog is a generator of steps, so the same prompts and checks run at this terminal
    # (one seat after another, _run_steps) and at a shared table (every seat at once, bj_shared):
    #   ("ask", prompt, suggested)                -> sends back the text typed
    #   ("command", name)                         -> a /command typed instead of an amount
    #   ("error", message)                        -> tell the player; sends back nothing
    #   ("remote", seat, view, options, default)  -> a remote player's decision; sends back the answer

    def _run_steps(self, steps) -> None:
        '''Play a betting dialog at this terminal, step by step.'''
        reply = None
        while True:
            try:
                step = steps.send(reply)
            except StopIteration:
                return
            reply = None
            kind = step[0]
            if kind == "ask":
                _, prompt, suggested = step
                if self.plugin_mode:
                    reply = self.ui.ask(f"{prompt}  [grey62]Esc leave table · ? help[/]",
                                        default=amount_text(suggested), hotkeys={"esc": "/leave", "?": "/help"})
                else:
                    reply = self.ui.ask(prompt, default=amount_text(suggested))
            elif kind == "command":
                self.parse_command(step[1])
            elif kind == "error":
                self.ui.error(step[1])
            elif kind == "remote":
                _, seat, view, options, default = step
                reply = self._remote_decide(seat, view, options, default)

    def _human_bet_steps(self, player: Player):
        '''One bet per hand (up to max_hands), then the side bets. If the dialog is cut short (a shared
        table deals), the hands already bet on still play.'''
        who = f"[bold]{esc(player.name)}[/]"
        bets: List[float] = []
        try:
            while len(bets) < self.max_hands:
                n = len(bets)
                left = cents(player.balance - sum(bets))
                if n and (left <= 0 or (self.min_bet is not None and left < self.min_bet)):
                    break                                   # can't cover another hand
                if n == 0:
                    suggested = player.last_bet if 0 < player.last_bet <= left else min(self.default_bet, left)
                    suggested = self._within_limits(suggested, left)
                    if self.max_hands > 1:
                        prompt = f"{who} ([green]{money(left)}[/]) — bet on hand 1 of {self.max_hands}, 0 to sit out"
                    elif self.plugin_mode:
                        prompt = f"{who} ([green]{money(player.balance)}[/]) — place your bet, 0 to sit out"
                    else:
                        prompt = f"{who} ([green]{money(player.balance)}[/]) — bet amount, 0 to sit out, /help for commands"
                else:
                    prev = player.last_bets[n] if n < len(player.last_bets) else 0
                    suggested = self._within_limits(prev, left) if prev else 0
                    prompt = f"{who} ([green]{money(left)}[/]) — bet on hand {n + 1}, 0 to stop at {n}"
                bet = yield from self._amount_steps(prompt, suggested)
                if bet == 0:
                    if n == 0:
                        self.ui.log(f"[grey62]{esc(player.name)} sits out this round[/]")
                        return
                    break
                if self.min_bet is not None and bet < self.min_bet:
                    yield ("error", f"Table minimum is {money(self.min_bet)}.")
                    continue
                if self.max_bet is not None and bet > self.max_bet:
                    yield ("error", f"Table maximum is {money(self.max_bet)}.")
                    continue
                if bet > left:
                    yield ("error", "Bet amount exceeds available balance.")
                    continue
                bets.append(bet)
        except GeneratorExit:
            if bets and not getattr(player, "leaving", False):
                self._place_human_bets(player, bets)
            raise
        self._place_human_bets(player, bets)
        yield from self._side_bet_steps(player)

    def _place_human_bets(self, player: Player, bets: List[float]) -> None:
        player.place_bets(bets)
        player.last_bet, player.last_bets = bets[0], list(bets)
        each = " + ".join(money(b) for b in bets)
        self.ui.log(f"[green3]{esc(player.name)}[/] bets {each}" + (f" on {len(bets)} hands" if len(bets) > 1 else ""))

    def collect_side_bets(self, player: Player) -> None:
        self._run_steps(self._side_bet_steps(player))

    def _side_bet_steps(self, player: Player):
        '''Ask for each side bet on offer; the amount goes on every hand the player is playing.'''
        n = len(player.hands)
        for key, (lo, hi) in self.side_bets.items():
            info = SIDE_BETS[key]
            if player.balance < cents(lo * n):
                continue
            last = player.last_side.get(key, 0)
            suggested = last if last and lo <= last <= hi and cents(last * n) <= player.balance else 0
            each = " per hand" if n > 1 else ""
            # kept short so the key hints fit at 80 columns; the paytable is in the ? rules
            prompt = (f"[bold]{esc(player.name)}[/] — [gold1]{info['label']}[/] {money(lo)}–{money(hi)}{each}, "
                      f"0 for none")
            while True:
                amount = yield from self._amount_steps(prompt, suggested)
                if amount and not lo <= amount <= hi:
                    yield ("error", f"{info['label']} bets are {money(lo)}–{money(hi)}{each}.")
                elif cents(amount * n) > player.balance:
                    yield ("error", "Side bet exceeds available balance.")
                else:
                    break
            player.last_side[key] = amount
            if not amount:
                continue
            for hand in player.hands:
                hand.side_bets[key] = amount
            player.balance -= amount * n
            self.ui.log(f"[green3]{esc(player.name)}[/] bets {money(amount)}{' on each hand' if n > 1 else ''} "
                        f"on {info['label']}")

    def _ask_amount(self, prompt: str, suggested) -> float:
        '''A dollar amount (0 allowed) from the player, handling /commands (and Esc / ? at the casino).'''
        box = {}

        def steps():
            box["amount"] = yield from self._amount_steps(prompt, suggested)

        self._run_steps(steps())
        return box["amount"]

    def _amount_steps(self, prompt: str, suggested):
        while True:
            raw = yield ("ask", prompt, suggested)
            if raw.startswith('/'):
                yield ("command", raw[1:])
                continue
            try:
                amount = float(raw)
            except ValueError:
                yield ("error", "Bet must be a number.")
                continue
            if not math.isfinite(amount) or amount < 0:
                yield ("error", "Bet must be zero or more.")
                continue
            return cents(amount)

    def human_choose(self, player: Player, prompt: str, options: list) -> str:
        '''A human's move (hit, stand…). A shared table asks that person's own screen, on a clock.'''
        return self.ui.choose(prompt, options)

    def human_ask(self, player: Player, prompt: str, default: str) -> str:
        return self.ui.ask(prompt, default=default)

    #== Remote players (Terminal Casino, GAME_SPEC §3.6) ==#

    def _styled(self, player: Player) -> str:
        '''A seat's name for the log: humans green, remote players magenta, bots cyan.'''
        colour = "magenta" if isinstance(player, RemoteBot) else "cyan" if isinstance(player, (Bot, TrainableBot)) \
            else "green3"
        return f"[{colour}]{esc(player.name)}[/]"

    def remote_round_boundary(self) -> None:
        '''Seat and unseat remote players (only ever between rounds), and sync their balances.'''
        if self.remote is None:
            return
        leaving = set()
        for change in self.remote.seat_changes() or []:
            rp = change["player"]
            if change["type"] == "leave":
                leaving.add(rp.id)
                seat = next((s for s in self.remotes if s.remote_id == rp.id), None)
                if seat is not None:
                    self.remotes.remove(seat)
                    self.raw_ui.log(f"[magenta]{esc(seat.name)}[/] stands up with {money(rp.balance)}")
            elif change["type"] == "join":
                self._seat_remote(rp)
        # anyone the casino lists as seated (e.g. already there when the visit began) gets a seat
        for rp in list(getattr(self.remote, "players", []) or []):
            if rp.id not in leaving:
                self._seat_remote(rp)
        for seat in self.remotes:
            seat.balance = float(seat.remote_player.balance)
        self._pump_chat()

    def _seat_remote(self, rp) -> None:
        if any(s.remote_id == rp.id for s in self.remotes):
            return
        seat = RemoteBot(rp)
        self.remotes.append(seat)
        self.balance_history.setdefault(seat.name, [seat.balance])
        self.raw_ui.log(f"[magenta]{esc(seat.name)}[/] sits down with {money(seat.balance)}")

    def _pump_chat(self) -> None:
        '''Show remote players' chat in Table Talk (the casino already relays it to them).'''
        if self.remote is None:
            return
        try:
            messages = self.remote.messages() or []
        except Exception:
            return
        for player_id, text in messages:
            seat = next((s for s in self.remotes if s.remote_id == player_id), None)
            who = seat.name if seat is not None else str(player_id)
            self.raw_ui.log(f"[magenta]{esc(who)}[/]: [italic]{esc(text)}[/]")

    def _remote_decide(self, seat: "RemoteBot", view: dict, options: list, default: dict) -> dict:
        '''
        Ask a remote player and wait for the answer, keeping the table alive: the seat shows
        "thinking… 12s", chat comes in, and the human can still leave (Esc/Q) or read the rules (?).
        On a timeout, a disconnect or an answer that isn't legal, the default move is made.
        '''
        try:
            ticket = self.remote.ask(seat.remote_id, view, options, default)
        except Exception as e:
            self.raw_ui.log(f"[magenta]{esc(seat.name)}[/] [grey62]can't be asked ({esc(e)}) — {self._label(options, default)}[/]")
            return default
        seat.ticket = ticket
        self.ui.set_active(seat)
        try:
            while not ticket.done():
                key = self.raw_ui.poll_key(0.1)
                if key in ("esc", "q", "Q", "l", "L"):
                    self._human_leaves()
                elif key == "?":
                    self.parse_command("help")
                self._pump_chat()
        finally:
            seat.ticket = None
            self.raw_ui.refresh()
        answer = ticket.answer if isinstance(getattr(ticket, "answer", None), dict) else default
        if getattr(ticket, "timed_out", False):
            self.ui.log(f"{self._styled(seat)} ran out of time — {self._label(options, default)}")
        return answer if self._legal(answer, options) else default

    @staticmethod
    def _label(options: list, move: dict) -> str:
        opt = next((o for o in options if o["action"] == move.get("action")), None) or {}
        return str(opt.get("label") or move.get("action", "")).lower()

    @staticmethod
    def _legal(answer: dict, options: list) -> bool:
        opt = next((o for o in options if o["action"] == answer.get("action")), None)
        if opt is None:
            return False
        if "min" in opt or "max" in opt:
            try:
                amount = float(answer.get("amount"))
            except (TypeError, ValueError):
                return False
            return math.isfinite(amount) and opt.get("min", 0) <= amount <= opt.get("max", amount)
        return True

    def _human_leaves(self) -> None:
        '''Esc/Q while a remote player is deciding. Before the deal it's free; mid-round, the bets on
        the felt are lost (and the remote players' round is void, since it's never settled).'''
        if self.phase == "betting":
            self.refund_unplayed_bets()
            raise LeaveTable()
        choice = self.raw_ui.choose("Leave the table mid-round? Your bets on the felt are lost.",
                                    [("y", "y", "Leave"), ("n", "n", "Stay")], default="n")
        if choice == "y":
            raise LeaveTable()

    def _remote_bet(self, seat: "RemoteBot") -> None:
        self._run_steps(self._remote_bet_steps(seat))

    def _remote_bet_steps(self, seat: "RemoteBot"):
        lo = self.min_bet if self.min_bet is not None else 1.0
        hi = min(self.max_bet if self.max_bet is not None else seat.balance, seat.balance)
        if seat.balance < lo or hi <= 0:
            self.ui.log(f"{self._styled(seat)} [grey62]can't cover the {money(lo)} minimum — sits out[/]")
            return
        answer = yield ("remote", seat, self.remote_view(seat, "bet"),
                        [{"action": "bet", "label": "Bet", "min": lo, "max": hi},
                         {"action": "sit_out", "label": "Sit out"}],
                        {"action": "sit_out"})
        if answer["action"] != "bet":
            self.ui.log(f"{self._styled(seat)} [grey62]sits out this round[/]")
            return
        bet = cents(answer["amount"])
        seat.place_bets([bet])
        self.ui.log(f"{self._styled(seat)} bets {money(bet)}")
        for key, (s_lo, s_hi) in self.side_bets.items():
            s_hi = min(s_hi, seat.balance)
            if s_hi < s_lo:
                continue
            info = SIDE_BETS[key]
            answer = yield ("remote", seat, {**self.remote_view(seat, "side_bet"), "side_bet": key},
                            [{"action": "side_bet", "label": f"{info['label']} bet", "min": s_lo, "max": s_hi},
                             {"action": "no_side_bet", "label": f"No {info['label']}"}],
                            {"action": "no_side_bet"})
            if answer["action"] == "side_bet":
                amount = cents(answer["amount"])
                seat.hands[0].side_bets[key] = amount
                seat.balance -= amount
                self.ui.log(f"{self._styled(seat)} bets {money(amount)} on {info['label']}")

    def settle_remotes(self) -> None:
        '''Once per round, each remote player who had money in gets their net through remote.settle.'''
        for seat in self.remotes:
            if not seat.current_bet:
                continue
            net = round(seat.balance - seat.round_start_balance, 2)
            self.remote.settle(seat.remote_id, net, self.round_note(seat))

    def round_note(self, seat: Player) -> str:
        '''How a seat's round went, for the casino's history: "win 20 vs dealer 18; Perfect Pair".'''
        parts = [f"{result} {hand.calculate_value()}" for hand, result in zip(seat.hands, seat.results)]
        dealer = self.dealer.hands[0]
        note = f"{', '.join(parts)} vs dealer {'bust' if dealer.is_busted() else dealer.calculate_value()}"
        sides = [r[0] for h in seat.hands for r in h.side_results.values() if r]
        if sides:
            note += f"; {', '.join(sides)}"
        return note

    #== Live views and trophies (Terminal Casino 1.4, GAME_SPEC §3.8–3.9) ==#

    UPDATE_PHASES = {"betting": "betting", "playing": "play", "dealer": "dealer", "results": "results",
                     "over": "results"}

    def push_views(self) -> None:
        '''Send every seated remote player a fresh view (one call per visible event, never per frame).'''
        update = getattr(self.remote, "update", None) if self.remote is not None else None
        if update is None:
            return
        phase = self.UPDATE_PHASES.get(self.phase, self.phase)
        for seat in list(self.remotes):
            try:
                update(seat.remote_id, self.remote_view(seat, phase))
            except Exception:   # a guest's screen must never stop the game
                pass

    def check_trophies(self, player: Player) -> None:
        '''After a round: the trophies this seat earned. Each is announced once per visit with "★ Name";
        a remote player's goes to the casino through remote.award.'''
        if not player.current_bet:
            return
        dealer = self.dealer.hands[0]
        hands = []
        for i, hand in enumerate(player.hands):
            hands.append({"cards": hand.num_cards(), "total": hand.calculate_value(), "natural": hand.is_natural(),
                          "soft_double": hand.doubled and hand.soft_double, "split": hand.split,
                          "spot": hand.spot, "result": player.results[i] if i < len(player.results) else None,
                          "side_won": any(hand.side_results.values())})
        earned = round_trophies(hands, dealer.calculate_value(), dealer.is_busted(), player.trophy_state)
        new = [t for t in earned if t not in player.trophies]
        if not new:
            return
        player.trophies += new
        for trophy in new:
            self.ui.log(f"{self._styled(player)} [bold gold1]★ {esc(TROPHY_NAMES[trophy])}[/]")
        self.award(player, new)

    def award(self, player: Player, trophies: List[str]) -> None:
        '''Tell the casino about a remote player's new trophies (the host's come back from run()).'''
        if isinstance(player, RemoteBot) and hasattr(self.remote, "award"):
            try:
                self.remote.award(player.remote_id, trophies)
            except Exception:
                pass

    def remote_view(self, seat: Player, phase: str, hand_index: Optional[int] = None) -> dict:
        '''
        What one seat can see right now (GAME_SPEC §3.6 fair play): its own hands, the dealer's up card
        (the hole card only once revealed), every seat's face-up cards and bets, the rules and limits,
        its balance, and the shoe's size and cards left. Never the shoe's contents or the hole card.
        '''
        def hand_info(player, i, hand):
            total, soft = hand_total(hand)
            info = {"cards": [card_text(c) for c in hand.cards], "total": total, "soft": soft,
                    "bet": player.hand_stake(i), "doubled": hand.doubled, "split": hand.split}
            if i < len(player.results):                 # only once the dealer has played
                info["result"] = player.results[i]
            if hand.side_bets:
                info["side_bets"] = {k: {"bet": amt, "result": (hand.side_results[k] or (None,))[0],
                                         "won": (hand.side_results[k] or (0, 0, 0))[2]}
                                     if k in hand.side_results else {"bet": amt}
                                     for k, amt in hand.side_bets.items()}
            return info

        def hands_of(player):
            return [hand_info(player, i, h) for i, h in enumerate(player.hands) if h.cards or player.hand_bets]

        def kind_of(p):
            if isinstance(p, RemoteBot):
                return "person" if p.kind == "person" else "ai"
            return "bot" if isinstance(p, (Bot, TrainableBot)) else "human"

        def round_net(p):
            return {"net": round(float(p.balance - p.round_start_balance), 2)} \
                if self.phase in ("results", "over") and p.current_bet else {}

        dealer_cards = self.dealer.hands[0].cards
        revealed = self.phase in ("dealer", "results", "over")
        dealer = {"up": card_text(dealer_cards[1]) if len(dealer_cards) >= 2 else None}
        if revealed and dealer_cards:
            dealer["cards"] = [card_text(c) for c in dealer_cards]
            dealer["total"] = self.dealer.hands[0].calculate_value()
        elif len(dealer_cards) >= 2:
            dealer["cards"] = ["??", card_text(dealer_cards[1])]
        elif dealer_cards:
            dealer["cards"] = ["??"]                    # mid-deal: only the face-down card so far

        others = []
        for p in self.seats:
            if p is seat:
                continue
            others.append({"name": p.name, "kind": kind_of(p), "bet": sum(p.hand_bets), "hands": hands_of(p),
                           "balance": round(float(p.balance), 2), "insurance": p.insurance_bet,
                           "sitting_out": not p.current_bet and self.phase != "betting", **round_net(p)})

        # whose turn it is, as the table shows it: a seat (and hand), the dealer, or nobody
        active, active_hand = self.raw_ui.active_player, self.raw_ui.active_hand
        if active is self.dealer:
            turn = {"seat": "Dealer"}
        elif active in self.seats:
            turn = {"seat": active.name, "you": active is seat}
            if active_hand is not None and active.hands and active.hands[0].cards:
                turn["hand"] = active_hand
        else:
            turn = None

        rules = {
            "blackjack_pays": "3:2", "dealer": "stands on all 17s, peeks for blackjack with an Ace or ten up",
            "double": "any first two cards" + (", also after splitting" if self.allow_double_after_split else ""),
            "split_limit": "unlimited" if self.split_limit == -1 else self.split_limit,
            "insurance": self.allow_insurance, "hands_per_player": 1,
            "side_bets": {k: {"label": SIDE_BETS[k]["label"], "min": lo, "max": hi,
                              "pays": {name: f"{n}:1" for name, n in SIDE_BETS[k]["pays"]}}
                          for k, (lo, hi) in self.side_bets.items()},
        }
        view = {
            "phase": phase,
            "round": self.game_num,
            "table": {"name": self.table_name, "min_bet": self.min_bet, "max_bet": self.max_bet,
                      "decks": self.num_decks, "rules": rules},
            "shoe": {"size": self.num_decks * 52, "cards_left": len(self.shoe)},
            "player": {"name": seat.name, "balance": round(float(seat.balance), 2), "bet": sum(seat.hand_bets),
                    "insurance": seat.insurance_bet, "hands": hands_of(seat), "kind": kind_of(seat),
                    "sitting_out": not seat.current_bet and self.phase != "betting", **round_net(seat)},
            "dealer": dealer,
            "seats": others,
            "seat_index": self.seats.index(seat) if seat in self.seats else 0,
            "turn": turn,
        }
        if hand_index is not None:
            view["player"]["hand"] = hand_index
        return view

    def _within_limits(self, amount, balance):
        '''Clamp a suggested bet to the table limits (plugin mode) and the balance.'''
        if self.min_bet is not None:
            amount = max(amount, self.min_bet)
        if self.max_bet is not None:
            amount = min(amount, self.max_bet)
        return min(amount, balance)

    def table_limits(self) -> str:
        '''"$100–$5,000", or "$5+" with no maximum.'''
        low = money(self.min_bet or 0)
        return f"{low}–{money(self.max_bet)}" if self.max_bet is not None else f"{low}+"

    def play_round(self) -> None:
        self.remote_round_boundary()
        self.check_shoe()
        self.setup_round()
        self.ui.log(f"[bold gold1]── Round {self.game_num} ──[/]")

        self.collect_bets()
        self.ui.set_active(None)

        self.deal_cards()
        self.display_table()
        self.settle_side_bets()

        if self.allow_insurance and self.dealer.hands[0].cards[1].rank == "Ace":
            self.offer_insurance()

        # US rules: with an Ace or ten showing, the dealer peeks; a dealer blackjack ends the round
        # before anyone acts, so players only ever lose their original bet to it
        dealer_peeked_blackjack = self.dealer.hands[0].is_blackjack()
        if dealer_peeked_blackjack:
            self.ui.log("Dealer peeks… [bold red]Blackjack![/]")
            self.ui.pause(self.deal_delay)

        for player in self.seats:
            if player.current_bet > 0 and not dealer_peeked_blackjack:
                if isinstance(player, (Bot, TrainableBot)) and not isinstance(player, RemoteBot):
                    player.play_turn(self.shoe, str(self.dealer.hands[0].cards[1]), self.deal_delay, ui=self.ui)
                else:
                    self.player_turn(player)

        self.dealer_turn()

        for player in self.seats:
            if player.current_bet > 0:
                self.determine_winner(player)
                if isinstance(player, TrainableBot):
                    player.learn_from_round(player.results[0] if player.results else "",
                                            player.balance - player.round_start_balance, self.default_bet)
        self.phase = "results"
        self.ui.set_active(None)
        self.push_views()
        self.settle_remotes()
        for player in self.players + self.remotes:
            self.check_trophies(player)

        # counters see every card that was shown this round
        shown = [c.rank for c in self.dealer.hands[0].cards]
        shown += [c.rank for p in self.seats for h in p.hands for c in h.cards]
        for bot in self.bots:
            if isinstance(bot, CounterBot):
                bot.observe(shown, self.shoe)

        for player in self.seats:
            self.balance_history[player.name].append(player.balance)

        if self.log_enabled:
            self.log_game()
        self.ui.on_round_end(self)

    def prepare_training(self, rounds: int) -> None:
        '''Train mode: run a fixed number of rounds, and pace exploration to fit them.'''
        self.train_rounds = rounds
        self.train_until = self.game_num + rounds
        self.deal_delay = 0
        for bot in self.bots:
            if isinstance(bot, TrainableBot) and bot.epsilon > bot.epsilon_min:
                # decay so exploration bottoms out ~60% of the way through this run
                steps = max(1, int(rounds * 0.6))
                bot.epsilon_decay = (bot.epsilon_min / bot.epsilon) ** (1 / steps)

    def rebuy_broke_bots(self) -> None:
        '''Train mode: a bot that can't cover a bet gets a fresh stack so it keeps learning.'''
        for bot in self.bots:
            if bot.balance < self.default_bet:
                bot.balance = self.starting_balance
                bot.rebuys = getattr(bot, "rebuys", 0) + 1
                # rebase history so the top-up doesn't count as a winning round in the stats
                self.balance_history[bot.name][-1] = bot.balance
                self.ui.log(f"[magenta]{esc(bot.name)} rebuys for {money(self.starting_balance)} "
                            f"(rebuy #{bot.rebuys})[/]")

    def play_game(self):
        self.ui.attach(self)
        try:
            self._round_loop()
        except LeaveTable:
            pass
        self.end_game()

    def _round_loop(self) -> None:
        leave = (("l", "q", "esc"), "n", "Leave table") if self.plugin_mode else ("nq", "n", "Quit")
        while True:
            if self.plugin_mode and self.min_bet is not None and self.players[0].balance < self.min_bet:
                self.leave_reason = (f"{money(self.players[0].balance)} doesn't cover the "
                                     f"{money(self.min_bet)} table minimum")
                self.ui.log(f"[yellow]{esc(self.leave_reason)} — leaving the table.[/]")
                break
            if TRAIN_MODE:
                if not self.bots or self.game_num >= self.train_until:
                    break
                self.rebuy_broke_bots()
            self.play_round()

            if TRAIN_MODE:
                continue

            choice = None
            while choice not in ("y", "n"):
                choice = self.ui.choose("Round over.", [("y ", "y", "Next round"), leave], default="y")
                if choice not in ("y", "n"):
                    self.ui.error("Enter Y or N.")
            if choice == "n":
                break

    def log_game(self):
        log_entry = {
            "game_number": self.game_num,
            "dealer": {
                "initial_hand": [str(card) for card in self.dealer.hands[0].cards[:1]] + ["Hidden"],
                "final_hand": [str(card) for card in self.dealer.hands[0].cards],
                "final_value": self.dealer.hands[0].calculate_value()
            },
            "players": []
        }

        for player in self.seats:
            player_log = {
                "name": player.name,
                "bet": player.current_bet,
                "insurance_bet": getattr(player, 'insurance_bet', 0),
                "actions": player.actions,
                "hands": [
                    {
                        "final_hand": [str(card) for card in hand.cards],
                        "final_value": hand.calculate_value(),
                        "bet": player.hand_stake(i),
                        **({"side_bets": {k: {"bet": amt, "result": (hand.side_results.get(k) or (None,))[0],
                                              "won": (hand.side_results.get(k) or (0, 0, 0))[2]}
                                          for k, amt in hand.side_bets.items()}} if hand.side_bets else {}),
                    }
                    for i, hand in enumerate(player.hands)
                ],
                "results": player.results,
                "balance": player.balance
            }
            log_entry["players"].append(player_log)

        self.log_entries.append(log_entry)
        # rewriting the whole file each round gets slow over long training runs, so batch it there
        if not TRAIN_MODE or len(self.log_entries) % 1000 == 0:
            self.flush_log()

    def flush_log(self) -> None:
        if not self.log_enabled or not self.log_entries:
            return
        with open(self.log_file, "w") as file:
            json.dump(self.log_entries, file, indent=4)

    def check_shoe(self, force: bool = False):
        hands = len(self.players) * self.max_hands + len(self.remotes) + len(self.bots) + 1
        if len(self.shoe) < hands * 3 or force:
            self.ui.log("[magenta]Shuffling a fresh shoe…[/]")
            self.shoe = Shoe(self.num_decks)
            self.shoe.shuffle()

    def print_stats(self) -> None:
        self.ui.show_info(f"Session Stats — Round {self.game_num}", stats_table(self))

    def save_models(self) -> None:
        for bot in self.bots:
            if isinstance(bot, TrainableBot):
                bot.save(model_path(bot.name), log=self.ui.log)

    def end_game(self):
        self.phase = "over"
        self.ui.set_active(None)
        self.flush_log()

        self.save_models()

        if self.plugin_mode:
            # the casino takes the terminal straight back, so the summary has to be shown in our UI
            self.ui.set_overlay(f"Session Summary — {self.game_num} rounds", stats_table(self))
            reason = f"[yellow]{esc(self.leave_reason)}.[/]  " if self.leave_reason else ""
            self.ui.wait_key(f"{reason}Press any key to return to the casino")
            self.ui.clear_overlay()
            self.ui.stop()
            return

        saved_msg = None
        if not TRAIN_MODE:
            self.ui.set_overlay(f"Session Summary — {self.game_num} rounds", stats_table(self))
            choice = None
            while choice not in ("y", "n"):
                choice = self.ui.choose("Save this game?", [("y", "y", "Save"), ("n", "n", "Don't save")])
                if choice not in ("y", "n"):
                    self.ui.error("Enter Y or N.")

            if choice == "y":
                default_name = f"save_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
                save_name = self.ui.ask("Save name", default=default_name)
                saved_msg = self.save_game(save_name)
                self.ui.wait_key(f"[green]{saved_msg}[/]  —  press any key to exit")

        self.ui.clear_overlay()
        self.ui.stop()

        self.ui.print_after(stats_table(self))
        if saved_msg:
            self.ui.print_after(f"[green]{saved_msg}[/]")

        global SHOW_GRAPH
        if SHOW_GRAPH: parse_log_and_plot(self.log_file, log=self.ui.print_after)

    def _settled_balance(self, player: Player):
        '''Balance with any bet placed this round still counted — while betting, the round hasn't been played.'''
        if self.phase != "betting":
            return player.balance
        return player.balance + sum(player.hand_bets) + player.side_bets_staked()

    def _rounds_completed(self) -> int:
        return self.game_num - 1 if self.phase == "betting" else self.game_num

    def rules(self) -> List[tuple]:
        '''The table's rules as (rule, detail) rows, from the current settings.'''
        decks = f"{self.num_decks} deck{'s' if self.num_decks != 1 else ''}"
        splits = "no limit" if self.split_limit == -1 else f"up to {self.split_limit} time{'s' if self.split_limit != 1 else ''}"
        table = [("Table", f"{self.table_name} · bets {self.table_limits()}")] if self.table_name else []
        return table + [
            ("Goal", "Get closer to 21 than the dealer without going over"),
            ("Shoe", f"{decks}, reshuffled near the end"),
            ("Blackjack", "An Ace and a ten-card on your first two cards pays 3:2"),
            ("Wins / pushes", "Other wins pay 1:1; a tie returns your bet"),
            ("Dealer", "Stands on all 17s; with an Ace or ten showing, checks for blackjack first"),
            ("Double", "On any first two cards" + ("; also after splitting" if self.allow_double_after_split
                                                     else "; not after splitting")),
            ("Split", f"Two cards of the same rank, {splits}. 21 after a split pays 1:1"),
            ("Insurance", "Up to half your total bet when the dealer shows an Ace; pays 2:1" if self.allow_insurance
             else "Not offered"),
        ] + ([("Hands", f"Play up to {self.max_hands} hands at once, each with its own bet")]
             if self.max_hands > 1 else []) + [
            (SIDE_BETS[key]["label"], f"{money(lo)}–{money(hi)} per hand; {SIDE_BETS[key]['about']}. "
                                      f"{paytable(key)}. Settled on the deal")
            for key, (lo, hi) in self.side_bets.items()
        ]

    def cash_out_balance(self, player: Player) -> float:
        '''
        What a player walks away with if play stops right now (e.g. Ctrl-C at the casino): bets placed
        for a round that hasn't been dealt are returned; a hand already in play is forfeited.
        '''
        return max(0.0, float(self._settled_balance(player)))

    def refund_unplayed_bets(self) -> None:
        '''Quitting mid-betting: hand back bets for a round that will never be dealt.'''
        if self.phase != "betting":
            return
        for player in self.seats:
            player.balance = self._settled_balance(player)
            player.current_bet, player.hand_bets, player.hands = 0, [], [Hand()]
        self.game_num = self._rounds_completed()

    def save_game(self, save_name: str) -> str:
        save_name = save_name.strip().replace(".json", "")
        SAVES_DIR.mkdir(exist_ok=True)
        save_path = str(SAVES_DIR / f"{save_name}.json")

        save_data = {
            "saved_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "rounds_played": self._rounds_completed(),
            "players": [{"name": p.name, "balance": self._settled_balance(p)} for p in self.players],
            "bots": [],
            "balance_history": self.balance_history
        }

        for bot in self.bots:
            if isinstance(bot, TrainableBot):
                bot_entry = {"name": bot.name, "strategy": "ai-nn", "balance": self._settled_balance(bot),
                             "epsilon": bot.epsilon}
            else:
                bot_entry = {"name": bot.name, "strategy": bot.strategy, "balance": self._settled_balance(bot)}
            save_data["bots"].append(bot_entry)

        with open(save_path, 'w') as f:
            json.dump(save_data, f, indent=4)

        msg = f"Saved to {rel(save_path)} — load with: python3 play_blackjack.py --load {save_name}"
        self.ui.log(f"[green]{esc(msg)}[/]")
        return msg

    def parse_command(self, command: str):
        parts = command.split()
        if not parts:
            self.ui.error("Empty command — run /help for a list of commands.")
            return
        name = parts[0].lower()

        if self.plugin_mode:
            if name in ("leave", "exit", "quit"):
                self.refund_unplayed_bets()
                raise LeaveTable()
            if name in CASINO_DISABLED:
                self.ui.error(f"/{name} isn't available at the casino.")
                return

        if name == 'help':
            if self.plugin_mode:
                from rich.console import Group
                from rich.text import Text
                self.ui.show_info("Rules & Commands", Group(
                    Text("Table rules", "bold gold1"), key_value_table(self.rules()),
                    Text(""), Text("Commands", "bold gold1"), key_value_table(PLUGIN_COMMANDS)))
            else:
                self.ui.show_info("Commands", key_value_table(COMMANDS))

        elif name == 'exit':
            self.refund_unplayed_bets()
            self.end_game()
            raise QuitGame()

        elif name == 'stats':
            self.print_stats()

        elif name == 'graph':
            parse_log_and_plot(self.log_file, block=False, log=self.ui.error)

        elif name == 'editbalance':
            if len(parts) < 3:
                self.ui.error("Usage: /editbalance [player name] [new balance]")
                return
            new_balance_str = parts[-1]
            player_name = ' '.join(parts[1:-1])
            target_player = next((p for p in self.seats if p.name.lower() == player_name.lower()), None)
            if target_player is None:
                self.ui.error(f"Player '{player_name}' not found.")
                return
            try:
                new_balance = float(new_balance_str)
            except ValueError:
                self.ui.error("Invalid balance — must be a number.")
                return
            if new_balance < 0:
                self.ui.error("Balance cannot be negative.")
                return
            old_balance = target_player.balance
            target_player.balance = new_balance
            self.ui.log(f"[magenta]{esc(target_player.name)}: {money(old_balance)} → {money(new_balance)}[/]")

        elif name == 'showbalance':
            rows = [(esc(p.name), f"[green]{money(p.balance)}[/]") for p in self.seats]
            self.ui.show_info("Balances", key_value_table(rows, key_style="bold"))

        elif name == 'shuffle':
            self.check_shoe(force=True)

        elif name == 'godmode':
            global GOD_MODE
            if parts[-1] == "on":
                GOD_MODE = True
                self.ui.log("[magenta]GOD MODE ON[/]")
            elif parts[-1] == "off":
                GOD_MODE = False
                self.ui.log("[magenta]GOD MODE OFF[/]")

        elif name == 'save':
            split = command.split(maxsplit=1)
            save_name = split[1].strip() if len(split) > 1 else f"save_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
            self.save_game(save_name)

        elif name == 'load':
            self.ui.error("To load a save: python3 play_blackjack.py --load <save name>")

        else:
            self.ui.error("Unknown command — run /help for a list of commands.")


PLAY_ACTIONS = ["hit", "stand", "double"]
BET_MULTIPLIERS = [1, 2, 4, 6, 8]   # bet sizes the NN bot can pick, in units of default_bet
MODEL_ARCH = "v5"                    # bump when the network shapes or state features change


class QNetwork(nn.Module):
    '''Small MLP: state -> one Q-value per action.'''

    def __init__(self, state_size: int, action_size: int, hidden=(64, 32)):
        super().__init__()
        layers, prev = [], state_size
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers.append(nn.Linear(prev, action_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _masked_argmax(q_values: torch.Tensor, valid: List[bool]) -> int:
    q = q_values.clone()
    q[~torch.tensor(valid)] = -float("inf")
    return int(torch.argmax(q).item())


class TrainableBot(Player):
    '''
    Q-learning bot with two networks:

      play network  [hand total/21, soft hand, can double, dealer upcard/11] -> Q(hit, stand, double)
      bet network   [true count/10, shoe penetration]                        -> Q(bet 1x, 2x, 4x, 6x, 8x)

    Play rewards are in units of the hand's stake (doubling counts double). Bet rewards are the
    round's net result in units of default_bet, so the bet network learns expected profit per bet size.
    '''

    PLAY_FEATURES = 4
    BET_FEATURES = 2

    def __init__(self, name, balance, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
                 batch_size=64, target_sync=250, updates_per_round=4):
        super().__init__(name, balance)
        self.q_network = QNetwork(self.PLAY_FEATURES, len(PLAY_ACTIONS), hidden=(64, 32))
        self.target_network = QNetwork(self.PLAY_FEATURES, len(PLAY_ACTIONS), hidden=(64, 32))
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=1e-3)

        self.bet_network = QNetwork(self.BET_FEATURES, len(BET_MULTIPLIERS), hidden=(32, 16))
        self.bet_optimizer = optim.Adam(self.bet_network.parameters(), lr=1e-3)

        self.criterion = nn.SmoothL1Loss()
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.gamma = 1.0          # episodes are a few steps long and only the end pays out: no discounting
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.updates_per_round = updates_per_round
        self.train_steps = 0

        self.memory = deque(maxlen=50_000)       # (state, action_idx, reward, next_state, done)
        self.bet_memory = deque(maxlen=20_000)   # (state, multiplier_idx, reward)
        self.trajectory = []                     # this round's (state, action_idx) decisions
        self.doubled = False
        self.bet_state = None
        self.bet_action = None

    # ── state ────────────────────────────────────────────────────────────────
    def get_state(self, hand: Hand, dealer_visible_card: str, can_double: bool) -> np.ndarray:
        total, soft = hand_total(hand)
        return np.array([total / 21.0, float(soft), float(can_double),
                         get_card_value(dealer_visible_card) / 11.0], dtype=np.float32)

    @staticmethod
    def get_bet_state(shoe: Shoe) -> np.ndarray:
        return np.array([max(-1.0, min(1.0, shoe.true_count() / 10.0)), shoe.penetration()], dtype=np.float32)

    # ── decisions ────────────────────────────────────────────────────────────
    def choose_action(self, state: np.ndarray) -> int:
        valid = [True, True, bool(state[2])]
        with torch.no_grad():
            q = self.q_network(torch.from_numpy(state))
        self.last_q, self.last_valid = q.tolist(), valid
        self.last_explored = random.random() < self.epsilon
        if self.last_explored:
            return random.choice([i for i, ok in enumerate(valid) if ok])
        return _masked_argmax(q, valid)

    def choose_bet(self, shoe: Shoe, base_bet) -> float:
        '''Pick a bet size from the count. Falls back to whatever is left if below one unit.'''
        self.bet_state = self.bet_action = None
        if self.balance < base_bet:
            self.brain["bet"] = {"kind": "nn", "all_in": True, "bet": self.balance}
            return self.balance
        valid = [m * base_bet <= self.balance for m in BET_MULTIPLIERS]
        state = self.get_bet_state(shoe)
        with torch.no_grad():
            q = self.bet_network(torch.from_numpy(state))
        explored = random.random() < self.epsilon
        if explored:
            idx = random.choice([i for i, ok in enumerate(valid) if ok])
        else:
            idx = _masked_argmax(q, valid)
        self.bet_state, self.bet_action = state, idx
        self.brain["bet"] = {"kind": "nn", "tc": shoe.true_count(), "dealt": shoe.penetration(),
                             "q": q.tolist(), "valid": valid, "choice": idx, "explored": explored,
                             "mults": BET_MULTIPLIERS, "bet": BET_MULTIPLIERS[idx] * base_bet}
        return BET_MULTIPLIERS[idx] * base_bet

    # ── play ─────────────────────────────────────────────────────────────────
    def play_turn(self, shoe, dealer_visible_card, deal_delay: int, ui=None):
        ui = ui or NULL_UI
        name = f"[cyan]{esc(self.name)}[/]"
        self.trajectory = []
        self.doubled = False

        hand = self.hands[0]  # the NN bot never splits
        ui.set_active(self, 0)
        ui.pause(deal_delay / 2)
        while not hand.is_blackjack() and not hand.is_busted() and hand.calculate_value() < 21:
            stake = self.hand_bets[0] if self.hand_bets else self.current_bet
            can_double = hand.num_cards() == 2 and self.balance >= stake
            state = self.get_state(hand, dealer_visible_card, can_double)
            label = hand_label(hand)
            idx = self.choose_action(state)
            self.trajectory.append((state, idx))
            action = PLAY_ACTIONS[idx]
            self.brain["plays"].append({"hand": label, "up": dealer_visible_card.split(" ")[0], "action": action,
                                        "q": dict(zip(PLAY_ACTIONS, self.last_q)),
                                        "valid": dict(zip(PLAY_ACTIONS, self.last_valid)),
                                        "explored": self.last_explored, "epsilon": self.epsilon})
            tag = f"  [grey50]ε {self.epsilon:.3f}[/]"

            if action == "hit":
                card = shoe.draw_card()
                hand.add_card(card)
                ui.log(f"{name} hits → {card_markup(card)}  ({hand_label(hand)}){tag}")
                ui.pause(deal_delay)
            elif action == "stand":
                ui.log(f"{name} stands on {hand_label(hand)}{tag}")
                ui.pause(deal_delay / 2)
                break
            else:  # double
                self.balance -= stake
                self.hand_bets[0] = stake * 2
                self.doubled = hand.doubled = True
                card = shoe.draw_card()
                hand.add_card(card)
                ui.log(f"{name} [gold1]doubles[/] → {card_markup(card)}  ({hand_label(hand)}){tag}")
                ui.pause(deal_delay)
                break
        if hand.is_busted():
            ui.log(f"{name} [red]busts[/] with {hand.calculate_value()}")

    # ── learning ─────────────────────────────────────────────────────────────
    def learn_from_round(self, result: str, net_change: float, base_bet: float) -> None:
        '''Credit the round's outcome to every decision that led to it, then train both networks.'''
        outcome = {"blackjack": 1.5, "win": 1.0, "push": 0.0, "lose": -1.0, "busted": -1.0}.get(result, 0.0)
        if self.doubled:
            outcome *= 2
        for t, (state, idx) in enumerate(self.trajectory):
            if t == len(self.trajectory) - 1:
                self.memory.append((state, idx, outcome, state, True))    # final decision gets the payout
            else:
                self.memory.append((state, idx, 0.0, self.trajectory[t + 1][0], False))
        self.trajectory = []
        self.doubled = False     # a round can end before the bot acts (dealer blackjack)

        if self.bet_state is not None and base_bet:
            self.bet_memory.append((self.bet_state, self.bet_action, net_change / base_bet))
            self.bet_state = self.bet_action = None

        for _ in range(self.updates_per_round):
            self.replay()
            self.replay_bets()
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

    def replay(self) -> None:
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states = torch.from_numpy(np.stack([b[0] for b in batch]))
        actions = torch.tensor([b[1] for b in batch])
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.stack([b[3] for b in batch]))
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states)
            next_q[next_states[:, 2] < 0.5, 2] = -float("inf")   # can't double after a hit
            target = rewards + self.gamma * next_q.max(dim=1).values * (1 - dones)

        loss = self.criterion(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_sync == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def replay_bets(self) -> None:
        if len(self.bet_memory) < self.batch_size:
            return
        batch = random.sample(self.bet_memory, self.batch_size)
        states = torch.from_numpy(np.stack([b[0] for b in batch]))
        actions = torch.tensor([b[1] for b in batch])
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        q = self.bet_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.criterion(q, rewards)   # one-step: each bet's value is just its round result
        self.bet_optimizer.zero_grad()
        loss.backward()
        self.bet_optimizer.step()

    # ── persistence ──────────────────────────────────────────────────────────
    def save(self, file_path: str, log=None) -> None:
        torch.save({
            "arch": MODEL_ARCH,
            "play_state_dict": self.q_network.state_dict(),
            "play_optimizer": self.optimizer.state_dict(),
            "bet_state_dict": self.bet_network.state_dict(),
            "bet_optimizer": self.bet_optimizer.state_dict(),
            "additional_data": {"epsilon": self.epsilon, "train_steps": self.train_steps},
        }, file_path)
        if log:
            log(f"[grey50]Model saved to {esc(rel(file_path))}[/]")

    def load(self, file_path: str, log=None) -> dict:
        '''Load a checkpoint. Raises FileNotFoundError, or ValueError for an older architecture.'''
        checkpoint = torch.load(file_path)
        if checkpoint.get("arch") != MODEL_ARCH:
            raise ValueError(f"{file_path} is from an older model version")
        self.q_network.load_state_dict(checkpoint["play_state_dict"])
        self.target_network.load_state_dict(checkpoint["play_state_dict"])
        self.optimizer.load_state_dict(checkpoint["play_optimizer"])
        self.bet_network.load_state_dict(checkpoint["bet_state_dict"])
        self.bet_optimizer.load_state_dict(checkpoint["bet_optimizer"])
        extra = checkpoint.get("additional_data", {})
        self.train_steps = extra.get("train_steps", 0)
        if log:
            log(f"[grey50]Model loaded from {esc(rel(file_path))}[/]")
        return extra


#== Functions ==#

def rel(path) -> str:
    '''A path as shown to the player: relative to the game folder when it's inside it.'''
    try:
        return str(Path(path).resolve().relative_to(HERE))
    except ValueError:
        return str(path)


def game_version() -> str:
    '''The release version, read from PLUGIN_META in plugin.py (the single source of truth).'''
    import ast
    try:
        tree = ast.parse((HERE / "plugin.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PLUGIN_META" for t in node.targets):
                # just the version: other fields needn't be literals (e.g. "trophies": TROPHIES)
                for key, value in zip(node.value.keys, node.value.values):
                    if isinstance(key, ast.Constant) and key.value == "version":
                        return str(ast.literal_eval(value))
    except (OSError, SyntaxError, ValueError, KeyError):
        pass
    return "?"


def model_path(bot_name: str) -> str:
    return str(MODELS_DIR / f"{bot_name.replace(' ', '_')}_model.pth")


def new_log_file() -> str:
    '''Path for this session's log (created now if logging is on).'''
    if not LOG_GAME:
        return str(LOGS_DIR / "session_NULL.json")
    LOGS_DIR.mkdir(exist_ok=True)
    log_file = LOGS_DIR / f'session_{datetime.now().strftime("%Y-%m-%d_%H%M%S")}.json'
    log_file.write_text("[]")
    return str(log_file)


def get_card_value(card_str: str) -> int:
    rank = card_str.split(" ")[0]
    if rank in ["Jack", "Queen", "King"]:
        return 10
    elif rank == "Ace":
        return 11
    else:
        return int(rank)


def parse_log_and_plot(log_file, block=True, log=print):
    try:
        with open(log_file, 'r') as file:
            logs = json.load(file)
    except FileNotFoundError:
        log(f"Log file {log_file} not found.")
        return
    except json.JSONDecodeError:
        log(f"Failed to parse log file {log_file}.")
        return

    with open(SETTINGS_FILE, 'r') as file:
        settings = json.load(file)

    try:
        init_bal = settings["init_balance"]
        player_balances = {}
        players = logs[0].get("players", [])
        for player in players:
            name = player.get("name")
            player_balances[name] = [(0, init_bal)]

        for round_number, entry in enumerate(logs, start=1):
            players = entry.get("players", [])
            for player in players:
                name = player.get("name")
                balance = player.get("balance")
                if name and balance is not None:
                    if name not in player_balances:
                        player_balances[name] = []
                    if round_number == 0:
                        player_balances[name].append((0, init_bal))
                    else:
                        player_balances[name].append((round_number, balance))

        import matplotlib.pyplot as plt   # imported here: it adds ~0.2s to startup
        plt.figure(figsize=(10, 6))
        for player, rounds_and_balances in player_balances.items():
            rounds, balances = zip(*rounds_and_balances)
            plt.plot(rounds, balances, marker='o', linestyle='-', label=player)

        plt.title("Player Balances Over Rounds")
        plt.xlabel("Round Number")
        plt.ylabel("Balance")
        plt.grid(True)
        plt.legend()
        plt.show(block=block)
        if not block:
            plt.pause(0.001)  # let the window draw without blocking the game
    except IndexError:
        log("Cannot create graph — no data yet.")


def settings_summary(settings: dict) -> str:
    bots = ", ".join(f"{esc(b['name'])} [grey50]({esc(b['strategy'])})[/]" for b in settings.get("bots", [])) or "none"
    decks = settings["num_decks"]
    return (f"{decks} deck{'s' if decks != 1 else ''} · start {money(settings['init_balance'])} · "
            f"bot bet {money(settings['default_bet'])} · deal {settings['deal_delay']:g}s\nBots: {bots}")


def apply_settings(settings: dict) -> None:
    global SHOW_OUTPUT, LOG_GAME, SHOW_GRAPH, DEFAULT_BET
    SHOW_OUTPUT = bool(settings["show_output"])
    LOG_GAME = bool(settings["log_game"])
    SHOW_GRAPH = bool(settings["show_graph"])
    DEFAULT_BET = settings["default_bet"]


def open_settings(ui, settings: dict) -> None:
    if edit_settings(ui, settings, SETTINGS_FIELDS, BOT_STRATEGIES):
        with open(SETTINGS_FILE, 'w') as file:
            json.dump(settings, file, indent=4)
        ui.log(f"[green]Settings saved to {SETTINGS_FILE}[/]")
    ui.splash_info = settings_summary(settings)
    ui.refresh()


def bot_names(settings: Optional[dict]) -> set:
    return {b.get("name", "").lower() for b in (settings or {}).get("bots", [])}


def ask_player_names(ui, settings: Optional[dict] = None) -> List[str]:
    players = []
    if settings is not None:
        ui.splash_info = settings_summary(settings)
    while True:
        hint = "Enter to start" if players else "at least one player needed"
        if settings is not None:
            hint += " · Tab or /settings for settings"
        name = ui.ask(f"[bold]Player {len(players) + 1}[/] name ([grey62]{hint}[/])",
                      hotkeys={"tab": "/settings"} if settings is not None else None).strip()
        if name.lower() == "/settings" and settings is not None:
            open_settings(ui, settings)
            # a bot added or renamed in settings may now share a name with someone already seated
            clashes = [p for p in players if p.lower() in bot_names(settings)]
            if clashes:
                players = [p for p in players if p not in clashes]
                ui.set_splash_names(players)
                ui.error(f"{', '.join(clashes)} now matches a bot's name — enter a different name.")
            continue
        if not name or name.lower() == "done":
            if players:
                return players
            ui.error("Must have at least one player.")
        elif name.lower() in (p.lower() for p in players):
            ui.error(f"'{name}' is already at the table.")
        elif name.lower() in bot_names(settings):
            ui.error(f"'{name}' is a bot's name — pick another (stats are kept by name).")
        else:
            players.append(name)
            ui.add_splash_name(name)


def make_ui(train_mode: bool, show_output: bool):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return HeadlessUI(verbose=show_output or not train_mode, progress=train_mode)
    if train_mode and not show_output:
        return HeadlessUI(verbose=False, progress=True)
    return RichUI()


#== Terminal Casino ==#
def apply_table_rules(settings: dict, rules: dict) -> dict:
    '''
    Settings for one casino visit: this folder's game_settings.json with the table's rules on top
    (the rules declared in plugin.py's PLUGIN_META["rules"]). Returns a copy; nothing is written back.
    '''
    merged = dict(settings)
    if "num_decks" in rules:
        merged["num_decks"] = int(rules["num_decks"])
    if "allow_double_after_split" in rules:
        merged["allow_double_after_split"] = bool(rules["allow_double_after_split"])
    if "allow_insurance" in rules:
        merged["allow_insurance"] = bool(rules["allow_insurance"])
    if "split_limit" in rules:
        merged["split_limit"] = -1 if rules["split_limit"] == "unlimited" else int(rules["split_limit"])
    if "max_hands" in rules:
        merged["max_hands"] = int(rules["max_hands"])
    for key in SIDE_BETS:
        if key in rules:
            merged[key] = bool(rules[key])
        for bound in ("min", "max"):
            if f"{key}_{bound}" in rules:
                merged[f"{key}_{bound}"] = int(rules[f"{key}_{bound}"])
    return merged


def table_options(settings: dict) -> dict:
    '''BlackjackGame keyword arguments for multi-hand and the side bets switched on in `settings`.'''
    return {
        "max_hands": int(settings.get("max_hands", 1)),
        "side_bets": {key: side_bet_limits(settings, key) for key in SIDE_BETS if settings.get(key, False)},
    }


def casino_features(table: Optional[dict]) -> list:
    '''What the casino understands (GAME_SPEC §3.2, casino 1.4+): [] from an older casino or standalone.'''
    casino = (table or {}).get("casino") or {}
    return list(casino.get("features") or []) if isinstance(casino, dict) else []


def play_as_plugin(player_name: str, balance: float, table: Optional[dict] = None, remote=None):
    '''
    Run one visit to the table for Terminal Casino and return the player's balance when they leave.
    One human seat plus any remote players the casino seats (`remote`, GAME_SPEC §3.6), no bots.
    Remote players settle through remote.settle at the end of each round. Rules come from this folder's game_settings.json, overridden for this visit
    by the casino table's rules; the table's min/max bet are enforced. Never exits the process, and
    always gives the terminal back.

    Returns the balance as a float, or {"balance", "trophies"} when the casino lists "trophies" in
    table["casino"]["features"] (GAME_SPEC §3.8): the ids the player earned this visit.
    '''
    global PLUGIN_MODE, TRAIN_MODE, GOD_MODE, SHOW_GRAPH
    trophies = "trophies" in casino_features(table)

    def result(game, amount):
        amount = max(0.0, float(amount))
        if not trophies:
            return amount
        return {"balance": amount, "trophies": list(game.players[0].trophies) if game is not None else []}

    with open(SETTINGS_FILE, 'r') as file:
        settings = json.load(file)
    settings = apply_table_rules(settings, (table or {}).get("rules") or {})
    apply_settings(settings)
    PLUGIN_MODE, TRAIN_MODE, GOD_MODE, SHOW_GRAPH = True, False, False, False   # fresh state every visit

    ui = make_ui(train_mode=False, show_output=True)
    ui.animate = bool(settings.get("animate_cards", True))
    game = None
    try:
        ui.start()
        game = BlackjackGame(
            num_decks=settings['num_decks'],
            player_names=[player_name],
            bot_info=[],
            starting_balance=float(balance),
            log_file=new_log_file(),
            deal_delay=settings['deal_delay'],
            allow_double_after_split=settings.get('allow_double_after_split', True),
            split_limit=settings.get('split_limit', 1),
            allow_insurance=settings.get('allow_insurance', True),
            ui=ui,
            remote=remote,
            **table_options(settings),
        )
        if table is not None:
            game.table_name = table.get("name") or "Blackjack"
            game.min_bet = float(table["min_bet"]) if table.get("min_bet") is not None else None
            game.max_bet = float(table["max_bet"]) if table.get("max_bet") is not None else None
        game.play_game()
        return result(game, game.players[0].balance)
    except (KeyboardInterrupt, EOFError):
        # Ctrl-C means "leave now": keep winnings so far instead of letting the casino roll back
        if game is None:
            return result(None, balance)
        game.flush_log()
        return result(game, game.cash_out_balance(game.players[0]))
    finally:
        ui.stop()
        PLUGIN_MODE = False


#== Main ==#
def main() -> int:
    '''Standalone entry point. Returns the process exit code (never calls sys.exit itself).'''
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action='store_true', help="Train AI mode — no player interaction")
    parser.add_argument("--load", type=str, default=None, help="Load a saved game by save name")
    parser.add_argument("--train-counter", type=int, nargs="?", const=8000, default=None, metavar="STEPS",
                        help="Train the card-counting LSTM on simulated shoes (default 8000 steps)")
    args = parser.parse_args()

    if args.train_counter is not None:
        MODELS_DIR.mkdir(exist_ok=True)
        print(f"Training the card-counting LSTM for {args.train_counter:,} steps on simulated shoes…")
        model = train_counter(steps=args.train_counter)
        save_counter(model, COUNTER_MODEL_PATH)
        print("Average true-count error by shoe size (lower is better):")
        for decks in (1, 2, 6, 8):
            print(f"  {decks} deck{'s' if decks > 1 else ' '}: {evaluate_counter(model, shoes=20, decks=decks):.2f}")
        print(f"Saved to {rel(COUNTER_MODEL_PATH)}")
        return 0

    with open(SETTINGS_FILE, 'r') as file:
        settings = json.load(file)

    global SHOW_GRAPH, TRAIN_MODE
    apply_settings(settings)
    TRAIN_MODE = args.train

    ui = make_ui(TRAIN_MODE, SHOW_OUTPUT)
    ui.version = f"v{game_version()}"

    if TRAIN_MODE and not settings.get('bots'):
        print("Train mode requires at least one bot configured in game_settings.json.")
        return 1

    save_data = None
    if args.load:
        save_name = args.load.replace(".json", "")
        save_path = str(SAVES_DIR / f"{save_name}.json")
        try:
            with open(save_path, 'r') as f:
                save_data = json.load(f)
            ui.log(f"[green]Loaded save: {esc(save_name)}[/]")
        except FileNotFoundError:
            print(f"Save file '{rel(save_path)}' not found.")
            return 1

    bj_game = None
    try:
        ui.start()

        if save_data:
            players = [p["name"] for p in save_data["players"]]
            clashes = [p for p in players if p.lower() in bot_names(settings)]
            if clashes:
                ui.stop()
                print(f"Can't load: player {', '.join(clashes)} has the same name as a bot in {SETTINGS_FILE}. "
                      "Rename the bot in settings first.")
                return 1
        elif TRAIN_MODE:
            players = []
        else:
            players = ask_player_names(ui, settings)

        apply_settings(settings)  # pick up anything changed in the settings editor
        if SHOW_GRAPH and not LOG_GAME:
            ui.log("[yellow]Balance graph needs game logging on — graph will be skipped.[/]")
            SHOW_GRAPH = False

        log_file = new_log_file()

        ui.animate = bool(settings.get("animate_cards", True)) and not TRAIN_MODE
        bj_game = BlackjackGame(
            num_decks=settings['num_decks'],
            player_names=players,
            bot_info=settings['bots'],
            starting_balance=settings['init_balance'],
            log_file=log_file,
            deal_delay=settings['deal_delay'],
            allow_double_after_split=settings.get('allow_double_after_split', True),
            split_limit=settings.get('split_limit', 1),
            allow_insurance=settings.get('allow_insurance', True),
            save_data=save_data,
            ui=ui,
            counter_max_spread=int(settings.get("counter", {}).get("max_spread", 8)),
            **table_options(settings),
        )

        if TRAIN_MODE:
            rounds = int(settings.get("train_param", {}).get("rounds", 60000))
            bj_game.prepare_training(rounds)
            ui.log(f"[bold]Training for {rounds:,} rounds[/] (deal delay off)")

        bj_game.play_game()
    except QuitGame:
        pass
    except (KeyboardInterrupt, EOFError):
        ui.stop()
        if TRAIN_MODE and bj_game is not None:
            bj_game.flush_log()
            bj_game.save_models()
            print(f"\nTraining stopped after {bj_game.game_num:,} rounds — models saved.")
        else:
            print("\nGame interrupted — progress since the last save was not kept.")
        return 130
    finally:
        ui.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
