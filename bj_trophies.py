'''
Blackjack's own trophies for Terminal Casino (GAME_SPEC §3.8).

Pure and cheap: plugin.py imports TROPHIES for PLUGIN_META, and the game calls round_trophies()
once per seat at the end of every round. Every trophy comes from cards everyone at the table saw,
none depends on the stakes, and each can be earned within one visit (nothing is saved between visits).
Ids are permanent: never rename or reuse one.
'''

TROPHIES = [
    {"id": "natural", "name": "Natural", "desc": "Get a blackjack"},
    {"id": "five_card_charlie", "name": "Five-Card Charlie", "desc": "Win a hand with five or more cards"},
    {"id": "clean_sweep", "name": "Clean Sweep", "desc": "Split, then win every hand of the split"},
    {"id": "soft_double", "name": "Soft Touch", "desc": "Double down on a soft hand and win"},
    {"id": "photo_finish", "name": "Photo Finish", "desc": "Beat the dealer's 20 with 21"},
    {"id": "hot_streak", "name": "Hot Streak", "desc": "Win 5 hands in a row (pushes don't break it)"},
    {"id": "side_bet_hit", "name": "Long Shot", "desc": "Win a Perfect Pairs or 21+3 side bet"},
    {"id": "bust_machine", "name": "Bust Machine", "desc": "Play 5 rounds in a row where the dealer busts",
     "secret": True},
]
TROPHY_NAMES = {t["id"]: t["name"] for t in TROPHIES}

STREAK = 5          # hands in a row for hot_streak
DEALER_BUSTS = 5    # rounds in a row for bust_machine
WINS = ("win", "blackjack")


def new_state() -> dict:
    '''Per-seat streak counters, kept for one visit.'''
    return {"streak": 0, "dealer_busts": 0}


def round_trophies(hands: list, dealer_total: int, dealer_busted: bool, state: dict) -> list:
    '''
    The trophies one seat earned in a finished round, in TROPHIES order. `hands` are that seat's hands
    as dicts: cards (count), total, natural, soft_double, split, spot, result, side_won (bool). `state`
    (from new_state) carries the streaks between rounds and is updated in place.
    '''
    earned = set()
    for h in hands:
        won = h["result"] in WINS
        if h["natural"]:
            earned.add("natural")
        if won and h["cards"] >= 5:
            earned.add("five_card_charlie")
        if won and h["soft_double"]:
            earned.add("soft_double")
        if won and h["total"] == 21 and not dealer_busted and dealer_total == 20:
            earned.add("photo_finish")
        if h.get("side_won"):
            earned.add("side_bet_hit")
        if won:
            state["streak"] += 1
            if state["streak"] >= STREAK:
                earned.add("hot_streak")
        elif h["result"] in ("lose", "busted"):
            state["streak"] = 0

    spots: dict = {}
    for h in hands:
        if h["split"]:
            spots.setdefault(h["spot"], []).append(h["result"])
    if any(len(results) >= 2 and all(r == "win" for r in results) for results in spots.values()):
        earned.add("clean_sweep")

    if hands:
        state["dealer_busts"] = state["dealer_busts"] + 1 if dealer_busted else 0
        if state["dealer_busts"] >= DEALER_BUSTS:
            earned.add("bust_machine")
    return [t["id"] for t in TROPHIES if t["id"] in earned]
