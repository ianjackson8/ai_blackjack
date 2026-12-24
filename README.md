# AI Blackjack
## Play Blackjack in terminal
Run the program
```
python3 play_blackjack.py
```

### Controls
The game runs as a full-screen terminal UI with card art, a pile of casino chips for every bet (the bigger the bet, the bigger the pile; colours run red → green → black → purple → orange as bets grow) that animates as bets go in, winnings get paid and losing bets get swept away, a live table, and a side panel (on terminals 100+ columns wide) with:

- **Scoreboard** — seats ranked by net result, balance sparkline, win %, current streak, biggest win of the session
- **Bot Brains** — why each bot did what it did: the NN bot's Q-values for its bet and each hit/stand/double (and when it explored at random), Count Bot's live count, LSTM vs. real true count, tens+aces left and bet ramp, and the book/basic-strategy play for rule bots
- **Table Talk** — the log of every action, under the brains when there's room; `Tab` switches to a full-height log and back

| Key | Action |
| --- | --- |
| `H` / `1` | Hit |
| `S` / `2` | Stand |
| `D` / `3` | Double (only shown when allowed) |
| `P` / `4` | Split (only shown when allowed) |
| `Enter` | Accept the default: repeat your last bet, deal the next round |
| `Esc` | Clear the text you're typing |
| `Tab` | Switch the side panel between scoreboard/brains and the full log (works while bots play) |
| `Ctrl-C` | Quit immediately |

At the bet prompt, type an amount (`0` to sit out a round) or a `/command`.

### Multi-hand and side bets
Both are off by default; switch them on in the settings (or per table at the casino).

- **Multi-hand** (`max_hands` 2–3): you're asked for a bet on each hand in turn; `0` on a later hand plays the ones you've bet so far, and `Enter` repeats last round's bet for that hand. All your hands are dealt and played against one dealer, left to right, and each can be doubled and split on its own (the split limit is per hand). Bots always play one hand.
- **Side bets**, asked for after your main bets. The amount goes on each of your hands, and `Enter` repeats last round's. They're settled straight after the deal, before insurance and before anyone acts, so they pay even if the dealer has blackjack.

  | Side bet | Wins when | Pays |
  | --- | --- | --- |
  | Perfect Pairs | your first two cards are a pair | mixed pair (different colours) 6:1 · colored pair (same colour) 12:1 · perfect pair (same suit) 25:1 |
  | 21+3 | your first two cards plus the dealer's up card make a three-card poker hand | flush 5:1 · straight 10:1 · three of a kind 30:1 · straight flush 40:1 · suited trips 100:1 |

  A 21+3 straight can run A-2-3 or Q-K-A but doesn't wrap (K-A-2 loses).

## Training Mode
Train the AI bot without human player interaction
```
python3 play_blackjack.py --train
```
Training plays `train_param.rounds` rounds (default 60,000 — about 2 minutes with `show_output` off; editable in the settings menu) with no deal delay. A bot that runs out of money rebuys for `init_balance` so it keeps learning, and `Ctrl-C` stops early and still saves the model. Set `show_output` to false for the fastest run.

### Card-counting bot
The `counter` bot plays basic strategy (including splits) and lets an LSTM count cards for it.
The LSTM watches every card that is shown, predicts what is left in the shoe, and the bot raises its bet when the remaining cards favour the player.
Train the LSTM once (about 2 minutes) before using it:
```
python3 play_blackjack.py --train-counter        # optional: --train-counter 12000 for more steps
```
Its seat shows the LSTM's true count and estimated edge; the log shows its count next to the real one whenever it raises.

### How the AI bot works
The `ai-nn` bot has two small neural networks:
- **Play network** sees its hand total, whether the hand is soft, whether it can double, and the dealer's upcard, and picks hit / stand / double.
- **Bet network** sees the Hi-Lo true count and how deep into the shoe we are, and picks a bet of 1×, 2×, 4×, 6× or 8× `default_bet`.

## Bot Survival Trial
Pit BTB Bot, NN Bot and Count Bot against each other: $500 each, no rebuys, out at $0, last one standing wins.
Prints a stats table and saves a balance graph to `results/`.
```
python3 trial.py                  # one trial (seed 1)
python3 trial.py --seed 7         # a different trial
python3 trial.py --repeat 200     # plus 200 more trials to see who wins most often
```

## Terminal Casino
This repo doubles as a [Terminal Casino](../terminal_casino) game: `plugin.py` is the adapter the casino loads.
The casino ships it at a release tag (`python scripts/games.py set ai_blackjack v5.6.0` from the casino root records the tag in its `games.lock`), and it appears in the lobby as `plugins/ai_blackjack`.

At the casino the game runs in *plugin mode*:
- one seat for the casino player, no bots
- the casino's wallet is the bankroll; the game's `init_balance` isn't used
- `Esc` (or `/leave`) at the bet prompt, or `L`/`Q`/`Esc` after a round, leaves the table and returns the balance; `?` shows the table's rules and the commands
- money/persistence commands are off (`/editbalance`, `/godmode`, `/save`, `/load`, `/graph`), and there's no save prompt or graph on exit
- `Ctrl-C` leaves too: bets for a round that hasn't been dealt are returned, a hand already in play is forfeited
- **tables**: the casino can run several blackjack tables (e.g. a $5 table, a High Roller, a single-deck table). Each table's minimum and maximum bet are enforced, and its rules override this folder's `game_settings.json` for that visit (never written back). If you can't cover a table's minimum, the visit ends. The header shows the table, e.g. `High Roller · $100–$5,000`. Rules a table can set (declared in `plugin.py`):

  | Rule | Values | Default |
  | --- | --- | --- |
  | `num_decks` | 1–8 | 7 |
  | `allow_double_after_split` | true / false | true |
  | `split_limit` | `unlimited`, `1`, `2`, `3` | `unlimited` |
  | `allow_insurance` | true / false | true |
  | `max_hands` | 1–3 | 1 |
  | `perfect_pairs` | true / false | false |
  | `perfect_pairs_min`, `perfect_pairs_max` | $1–$10,000 per hand | $1, $100 |
  | `twenty_one_plus_three` | true / false | false |
  | `twenty_one_plus_three_min`, `twenty_one_plus_three_max` | $1–$10,000 per hand | $1, $100 |

  A side bet max set below its min is raised to the min. With the defaults a table plays exactly as before v5.3; a High Roller table might set `max_hands: 3` with both side bets on.

### Remote players (Terminal Casino 1.2)
Up to 3 Claude Code sessions can join your table through the casino's MCP server (`PLUGIN_META["multiplayer"] = {"mode": "seats", "max_remote": 3}`; GAME_SPEC §3.6). The casino handles joining, approval and wallets. The game seats them between rounds, after you and before any bots, and they play by the same table rules and limits as you. Each remote player has one hand (no multi-hand), but it can split.

On the felt, a remote player's seat has a magenta border and its label (`Ada (AI)`), balance and bets. While it decides, the seat's border and the footer show `thinking… 12s`. You can still press `Esc` to leave or `?` for the rules: leaving before the deal is free, but mid-round you're asked to confirm, and your bets on the felt are lost. Their chat, joins, leaves and timeouts appear in Table Talk, and everything in Table Talk is sent to them as events.

**Decisions.** Each one is a `remote.ask` with these options. The move in **bold** is the default when the clock runs out.

| `phase` | Options |
| --- | --- |
| `bet` | `bet` (`min` = table minimum, `max` = table maximum or their balance, whichever is lower) · **`sit_out`** |
| `side_bet` (once per side bet the table offers; `view["side_bet"]` says which) | `side_bet` (`min`/`max` per the table, capped at their balance) · **`no_side_bet`** |
| `insurance` (dealer shows an Ace, table offers insurance) | `insurance` (half their bet) · **`no_insurance`** |
| `play` (once per decision, per hand) | `hit` · **`stand`** · `double` · `split`. Only the legal ones are offered. |

**The view** holds only what that seat can see. The dealer's hole card shows as `"??"` until the dealer plays, and the shoe's contents never appear:

```json
{
  "phase": "play", "round": 12,
  "table": {"name": "Standard", "min_bet": 5.0, "max_bet": 500.0, "decks": 7,
            "rules": {"blackjack_pays": "3:2", "dealer": "stands on all 17s, …", "double": "…",
                      "split_limit": "unlimited", "insurance": true, "hands_per_player": 1,
                      "side_bets": {"perfect_pairs": {"label": "Perfect Pairs", "min": 5, "max": 100,
                                                      "pays": {"Perfect pair": "25:1", "…": "…"}}}}},
  "shoe": {"size": 364, "cards_left": 301},
  "player": {"name": "Ada (AI)", "balance": 475.0, "bet": 25, "insurance": 0, "hand": 0,
          "hands": [{"cards": ["9♠", "7♦"], "total": 16, "soft": false, "bet": 25, "doubled": false, "split": false,
                     "side_bets": {"perfect_pairs": {"bet": 5, "result": null, "won": 0}}}]},
  "dealer": {"up": "10♣", "cards": ["??", "10♣"]},
  "seats": [{"name": "Ian", "kind": "human", "bet": 50, "balance": 950.0, "insurance": 0, "sitting_out": false,
             "hands": [{"cards": ["10♥", "6♣"], "total": 16, "…": "…"}]}],
  "seat_index": 1,
  "turn": {"seat": "Ada (AI)", "you": true, "hand": 0}
}
```

`player` is this seat (its own hands; `hand` is the one being played). The casino adds its own `you` entry (name, label, balance) to every view. Once the dealer has played, `dealer` also has every card and the `total`. Since v5.5 a view also has:

| Key | Meaning |
| --- | --- |
| `turn` | Whose turn the table shows: `{"seat": name, "you": bool, "hand": i}` (`hand` once cards are out), `{"seat": "Dealer"}`, or `null` between turns |
| `seat_index` | Where this seat sits among all seats, so `seats` (everyone else, in table order) can be put back in order |
| `player.kind`, `seats[].kind` | `human` (the host), `ai` or `person` (remote players), `bot` |
| `seats[].balance`, `.insurance` | Each other seat's stack and insurance bet, as anyone at the table can see them |
| `sitting_out` | No bet this round (only after betting closes) |
| `hands[].result` | `win`, `blackjack`, `push`, `lose` or `busted`, once the dealer has played |
| `player.net`, `seats[].net` | The seat's net for the round, in the results |
| `dealer.cards` | `["??"]` mid-deal, when only the face-down card is out |

**Live views (casino 1.4, GAME_SPEC §3.9).** On a casino that has `remote.update`, every remote player gets a fresh view on each visible event: each card dealt, each move, the dealer's reveal and each draw, and the results. Live views use the same builder as the decisions, so the hole card stays `??` until the dealer plays. Their `phase` is `betting`, `play`, `dealer` or `results`.

**Settling.** At the end of each round they had money in, every remote player is settled once with their net for the round (main bet, double, splits, insurance and side bets together), plus a note like `win 19 vs dealer 17; Mixed pair`. A round that never finishes (you leave mid-round, or Ctrl-C) is void for them.

(5.5's `render_view` guest screen is gone in 5.6: casino 2.0 retired it, and friends now sit at shared tables, below.)

Running `python3 play_blackjack.py` directly is unchanged, and so is any casino table without remote seats.

### Shared tables (Terminal Casino 2.0)
From casino 2.0, a Blackjack table can be **shared**: the host, friends on the home network and Claude players sit at the same table, which keeps running whether or not the host is there (`PLUGIN_META["shared"] = {"max_seats": 4}`, `run_shared(table, house)`; GAME_SPEC §3.10). The code is in `bj_shared.py`.

- **Everyone gets the full screen.** Each person's screen is the same Rich table as solo play (dealer, shoe, every seat's hands and chips, side bets, the scoreboard and Table Talk), drawn on their own console at their own size and from their own seat. Their seat has a heavy white border marked `you`, the header shows their own wallet, and the footer holds their own prompt. The dealer's hole card stays face down on every screen until the dealer plays.
- **Betting is at once.** Everyone types their own bets (one per hand, up to the table's `max_hands`) and side bets at the same time. Once anyone has bet, any seated person can press `D` to deal, and the table deals itself 10 s after the first bet, or as soon as everyone is done. A dialog cut short by the deal keeps the hands already bet on.
- **Play goes seat by seat**, in the order people sat down. Each person has their own 60 s clock for every move, shown on their prompt; the other screens show `thinking… 42s` on that seat. When it runs out they stand (or skip insurance). Claude players decide through `house.remote`, exactly as at a 1.x table (above).
- **The keys are the same as solo:** `H` `S` `D` `P` on your turn, digits and `Enter` for a bet, `Tab` for scores / Table Talk, `?` for the rules, `Esc`/`Q` to leave.
- **Money:** every seat with money in the round gets one `house.settle` with its net, side bets included.
- **Coming and going:** people and Claude players who sit down mid-round watch until the next round. Leaving during betting is free: the bets come back. Leaving mid-round stands your hand (`house.hold` keeps the seat until it's settled), and you're released when the round ends. Press `Esc` again to stay. A dropped session is released at once, and its hand stands and is settled after the dealer plays. Anyone who can't cover the table minimum stands up between rounds. When the casino closes the table mid-round, only the side bets (already decided) are settled, and the main bets come back.
- **No bots** at shared tables, so no torch model is loaded. `run()` still plays solo, as before.

### Trophies (Terminal Casino 1.4)
The game declares its own trophies (`PLUGIN_META["trophies"]`, GAME_SPEC §3.8; defined in `bj_trophies.py`). Each can be earned in one visit, by you or a remote player, at any stakes. When someone earns one, `★ Name` appears in Table Talk, once per visit.

| Id | Name | How to earn it |
| --- | --- | --- |
| `natural` | Natural | Get a blackjack |
| `five_card_charlie` | Five-Card Charlie | Win a hand with five or more cards |
| `clean_sweep` | Clean Sweep | Split, then win every hand of the split |
| `soft_double` | Soft Touch | Double down on a soft hand and win |
| `photo_finish` | Photo Finish | Beat the dealer's 20 with 21 |
| `hot_streak` | Hot Streak | Win 5 hands in a row (pushes don't break it) |
| `side_bet_hit` | Long Shot | Win a Perfect Pairs or 21+3 side bet (tables with side bets) |
| `bust_machine` | Bust Machine *(secret)* | Play 5 rounds in a row where the dealer busts |

On a casino that lists `"trophies"` in `table["casino"]["features"]`, `run()` returns `{"balance": …, "trophies": [ids earned this visit]}`; on older casinos it returns the bare balance as before. Remote players' trophies go through `remote.award` when the round ends, if the casino has it.

## Game Settings
Settings can be changed in-game: on the player name screen press `Tab` (or type `/settings`) to open the settings editor.
Use `↑`/`↓` to move, `Enter` to edit or toggle, `A`/`R`/`X` to add, rename or remove bots, `S` to save to `game_settings.json`, and `Esc` to cancel.

They can also be edited directly in `game_settings.json`:
- `num_decks` : \<int\>  number of decks to use in the shoe
- `init_balance` : \<float\> initial balance of all players
- `default_bet` : \<float\> default bet of bots
- `show_output` : \<bool\> show the table UI during `--train` (false = a one-line progress counter, much faster)
- `log_game` : \<bool\> save game information to a log file (true/false)
- `show_graph` : \<bool\> show balance throughout play after quitting game (true/false)
- `deal_delay` : \<float\> time to deal cards (set to 0 for no delay)
- `allow_double_after_split`: \<bool\> allows the player to double on a split (true/false)
- `split_limit`: \<int\> The amount of splits allowed for a player (set to -1 for no limit)
- `allow_insurance`: \<bool\> offer insurance side-bet to human players when dealer shows Ace (true/false)
- `max_hands` : \<int\> hands a human player can play at once, 1–3 (see [Multi-hand and side bets](#multi-hand-and-side-bets))
- `perfect_pairs` / `twenty_one_plus_three` : \<bool\> offer the Perfect Pairs / 21+3 side bet
- `perfect_pairs_min`, `perfect_pairs_max`, `twenty_one_plus_three_min`, `twenty_one_plus_three_max` : \<int\> side bet limits, per hand
- `train_param.rounds` : \<int\> rounds played by `--train`
- `counter.max_spread` : \<int\> most a counter bot will bet, in units of `default_bet`
- `bots` : \<List[dict]> information of bots to play alongside player
  - `name` : \<str\> name of the bot
  - `strategy` : \<str\> playing strategy (options below)
    - "default" - hits on anything below 17, stands otherwise
    - "by the books" - plays based on best odds table
    - "ai-nn" - trainable reinforcement learning bot using Q-learning (also sizes its own bets from the card count)
    - "counter" - plays perfect basic strategy and sizes bets with an LSTM card counter (see below)
    - "counter-hilo" - same, but counts with the classic Hi-Lo system (handy for comparison)

> **Note:** `show_graph` requires `log_game: true`. If `log_game` is false, the graph will be skipped with a warning at startup.

## Save & Load
Save a game to resume later:
```
/save [optional name]
```
At the end of a game you will also be prompted to save. If no name is given, the save defaults to `save_YYYY-MM-DD_HHMMSS`. All saves are stored in the `saves/` folder.

Load a saved game:
```
python3 play_blackjack.py --load <save name>
```
Player balances, bot balances, AI training state (epsilon), and balance history are all restored from the save.

## Commands
- `/help` - display available commands
- `/exit` - quit the game
- `/stats` - show win/loss/push/bust counts, net P&L, and win rate for all players
- `/graph` - display player balance graph
- `/editbalance [player] [new balance]` - set a players balance
- `/showbalance` - shows the current balance of all players
- `/shuffle` - shuffle the deck
- `/save [name]` - save the current game state

## AI Bot
The `ai-nn` bot uses deep Q-learning:
- **Play network**: `[hand total, soft, can double, dealer upcard]` → 64 → 32 → Q-values for hit / stand / double (doubling only allowed on two cards)
- **Bet network**: `[Hi-Lo true count, shoe penetration]` → 32 → 16 → Q-values for betting 1×, 2×, 4×, 6× or 8× `default_bet`
- **Rewards**: the hand's result in units of its stake (blackjack +1.5, win +1, push 0, lose/bust −1, doubled hands count twice), credited back through every decision in the hand
- **Training**: ε-greedy exploration, experience replay, a target network, Smooth L1 loss
- **Model persistence**: saved to `models/{bot_name}_model.pth`; models from older versions are rejected and retrained from scratch

## Changelog
See [CHANGELOG.md](CHANGELOG.md).
