# undervisited-radar-v1

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guoy600011/undervisited-radar-v1/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guoy600011/undervisited-radar-v1/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A breakout radar for Roblox games: given one snapshot of game records, it ranks the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days, likeliest first.

The program is a logistic model fitted on the kit's 12 public practice snapshots (68 breakouts among 1,066 hard-filtered eligible games). Each game is scored from its 14-day daily-visits shape — level, growth, spike shape, favorites share, session length, age — plus week-level context (platform drift among established games, share of growing games). Games that fail a hard filter (age over 60, a one-day spike over 8x their baseline, an abrupt day-over-day jump over 3x, or the last day below half their 14-day peak) are never picked: none of the 68 practice breakouts failed any of them. When the established games are shrinking, the answer is the empty list — a week where nothing broke out. Otherwise the list length is the rounded sum of the probabilities (at least 2, at most 10).

On the kit's public examples it passes all 13 cases (the example at a score of 1.0, the 12 practice snapshots at 0.45–1.0 against the 0.4 bar).

## Run it

```sh
python3 main.py
```

The program reads the single `.in` file from `/input` and writes `<id>.out` to `/output` as `{"ranked": [...]}`. For local testing, `INPUT_DIR` and `OUTPUT_DIR` override those paths. Pure standard library, deterministic: the same snapshot always yields the same bytes. A case runs in about 0.07 s, well inside the 2 s cap.
