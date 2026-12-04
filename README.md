# undervisited-radar-v1

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guoy600011/undervisited-radar-v1/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guoy600011/undervisited-radar-v1/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A breakout radar for Roblox games: given one snapshot of game records, it ranks the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days, likeliest first.

The program is a ridge regression that predicts each game's log10(visits 30 days after the snapshot). It was fitted on the kit's 12 public practice snapshots, where the reference files carry every game's actual 30-day outcome -- continuous outcomes, not just the 68 binary breakout labels, so the fit learns from near-misses as well as hits. Each game is scored from its 14-day daily-visits shape -- level, growth, spike shape, favorites share, session length, age -- computed on the game's own observed history, so a 3-day-old launch is not judged on 11 days of pre-release zeros -- plus week-level context (platform drift among established games, share of growing games).

Four hard filters exclude games that never break out in practice: older than 60 days, a one-day spike over 8x the median whose peak is at least 3 days old, a day-over-day jump over 3x, or the last day below half the 14-day peak. When the established games are shrinking (platform drift below -0.18), the answer is the empty list -- a week where nothing broke out. Otherwise the list holds every game whose predicted final visits reach 10^4.8, at least 2 and at most 10, likeliest first.

On the kit's public examples it passes all 13 cases (the example at a score of 1.0, the 12 practice snapshots at 0.46-1.0 against the 0.4 bar). Leave-one-snapshot-out, the same setup passes all 12 practice snapshots with a mean score of 0.72.

## Run it

```sh
python3 main.py
```

The program reads the single `.in` file from `/input` and writes `<id>.out` to `/output` as `{"ranked": [...]}`. For local testing, `INPUT_DIR` and `OUTPUT_DIR` override those paths. Pure standard library, deterministic: the same snapshot always yields the same bytes. A case runs in about 0.05 s, well inside the 2 s cap.
