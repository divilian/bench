#!/usr/bin/env bash
# Run fewer algorithms.
bench --dv pts /home/stephen/src/bench/wnba.csv \
    --omit-cols year player fgm fga fg3m fg3a ftm fta player_id birth_date \
    --only-algs lin-reg \
    --quick
