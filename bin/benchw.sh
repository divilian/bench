#!/usr/bin/env bash
bench --dv pts /home/stephen/src/bench/wnba.csv \
    --omit-cols year player fgm fga fg3m fg3a ftm fta player_id birth_date \
    --quick
