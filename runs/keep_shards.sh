#!/usr/bin/env bash
# Keep the even/odd shard files of a lens fit (split-half reliability check): lensfit_chain.sh deletes them after the
# merge. Waits for that lens's jlns_merge.py to start (both shards have made their final save by then), then hard-links
# them as lensfit/keep.<name>.s{0,1}of2.jlns (18.4 GB per lens; delete when the check is done).
# usage: bash keep_shards.sh slens_rollout_mixed
L=/home/bepis/prog/llm-tests/lensfit
until pgrep -f "jlns_merg[e].py .*$1.jlns" > /dev/null; do sleep 5; done
for s in 0 1; do ln "$L/$1.s${s}of2.jlns" "$L/keep.$1.s${s}of2.jlns" && echo "$(date '+%F %T') kept $1 shard $s"; done
