# The final test of version 7 (docs/REPAIR_V7_PROTOCOL.md), two runs at a time. A run whose result file exists is skipped,
# so the test can be continued after an interruption. First argument: "etth1" or "unseen".
export PY=${PY:-python}
one() { local name=$1_$2; [ "$1" = unseen ] && name=unseen_$4_$6_$2
  [ -s runs/v7_final/$name.json ] || $PY scripts/run_repair_v7.py "$@"; }
export -f one
if [ "$1" = etth1 ]; then for s in 1 2 3 4 5; do for t in lost noisy sensorfault published; do echo $t $s; done; done
else for s in 1 2; do for p in Tiantan Huairou; do for c in lost noisy; do echo unseen $s --station $p --case $c; done; done; done
fi | xargs -P 2 -L 1 bash -c 'one "$@"' _
