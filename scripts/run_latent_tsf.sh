# All runs of docs/LATENTTSF_PLAN.md, two at a time. Finished runs are skipped. PY is the Python program.
one() {
  if [ "$1" = paper ]; then
    [ -f runs/latent_tsf/paper720_$2.json ] || "$PY" scripts/check_latent_tsf.py $2 2>&1 | sed "s/^/paper $2 /"
  else
    [ -f runs/latent_tsf/$1_$2.json ] || "$PY" scripts/compare_latent_tsf.py $1 $2 2>&1
  fi
}
export -f one; export PY
for s in 1 2 3 4 5; do for t in lost noisy sensorfault published paper; do echo "$t $s"; done; done | xargs -P 2 -L 1 bash -c 'one $0 $1'
