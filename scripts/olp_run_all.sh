#!/usr/bin/env bash
# Unattended OLP run (started 2026-11-30): Ket vs QLM (myQLM) vs Qiskit on Ch4, then commit+push
# the results to branch `kevin` of the team repo. Organisers' data is never committed.
#   phase 1: [timing -> solve small/medium]  in parallel with  [large: qiskit, ket, qlm run 0]
#   commit + push
#   phase 2: [large run 1 for each backend]  ->  commit + push again
set -u
cd ~/ahq
PY=.venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
mkdir -p results
log() { echo "$(date -u '+%F %T') $*" >> results/olp_run_all.log; }

publish() {  # $1 = commit message
  $PY -I scripts/olp_summary.py > /dev/null 2>> results/olp_run_all.log
  cd ~/ahq_repo || return
  git fetch -q origin kevin && git checkout -q kevin && git reset -q --hard origin/kevin
  mkdir -p results scripts
  cp ~/ahq/results/olp_*.csv ~/ahq/results/olp_*.log ~/ahq/results/OLP_SUMMARY.md results/ 2>/dev/null
  cp ~/ahq/results/large_bfdcqo_olp_a.csv results/ 2>/dev/null
  cp ~/ahq/scripts/olp_*.py ~/ahq/scripts/olp_run_all.sh scripts/
  git add results/olp_* results/OLP_SUMMARY.md results/large_bfdcqo_olp_a.csv scripts/olp_* 2>/dev/null
  if git diff --cached --name-only | grep -q '^data/'; then log "refusing: data staged"; cd ~/ahq; return; fi
  git -c user.name=KmarH -c user.email=221228153+KmarH@users.noreply.github.com \
      commit -q -m "$1

Written and pushed unattended by scripts/olp_run_all.sh on the OLP.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed: $1"
  for i in 1 2 3 4 5; do git push -q origin kevin && { log "pushed"; break; }; sleep 60; done
  cd ~/ahq
}

log "start"
( $PY -I -u scripts/olp_backends.py timing conserv data > results/olp_timing.log 2>&1
  log "timing done (exit $?)"
  $PY -I -u scripts/olp_backends.py solve conserv data 0 1 2 > results/olp_solve.log 2>&1
  log "solve done (exit $?)" ) &
P1=$!
( for be in qiskit ket qlm; do
    $PY -I -u scripts/olp_large.py "$be" 0:1 >> results/olp_large.log 2>&1
    log "large $be run 0 done (exit $?)"
  done ) &
P2=$!
wait $P1 $P2
publish "OLP: Ket vs QLM (myQLM) vs Qiskit, BF-DCQO + SA, small/medium/large (phase 1)"

for be in qiskit ket qlm; do
  $PY -I -u scripts/olp_large.py "$be" 1:2 >> results/olp_large.log 2>&1
  log "large $be run 1 done (exit $?)"
done
publish "OLP: second large run per backend (phase 2)"
log "all done"
touch results/olp_all.done
