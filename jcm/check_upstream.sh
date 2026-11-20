#!/bin/bash
# SAFARI-AR-experiments port: the jcm-jem-veros env imports jcm, jem and veros as editable installs of SAFARI-DA's
# checkouts (env site-packages __editable__ finders -> /projects/$USER/SAFARI-DA/jcm_jem_veros/upstream/*). Every run
# fails unless those checkouts are clean and at the commits this suite was ported and verified on (SAFARI-DA 66fd8dc;
# its LESSONS_LEARNED.md 2026-11-19 "One up-to-date checkout of every upstream").
set -euo pipefail
UPSTREAM=/projects/$USER/SAFARI-DA/jcm_jem_veros/upstream
declare -A PIN=([jax-gcm]=f3c49175 [jax-esm]=cf47bf0 [veros-jittable]=1536cdf)
for repo in jax-gcm jax-esm veros-jittable; do
    head=$(git -C "$UPSTREAM/$repo" rev-parse HEAD)
    dirty=$(git -C "$UPSTREAM/$repo" status --porcelain --untracked-files=no | wc -l)
    printf '%-15s %s  (pin %s, %s modified files)\n' "$repo" "$head" "${PIN[$repo]}" "$dirty"
    [[ "$head" == "${PIN[$repo]}"* && "$dirty" == 0 ]] || { echo "upstream $repo is not at its pin or is modified"; exit 1; }
done
