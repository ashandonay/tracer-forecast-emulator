#!/usr/bin/env bash
# Move the data tree from $SCRATCH/bedcosmo/num_tracers/emulator to
# $SCRATCH/tracer-forecast-emulator and rewrite the absolute artifact paths
# MLflow stores in each mlruns/**/meta.yaml.
#
# The move is a rename (same filesystem required, checked below), so nothing is
# copied. Old copies of the meta.yaml files go to a tar next to the new tree first.
#
#   scripts/move_data_root.sh            # dry run: prints what would happen
#   scripts/move_data_root.sh --apply
set -euo pipefail

SCRATCH="${SCRATCH:?set SCRATCH}"
OLD="$SCRATCH/bedcosmo/num_tracers/emulator"
NEW="${TFE_DATA_ROOT:-$SCRATCH/tracer-forecast-emulator}"
APPLY=0; [[ "${1:-}" == "--apply" ]] && APPLY=1

[[ -d "$OLD" && ! -L "$OLD" ]] || { echo "no directory at $OLD" >&2; exit 1; }
[[ ! -e "$NEW" ]] || { echo "$NEW already exists; refusing to merge into it" >&2; exit 1; }
mkdir -p "$(dirname "$NEW")"
[[ "$(stat -c %d "$OLD")" == "$(stat -c %d "$(dirname "$NEW")")" ]] \
    || { echo "$OLD and $(dirname "$NEW") are on different filesystems" >&2; exit 1; }

if lsof +D "$OLD" >/dev/null 2>&1; then
    echo "files under $OLD are open:" >&2; lsof +D "$OLD" | head >&2; exit 1
fi

mapfile -t METAS < <(cd "$OLD" && grep -rl --include=meta.yaml "file://$OLD/" . || true)
echo "move:    $OLD -> $NEW ($(du -sh "$OLD" | cut -f1))"
echo "rewrite: ${#METAS[@]} meta.yaml files, file://$OLD/ -> file://$NEW/"
(( APPLY )) || { echo "dry run; pass --apply"; exit 0; }

BACKUP="$(dirname "$NEW")/tfe_mlflow_meta_backup_$(date +%Y%m%d_%H%M%S).tar"
(cd "$OLD" && printf '%s\0' "${METAS[@]}" | tar --null -cf "$BACKUP" -T -)
echo "backup:  $BACKUP"

mv "$OLD" "$NEW"
(cd "$NEW" && printf '%s\0' "${METAS[@]}" \
    | xargs -0 sed -i "s#file://$OLD/#file://$NEW/#g")

left=$(grep -rl --include=meta.yaml "file://$OLD/" "$NEW" | wc -l)
echo "done; meta.yaml files still naming the old path: $left"
