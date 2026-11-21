#!/usr/bin/env bash
# A119, owner only: write ops/r0/approved-code.sha256 for the current tree and
# print its SHA-256 - the trust anchor the owner records in A119 and keeps in
# private notes outside the repository. Run it only when the code is final, all
# other work is committed and APPROVED_IMAGE_ID is set in common.sh; then commit
# common.sh and the manifest together (PHASE_09 §14.10). Never overwrites a manifest.
#   ops/r0/r0-manifest.sh
source "$(dirname "$0")/common.sh"
OUT="$SCRIPTS/$MANIFEST_NAME"
[ ! -e "$OUT" ] && [ ! -L "$OUT" ] || stop "$OUT already exists; a new approval needs a new decision, not an overwrite"
write_manifest "$REPO" "$OUT"
echo "manifest written: $OUT ($(/usr/bin/wc -l < "$OUT") files)"
echo "its SHA-256 (record it in A119 and in your private notes): $(/usr/bin/sha256sum < "$OUT" | /usr/bin/cut -d' ' -f1)"
