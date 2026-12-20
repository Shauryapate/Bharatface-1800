#!/usr/bin/env bash
# Build the synthetic rehearsal world (generated data only; reads no private data).
#   R0_REHEARSAL_DIR=/new/folder r0-rehearsal-setup.sh [--train 900 ...]
source "$(dirname "$0")/common.sh"
W="${R0_REHEARSAL_DIR:-}"
[ -n "$W" ] || stop "set R0_REHEARSAL_DIR to a new folder outside the repository and the private folder"
# Checked before anything is created (the same rule as rehearsal_dir in common.sh).
case "$(realpath -m -- "$W")/" in
  "$(realpath -m -- "$REAL_H")/"*|"$(realpath -m -- "$REPO")/"*)
    stop "the rehearsal folder is inside the private folder or the repository; nothing was created" ;;
esac
[ ! -e "$W" ] && [ ! -L "$W" ] || stop "$W already exists"
mkdir -m 700 "$W"
mkdir -m 700 "$W/pending"
(cd / && "${PYH[@]}" "$SCRIPTS/make_world.py" "$W" "$@")
mkdir -m 700 "$W/private/embeddings/sface__scrfd__train" "$W/private/embeddings/arcface_r50__scrfd__train"
[ -e "$W/private/access.log" ] || : > "$W/private/access.log"
chmod 600 "$W/private/access.log"
# A119: the rehearsal's own manifest of the current tree and its hash. It tests
# the mechanism only; it is never the owner's approval and a real step never reads it.
write_manifest "$REPO" "$W/$MANIFEST_NAME"
/usr/bin/sha256sum < "$W/$MANIFEST_NAME" | /usr/bin/cut -d' ' -f1 > "$W/manifest.sha256"
echo "rehearsal world ready in $W (its code manifest is synthetic: NOT owner-approved)"
