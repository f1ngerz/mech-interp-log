#!/usr/bin/env bash
set -euo pipefail

# Legt einen neuen Tageseintrag oder eine Notiz im Ordner posts/ an.
# Nutzung:
#   ./scripts/new-log.sh "Tag 01: Backprop und Kettenregel"
#   ./scripts/new-log.sh --notiz "Superposition in hohen Dimensionen"

TYPE="log"
if [[ "${1:-}" == "--notiz" ]]; then
  TYPE="notiz"
  shift
fi

TITLE="${1:-}"
if [[ -z "$TITLE" ]]; then
  echo "Nutzung: $0 [--notiz] \"Titel des Eintrags\""
  exit 1
fi

DATE="$(date +%Y-%m-%d)"
SLUG="$(echo "$TITLE" | tr '[:upper:]' '[:lower:]' \
  | sed -e 's/ä/ae/g' -e 's/ö/oe/g' -e 's/ü/ue/g' -e 's/ß/ss/g' \
  | sed -E 's/[^a-z0-9]+/-/g' -e 's/^-+|-+$//g')"

DIR="posts/${DATE}-${SLUG}"
FILE="${DIR}/index.qmd"

if [[ -e "$FILE" ]]; then
  echo "Existiert bereits: $FILE"
  exit 1
fi

mkdir -p "$DIR"

cat > "$FILE" <<EOF
---
title: "${TITLE}"
date: ${DATE}
type: ${TYPE}
phase: 1
categories: [${TYPE}]
---

## Was ich heute gemacht habe


## Kern-Intuition & Mathematik


## Wo es gehakt hat / Überraschung


## Offene Fragen
- [ ] 

## Nächster Schritt

EOF

echo "Angelegt: $FILE"
if [[ -n "${EDITOR:-}" ]]; then
  "$EDITOR" "$FILE"
fi
