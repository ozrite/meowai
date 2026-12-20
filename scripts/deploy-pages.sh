#!/usr/bin/env bash
# Publish the static landing page in site/ to the gh-pages branch, which
# GitHub Pages serves at https://<owner>.github.io/meowai/.
# No GitHub Actions workflow (and no `workflow` token scope) is required.
set -euo pipefail
cd "$(dirname "$0")/.."

remote=$(git remote get-url origin)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cp -R site/. "$tmp/"
touch "$tmp/.nojekyll"

(
  cd "$tmp"
  git init -q -b gh-pages
  git add -A
  git -c user.name="MeowAI Contributors" -c user.email="meowai@users.noreply.github.com" \
    commit -qm "site: deploy landing page"
  git push -f "$remote" gh-pages
)

echo "Deployed site/ → gh-pages ($remote)"
