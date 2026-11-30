#!/bin/sh
# Build the published site into docs/ (what GitHub Pages serves): the landing page from site/, and the demo from app/.
# Run from anywhere; needs Node.js. app/public/replay.json must exist (tools/export_replay.py writes it).
set -e
cd "$(dirname "$0")/.."
[ -f app/public/replay.json ] || { echo "app/public/replay.json is missing: run tools/export_replay.py first (README.md)"; exit 1; }
[ -d app/node_modules ] || (cd app && npm install)
(cd app && npm run build)               # writes docs/demo/
cp site/site.css docs/
# The stylesheet and the demo are addressed with a stamp of their content (?v=…), so a browser that has an older
# copy fetches the new one instead of showing a new page with old styling or an old demo.
STAMP=$(cat site/site.css docs/demo/index.html app/public/replay.json | shasum | cut -c1-10)
sed "s/?v=BUILD/?v=$STAMP/g" site/index.html > docs/index.html
rm -rf docs/team && cp -R site/team docs/team
mkdir -p docs/media
touch docs/.nojekyll                    # serve the files as they are
echo "built docs/"
