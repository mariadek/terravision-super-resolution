#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ -d sentinel2-sr-10m && -d prisma-pansharpening && -d enmap-pansharpening && -d sentinel3lst-sharpening ]] || { echo 'Wrong repository'; exit 1; }
[[ -z $(git status --porcelain) ]] || { echo 'Commit or stash existing changes first'; exit 1; }
# Only remove verified empty placeholders and invalid image.
for p in prisma-pansharpening/{CHANGELOG.md,CITATION.cff,CONTRIBUTING.md,LICENSE}; do
  if [[ -f "$p" && ! -s "$p" ]]; then git rm -- "$p"; fi
done
if [[ -f figures/test.png && $(wc -c < figures/test.png) -eq 1 ]]; then git rm -- figures/test.png; fi
# Preserve existing ignore rules, except the incorrect template exclusion.
python3 - <<'PY'
from pathlib import Path
p=Path('.gitignore')
s=p.read_text(); s='\n'.join(x for x in s.splitlines() if x.strip() not in {'.env.example','!.env.example'})
p.write_text(s+'\n\n# Local secrets and generated workflow artifacts\n.env.*\n!.env.example\n*.SAFE/\n')
PY
for p in prisma-pansharpening/.gitignore sentinel2-sr-10m/.gitignore; do
  # These rules were already covered by the root ignore file, except *.py[cod].
  if [[ -f "$p" ]]; then git rm -- "$p"; fi
done
for w in sentinel2-sr-10m prisma-pansharpening enmap-pansharpening sentinel3lst-sharpening; do
  if [[ ! -e "$w/.env.example" ]]; then
    printf '# Copy to .env and supply your own credentials.\nCDSE_USERNAME=\nCDSE_PASSWORD=\nICCS_USERNAME=\nICCS_PASSWORD=\nAWS_ACCESS_KEY_ID=\nAWS_SECRET_ACCESS_KEY=\nAWS_SESSION_TOKEN=\n' > "$w/.env.example"
    if [[ "$w" == enmap-pansharpening ]]; then printf 'DLR_USERNAME=\nDLR_PASSWORD=\n' >> "$w/.env.example"; fi
  fi
  if [[ ! -e "$w/.dockerignore" ]]; then
    printf '.env\n.env.*\n!.env.example\n.git\n**/__pycache__\n**/.ipynb_checkpoints\ndata/\noutputs/\ntmp/\ndownloads/\n.venv/\n' > "$w/.dockerignore"
  fi
  git add -- "$w/.env.example" "$w/.dockerignore"
done
# PRISMA Compose currently reads the example rather than the private .env.
python3 - <<'PY'
from pathlib import Path
p=Path('prisma-pansharpening/docker-compose.yml'); s=p.read_text(); p.write_text(s.replace('      - .env.example','      - .env'))
PY
printf '\n*.py[cod]\n' >> .gitignore
git add -- .gitignore prisma-pansharpening/docker-compose.yml
git diff --cached --stat
echo 'Review git diff --cached before committing. No commit or push was performed.'
