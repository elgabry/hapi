#!/usr/bin/env bash
# Build the HAPI manuscript (citations + figures resolved) to DOCX + HTML (+ PDF
# if a LaTeX engine is present). Outputs to docs/paper/build/ (gitignored).
#
# Pandoc: if not on PATH, this uses the one bundled by `pip install pypandoc_binary`
# (no root needed). Tested with pandoc 3.9.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../docs/paper"

PANDOC="$(command -v pandoc || true)"
if [ -z "$PANDOC" ]; then
  PANDOC="$(python -c 'import pypandoc; print(pypandoc.get_pandoc_path())' 2>/dev/null || true)"
fi
[ -n "$PANDOC" ] || { echo "No pandoc found. Run: pip install pypandoc_binary"; exit 1; }
echo "using pandoc: $PANDOC ($("$PANDOC" --version | head -1))"

mkdir -p build
COMMON=(HAPI_platform_paper.md --citeproc --bibliography references.bib
        --resource-path=.:figures --toc)

echo "-> build/HAPI.docx"
"$PANDOC" "${COMMON[@]}" -o build/HAPI.docx

echo "-> build/HAPI.html (self-contained)"
"$PANDOC" "${COMMON[@]}" --embed-resources --standalone -o build/HAPI.html

if command -v xelatex >/dev/null 2>&1 || command -v pdflatex >/dev/null 2>&1; then
  echo "-> build/HAPI.pdf"
  "$PANDOC" "${COMMON[@]}" -o build/HAPI.pdf
else
  echo "(no LaTeX engine -> skipping PDF; apt install texlive-xetex to enable)"
fi
echo "done -> docs/paper/build/"
