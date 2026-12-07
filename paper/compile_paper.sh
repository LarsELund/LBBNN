#!/usr/bin/env bash
set -euo pipefail
export PATH="/Users/aliaksandrhome/Library/TinyTeX/bin/universal-darwin:/Library/TeX/texbin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")"

TEX_FILE="${1:-symbolic_lbbnn_paper_continuous.tex}"
BASE="${TEX_FILE%.tex}"

if command -v pdflatex &> /dev/null; then
    pdflatex -interaction=nonstopmode "${TEX_FILE}"
    if grep -q "\\\\bibdata" "${BASE}.aux" 2>/dev/null; then
        bibtex "${BASE}"
    fi
    pdflatex -interaction=nonstopmode "${TEX_FILE}"
    pdflatex -interaction=nonstopmode "${TEX_FILE}"
elif command -v tectonic &> /dev/null; then
    tectonic "${TEX_FILE}"
fi
echo "Successfully compiled $(pwd)/${BASE}.pdf"
