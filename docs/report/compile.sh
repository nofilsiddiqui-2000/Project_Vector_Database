#!/bin/sh
# Compile the report inside the TeX Live Docker image (nothing installed on Windows).
# From Git Bash in docs/report:
#   MSYS_NO_PATHCONV=1 docker run --rm -v "$(cygpath -w "$PWD"):/w" -w /w texlive/texlive:latest-medium sh compile.sh
# Writes main.pdf here, and page-N.png previews when PREVIEW=1 is set.
tlmgr install acmart totpages environ trimspaces ncctools comment xstring libertine inconsolata newtx \
  fontaxes kastrup preprint draftwatermark cmap hyperxmp ifmtarg upquote >/dev/null 2>&1
pdflatex -interaction=nonstopmode main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main >/dev/null
pdflatex -interaction=nonstopmode main | grep "Output written"
grep -E "^!|Overfull|undefined" main.log
if [ "$PREVIEW" = 1 ]; then gs -q -sDEVICE=png16m -r70 -o page-%d.png main.pdf; fi
