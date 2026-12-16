#!/bin/sh
# Compile the report inside the TeX Live Docker image (nothing installed on Windows).
# The report uses Calibri, so the Windows font folder is mounted read-only. From Git Bash in docs/report:
#   MSYS_NO_PATHCONV=1 docker run --rm -v "$(cygpath -w "$PWD"):/w" -v "C:\Windows\Fonts:/winfonts:ro" -w /w texlive/texlive:latest-medium sh compile.sh
# Writes COEN6317_Final_Report_Nofil_Mustafa.pdf here, and page-N.png previews when PREVIEW=1 is set.
DOC=COEN6317_Final_Report_Nofil_Mustafa
export OSFONTDIR=/winfonts
tlmgr install acmart totpages environ trimspaces ncctools comment xstring libertine inconsolata newtx \
  fontaxes kastrup preprint draftwatermark cmap hyperxmp ifmtarg upquote fontspec luaotfload unicode-math libertinus-fonts libertinus-otf >/dev/null 2>&1
lualatex -interaction=nonstopmode "$DOC" >/dev/null
bibtex "$DOC" >/dev/null
lualatex -interaction=nonstopmode "$DOC" >/dev/null
lualatex -interaction=nonstopmode "$DOC" | grep "Output written"
grep -E "^!|Overfull|undefined|not found" "$DOC.log"
if [ "$PREVIEW" = 1 ]; then gs -q -sDEVICE=png16m -r70 -o page-%d.png "$DOC.pdf"; fi
