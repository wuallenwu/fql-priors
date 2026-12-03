# The poster needs LuaLaTeX (fontspec fonts in the Gemini theme). Editors that build on save often call
# `latexmk -pdf`, which means pdfLaTeX; point that at lualatex too so every build here uses the right engine.
$pdf_mode = 4;
$lualatex = 'lualatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$pdflatex = 'lualatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
