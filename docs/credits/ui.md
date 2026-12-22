# Interface: sources and licences

| What | Source | Licence | Attribution |
|---|---|---|---|
| Typeface Special Gothic (variable, weight and width) | github.com/AlistairMcCready/Special-Gothic, through Google Fonts | SIL Open Font License 1.1, text in `public/fonts/OFL.txt` | Copyright 2023 The Special Gothic Project Authors |
| Terrain section of the loading screen | swisstopo swissALTI3D, sampled from the project's height raster by `tools/tests/ui/section.py` | Open government data, free use with attribution | © swisstopo |

The font is a subset (Latin letters, figures, arrows) of the unmodified upstream file, converted to woff2 by
`tools/tests/ui/subset-font.sh`. The upstream project declares no reserved font name.
Test pictures made by `tools/tests/ui/backdrops.py` use swisstopo SWISSIMAGE and swissSURFACE3D and are not shipped.
