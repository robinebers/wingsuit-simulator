# Credits: colour and surface classes (L0, L1)

| Source | Used for | Provider | Licence |
|---|---|---|---|
| SWISSIMAGE 10 cm (dop10), epochs 2017, 2018, 2020, 2021, 2023, 2024 | all ground colour | Federal Office of Topography swisstopo | Open Government Data, free use with attribution |
| Flight strip index (LUBIS image strips) | capture times, from which the sun directions follow | Federal Office of Topography swisstopo | Open Government Data, free use with attribution |
| swissALTI3D, swissSURFACE3D | shading, cast shadows, slope, canopy height | Federal Office of Topography swisstopo | Open Government Data, free use with attribution |
| Base map vector tiles (`ch.swisstopo.base.vt`) | land cover prior: glacier, forest, scrub, lakes, rivers | Federal Office of Topography swisstopo | Open Government Data, free use with attribution |

Attribution line to show in the product:

> © swisstopo

Terms: https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices

The pictures were changed: baked sunlight and shadows were removed, several years were merged, and colours were calibrated to
surface albedo. No generative model was used. All tools are in `tools/geo/imagery/`.
