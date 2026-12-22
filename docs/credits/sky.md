# Credits: sky

Everything in `src/render/sky/` and `public/sky/` was made for this project. No images, photos or third-party code are shipped.

| Used for | Source | Licence |
|---|---|---|
| Solar spectrum (ASTM G-173) and ozone cross sections (Serdyuchenko-Gorshelev, IUP Bremen), tabulated at 10 nm, only in `tools/tests/sky/spectral.py` | E. Bruneton, "Precomputed Atmospheric Scattering", github.com/ebruneton/precomputed_atmospheric_scattering | BSD 3-Clause |
| CIE 1931 colour matching functions, only offline | `colour-science` Python package | BSD 3-Clause |
| Refractive index of water, only offline | IAPWS values at eight spectral lines | facts, no licence |

Methods: S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique" (2020); A. Schneider, "Nubis" talks (2015 to 2023);
Bohren and Huffman, "Absorption and Scattering of Light by Small Particles" (Lorenz-Mie series); D. Hestroffer and C. Magnan (1998), solar limb darkening.
