# METIS Project Website

Static project page for **METIS: A Routed Multi-Granularity Transformer for Stock Ranking from High-Frequency Market Data** (AAAI 2027).

- **Website:** https://jefferhe.github.io/METIS/
- **Code and paper README:** https://github.com/jefferhe/METIS/tree/main
- **Camera-ready paper:** [static/papers/METIS.pdf](static/papers/METIS.pdf)
- **Supplement:** [static/papers/METIS_Supplement.pdf](static/papers/METIS_Supplement.pdf)

## Local Preview

This branch contains the static website. No build step is required.

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open http://127.0.0.1:8765/.

## GitHub Pages

In **Settings → Pages**, choose **Deploy from a branch**, select **gh_pages** and **/ (root)**, then save.

## Files

```text
index.html       Project page
static/css/      Styles
static/js/       Scripts
static/images/  Paper figures and favicon
static/papers/  Paper and supplement PDFs
.nojekyll        Serve the static files directly
```

The page uses the provided Academic Project Website Template. Paper figures and text follow the camera-ready manuscript.
