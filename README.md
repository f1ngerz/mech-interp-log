# mech-interp.log

Minimalistisches Lern- und Forschungs-Logbuch für **Mechanistic Interpretability** — gebaut mit [Quarto](https://quarto.org/) und gehostet über GitHub Pages (vorerst *unlisted*).

## Lokales Setup

1. [Quarto CLI installieren](https://quarto.org/docs/get-started/) (einmalig, z. B. per `.deb` unter Linux oder `brew install --cask quarto` unter macOS).
2. Repository klonen und lokale Live-Vorschau starten:

```bash
quarto preview
```

## Täglicher Schreib-Workflow

### Option A: Kurzer Daily Log (Markdown / `.qmd`)

```bash
./scripts/new-log.sh "Tag 01: Backprop und Kettenregel"
# oder für ausgearbeitete Deep Dives:
./scripts/new-log.sh --notiz "Residual Stream als linearer Bus"
```

Danach einfach committen und pushen — GitHub Actions rendert und deployed automatisch:

```bash
git add .
git commit -m "log: tag 01"
git push
```

### Option B: Direkt aus einem Jupyter Notebook (`.ipynb`) bloggen

1. Neuen Ordner anlegen, z. B. `posts/2026-12-28-mein-experiment/`.
2. Dein Notebook dort als `index.ipynb` speichern und die **erste Zelle als Raw-Zelle** mit YAML-Frontmatter anlegen:

```yaml
---
title: "Mein Experiment"
date: 2026-12-28
type: notiz
phase: 3
categories: [notiz, notebook]
---
```

3. Notebook lokal (oder in Colab) ausführen und **mit gespeicherten Outputs** committen.
   - Standardmäßig rendert Quarto `.ipynb`-Dateien direkt aus den gespeicherten Outputs, sodass GitHub Actions weder PyTorch noch eine GPU benötigt.
   - Bei ausführbaren `.qmd`-Dateien sorgt `execute: freeze: auto` in `_quarto.yml` dafür, dass lokale Ergebnisse in `_freeze/` zwischengespeichert und in CI unverändert übernommen werden.

## Einmalig auf GitHub prüfen

Unter **Settings → Pages → Build and deployment → Source** muss **GitHub Actions** ausgewählt sein.

## Später von *unlisted* auf *öffentlich* umschalten

1. In `includes/head-unlisted.html` die Zeile `<meta name="robots" content="noindex, nofollow">` entfernen.
2. In `robots.txt` `Disallow: /` auf `Allow: /` ändern.
3. Optional in `_quarto.yml` einen RSS-Feed (`feed: true` im Listing von `index.qmd`) und ggf. eine eigene Domain (CNAME) ergänzen.
