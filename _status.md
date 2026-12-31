# Aktueller Lernstand (Thread-Übergabe)

*(Interne Statusdatei — durch den führenden Unterstrich von Quarto ignoriert. Wird am Ende jeder Session im PR mitaktualisiert, damit jeder neue Chat-Thread sofort auf Stand ist.)*

## Wo ich gerade stehe
* **Phase:** Phase 2 — Transformer-Mathematik von Grund auf (Phase 1 abgeschlossen an Tag 06)
* **Zuletzt erledigt:** Tag 07 (2026-12-31) — 3Blue1Brown *Attention*-Video + Übung 06 (`06_self_attention_und_residual_stream.ipynb`: kausaler Self-Attention-Head, 1-Layer-Transformer auf Position-0-Kopie, QK- & OV-Heatmaps)
* **Als Nächstes dran:** Übung 07 (`_exercises/07_two_layer_composition_induction_head.ipynb`) — Multi-Head Attention im Residual Stream, 2-Layer-Composition (`'*'`-Marker-Problem & inhaltsbasierter Induction Head)

## Was konzeptionell schon gut sitzt
* **Training & Backprop:** Loss-Landschaft, Gradienten, Kettenregel (`micrograd`), Train/Val-Split, Under- vs. Overfitting (Kompressionsdruck).
* **Tensoren & `einsum`:** Shapes/Dimensionsübergänge und `einsum`-Intuition klicken durch Wiederholung.
* **Geometrie & Embeddings:** Kosinus-Ähnlichkeit, 1D-Richtungsproben, Johnson-Lindenstrauss / Fast-Orthogonalität in hohen Dimensionen (Brücke zu Superposition).
* **Self-Attention (Grundprinzip):** Arbeitsteilung QK-Circuit (Mischgewichte vor Softmax) vs. OV-Circuit ($W_U W_O W_V W_E$ hinter Softmax); 2-Layer-K-Composition über den Residual Stream ohne Zukunfts-Blick.

## Wo es noch hakt (gezielt wiederholen / einbauen)
* **Python-/PyTorch-Syntax frei abrufen:** Konzepte sind klar, aber freies Schreiben von `nn.Module`/Klassenvererbung, `AdamW`, Sampling-Schleifen und PyTorch-Bausteinen stockt noch ohne Vorlage.
* **Rollen der 6 Transformer-Matrizen:** Qualitatives Bauchgefühl für $W_E, W_Q, W_K, W_V, W_O, W_U$ sitzt noch nicht komplett eingerastet (Übung 07 vertieft genau das).
* **Abstraktion vs. Unter-der-Haube:** `nn.Module` macht Code sauberer, verleitet aber dazu, die dahinterliegenden Matrix-Operationen aus dem Blick zu verlieren — kurz bewusst halten.

## Parkplatz / Notizen für kommende Posts & Sitzungen
* *(Aktuell leer — hier landen spontane Ideen, Themenwünsche oder Fragen für den nächsten Blogpost.)*
