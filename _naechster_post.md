# Notizen für den nächsten Blogpost

*(Interne Merkliste — durch den führenden Unterstrich von Quarto ignoriert. Nach dem Einbau in den nächsten Post können erledigte Punkte hier wieder entfernt werden.)*

## Zu Übung 04 (MLP & Embeddings)

- **Johnson-Lindenstrauss-Lemma & Embedding-Dimension $d$ vs. Vokabulargröße $V$:**
  - **Ausgangsfrage:** Wenn man statt One-Hot-Vektoren einen $d$-dimensionalen Embedding-Raum mit $d < V$ nutzt — wird der Raum bei großem Vokabular irgendwann zu „eng“ / nicht hochauflösend genug?
  - **Kein festes lineares Verhältnis „Dimensionen pro Eintrag“, sondern drei Regimes über die erlaubte Richtungs-Überlappung $\varepsilon \in [0, 1]$:**
    - $\varepsilon = 0$ (echte Orthogonalität, null Interferenz): $d \ge V$ (One-Hot).
    - $0 < \varepsilon < 1$ (Fast-Orthogonalität): Nach dem **Johnson-Lindenstrauss-Lemma** genügt $d \sim \frac{\log V}{\varepsilon^2}$ — $d$ wächst also nur **logarithmisch** mit $V$ (bzw. es passen exponentiell viele fast-orthogonale Richtungen in $\mathbb{R}^d$). Teuer ist nicht $V$, sondern kleine Interferenz $\varepsilon$ (halbe Überlappung $\Rightarrow$ 4× so viele Dimensionen).
    - $\varepsilon = 1$ (maximale Richtungs-Überlappung, Unterscheidung nur noch über Skalarwert/Länge): $d = 1$ (für lineare Schichten/Skalarprodukte unbrauchbar).
  - **Brücke nach vorn (Interpretability & LLMs):** Direkter Vorläufer von **Superposition** (mehr Konzepte als Dimensionen im Raum durch fast-orthogonale Richtungen) sowie dem **Softmax Bottleneck** (Rang-Grenze, wenn $d$ kleiner ist als die intrinsische Dimensionalität der Aufgabe).
