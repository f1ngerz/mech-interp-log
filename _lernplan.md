# Lernplan: AI Interpretability in der Tiefe

Dieser Lernplan ist speziell auf dein Profil zugeschnitten: **Physik-Bachelor (vor ~10 Jahren) + IT-Systemadministration**.

> [!NOTE]
> **Herkunft & Qualitätsanspruch dieses Lernplans**
> Dieser Lernplan ist **kein Lehrbuch**, sondern eine strukturierte Landkarte zu den **Original-Primärquellen** der Mechanistic-Interpretability-Forschung (Stand 2025/2026). Die Struktur und Reihenfolge orientieren sich an den etablierten Standard-Curricula des Feldes:
> * [**Neel Nandas Roadmap (Sept. 2025)**](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher) (Leiter des Mech-Interp-Teams bei Google DeepMind)
> * [**ARENA 3.0 Curriculum**](https://www.arena.education/curriculum) (Open-Source-Ausbildungsprogramm für Technical AI Safety & Interpretability)
> * [**Anthropic Transformer Circuits Thread**](https://transformer-circuits.pub/) (die maßgeblichen Grundlagen- und 2025er-Circuit-Tracing-Paper)
> * [**Andrej Karpathy: Neural Networks – Zero to Hero**](https://karpathy.ai/zero-to-hero.html) (für die tiefen PyTorch-/GPT-Grundlagen)
> * **Peer-reviewed Paper & Workshops** auf arXiv und dem [ICML Mechanistic Interpretability Workshop](https://mechinterpworkshop.com/).
>
> Alle unten verlinkten Paper, Kurse und Open-Source-Repositories sind direkte Primärquellen — die Mathematik und dein eigener PyTorch-Code dienen dir dabei als „Ground Truth“.

> [!TIP]
> **Dein unfairer Vorteil als Physiker & Sysadmin**
> Mechanistic Interpretability (MI) fühlt sich viel eher wie **Experimentalphysik an künstlichen Systemen** an als wie klassische Softwareentwicklung. Du bringst drei Dinge mit, die vielen Quereinsteigern fehlen:
> 1. **Mathematische Intuition**: Vektorräume, Basiswechsel, Eigenwerte/SVD, Tensor-/Indexnotation (`einsum`), statistische Physik und Phasenübergänge liegen bei dir nur „unter Staub“, nicht bei Null.
> 2. **Wissenschaftliches Denken**: Hypothesen aufstellen, Störungen (Ablationen/Patching) anlegen, Kontroll-Experimente fahren, Fehlinterpretationen misstrauen.
> 3. **Infrastruktur-Kompetenz**: Linux, Python-Environments, SSH, GPU-Server/Cloud-VMs, Git und Reproduzierbarkeit bremsen dich nicht aus.

---

## Überblick: Der 5-Phasen-Pfad (ca. 6–9 Monate berufsbegleitend)

Kalkuliert mit **7–10 Stunden pro Woche** (z. B. 45–60 min täglich + ein längerer Block am Wochenende). Wenn es mal weniger ist, skaliert der Plan einfach mit — Kontinuität schlägt Tempo.

```mermaid
flowchart LR
    P1["Phase 1: Fundament<br/>(4-6 Wochen)<br/>Mathe-Refresh & PyTorch"] --> P2["Phase 2: Transformer-Mathe<br/>(4-6 Wochen)<br/>Residual Stream & OV/QK"]
    P2 --> P3["Phase 3: Kern-MI<br/>(6-8 Wochen)<br/>Circuits, Patching & Superposition"]
    P3 --> P4["Phase 4: Moderne MI<br/>(4-6 Wochen)<br/>SAEs, Transcoder & Tracing"]
    P4 --> P5["Phase 5: Eigene Forschung<br/>(fortlaufend)<br/>1-5-Tage-Sprints & Publikation"]
```

> [!IMPORTANT]
> **Leitprinzip (nach Neel Nandas Roadmap 2025):**
> Vermeide die „Endlos-Lese-Falle“. Lerne in jeder Phase nur so viel Theorie, dass du **sofort Code schreiben und eigene kleine Experimente durchführen** kannst. Sobald du Phase 3 abgeschlossen hast, lernst du am schnellsten durch **kurze, eigenständige Mini-Forschungsprojekte (1–5 Tage)**.

---

## Phase 1: Reaktivierung — Mathematik, Python & Deep Learning (Woche 1–6)

**Ziel:** Deine Physik-Mathematik wieder scharf schalten und ein tiefes Verständnis von Backpropagation, Optimierung und PyTorch aufbauen — ohne Black-Box-Bibliotheken.

### Mathematische Kernthemen (Physik-Brücke)
* **Lineare Algebra in hohen Dimensionen:** Skalarprodukte, Projektionen, Singulärwertzerlegung (SVD: $A = U \Sigma V^T$), Niedrigrang-Approximationen, Kosinus-Ähnlichkeit und das Phänomen, dass es in $\mathbb{R}^d$ exponentiell viele *fast orthogonale* Vektoren gibt (Johnson-Lindenstrauss-Intuition — später der Schlüssel zu *Superposition*).
* **Mehrdimensionale Analysis & Matrix-Differentiation:** Kettenregel auf Tensoren, Jacobian, Vector-Jacobian Products (VJP = Backpropagation).
* **Wahrscheinlichkeit & Informationstheorie:** Kreuzentropie ($H(p, q) = -\sum p_i \log q_i$), KL-Divergenz ($D_{\text{KL}}(p \| q)$), Softmax als Boltzmann-Verteilung mit Temperatur $T$:
  $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

### Verifizierte Primärquellen & Meilensteine
1. **Auffrischung (parallel, 1–2 Wochen):**
   * [3Blue1Brown (YouTube)](https://www.youtube.com/c/3blue1brown): Serien *„Essence of Linear Algebra“* & *„Neural Networks / Transformers“* (schnelle visuelle Reaktivierung).
   * Terence Parr & Jeremy Howard (2018): [*The Matrix Calculus You Need For Deep Learning* (arXiv:1802.01528)](https://arxiv.org/abs/1802.01528) — kompakt und formal sauber zum Nachschlagen.
2. **Hands-on Deep Learning von Grund auf (2–3 Wochen):**
   * Andrej Karpathy: [*Neural Networks: Zero to Hero* (Kurs-Übersicht)](https://karpathy.ai/zero-to-hero.html) & [GitHub-Repo (`karpathy/nn-zero-to-hero`)](https://github.com/karpathy/nn-zero-to-hero) — baue `micrograd` (Autograd-Engine in ~100 Zeilen Python) und `makemore` (MLP, BatchNorm, Backprop von Hand).
   * Lerne **`einops`** (`rearrange`, `einsum`) von Tag 1 an. Als Physiker wirst du Einstein-Summenkonvention lieben — und der gesamte MI-Code nutzt sie.
3. **Optionaler Feinschliff (1 Woche):**
   * [ARENA 3.0 — Curriculum](https://www.arena.education/curriculum), Chapter 0 (*Prerequisites*): ausgewählte PyTorch-/Backprop-/Optimierungs-Übungen.

### Abschluss-Meilenstein Phase 1
* [ ] Eigenes Autograd + kleines MLP in reinem PyTorch (einmal ohne `nn.Linear` nachgebaut, danach idiomatisch mit `einops`).
* [ ] **Blog-Deep-Dive #1:** *„Backpropagation als Kettenregel auf Tensoren — und warum Softmax wie statistische Mechanik aussieht“*.

---

## Phase 2: Transformer-Mathematik von Grund auf (Woche 7–12)

**Ziel:** Den Transformer nicht als Schaltbild aus Kästchen sehen, sondern als **linearen Informationskanal (Residual Stream)**, in den Attention-Heads und MLPs additiv lesen und schreiben.

### Mathematische Kernthemen
* **Residual Stream View:** Der Zustand nach Layer $l$ ist eine Summe aller vorherigen Beiträge:
  $$x_l = x_0 + \sum_{k=1}^{l} \text{Attn}_k(x_{k-1}) + \sum_{k=1}^{l} \text{MLP}_k(\tilde{x}_{k-1})$$
* **Bilinearität von Attention (QK- und OV-Circuits):**
  * **QK-Circuit** ($W_{QK}^h = W_Q^{h\,T} W_K^h$): bestimmt, *wohin* ein Head schaut (Aufmerksamkeitsmuster $A^h$).
  * **OV-Circuit** ($W_{OV}^h = W_O^h W_V^h$): bestimmt, *welche Information* kopiert/transformiert wird.
  * Composition: Q-, K- und V-Composition zwischen Layern (warum 2-Layer-Attention-only-Modelle *Induction Heads* bauen können).
* **LayerNorm / RMSNorm & Positional Embeddings (insb. RoPE):** Rotationsmatrizen in 2D-Unterräumen — klassische Physik-Geometrie.

### Verifizierte Primärquellen & Meilensteine
1. **Implementierung:** Karpathys *Let's build GPT from scratch* (Teil von [Zero to Hero](https://karpathy.ai/zero-to-hero.html)) + [ARENA 3.0 — Chapter 1 (*Transformer Interpretability*)](https://www.arena.education/chapter1): Implementiere GPT-2 Small komplett selbst in PyTorch und lade die echten OpenAI-Gewichte hinein, bis deine Logits auf $10^{-4}$ übereinstimmen.
2. **Pflichtlektüre (mit Stift & Papier durchrechnen!):**
   * Elhage et al. (Anthropic, 2021): [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)
   * Olsson et al. (Anthropic, 2022): [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/) ([arXiv:2209.11895](https://arxiv.org/abs/2209.11895))

### Abschluss-Meilenstein Phase 2
* [ ] Eigene GPT-2-Implementierung + Visualisierung der QK- und OV-Matrizen eines 1- und 2-Layer-Attention-only-Modells.
* [ ] **Blog-Deep-Dive #2:** *„Der Residual Stream als gemeinsamer Bus: QK- und OV-Matrizen Schritt für Schritt hergeleitet“*.

---

## Phase 3: Kern-Methoden der Mechanistic Interpretability (Woche 13–20)

**Ziel:** Die klassischen Werkzeuge beherrschen, mit denen wir kausale Hypothesen über das Innere eines Modells testen (statt nur Korrelationen anzuschauen).

### Konzepte & Mathematik
1. **Logit Lens & Direct Logit Attribution (DLA):** Projektion beliebiger Zwischenaktivierungen auf die Unembedding-Matrix $W_U$ — welche Komponente trägt direkt zu Logit $A$ vs. $B$ bei?
2. **Kausale Interventionen (das „Experiment“ in der MI):**
   * **Activation Patching (Causal Tracing):** Aktivierungen eines sauberen Laufs in einen korrumpierten Lauf einsetzen und den Effekt auf die Logit-Differenz messen.
   * **Path Patching & Attribution Patching:** Schnelle 1.-Ordnung-Taylor-Approximation von Activation Patching über Gradienten:
     $$\Delta \mathcal{L} \approx (a_{\text{clean}} - a_{\text{corrupt}}) \cdot \nabla_a \mathcal{L}$$
   * **Ablationen:** Zero-, Mean- und Resample-Ablation (und warum Zero-Ablation Out-of-Distribution-Artefakte erzeugt).
3. **Lineare Repräsentationen & Probing:** Linear Representation Hypothesis, Difference-in-Means, Logistic/Ridge Probes, Activation Steering.
4. **Superposition & Polysemantizität (Physik-Highlight!):**
   * Warum ein Modell $M \gg d$ Features in einem $d$-dimensionalen Raum unterbringt (Sparsity macht Interferenz klein).
   * Geometrie von Polytopen (Pentagon, Tetraeder, Thomson-Problem-Analogien) und Phasenübergänge als Funktion der Feature-Sparsity.
5. **Grokking & Algorithmische Circuits:**
   * Modulare Addition $(a + b) \bmod p$: Wie ein 1-Layer-Transformer diskrete Fourier-Transformationen und trigonometrische Identitäten ($\cos(\omega(a+b))$) lernt!

### Verifizierte Primärquellen & Tooling
* **Tool:** [`TransformerLens` (GitHub)](https://github.com/TransformerLensOrg/TransformerLens) (HookPoints auf jeder Aktivierung) + `Plotly`/`Matplotlib`.
* **Curriculum:** [ARENA 3.0 — Chapter 1](https://www.arena.education/chapter1) (Induction Heads, Indirect Object Identification / IOI-Circuit in GPT-2 Small, Toy Models of Superposition, Grokking).
* **Pflichtlektüre:**
  * Wang et al. (2022): [*Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small* (arXiv:2211.00593)](https://arxiv.org/abs/2211.00593)
  * Elhage et al. (Anthropic, 2022): [*Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html)
  * Nanda et al. (2023): [*Progress Measures for Grokking via Mechanistic Interpretability* (arXiv:2301.05217)](https://arxiv.org/html/2301.05217)

### Abschluss-Meilenstein Phase 3
* [ ] Reproduziere den **IOI-Circuit** oder das **Fourier-Grokking-Experiment** eigenständig im Notebook.
* [ ] Baue ein kleines **Toy Model of Superposition** und plotte das Phasendiagramm (Feature-Wichtigkeit vs. Sparsity).
* [ ] **Blog-Deep-Dive #3:** *„Wie ein Transformer Fourier-Analyse für modulare Arithmetik entdeckt“* (oder deine Superposition-Analyse).

---

## Phase 4: Moderne Interpretability (2024–2026) — SAEs, Transcoder & Circuit Tracing (Woche 21–26)

**Ziel:** Den Übergang von kleinen Spielzeug- und GPT-2-Circuits zu modernen, größeren Modellen (Gemma-2, Llama-3, Qwen) und aktuellen Methoden verstehen.

### Konzepte & Mathematik
1. **Sparse Autoencoders (SAEs) & Dictionary Learning:**
   * Zerlegung polysemantischer Aktivierungen $x \in \mathbb{R}^d$ in eine übervollständige, dünn besetzte Basis $z \in \mathbb{R}^M$ ($M \gg d$):
     $$z = \sigma(W_{\text{enc}} x + b_{\text{enc}}), \qquad \hat{x} = W_{\text{dec}} z + b_{\text{dec}}$$
     $$\mathcal{L}(x) = \|x - \hat{x}\|_2^2 + \lambda \|z\|_1$$
   * Moderne Varianten: **JumpReLU**, **TopK / BatchTopK SAEs**, **Matryoshka SAEs** — und bekannte Probleme (*Feature Absorption*, *Feature Splitting*, Rekonstruktionsfehler vs. L0-Sparsity).
2. **Transcoder, Crosscoder & Attribution Graphs (Anthropic 2025):**
   * Statt nur *Aktivierungen* zu zerlegen, ersetzen **Transcoder** / **Cross-Layer Transcoders (CLTs)** die nichtlinearen MLPs durch lineare Kombinationen interpretierbarer Features.
   * **Attribution Graphs** (März 2025): Wie man damit mehrstufiges Denken, Planung oder Halluzinations-Auslöser in Modellen nachzeichnet.
3. **Pragmatische Interpretability & „Model Biology“ (2025/2026):**
   * Warum das Feld sich teilweise von „vollständigem Reverse-Engineering aller Gewichte“ hin zu pragmatischer *Model Biology* bewegt: Deception-/Sycophancy-Erkennung, Probes vs. SAEs (wann schlägt eine simple lineare Probe einen SAE?), Chain-of-Thought-Monitoring.

### Verifizierte Primärquellen & Tooling
* **Tools:**
  * [`SAELens` (GitHub)](https://github.com/decoderesearch/SAELens) + [**Neuronpedia**](https://www.neuronpedia.org/) ([GitHub](https://github.com/hijohnnylin/neuronpedia)) — vortrainierte SAEs & Transcoder für Gemma-2-2B / GPT-2 / Llama-3 im Browser und per API erkunden.
  * [`circuit-tracer` (GitHub)](https://github.com/safety-research/circuit-tracer) — Anthropics Open-Source-Tooling für Attribution Graphs (inkl. Tutorial-Notebooks für Gemma-2-2B & Llama-3.2-1B).
  * [`nnsight` (GitHub)](https://github.com/ndif-team/nnsight) + **NDIF** ([nnsight.net](https://nnsight.net/)) — erlaubt Interventionen auf großen Open-Weight-Modellen remote, ohne eigene H100-Server.
* **Pflichtlektüre:**
  * Bricken et al. (Anthropic, 2023): [*Towards Monosemanticity*](https://transformer-circuits.pub/2023/monosemantic-features/index.html)
  * Templeton et al. (Anthropic, 2024): [*Scaling Monosemanticity*](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
  * Ameisen et al. (Anthropic, März 2025): [*Circuit Tracing: Revealing Computational Graphs in Language Models*](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
  * Lindsey et al. (Anthropic, März 2025): [*On the Biology of a Large Language Model*](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
  * Sharkey et al. (2025): [*Open Problems in Mechanistic Interpretability* (arXiv:2501.16496)](https://arxiv.org/abs/2501.16496) — Landkarte offener Forschungsfragen.
  * Neel Nanda (Sept. 2025): [*How To Become A Mechanistic Interpretability Researcher* (Alignment Forum)](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)

### Abschluss-Meilenstein Phase 4
* [ ] Lade ein vortrainiertes SAE oder einen Transcoder (z. B. über `SAELens` / `circuit-tracer` für Gemma-2-2B), finde ein konkretes Phänomen (z. B. Mehrsprachigkeit Deutsch/Englisch, Zahlenvergleich oder Reime), erstelle einen Attribution Graph und verifiziere deine Hypothese durch **Intervention (Steering/Clamping)**.
* [ ] **Blog-Deep-Dive #4:** Dokumentation deines ersten vollständigen Attribution-Graph-Experiments inkl. Gegenprobe (was hat *nicht* funktioniert?).

---

## Phase 5: Eigene Mini-Forschungsprojekte (ab Monat 7, fortlaufend)

**Ziel:** Vom Nachvollziehen zum eigenständigen Forschen. Das ist der Punkt, an dem dein Blog zu einem echten Forschungs-Notizbuch wird.

### Das 1–5-Tage-Mini-Projekt-Format
Statt sofort ein riesiges Paper zu planen, fahre wiederholt kurze Forschungs-Sprints:
1. **Tag 1 — Frage & Hypothese:** Wähle eine eng begrenzte, falsifizierbare Frage. Prüfe kurz, ob das Phänomen im Modell überhaupt zuverlässig auftritt (Behavioral Check!).
2. **Tag 2–3 — Messen & Intervenieren:** Logit Lens, Patching, Probes, SAE/Transcoder-Features. Teste immer eine **Nullhypothese / Baseline**.
3. **Tag 4 — Falsifikation & Stress-Test:** Versuche aktiv, deine eigene Erklärung kaputt zu machen (andere Prompts, andere Sprachen, Zufalls-Features als Kontrolle).
4. **Tag 5 — Aufschreiben & Teilen:** Klarer, ehrlicher Write-up auf deinem Blog (inkl. negativer Ergebnisse!).

### Ideen für erste kleine Forschungsprojekte (gut machbar auf 1 GPU)
* **Deutsch vs. Englisch im Residual Stream:** Wo genau konvergieren Konzepte in mehrsprachigen Modellen (z. B. Gemma-2-2B oder Qwen) — und gibt es sprachspezifische „Übersetzungs-Heads“?
* **Physik- & Einheiten-Rechnen:** Wie verarbeitet ein kleines Modell physikalische Größenordnungen oder Einheitenumrechnungen (z. B. km/h ↔ m/s) — eher als Lookup-Tabelle oder über kontinuierliche Zahlenstrahlen?
* **Replikation & Variation:** Nimm ein aktuelles Poster vom [Mechanistic Interpretability Workshop (ICML/NeurIPS)](https://mechinterpworkshop.com/) und teste, ob das Ergebnis auf einer anderen Modellfamilie oder leicht geänderten Prompts noch hält.
* **Probes vs. SAEs bei konkreten Failure Modes:** Vergleiche einfache lineare Probes mit SAE-Features bei der Erkennung von Unsicherheit/Halluzinationen.

### Wo man später teilen & Feedback holen kann
* **Erstmal:** Dein Blog mit Freunden + GitHub-Repo mit reproduzierbarem Notebook.
* **Wenn du bereit für die Community bist:** [AI Alignment Forum](https://www.alignmentforum.org/) / LessWrong (sehr offen für gut gemachte, ehrliche Mini-Forschungsposts!), EleutherAI / Mech Interp Discord, oder Programme wie ARENA / MATS.

---

## Praktisches Setup: Hardware, Compute & Wochenrhythmus

### Hardware & Compute (Realitäts-Check)
Du brauchst **keinen eigenen GPU-Cluster**:
* **Phase 1–2:** Jeder normale Laptop (CPU) oder kostenloses Google Colab / Kaggle (T4 GPU) reicht völlig.
* **Phase 3–5:**
  * **Kostenlos:** Google Colab / Kaggle Notebooks (für GPT-2 Small, Pythia-160M/410M, Gemma-2-2B in `bfloat16`) + **NDIF / `nnsight`** für größere Modelle.
  * **Günstig on-demand (~0,20–0,60 €/Std.):** RunPod oder Vast.ai (z. B. RTX 4090 / A100) — als Sysadmin bist du per SSH + `tmux` + `uv` in 5 Minuten startklar.

### Empfohlener Wochenrhythmus (nachhaltig neben dem Job)
| Tag | Fokus | Dauer | Blog-Output |
| :--- | :--- | :--- | :--- |
| **Mo – Do** | Theorie lesen/rechnen oder kleine Code-Übung | 45–60 min | Kurzer **Daily Log** (5–10 min, 100–250 Wörter) |
| **Fr** | Konsolidierung: Offene Fragen sortieren, Code aufräumen | 30–45 min | Kurzer Wochenrückblick / Fragen-Update |
| **Sa oder So** | Tiefen-Session: Experiment / Notebook / Implementierung | 2–4 Std. | Optional: kleiner **Deep Dive** mit Plot/Formel |
| **1 Ruhetag** | Bewusst Pause (das Gehirn konsolidiert Mathe im Schlaf!) | — | — |
