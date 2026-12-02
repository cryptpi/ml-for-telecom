# S3 — Machine Learning for Telecommunications Systems

**Institution:** Université Ibn Tofaïl — Faculté des Sciences, Kénitra  
**Program:** Master S3  
**Instructor:** Moussa Moussaoui (`moussa.moussaoui@uit.ac.ma`)  
**Official Syllabus:** [`syllabus/module_s3_syllabus.pdf`](syllabus/module_s3_syllabus.pdf) · **Reading List:** [`resources/README.md`](resources/README.md)

> Official course repository containing lecture notes, tutorials (**TD**), hands-on coding labs (**TP**), video lecture indexes, curated research readings, and Capstone Project guidelines for **Machine Learning for Telecommunications Systems**.

---

## Course Roadmap & Materials

| Unit | Topic | Lectures | TD | TP (Labs) | Videos |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[Chapter 01](lessons/chapter-01/)** | Advanced ML for Telecom: Beyond the Basics *(RL, Bayesian Opt., 5G/6G)* | [`lectures/`](lessons/chapter-01/lectures/) | [`td/`](lessons/chapter-01/td/) | [`tp/`](lessons/chapter-01/tp/) | [`videos/`](lessons/chapter-01/videos/) |
| **[Chapter 02](lessons/chapter-02/)** | ML for Antenna Design & Optimization *(Surrogates, PSO/GA, SAEA)* | [**Architecture Notes (PDF)**](lessons/chapter-02/lectures/chapter02_architecture.pdf) | [`td/`](lessons/chapter-02/td/) | [**TP 1: Linear Array SAEA**](lessons/chapter-02/tp-01/) | [`videos/`](lessons/chapter-02/videos/) |
| **[Chapter 03](lessons/chapter-03/)** | Intelligent Signal Processing *(Modulation CNNs, Autoencoders, Equalization)* | [`lectures/`](lessons/chapter-03/lectures/) | [`td/`](lessons/chapter-03/td/) | [TP 2: Modulation Classification *(soon)*](lessons/chapter-03/tp-02/) | [`videos/`](lessons/chapter-03/videos/) |
| **[Chapter 04](lessons/chapter-04/)** | Optimizing Network Systems with ML *(MIMO, Anomaly Detection, Resource Alloc., SON RL)* | [`lectures/`](lessons/chapter-04/lectures/) | [`td/`](lessons/chapter-04/td/) | [TP 3: Network Anomaly Detection *(soon)*](lessons/chapter-04/tp-03/) | [`videos/`](lessons/chapter-04/videos/) |
| **[Capstone](capstone/)** | Semester-Long Telecom ML Engineering Project | [Guidelines](capstone/README.md) | — | — | — |

---

## Repository Architecture

```text
MachineLearningForTelecom/
├── README.md                              # Course overview, roadmap & quick links
├── syllabus/
│   └── module_s3_syllabus.pdf             # Official Module S3 syllabus
├── resources/
│   ├── README.md                          # Curated 5G/6G, antenna, PHY & network ML papers (DOIs)
│   └── recommended_readings.csv           # Structured reading list
├── lessons/
│   ├── chapter-01/                        # Chapter 1: Advanced ML for Telecom
│   │   ├── lectures/                      # Lecture notes & slides (PDF)
│   │   ├── td/                            # Travaux Dirigés (problem sets)
│   │   ├── tp/                            # Travaux Pratiques (hands-on exercises)
│   │   └── videos/                        # Recorded lecture & tutorial links
│   ├── chapter-02/                        # Chapter 2: ML for Antenna Design & Optimization
│   │   ├── lectures/
│   │   │   └── chapter02_architecture.pdf # System & model architecture notes
│   │   ├── td/
│   │   ├── tp-01/                         # TP 1: Surrogate-Assisted Linear Array Synthesis
│   │   └── videos/
│   ├── chapter-03/                        # Chapter 3: Intelligent Signal Processing
│   │   ├── lectures/
│   │   ├── td/
│   │   ├── tp-02/                         # TP 2: Deep Learning for Modulation Classification
│   │   └── videos/
│   └── chapter-04/                        # Chapter 4: Optimizing Network Systems with ML
│       ├── lectures/
│       ├── td/
│       ├── tp-03/                         # TP 3: Unsupervised Network Anomaly Detection
│       └── videos/
└── capstone/                              # Semester-long Capstone Project specifications
```

---

## Getting Started (Students)

1. **Clone the repository** (and pull regularly as new chapters, TDs, TPs, and video links are released):
   ```bash
   git clone <repo-url>
   cd MachineLearningForTelecom
   ```

2. **Run a Practical Lab (e.g., TP 1 in Chapter 02):**
   Each TP folder is self-contained with its own `requirements.txt`, lab sheet (`docs/`), code package, and automated `pytest` self-checks:
   ```bash
   cd lessons/chapter-02/tp-01
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pytest -v
   python3 -m chapter02_antenna_ml.run_tp1 --n-init 600 --rounds 6 --hpbw-max 11.0
   ```

3. **Stay Updated:**
   ```bash
   git pull origin main
   ```
