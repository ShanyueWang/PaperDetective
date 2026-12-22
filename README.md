<h1 align="center">🔎 PaperDetective</h1>

<p align="center">
  <strong>A Codex skill for checking whether a paper’s experiments support its claims.</strong><br>
  Give Codex a PDF, an arXiv link, or an OpenReview link. Get a report with page references,<br>
  recalculated values, error bounds, and a clear account of what remains unverified.
</p>

## What it checks

| Area | Questions PaperDetective investigates |
| --- | --- |
| 🧮 Tables | Do the averages and rankings add up? Would restoring a baseline’s original score change the winner? |
| 📈 Figures | Do curves and error bands match the caption? Can a seeded random sequence reproduce the fluctuations? |
| 📚 Related papers | Do papers share results, figures, or passages? Do they credit the same source? |
| ⚖️ Evaluation | Are the scores possible under the stated protocol? Did competing methods use comparable budgets and data splits? |
| 🧾 Code and logs | Can the recorded runs reproduce the published results? Were failures or filtering steps left out? |

For public papers, Codex follows leads to original sources, earlier versions, and corrections. Private drafts and logs stay local by default.

## Installation

You need Python 3.10+ and a GitHub account with access to this repository.

```bash
git clone https://github.com/ShanyueWang/PaperDetective.git
cd PaperDetective
python3 install.py
```

The installer creates an isolated Python environment and installs the dependencies. No additional API key is required.

## Usage

Start a new Codex chat, attach a paper or paste its link, and try this prompt.

> Use `$paper-detective` to audit this paper. Prioritize discrepancies that could change its main conclusions.

By default, the skill checks the full paper and appendices and writes in English. You can specify a different language or narrow the scope.

| Goal | Prompt |
| --- | --- |
| Compare papers | Use `$paper-detective` to compare these two papers and trace any shared results to their sources. |
| Check one figure | Use `$paper-detective` to check whether the highlighted figure’s mean curve and error bands match the caption. |
| Review a draft | Use `$paper-detective` to check my draft against the plotting code and run logs. Flag any results you can’t reproduce. |

---

Licensed under the [MIT License](LICENSE).
