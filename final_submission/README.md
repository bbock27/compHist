# 1950 Survey of Consumer Finances: data and code

This folder reproduces the tables, figures, and survey estimates in the essay
(`Optimistic_Consumer_essay.pdf`) and the technical paper (`Technical_Paper.pdf`),
starting from the raw punch-card file.

## Setup

The code needs Python 3.12. From this folder, create a conda environment and install
the packages:

```bash
conda create -n scf1950 python=3.12
conda activate scf1950
python -m pip install -r requirements.txt
```

## Run

Run the scripts in this order. None of them take arguments.

```bash
python clean_scf1950.py
python analysis_attitudes.py
python analysis_attitudes_2.py
python figures_attitudes.py
```

Keep all the files in one folder. Each script uses files made by the ones before it.

| Script | What it does | Writes to |
|---|---|---|
| `clean_scf1950.py` | Reads and cleans the raw card file | `clean/` |
| `analysis_attitudes.py` | Group comparisons, regressions, and clustering check | `output/attitudes/` |
| `analysis_attitudes_2.py` | Wives and husbands, savings, reasons, and assumption checks | `output/attitudes/` |
| `figures_attitudes.py` | Draws the figures | `output/attitudes/` |

`scf_survey.py` sets up the survey weights and is loaded by the other scripts. It does
not need to be run.

## Where to find the results

- `output/attitudes/report.txt` and `report_2.txt` list the survey estimates used in the papers.
- `clean/cleaning_report.txt` lists every check and repair made to the raw data.

| Figure | File in `output/attitudes/` |
|---|---|
| Essay, Figure 1 | `fig2_sex_of_head.png` |
| Essay, Figure 2 | `fig5_insecurity_liquid_assets.png` |
| Essay, Figure 3 | `fig1_outlook_by_speaker.png` |
| Technical paper, Figure 1 | `fig4_odds_ratios.png` |

## Data

`03612-0001-Data-card_image.txt` is the raw card-image file for the Survey of Consumer
Finances, 1950 (ICPSR study 3612).
