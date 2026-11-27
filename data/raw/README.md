# Put real documents here

Name files `<company>_<year>_<doctype>.pdf` so the filters work, for example:

| File name | What it is | Where to get it |
|---|---|---|
| `allianz_2024_annual-report.pdf` | Allianz Group annual report | Allianz investor relations website |
| `deutsche-bank_2024_annual-report.pdf` | Deutsche Bank annual report | Deutsche Bank investor relations website |
| `commerzbank_2024_annual-report.pdf` | Commerzbank annual report | Commerzbank investor relations website |
| `bafin_2023_marisk.pdf` | MaRisk (Mindestanforderungen an das Risikomanagement), German | bafin.de (search "MaRisk Rundschreiben") |
| `eba_2020_loan-origination-guidelines.pdf` | EBA Guidelines on loan origination and monitoring (EBA/GL/2020/06) | eba.europa.eu |
| `eu_2024_ai-act.pdf` | EU AI Act, Regulation (EU) 2024/1689 | eur-lex.europa.eu |

Tips:
- Annual reports are 300+ pages; start with 2-3 documents, then add more.
- Year in the filename = the reporting year, not the publication year.
- After adding files run: `python -m findoc.cli ingest`
- PDFs in this folder are git-ignored (licensing / repo size).
