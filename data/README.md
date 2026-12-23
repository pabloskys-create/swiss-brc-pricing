# data/

| Path | In git? | Content |
|---|---|---|
| `term_sheets/` | no | Issuer PDFs, kept locally only |
| `brc_terms.csv` | yes | Parameters extracted from the term sheets (phase 5, not created yet) |

`.gitignore` works as an allow-list here: anything new in this folder stays local
unless it is explicitly added. `tests/test_repo_rules.py` checks this.
