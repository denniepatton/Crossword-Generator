# Crossword Generator

Generate a printable crossword puzzle from a **custom word bank** with clues.

The included example is a 140-clue crossword I made as part of my proposal to my now fiancé - it works!
Feel free to use that example as a template and make your own crossword puzzle.

---

## Quick Start

```bash
# 1 — Clone the repo
git clone https://github.com/denniepatton/Crossword-Generator.git
cd Crossword-Generator

# 2 — Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 3 — Run the bundled example
python generate_crossword.py --example
```

The `--example` flag reads `config/answers_clues.tsv` and writes three PDFs
to `example/`:

| File | Description |
|------|-------------|
| `crossword_grid.pdf` | Blank numbered grid (the puzzle to solve) |
| `crossword_key.pdf` | Filled grid with all answers |
| `crossword_answers.pdf` | Across / Down clue sheet for printing |

### Run with your own words

Create a **tab-separated** file (`ANSWER<tab>CLUE`, one per line):

```tsv
PYTHON	A snake or a language
GITHUB	Where code lives
CROSSWORD	You're making one right now!
```

Then:

```bash
python generate_crossword.py my_words.tsv grid.pdf key.pdf clues.pdf
```

All four positional arguments are optional and have sensible defaults.
Run `python generate_crossword.py --help` for the full list.

You can also set `--seed <int>` for reproducible grids.

---

## Example

The `example/` directory contains pre-generated output from the bundled word
bank — **140 custom clues** crafted as an engagement crossword, packed with
references to trips, inside jokes, favorite restaurants, and shared memories.

> _"What is hosted by [JENNINGS]?"_ → **JEOPARDY**

---

## How It Works

The generator follows a **multi-phase heuristic** approach:

1. **Word loading & preprocessing**
   The TSV file is read, answers are upper-cased, and a *crossability score*
   is computed for each word (how many distinct letters it shares with the
   rest of the bank). Words shorter than 3 letters are discarded.

2. **Greedy initial placement**
   Words are sorted by a combination of length and crossability. The first
   word is placed at the origin, and subsequent words are positioned by
   scanning for letter-level intersections with already-placed words.
   Candidate positions are scored by a formula that rewards overlaps (shared
   cells), penalises isolated tails, and includes a one-step look-ahead for
   *prospective* overlaps with remaining words.

3. **Constraint propagation**
   *Forward checking* — after every tentative placement, the algorithm
   verifies that every remaining word still has at least one legal position.
   If not, the placement is rejected.
   *MRV / degree* ordering — the next word to place is chosen by
   Minimum Remaining Values (fewest legal positions) with ties broken by
   degree (most intersections with placed words).

4. **Backtracking**
   When no word can be placed, the algorithm undoes the last several
   placements (configurable depth) and retries with alternative candidates.

5. **Refinement**
   After all words are placed, a local-search pass tries to relocate each
   word to a position that reduces the overall grid bounding box.

6. **Large Neighbourhood Search (LNS)**
   A percentage of words are removed and re-inserted using multiple
   strategies (random, boundary-targeting, structure-breaking, etc.).
   The best-found layout is kept. Multiple "top-k" solutions are maintained
   and occasionally recombined.

7. **PDF rendering**
   The final grid is normalised, numbered according to standard crossword
   convention (top-to-bottom, left-to-right), and rendered with ReportLab
   into three separate PDFs.

---

## Limitations & Notes

* **Not a standard "American-style" crossword.** Traditional American
  crosswords enforce 180° rotational symmetry, fully interlocking grids, and
  limits on black-square runs. This generator does **not** impose those
  rules — and for good reason: those constraints are fundamentally
  incompatible with a *fixed, custom word bank*. When every word must appear,
  symmetry and density constraints become unsatisfiable for most input sets.

* **Heuristic, not exact.** The placement algorithm is greedy with
  backtracking and LNS refinement. It is not guaranteed to find a globally
  optimal layout, but in practice it reliably places 100+ word banks in
  compact grids.

* **Runtime.** For ~140 words the generator typically finishes in a few
  minutes, but heavily depends on the word bank's letter-overlap
  characteristics. The search parameters at the top of
  `generate_crossword.py` can be tuned.

---

## Project Structure

```
Crossword-Generator/
├── generate_crossword.py      # Main script
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT license
├── config/
│   ├── answers_clues.tsv      # Example word bank (126 clues)
│   ├── Helvetica-Regular.ttf  # Font used by the PNG renderer
│   └── Clues.xlsx             # Original clue spreadsheet
└── example/
    ├── crossword_grid.pdf     # Pre-generated blank grid
    ├── crossword_key.pdf      # Pre-generated answer key
    └── crossword_answers.pdf  # Pre-generated clue sheet
```

---

## License

MIT — see [LICENSE](LICENSE) for the full text.
