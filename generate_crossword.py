#!/usr/bin/env python3
"""
Crossword Grid Generator
========================
Generates a crossword-style grid from a custom word bank with clues.

Given a TSV file of answers and clues, this script uses a heuristic placement
algorithm (with backtracking, Large Neighborhood Search refinement, and
forward-checking) to fit every word into an interlocking grid. It then
produces three PDF outputs:

  1. **Blank grid** — numbered cells, no letters (the puzzle to solve).
  2. **Answer key** — the same grid with letters filled in.
  3. **Clue sheet** — across / down clues laid out for printing.

Usage
-----
```bash
# Run with the bundled example (engagement crossword)
python generate_crossword.py --example

# Run with your own word bank
python generate_crossword.py my_words.tsv grid.pdf key.pdf clues.pdf
```

Requires: Pillow, ReportLab  (see requirements.txt)
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors as reportlab_colors
from reportlab.lib.pagesizes import landscape, letter as letter_pagesize
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR / "config"
EXAMPLE_DIR = SCRIPT_DIR / "example"


# ---------------------------------------------------------------------------
# Grid / rendering constants
# ---------------------------------------------------------------------------
CELL_PX = 30
MIN_WORD_LEN = 3

# ---------------------------------------------------------------------------
# Heuristic search parameters
# ---------------------------------------------------------------------------
MAX_HEURISTIC_ATTEMPTS = 1000       # Full restart attempts
HEURISTIC_RANDOM_RESTARTS = 100     # Random restarts for tie-breaking
PROSPECTIVE_OVERLAP_WEIGHT = 0.2    # Weight for prospective overlaps
ENABLE_FORWARD_CHECKING = True

# Grid scoring weights
DENSITY_WEIGHT = 0.3
COMPACTNESS_WEIGHT = 0.2
TARGET_ASPECT_RATIO = 1.0
ASPECT_RATIO_WEIGHT = 0.1

# Large Neighborhood Search (LNS)
MULTI_LEVEL_LNS = True
LNS_MAX_ITERATIONS = 200
LNS_ITERATIONS = 10
LNS_REMOVAL_PERCENTAGE = 5

# Backtracking / refinement
BACKTRACKING_DEPTH = 10
BOUNDARY_TOUCH_PENALTY = 0.5
HEURISTIC_REFINEMENT_PASSES = 1000

# ---------------------------------------------------------------------------
# Font / PDF constants
# ---------------------------------------------------------------------------
FONT_SIZE = 15
FONT_TARGET_FILENAME = "Helvetica-Regular.ttf"
FONT = None

PDF_NUMBER_FONT_SIZE = 6
PDF_LETTER_FONT_SIZE = 15
PDF_FONT_NAME = "Helvetica"
PDF_NUMBER_FONT_NAME = "Helvetica"
PDF_GRID_LINE_WIDTH = 0.5


def load_font():
    """Load the TTF font, searching config/ and the current directory."""
    global FONT
    candidates = [
        CONFIG_DIR / FONT_TARGET_FILENAME,
        Path(FONT_TARGET_FILENAME),
    ]
    for font_path in candidates:
        if font_path.exists():
            FONT = ImageFont.truetype(str(font_path), FONT_SIZE)
            print(f"Loaded font: {font_path}")
            return
    # Fallback: let Pillow use its default
    FONT = ImageFont.load_default()
    print("Warning: TTF font not found — using Pillow default font.")

load_font()

Coord = Tuple[int, int]
Direction = str
GridType = List[List[Optional[str]]]
PlacementInfo = Tuple[str, int, int, Direction, int, Dict[Coord, str]]
ExtractedWordInfo = Tuple[int, int, str] # Renamed from NumberedWordInfo: (r_start, c_start, word_str)
ClueInfo = Tuple[int, str, str] # New: (number, word_str, clue_text)


class Crossword:
    def __init__(self, input_words_with_clues: List[Tuple[str, str]]):
        processed_words_set = set()
        self.sorted_input_words: List[str] = []
        self.answer_to_clue_map: Dict[str, str] = {}

        for answer, clue in input_words_with_clues:
            u_answer = answer.upper().strip()
            if len(u_answer) >= MIN_WORD_LEN and u_answer not in processed_words_set:
                self.sorted_input_words.append(u_answer)
                processed_words_set.add(u_answer)
                self.answer_to_clue_map[u_answer] = clue.strip() if clue else f"Clue for {u_answer}"
        
        self.sorted_input_words.sort(key=len, reverse=True)
        
        self.all_input_words_set: Set[str] = processed_words_set
        self.original_input_word_count = len(processed_words_set)
        
        # Calculate crossability scores for all words
        self.word_crossability_scores = self._calculate_crossability_scores(self.sorted_input_words)

        self.final_solution_grid: Optional[GridType] = None
        self.final_solution_grid_size: Optional[int] = None
        self.words_placed_in_final_solution: Set[str] = set()
        
        self.across_words_data: List[ExtractedWordInfo] = [] # Type updated
        self.down_words_data: List[ExtractedWordInfo] = []   # Type updated
        self.cell_to_number_map: Dict[Coord, int] = {}
        self.unplaced_words_in_final_solution: List[str] = []
        self.heuristic_solution_occupied_cells: Optional[Dict[Coord, str]] = None
        self.output_grid_pdf_path_template: Optional[Path] = None
        self.output_key_pdf_path_template: Optional[Path] = None
        self.output_answers_pdf_path_template: Optional[Path] = None # New attribute

        self.numbered_across_clues: List[ClueInfo] = []
        self.numbered_down_clues: List[ClueInfo] = []
    def _calculate_bounds_from_occupied(self, occupied_cells: Dict[Coord, str]) -> Optional[Tuple[int, int, int, int]]:
        """Calculates the bounding box (min_r, max_r, min_c, max_c) of occupied cells."""
        if not occupied_cells:
            return None

        min_r = float('inf')
        max_r = float('-inf')
        min_c = float('inf')
        max_c = float('-inf')

        for r, c in occupied_cells.keys():
            if r < min_r:
                min_r = r
            if r > max_r:
                max_r = r
            if c < min_c:
                min_c = c
            if c > max_c:
                max_c = c
        
        return int(min_r), int(max_r), int(min_c), int(max_c)

    def _calculate_heuristic_score(self, bounds: Optional[Tuple[int, int, int, int]]) -> float:
        """Calculates a heuristic score for the grid based on its bounds and density. Lower is better."""
        if bounds is None:
            return float('inf')  # Should not happen with valid placements

        min_r, max_r, min_c, max_c = bounds
        height = max_r - min_r + 1
        width = max_c - min_c + 1
        area = height * width
        
        # Calculate density: ratio of filled cells to total area
        filled_cells = len(self.heuristic_solution_occupied_cells) if self.heuristic_solution_occupied_cells else 0
        density = filled_cells / area if area > 0 else 0
        
        # Calculate compactness: perimeter to area ratio (lower is better)
        perimeter = 2 * (height + width)
        compactness_ratio = perimeter / area if area > 0 else float('inf')
        
        # Calculate aspect ratio deviation from target (1.0 = square)
        aspect_ratio = width / height if height > 0 else float('inf')
        aspect_ratio_deviation = abs(aspect_ratio - TARGET_ASPECT_RATIO)
        
        # Base score is still the area of the smallest square that can contain the grid
        max_dim = max(height, width)
        base_score = float(max_dim * max_dim)
        
        # Apply penalties/bonuses
        density_bonus = -DENSITY_WEIGHT * density * area  # Negative because higher density is better
        compactness_penalty = COMPACTNESS_WEIGHT * compactness_ratio * area
        aspect_ratio_penalty = ASPECT_RATIO_WEIGHT * aspect_ratio_deviation * area
        
        return base_score + density_bonus + compactness_penalty + aspect_ratio_penalty

    def _calculate_crossability_scores(self, words: List[str]) -> Dict[str, int]:
        """Calculate a 'crossability' score for each word based on shared distinct letters with other words."""
        crossability = {}
        all_words_letters = {}
        
        # First, get distinct letters for each word
        for word in words:
            all_words_letters[word] = set(word)
        
        # Calculate crossability as the sum of distinct shared letters with all other words
        for word1 in words:
            score = 0
            letters1 = all_words_letters[word1]
            
            for word2 in words:
                if word1 != word2:
                    letters2 = all_words_letters[word2]
                    # Count shared distinct letters
                    score += len(letters1.intersection(letters2))
            
            crossability[word1] = score
            
        return crossability

    def _extract_words_from_occupied_cells(self, occupied_cells: Dict[Coord, str]) -> Set[str]:
        """Extracts all words (horizontal and vertical) from a dict of occupied cells."""
        if not occupied_cells:
            return set()

        words_found = set()
        
        # Find min/max r, c to iterate efficiently if needed, or assume dense enough
        # For simplicity, we'll rely on checking neighbors.

        # Horizontal words
        for r, c in occupied_cells.keys():
            # Check if it's a start of a horizontal word
            if (r, c - 1) not in occupied_cells:
                current_word = ""
                cc = c
                while (r, cc) in occupied_cells:
                    current_word += occupied_cells[(r, cc)]
                    cc += 1
                if len(current_word) >= MIN_WORD_LEN:
                    words_found.add(current_word)

        # Vertical words
        for r, c in occupied_cells.keys():
            # Check if it's a start of a vertical word
            if (r - 1, c) not in occupied_cells:
                current_word = ""
                rr = r
                while (rr, c) in occupied_cells:
                    current_word += occupied_cells[(rr, c)]
                    rr += 1
                if len(current_word) >= MIN_WORD_LEN:
                    words_found.add(current_word)
        
        return words_found

    def _verify_all_words_in_grid(self, 
                                  occupied_cells: Dict[Coord, str], 
                                  placed_words_details: List[PlacementInfo]) -> List[str]:
        """
        Verifies that all words in placed_words_details are correctly formed in occupied_cells
        and that all input words are present. Returns a list of missing words.
        """
        if not placed_words_details and not self.all_input_words_set:
             return [] # Nothing to verify

        expected_words_from_details = {info[0] for info in placed_words_details}
        
        # Check 1: All words from details must be extractable from the grid correctly
        for word_str, r_start, c_start, direction, word_len, cells_map_detail in placed_words_details:
            extracted_segment = ""
            if direction == "across":
                for i in range(word_len):
                    coord = (r_start, c_start + i)
                    if coord in occupied_cells:
                        extracted_segment += occupied_cells[coord]
                    else: # Part of the word is missing from occupied_cells
                        extracted_segment = "" # Invalidate
                        break
            else: # "down"
                for i in range(word_len):
                    coord = (r_start + i, c_start)
                    if coord in occupied_cells:
                        extracted_segment += occupied_cells[coord]
                    else: # Part of the word is missing from occupied_cells
                        extracted_segment = "" # Invalidate
                        break
            
            if extracted_segment != word_str:
                # This specific placement is not correctly represented
                # This check is more about the integrity of one placement.
                # The broader check below covers if the word exists *somewhere*.
                pass # For now, rely on the _extract_words_from_occupied_cells for overall presence

        # Check 2: Use the more general extraction to see if all *input* words are present
        # This is the more crucial check for overall solution validity.
        grid_extracted_words = self._extract_words_from_occupied_cells(occupied_cells)
        
        missing_words = []
        target_word_set = self.all_input_words_set # Always verify against all input words
        
        for word in target_word_set:
            if word not in grid_extracted_words:
                missing_words.append(word)
        
        return missing_words

    def _sort_words_by_criteria(self, words: List[str], use_crossability: bool = True, randomize_same_length: bool = True) -> List[str]:
        """Sort words by length and optionally by crossability, with option to randomize words of same length."""
        if not words:
            return []
            
        # Group words by length
        words_by_length = {}
        for word in words:
            length = len(word)
            if length not in words_by_length:
                words_by_length[length] = []
            words_by_length[length].append(word)
        
        # Sort each length group by crossability and/or randomize
        for length, words_group in words_by_length.items():
            if use_crossability:
                words_group.sort(key=lambda w: -self.word_crossability_scores[w])
            if randomize_same_length:
                random.shuffle(words_group)
            words_by_length[length] = words_group
        
        # Reconstruct list, starting with longest words
        sorted_words = []
        for length in sorted(words_by_length.keys(), reverse=True):
            sorted_words.extend(words_by_length[length])
            
        return sorted_words

    def _is_placement_valid_heuristic(self, 
                                      word_str: str, 
                                      r_start: int, 
                                      c_start: int, 
                                      direction: str, 
                                      occupied_cells: Dict[Coord, str], 
                                      is_first_word: bool = False) -> Optional[Dict[Coord, str]]:
        """
        Checks if placing a word is valid according to heuristic rules.
        - Letters must match at intersections.
        - Words must not run parallel and touch.
        - Words must be separated by at least one empty cell or grid boundary along their axis.
        Returns a map of cells for the word if valid, otherwise None.
        """
        current_word_cells_map: Dict[Coord, str] = {}
        word_len = len(word_str)

        # Rule 1: Cells immediately before the start and after the end of the word (in its direction) must be empty.
        # This check is not applied if it's the first word placed into an entirely empty grid.
        if not (is_first_word and not occupied_cells): 
            if direction == "across":
                if (r_start, c_start - 1) in occupied_cells:
                    return None
                if (r_start, c_start + word_len) in occupied_cells:
                    return None
            else:  # direction == "down"
                if (r_start - 1, c_start) in occupied_cells:
                    return None
                if (r_start + word_len, c_start) in occupied_cells:
                    return None

        # Rule 2: Check each cell where the word's letters would be placed.
        for i, char_to_place in enumerate(word_str):
            r_char, c_char = -1,-1 # Initialize to satisfy linter, will be set
            if direction == "across":
                r_char, c_char = r_start, c_start + i
            else:  # direction == "down"
                r_char, c_char = r_start + i, c_start

            if (r_char, c_char) in occupied_cells:
                # Cell is already occupied. The letter must match.
                if occupied_cells[(r_char, c_char)] != char_to_place:
                    return None  # Conflict: trying to place a different letter.
            else:
                # Cell is not occupied (it's an empty square where a new letter will go).
                # Rule 2a: Orthogonal neighbors of this new letter must be empty.
                # This prevents words from running parallel and touching side-by-side.
                if direction == "across": # Placing horizontally
                    # Check cell above and cell below this new letter
                    if (r_char - 1, c_char) in occupied_cells:
                        return None 
                    if (r_char + 1, c_char) in occupied_cells:
                        return None
                else:  # direction == "down" (placing vertically)
                    # Check cell to the left and cell to the right of this new letter
                    if (r_char, c_char - 1) in occupied_cells:
                        return None
                    if (r_char, c_char + 1) in occupied_cells:
                        return None
            
            current_word_cells_map[(r_char, c_char)] = char_to_place
        
        return current_word_cells_map

    def _count_legal_placements(self, word: str, occupied_cells: Dict[Coord, str]) -> int:
        """Count how many legal placements exist for a word in the current grid state."""
        count = 0
        word_len = len(word)
        
        # If grid is empty, can place anywhere
        if not occupied_cells:
            return 2  # Can be placed horizontally or vertically
        
        # Check all possible intersections
        for i_char in range(word_len):
            char_at_i = word[i_char]
            for (cell_r, cell_c), cell_char in occupied_cells.items():
                if cell_char == char_at_i:
                    # Try both directions at this intersection
                    for direction in ["across", "down"]:
                        r_start = cell_r - (i_char if direction == "down" else 0)
                        c_start = cell_c - (i_char if direction == "across" else 0)
                        
                        if self._is_placement_valid_heuristic(
                            word, r_start, c_start, direction, 
                            occupied_cells, is_first_word=False
                        ):
                            count += 1
        
        return count

    def _count_intersections(self, word: str, placed_words_details: List[PlacementInfo]) -> int:
        """Count how many placed words this word can potentially intersect with."""
        intersections = 0
        word_chars = set(word)
        
        for placed_info in placed_words_details:
            placed_word = placed_info[0]
            placed_chars = set(placed_word)
            if word_chars.intersection(placed_chars):
                intersections += 1
                
        return intersections

    def _calculate_placement_score(self, 
                                   word_str: str,
                                   r_start: int, 
                                   c_start: int, 
                                   direction: str,
                                   cells_map: Dict[Coord, str],
                                   occupied_cells: Dict[Coord, str],
                                   remaining_words: List[str]) -> float:
        """
        Calculate a placement score using one-step look-ahead heuristic.
        Score = overlaps - isolates + 0.2 * prospective_overlaps - boundary_touch_penalty
        """
        # Create a temporary grid with this placement
        temp_occupied = occupied_cells.copy()
        temp_occupied.update(cells_map)
        
        # Calculate grid bounds with this placement
        bounds = self._calculate_bounds_from_occupied(temp_occupied)
        base_score = -self._calculate_heuristic_score(bounds)  # Negative because lower score is better
        
        # Count overlaps (intersections with existing words)
        overlaps = 0
        for cell in cells_map:
            if cell in occupied_cells:
                overlaps += 1
        
        # Count isolates (cells that don't connect with existing cells)
        isolates = 0
        for cell, char in cells_map.items():
            if cell not in occupied_cells:  # Only count new cells
                r, c = cell
                # Check 4 adjacent cells
                adjacent_cells = [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]
                has_neighbor = False
                for adj_cell in adjacent_cells:
                    if adj_cell in occupied_cells and adj_cell not in cells_map:
                        has_neighbor = True
                        break
                if not has_neighbor:
                    isolates += 1
        
        # Calculate prospective overlaps for remaining words
        prospective_overlaps = 0
        if remaining_words:
            # Take up to 10 words for efficiency
            sample_words = remaining_words[:min(10, len(remaining_words))]
            for next_word in sample_words:
                for i, char_next in enumerate(next_word):
                    for cell, char_current in cells_map.items():
                        if char_current == char_next:
                            # This could be a potential intersection point
                            prospective_overlaps += 1
        
        # NEW: Check for boundary touches (penalize dangling "tails")
        if bounds:
            min_r, max_r, min_c, max_c = bounds
            boundary_touches = 0
            
            if direction == "across":
                # If first or last letter touches left/right boundary
                leftmost_c = r_start, c_start
                rightmost_c = r_start, c_start + len(word_str) - 1
                
                # Check if these points are at the boundaries of the grid
                if leftmost_c[1] == min_c and (leftmost_c[0] - 1, leftmost_c[1]) not in occupied_cells and (leftmost_c[0] + 1, leftmost_c[1]) not in occupied_cells:
                    boundary_touches += 1
                if rightmost_c[1] == max_c and (rightmost_c[0] - 1, rightmost_c[1]) not in occupied_cells and (rightmost_c[0] + 1, rightmost_c[1]) not in occupied_cells:
                    boundary_touches += 1
            else:  # direction == "down"
                # If first or last letter touches top/bottom boundary
                topmost_r = r_start, c_start
                bottommost_r = r_start + len(word_str) - 1, c_start
                
                # Check if these points are at the boundaries of the grid
                if topmost_r[0] == min_r and (topmost_r[0], topmost_r[1] - 1) not in occupied_cells and (topmost_r[0], topmost_r[1] + 1) not in occupied_cells:
                    boundary_touches += 1
                if bottommost_r[0] == max_r and (bottommost_r[0], bottommost_r[1] - 1) not in occupied_cells and (bottommost_r[0], bottommost_r[1] + 1) not in occupied_cells:
                    boundary_touches += 1
        else:
            boundary_touches = 0
        
        # Apply the scoring formula with boundary touch penalty
        placement_score = overlaps - isolates + PROSPECTIVE_OVERLAP_WEIGHT * prospective_overlaps - BOUNDARY_TOUCH_PENALTY * boundary_touches
        
        # Combine with base geometric score
        return base_score + placement_score

    def _try_backtrack(self, 
                      occupied_cells: Dict[Coord, str],
                      placed_words_details: List[PlacementInfo],
                      remaining_words: List[str],
                      attempt_label: str,
                      depth: int = 0) -> Tuple[Dict[Coord, str], List[PlacementInfo], List[str], bool]:
        """
        Try to backtrack by undoing the last 'depth' placements and trying alternatives.
        Returns: (modified_occupied_cells, modified_placed_words_details, updated_remaining_words, success)
        """
        if depth >= BACKTRACKING_DEPTH or len(placed_words_details) == 0:
            return occupied_cells, placed_words_details, remaining_words, False
        
        # Remove the last placed word
        last_word_info = placed_words_details.pop()
        last_word, _, _, _, _, last_cells = last_word_info
        
        print(f"      Backtracking: Removing word '{last_word}' (depth {depth+1}/{BACKTRACKING_DEPTH})")
        
        # Remove its cells from the grid (only if they're not used by other words)
        for cell in last_cells:
            if cell in occupied_cells:
                # Check if cell is used by any other word
                is_shared = False
                for _, _, _, _, _, other_cells in placed_words_details:
                    if cell in other_cells:
                        is_shared = True
                        break
                
                if not is_shared:
                    del occupied_cells[cell]
        
        # Add the word back to remaining words
        if last_word not in remaining_words:
            remaining_words.append(last_word)
        
        # Try to place a different word from remaining_words
        # Sort remaining words by MRV/degree
        remaining_words_sorted = self._sort_words_by_mrv_degree(remaining_words, occupied_cells, placed_words_details)
        
        for word_to_try in remaining_words_sorted[:min(3, len(remaining_words_sorted))]:  # Try top 3 candidates
            best_placement = self._find_best_placement(
                word_to_try, occupied_cells, placed_words_details, remaining_words, attempt_label
            )
            
            if best_placement:
                bc_r, bc_c, bc_dir, bc_cells_map, bc_score = best_placement
                word_len = len(word_to_try)
                
                # Place this word
                occupied_cells.update(bc_cells_map)
                placed_words_details.append((word_to_try, bc_r, bc_c, bc_dir, word_len, bc_cells_map))
                remaining_words.remove(word_to_try)
                print(f"        Backtracking: Successfully placed '{word_to_try}' instead")
                return occupied_cells, placed_words_details, remaining_words, True
        
        # If we couldn't place any word, try deeper backtracking
        return self._try_backtrack(occupied_cells, placed_words_details, remaining_words, attempt_label, depth + 1)

    def _sort_words_by_mrv_degree(self, 
                                 words: List[str], 
                                 occupied_cells: Dict[Coord, str],
                                 placed_words_details: List[PlacementInfo]) -> List[str]:
        """Sort words by MRV (minimum remaining values) and degree heuristic."""
        if not words:
            return []
        
        # Calculate metrics for each word
        word_metrics = []
        for word in words:
            # MRV: fewer legal placements is better (place constrained words first)
            legal_placements = self._count_legal_placements(word, occupied_cells)
            
            # Degree: more intersections is better (place words with most intersections first)
            intersections = self._count_intersections(word, placed_words_details)
            
            word_metrics.append((word, legal_placements, intersections))
        
        # Sort by MRV (ascending) and then by degree (descending) if tied
        # If both tied, prefer longer words
        sorted_words = [
            w[0] for w in sorted(word_metrics, 
                               key=lambda x: (x[1], -x[2], -len(x[0])))
        ]
        
        return sorted_words

    def _find_best_placement(self, 
                            word_to_place: str,
                            occupied_cells: Dict[Coord, str],
                            placed_words_details: List[PlacementInfo],
                            remaining_words: List[str],
                            attempt_label: str) -> Optional[Tuple[int, int, str, Dict[Coord, str], float]]:
        """Find the best placement for a word in the current grid state."""
        word_len = len(word_to_place)
        best_placement = None
        max_score = float('-inf')
        
        # If grid is empty, place in the center
        if not occupied_cells:
            direction = random.choice(["across", "down"])
            r0, c0 = 0, 0
            cells_map = {}
            
            if direction == "across":
                for i, char in enumerate(word_to_place):
                    cells_map[(r0, c0 + i)] = char
            else:  # direction == "down"
                for i, char in enumerate(word_to_place):
                    cells_map[(r0 + i, c0)] = char
            
            return r0, c0, direction, cells_map, 0.0
        
        # Try to intersect with every placed word
        for i_char_new_word in range(word_len):
            char_from_new_word = word_to_place[i_char_new_word]
            
            for existing_placement in placed_words_details:
                _ep_word_str, _ep_r, _ep_c, _ep_dir, _ep_len, ep_cells_map = existing_placement
                
                for (cell_r, cell_c), exist_char in ep_cells_map.items():
                    if exist_char == char_from_new_word:
                        for direction_to_try in ["across", "down"]:
                            # Skip if direction matches existing word (would be parallel)
                            if direction_to_try == _ep_dir:
                                continue
                            
                            # Calculate start position based on intersection
                            cand_r, cand_c = (
                                (cell_r, cell_c - i_char_new_word) if direction_to_try == "across" 
                                else (cell_r - i_char_new_word, cell_c)
                            )
                            
                            # Check if placement is valid
                            cells_map = self._is_placement_valid_heuristic(
                                word_to_place, cand_r, cand_c, direction_to_try, 
                                occupied_cells, is_first_word=False
                            )
                            
                            if cells_map:
                                # Forward checking
                                other_remaining = [w for w in remaining_words if w != word_to_place]
                                
                                if self._check_forward_placement_validity(
                                    word_to_place, cand_r, cand_c, direction_to_try,
                                    cells_map, occupied_cells, other_remaining
                                ):
                                    # Score the placement
                                    score = self._calculate_placement_score(
                                        word_to_place, cand_r, cand_c, direction_to_try,
                                        cells_map, occupied_cells, other_remaining
                                    )
                                    
                                    if score > max_score:
                                        max_score = score
                                        best_placement = (cand_r, cand_c, direction_to_try, cells_map, score)
        
        return best_placement

    def _apply_lns_refinement(self, 
                         initial_occupied_cells: Dict[Coord, str],
                         initial_placed_words_details: List[PlacementInfo],
                         attempt_label: str) -> Tuple[Dict[Coord, str], List[PlacementInfo]]:
        """
        Apply Large Neighborhood Search refinement by removing and replacing random words.
        """
        print(f"    Applying LNS refinement ({attempt_label}): {LNS_ITERATIONS} iterations with {LNS_REMOVAL_PERCENTAGE}% removal")
        
        best_occupied = initial_occupied_cells.copy()
        best_placed_details = copy.deepcopy(initial_placed_words_details)
        best_bounds = self._calculate_bounds_from_occupied(best_occupied)
        best_score = self._calculate_heuristic_score(best_bounds) if best_bounds else float('inf')
        
        all_words = [info[0] for info in initial_placed_words_details]
        
        # Track stagnation to adjust strategy
        stagnant_iterations = 0
        dynamic_removal_percentage = LNS_REMOVAL_PERCENTAGE
        improvement_found = False
        max_iterations = LNS_MAX_ITERATIONS if MULTI_LEVEL_LNS else LNS_ITERATIONS
        
        # Store multiple best solutions for potential recombination
        top_solutions = [(best_score, best_occupied.copy(), copy.deepcopy(best_placed_details))]
        
        for iteration in range(max_iterations):
            # Stop early if we've reached our basic iterations and found no improvements
            if iteration >= LNS_ITERATIONS and not improvement_found:
                print(f"      LNS: Stopping early at iteration {iteration} - no improvements after {LNS_ITERATIONS} iterations")
                break
            
            # Increase removal percentage if we're stuck
            if stagnant_iterations > 10:
                dynamic_removal_percentage = min(50, dynamic_removal_percentage + 5)
                stagnant_iterations = 0
                print(f"      LNS: Increasing removal percentage to {dynamic_removal_percentage}% to escape local minimum")
            
            # 1. Select words to remove with various strategies
            # Every few iterations, try a targeted approach for word removal
            removal_strategy = random.choices(
                ["random", "long_words", "boundary_words", "grid_expanding", "structure_breaking", "pattern"],
                weights=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1],
                k=1
            )[0]
            
            num_to_remove = max(2, int(len(all_words) * dynamic_removal_percentage / 100))
            words_to_remove = []
            
            if removal_strategy == "long_words" and len(all_words) > 10:
                # Remove longer words which have more impact on grid shape
                words_sorted_by_length = sorted(all_words, key=len, reverse=True)
                candidate_pool = words_sorted_by_length[:max(num_to_remove*3, len(all_words)//3)]
                words_to_remove = random.sample(candidate_pool, min(num_to_remove, len(candidate_pool)))
                
            elif removal_strategy == "boundary_words" and best_bounds and len(all_words) > 10:
                # Try to identify and remove words at the grid boundaries
                min_r, max_r, min_c, max_c = best_bounds
                boundary_words = []
                for word, r, c, direction, length, cells in best_placed_details:
                    # Check if word touches a boundary
                    touches_boundary = False
                    for (cell_r, cell_c) in cells.keys():
                        if cell_r == min_r or cell_r == max_r or cell_c == min_c or cell_c == max_c:
                            touches_boundary = True
                            break
                    if touches_boundary:
                        boundary_words.append(word)
                
                if len(boundary_words) >= num_to_remove:
                    words_to_remove = random.sample(boundary_words, num_to_remove)
                else:
                    words_to_remove = random.sample(all_words, num_to_remove)
                    
            elif removal_strategy == "grid_expanding" and best_bounds:
                # Target words that contribute most to grid expansion
                min_r, max_r, min_c, max_c = best_bounds
                expanding_words = []
                
                # For each word, calculate how much the grid would shrink if removed
                for word, r, c, direction, length, cells in best_placed_details:
                    # Check if removing this word would reduce grid dimensions
                    temp_occupied = best_occupied.copy()
                    for cell in cells:
                        # Check if cell is used by other words first
                        is_shared = False
                        for other_word, _, _, _, _, other_cells in best_placed_details:
                            if other_word != word and cell in other_cells:
                                is_shared = True
                                break
                    
                    if not is_shared:
                        temp_occupied.pop(cell, None)
                
                new_bounds = self._calculate_bounds_from_occupied(temp_occupied)
                if new_bounds:
                    new_min_r, new_max_r, new_min_c, new_max_c = new_bounds
                    old_area = (max_r - min_r + 1) * (max_c - min_c + 1)
                    new_area = (new_max_r - new_min_r + 1) * (new_max_c - new_min_c + 1)
                    
                    # Words that reduce grid area the most when removed
                    if old_area > new_area:
                        expanding_words.append((word, old_area - new_area))
                
                # Sort by area reduction and take the top contributors
                if expanding_words:
                    expanding_words.sort(key=lambda x: x[1], reverse=True)
                    words_to_remove = [w[0] for w in expanding_words[:min(num_to_remove, len(expanding_words))]]
                else:
                    words_to_remove = random.sample(all_words, num_to_remove)
            
            elif removal_strategy == "structure_breaking":
                # Remove words that have few intersections with other words
                word_intersections = {}
                for word, r, c, direction, length, cells in best_placed_details:
                    # Count how many other words this word intersects with
                    intersections = 0
                    for other_word, _, _, _, _, other_cells in best_placed_details:
                        if word != other_word:
                            # Check if they share any cells
                            if any(cell in other_cells for cell in cells):
                                intersections += 1
                    
                    word_intersections[word] = intersections
                
                # Sort by fewest intersections (words that contribute less to structure)
                candidates = sorted(word_intersections.items(), key=lambda x: x[1])
                words_to_remove = [w[0] for w in candidates[:min(num_to_remove, len(candidates))]]
                
            elif removal_strategy == "pattern" and iteration > 20:
                # For later iterations, try a pattern-based approach
                # Remove words in a specific region of the grid
                min_r, max_r, min_c, max_c = best_bounds
                
                # Choose a quadrant or strip to focus on
                pattern = random.choice(["top", "bottom", "left", "right", "center", "quadrant"])
                pattern_words = []
                
                mid_r = (min_r + max_r) // 2
                mid_c = (min_c + max_c) // 2
                
                for word, r, c, direction, length, cells in best_placed_details:
                    cells_in_pattern = 0
                    total_cells = len(cells)
                    
                    for (cell_r, cell_c) in cells:
                        if pattern == "top" and cell_r < mid_r:
                            cells_in_pattern += 1
                        elif pattern == "bottom" and cell_r > mid_r:
                            cells_in_pattern += 1
                        elif pattern == "left" and cell_c < mid_c:
                            cells_in_pattern += 1
                        elif pattern == "right" and cell_c > mid_c:
                            cells_in_pattern += 1
                        elif pattern == "center" and abs(cell_r - mid_r) + abs(cell_c - mid_c) < (max_r - min_r + max_c - min_c) // 4:
                            cells_in_pattern += 1
                        elif pattern == "quadrant":
                            # Choose a random quadrant
                            quadrant = random.choice([(0,0), (0,1), (1,0), (1,1)])
                            qr, qc = quadrant
                            if (cell_r > mid_r) == qr and (cell_c > mid_c) == qc:
                                cells_in_pattern += 1
                    
                    # If at least 70% of word is in the pattern region
                    if cells_in_pattern / total_cells > 0.7:
                        pattern_words.append(word)
                
                if len(pattern_words) >= num_to_remove:
                    words_to_remove = random.sample(pattern_words, num_to_remove)
                else:
                    words_to_remove = random.sample(all_words, num_to_remove)
            else:
                # Default random selection
                words_to_remove = random.sample(all_words, num_to_remove)
        
        # 3. Create a copy of the solution and remove the selected words
        current_occupied = best_occupied.copy()  # Use best found so far, not initial
        current_placed_details = [info for info in best_placed_details if info[0] not in words_to_remove]
        
        # Remove cells that belong only to removed words
        cells_to_check = set()
        for word in words_to_remove:
            for info in best_placed_details:
                if info[0] == word:
                    cells_to_check.update(info[5].keys())
        
        for cell in cells_to_check:
            # Check if cell is used by any remaining word
            is_used = False
            for _, _, _, _, _, cells in current_placed_details:
                if cell in cells:
                    is_used = True
                    break
            
            if not is_used and cell in current_occupied:
                del current_occupied[cell]
        
        # 4. Re-place the removed words using multiple placement attempts
        placement_attempts = 0
        max_placement_attempts = 3  # Try multiple rounds of placement
        total_placed = 0
        
        # Initialize remaining_words with the words we removed
        remaining_words = list(words_to_remove)
        
        # Add temperature-based simulated annealing behavior
        # Higher temperature = more randomness, decreases over iterations
        temperature = max(0.5, 1.0 - (iteration / float(LNS_ITERATIONS)))
        
        while remaining_words and placement_attempts < max_placement_attempts:
            placement_attempts += 1
            placed_at_least_one = False
            
            # Occasionally switch placement strategy entirely (more randomness)
            placement_strategy = random.choices(
                ["default", "random_only", "greedy", "diversify"], 
                weights=[0.5, 0.2, 0.2, 0.1], 
                k=1
            )[0]
            
            if placement_strategy == "default":
                # Sort by MRV/degree with randomization to avoid local optima
                sorted_words = self._sort_words_by_mrv_degree(
                    remaining_words, current_occupied, current_placed_details
                )
                
                # Add randomness occasionally to explore different solutions
                if random.random() < 0.4:  # 40% chance to shuffle
                    random.shuffle(sorted_words)
            
            elif placement_strategy == "random_only":
                # Completely random order
                sorted_words = list(remaining_words)
                random.shuffle(sorted_words)
            
            elif placement_strategy == "greedy":
                # Focus on longest/most constrained words first (deterministic)
                sorted_words = sorted(remaining_words, key=len, reverse=True)
            
            else:  # "diversify"
                # Try to maximize diversity of placed words
                letter_counts = {}
                for w in current_placed_details:
                    for char in w[0]:
                        letter_counts[char] = letter_counts.get(char, 0) + 1
                
                # Sort by unique/rare letters to increase variety
                sorted_words = sorted(
                    remaining_words,
                    key=lambda w: sum(1.0/letter_counts.get(c, 0.01) for c in set(w)),
                    reverse=True
                )
            
            print(f"        LNS Iteration {iteration}: Using '{placement_strategy}' strategy, temp={temperature:.2f}")
            
            for word in sorted_words[:]:  # Copy to allow removal during iteration
                # Try more aggressively to find placements
                best_placement = None
                best_score_for_word = float('-inf')
                all_candidate_placements = []
                
                # Try multiple potential placements for each word
                # Increase samples when temperature is high for more exploration
                num_samples = min(5 + int(10 * temperature), len(current_placed_details))
                for _ in range(max(1, num_samples)):
                    # Randomly select a placed word to try to intersect with
                    if current_placed_details:
                        target_placement = random.choice(current_placed_details)
                        _, target_r, target_c, target_dir, _, target_cells = target_placement
                        
                        # Find a potential intersection
                        for i, char_word in enumerate(word):
                            for (cell_r, cell_c), cell_char in target_cells.items():
                                if cell_char == char_word:
                                    # Try direction perpendicular to target
                                    direction = "down" if target_dir == "across" else "across"
                                    r_start = cell_r - (i if direction == "down" else 0)
                                    c_start = cell_c - (i if direction == "across" else 0)
                                    
                                    cells_map = self._is_placement_valid_heuristic(
                                        word, r_start, c_start, direction, 
                                        current_occupied, is_first_word=False
                                    )
                                    
                                    if cells_map:
                                        # Score this placement
                                        score = self._calculate_placement_score(
                                            word, r_start, c_start, direction,
                                            cells_map, current_occupied, remaining_words
                                        )
                                        
                                        # Add random noise to scores based on temperature
                                        if temperature > 0.1:
                                            noise = random.uniform(0.8, 1.2) * temperature
                                            score = score * noise
                                        
                                        all_candidate_placements.append((r_start, c_start, direction, cells_map, score))
                                        
                                        if score > best_score_for_word:
                                            best_score_for_word = score
                                            best_placement = (r_start, c_start, direction, cells_map, score)
                
                # Sometimes pick a random placement rather than the best one
                if all_candidate_placements and random.random() < temperature * 0.3:  # Explore more at high temps
                    random_placement = random.choice(all_candidate_placements)
                    best_placement = random_placement
                    print(f"          LNS: Using randomized placement for '{word}' (exploration)")
                
                # Standard placement attempt if above didn't find anything
                if best_placement is None:
                    best_placement = self._find_best_placement(
                        word, current_occupied, current_placed_details, 
                        remaining_words, f"LNS-{iteration}"
                    )
                
                if best_placement:
                    bc_r, bc_c, bc_dir, bc_cells_map, _ = best_placement
                    
                    # Place this word
                    current_occupied.update(bc_cells_map)
                    current_placed_details.append((word, bc_r, bc_c, bc_dir, len(word), bc_cells_map))
                    remaining_words.remove(word)
                    placed_at_least_one = True
                    total_placed += 1
            
            if not placed_at_least_one:
                break  # No progress, move to evaluation
            
        # 5. Evaluate the new solution with enhanced evaluation
        # Allow partial improvements if they significantly reduce grid size
        placement_ratio = total_placed / len(words_to_remove) if words_to_remove else 1.0
        
        if placement_ratio > 0.8:  # At least 80% of removed words placed back
            current_bounds = self._calculate_bounds_from_occupied(current_occupied)
            if current_bounds:
                current_score = self._calculate_heuristic_score(current_bounds)
                
                # Accept the solution if it's better AND all words are placed
                if current_score < best_score and len(current_placed_details) == len(initial_placed_words_details):
                    print(f"      LNS Iteration {iteration+1}: Found better solution with score {current_score:.2f} (was {best_score:.2f})")
                    best_score = current_score
                    best_occupied = current_occupied.copy()
                    best_placed_details = copy.deepcopy(current_placed_details)
                    stagnant_iterations = 0  # Reset stagnation counter
                    improvement_found = True
                    
                    # Store this solution for potential recombination
                    top_solutions.append((current_score, current_occupied.copy(), copy.deepcopy(current_placed_details)))
                    # Keep only the top 5 solutions
                    top_solutions.sort(key=lambda x: x[0])
                    top_solutions = top_solutions[:5]
                else:
                    stagnant_iterations += 1
            else:
                stagnant_iterations += 1
        else:
            stagnant_iterations += 1
        
        # Every 30 iterations, try recombining top solutions
        if MULTI_LEVEL_LNS and iteration > 0 and iteration % 30 == 0 and len(top_solutions) >= 2:
            print(f"      LNS Iteration {iteration+1}: Attempting solution recombination")
            
            # Select two parent solutions
            parent1_idx = random.randint(0, min(2, len(top_solutions)-1))
            parent2_idx = random.randint(0, min(2, len(top_solutions)-1))
            while parent2_idx == parent1_idx and len(top_solutions) > 1:
                parent2_idx = random.randint(0, min(2, len(top_solutions)-1))
            
            _, parent1_occupied, parent1_details = top_solutions[parent1_idx]
            _, parent2_occupied, parent2_details = top_solutions[parent2_idx]
            
            # Map words to their placement details
            p1_word_to_details = {info[0]: info for info in parent1_details}
            p2_word_to_details = {info[0]: info for info in parent2_details}
            
            # Create a hybrid solution favoring more compact placements
            hybrid_details = []
            hybrid_occupied = {}
            
            # For each word, choose the placement from the parent that contributes to a more compact grid
            for word in all_words:
                if word in p1_word_to_details and word in p2_word_to_details:
                    p1_info = p1_word_to_details[word]
                    p2_info = p2_word_to_details[word]
                    
                    # Choose based on a heuristic (e.g., closer to center)
                    if random.random() < 0.5:  # 50% chance to pick either parent
                        chosen_info = p1_info
                    else:
                        chosen_info = p2_info
                    
                    hybrid_details.append(chosen_info)
                    hybrid_occupied.update(chosen_info[5])
                elif word in p1_word_to_details:
                    hybrid_details.append(p1_word_to_details[word])
                    hybrid_occupied.update(p1_word_to_details[word][5])
                elif word in p2_word_to_details:
                    hybrid_details.append(p2_word_to_details[word])
                    hybrid_occupied.update(p2_word_to_details[word][5])
            
            # Evaluate the hybrid
            hybrid_bounds = self._calculate_bounds_from_occupied(hybrid_occupied)
            if hybrid_bounds:
                hybrid_score = self._calculate_heuristic_score(hybrid_bounds)
                
                # Check if the hybrid is better than the current best
                if hybrid_score < best_score and len(hybrid_details) == len(initial_placed_words_details):
                    print(f"      LNS Iteration {iteration+1}: Recombination produced better solution with score {hybrid_score:.2f} (was {best_score:.2f})")
                    best_score = hybrid_score
                    best_occupied = hybrid_occupied.copy()
                    best_placed_details = copy.deepcopy(hybrid_details)
                    stagnant_iterations = 0
                    improvement_found = True
                    
                    # Add hybrid to top solutions
                    top_solutions.append((hybrid_score, hybrid_occupied.copy(), copy.deepcopy(hybrid_details)))
                    top_solutions.sort(key=lambda x: x[0])
                    top_solutions = top_solutions[:5]
        
        if iteration % 10 == 0 and iteration > 0:
            print(f"      LNS Progress: Completed {iteration}/{max_iterations if improvement_found else LNS_ITERATIONS} iterations, best score: {best_score:.2f}")
    
        print(f"    LNS refinement complete. Final score: {best_score:.2f}")
        return best_occupied, best_placed_details

    def _check_forward_placement_validity(self, 
                                          word_to_place: str,
                                          r_start: int,
                                          c_start: int,
                                          direction: str,
                                          cells_map: Dict[Coord, str],
                                          occupied_cells: Dict[Coord, str],
                                          remaining_words: List[str]) -> bool:
        """
        Check if placing this word would leave any remaining word without valid placements.
        Returns True if all remaining words have at least one valid placement, False otherwise.
        """
        # Skip check if forward checking is disabled
        if not ENABLE_FORWARD_CHECKING:
            return True
            
        # Only check a sample of remaining words for efficiency (up to 100)
        words_to_check = remaining_words[:min(100, len(remaining_words))] # Increased from 50
        
        if not words_to_check:
            return True  # No words to check
            
        # Create temporary occupied cells with the current placement
        temp_occupied = occupied_cells.copy()
        temp_occupied.update(cells_map)
        
        # Check if each remaining word has at least one valid placement
        for next_word in words_to_check:
            has_valid_placement = False
            
            # Try to find at least one valid placement for this word
            for i, char_next in enumerate(next_word):
                for (cell_r, cell_c), cell_char in temp_occupied.items():
                    if cell_char == char_next:
                        # Try both directions at this intersection
                        for dir_to_try in ["across", "down"]:
                            start_r = cell_r - (i if dir_to_try == "down" else 0)
                            start_c = cell_c - (i if dir_to_try == "across" else 0)
                            
                            # Check if placement is valid
                            placement_cells = self._is_placement_valid_heuristic(
                                next_word, start_r, start_c, dir_to_try, 
                                temp_occupied, is_first_word=False
                            )
                            
                            if placement_cells:
                                has_valid_placement = True
                                break
                
                if has_valid_placement:
                    break
            
            if not has_valid_placement:
                # If any word doesn't have a valid placement, return False
                return False
        
        return True


    def _run_heuristic_core(self, 
                            initial_occupied_cells: Dict[Coord, str], 
                            initial_placed_words_details: List[PlacementInfo], 
                            words_to_attempt_placement: List[str],
                            attempt_label: str) -> Optional[Tuple[Dict[Coord, str], List[PlacementInfo]]]:
        """
        Core logic for iteratively placing words in the heuristic strategy.
        Includes an initial placement phase and a refinement phase.
        Returns final occupied_cells and placed_words_details if successful, else None.
        """
        occupied_cells = copy.deepcopy(initial_occupied_cells)
        placed_words_details = copy.deepcopy(initial_placed_words_details)
        
        successfully_placed_words = {placement_info[0] for placement_info in placed_words_details}
        remaining_words_to_place = [w for w in words_to_attempt_placement if w not in successfully_placed_words]
        
        # Ensure all original words are accounted for if this is the main call
        # This check is primarily for the initial call from _heuristic_initial_placement
        target_words_for_this_run_set = set(words_to_attempt_placement)
        if target_words_for_this_run_set == self.all_input_words_set:
            current_words_in_play = successfully_placed_words.union(set(remaining_words_to_place))
            if current_words_in_play != self.all_input_words_set:
                missing_from_start = self.all_input_words_set - current_words_in_play
                print(f"Warning: Initial word accounting mismatch for heuristic run. Missing: {list(missing_from_start)}")
                # Add them to remaining_words_to_place to ensure they are attempted
                remaining_words_to_place.extend(list(missing_from_start))
                # Remove duplicates that might have arisen if a word was in both lists
                remaining_words_to_place = list(dict.fromkeys(remaining_words_to_place))


        print(f"    Heuristic ({attempt_label} start): Beginning initial placement passes...")
        print(f"    Already placed: {len(successfully_placed_words)} words. Remaining: {len(remaining_words_to_place)} words.")

        # --- Initial Placement Phase ---
        placement_attempts = 0
        max_placement_attempts = 1000
        
        while remaining_words_to_place and placement_attempts < max_placement_attempts: 
            placement_attempts += 1
            
            # Use MRV/Degree heuristic to sort words
            remaining_words_to_place = self._sort_words_by_mrv_degree(
                remaining_words_to_place, occupied_cells, placed_words_details
            )
            
            placed_at_least_one_in_this_pass = False
            words_still_unplaced_after_this_pass: List[str] = []
            
            current_pass_word_count = len(remaining_words_to_place)
            print(f"      Initial Placement Pass {placement_attempts} ({attempt_label}): {current_pass_word_count} words to attempt.")

            # Process each word using MRV/degree ordered list
            for word_to_place_str in remaining_words_to_place.copy():
                # Find best placement for this word
                best_placement = self._find_best_placement(
                    word_to_place_str, occupied_cells, placed_words_details, 
                    remaining_words_to_place, attempt_label
                )
                
                if best_placement:
                    bc_r, bc_c, bc_dir, bc_cells_map, bc_score = best_placement
                    
                    # Create a temporary grid with this placement to verify
                    temp_occupied = occupied_cells.copy()
                    temp_occupied.update(bc_cells_map)
                    temp_extracted = self._extract_words_from_occupied_cells(temp_occupied)
                    
                    if word_to_place_str in temp_extracted:
                        # Word is properly placed in the grid
                        word_len = len(word_to_place_str)
                        placed_words_details.append((word_to_place_str, bc_r, bc_c, bc_dir, word_len, bc_cells_map))
                        occupied_cells.update(bc_cells_map)
                        successfully_placed_words.add(word_to_place_str)
                        placed_at_least_one_in_this_pass = True
                        
                        # Remove this word from remaining words as it's now placed
                        if word_to_place_str in remaining_words_to_place:
                            remaining_words_to_place.remove(word_to_place_str)
                    else:
                        print(f"        Warning: Word '{word_to_place_str}' appeared to place correctly but was not found in grid verification. Skipping.")
                        if word_to_place_str not in words_still_unplaced_after_this_pass:
                            words_still_unplaced_after_this_pass.append(word_to_place_str)
                else:
                    if word_to_place_str not in words_still_unplaced_after_this_pass:
                        words_still_unplaced_after_this_pass.append(word_to_place_str)
            
            # After all words, make sure we have an up-to-date list of remaining words
            remaining_words_to_place = [w for w in words_still_unplaced_after_this_pass if w not in successfully_placed_words]

            if not placed_at_least_one_in_this_pass and remaining_words_to_place:
                # Try backtracking if we're stuck
                print(f"    Heuristic ({attempt_label}): No words placed in this pass. Trying backtracking...")
                new_occupied, new_placed_details, new_remaining, backtracking_success = self._try_backtrack(
                    occupied_cells, placed_words_details, remaining_words_to_place, attempt_label
                )
                
                if backtracking_success:
                    occupied_cells = new_occupied
                    placed_words_details = new_placed_details
                    remaining_words_to_place = new_remaining
                    successfully_placed_words = {placement_info[0] for placement_info in placed_words_details}
                    placed_at_least_one_in_this_pass = True
                else:
                    # If backtracking failed and we're on our last few attempts, try more aggressive approaches
                    if placement_attempts >= max_placement_attempts - 10:
                        print(f"    Heuristic ({attempt_label}): Running aggressive placement strategy ({placement_attempts}/{max_placement_attempts})...")
                        
                        # Try placing remaining words with reduced constraints
                        for word_to_place_str in remaining_words_to_place.copy():
                            # Try each letter of each existing word as a potential intersection point
                            for existing_placement in placed_words_details:
                                _ep_word_str, _ep_r, _ep_c, _ep_dir, _ep_len, ep_cells_map = existing_placement
                                
                                # Try to find any character match between the words
                                for char_pos_new, char_new in enumerate(word_to_place_str):
                                    for (cell_r, cell_c), cell_char in ep_cells_map.items():
                                        if char_new == cell_char:  # Found a potential intersection
                                            for dir_to_try in ["across", "down"]:
                                                if dir_to_try != _ep_dir:  # Perpendicular placement for intersection
                                                    start_r = cell_r - (char_pos_new if dir_to_try == "down" else 0)
                                                    start_c = cell_c - (char_pos_new if dir_to_try == "across" else 0)
                                                    
                                                    cells_map = {}
                                                    valid_placement = True
                                                    
                                                    # Check if this placement would work
                                                    for i, char in enumerate(word_to_place_str):
                                                        r = start_r + (i if dir_to_try == "down" else 0)
                                                        c = start_c + (i if dir_to_try == "across" else 0)
                                                        
                                                        # If cell is already occupied, it must match
                                                        if (r, c) in occupied_cells and occupied_cells[(r, c)] != char:
                                                            valid_placement = False
                                                            break
                                                        
                                                        cells_map[(r, c)] = char
                                                    
                                                    if valid_placement:
                                                        # We found a valid placement - add it
                                                        placed_words_details.append((word_to_place_str, start_r, start_c, 
                                                                                    dir_to_try, len(word_to_place_str), cells_map))
                                                        occupied_cells.update(cells_map)
                                                        successfully_placed_words.add(word_to_place_str)
                                                        remaining_words_to_place.remove(word_to_place_str)
                                                        placed_at_least_one_in_this_pass = True
                                                        break
                                                
                            if word_to_place_str not in remaining_words_to_place:
                                break  # Word has been placed, move to next word
            
            # If all words placed, we're done
            if not remaining_words_to_place:
                print(f"    Heuristic ({attempt_label} start): All {len(successfully_placed_words)} words successfully placed "
                      f"in {placement_attempts} placement passes.")
                break
        
        # After all placement attempts, STRICT verification that ALL target words are placed
        if remaining_words_to_place:
            print(f"    Heuristic ({attempt_label} start): Failed to place all words after {placement_attempts} attempts. "
                  f"{len(remaining_words_to_place)} words remain unplaced: {', '.join(remaining_words_to_place)}")
            return None

        # Triple verification of placed words
        placed_in_this_run_set = {placement[0] for placement in placed_words_details}
        
        # Verify 1: Check that all words are in the placement details
        missing_from_details = target_words_for_this_run_set - placed_in_this_run_set
        if missing_from_details:
            print(f"    CRITICAL ERROR: After initial placement, {len(missing_from_details)} words are missing from details: {', '.join(missing_from_details)}")
            return None

        # Verify 2: Extract words directly from the grid and check all expected words are present
        extracted_words = self._extract_words_from_occupied_cells(occupied_cells)
        missing_from_extracted = set()
        for word in target_words_for_this_run_set:
            if word not in extracted_words:
                missing_from_extracted.add(word)
        
        if missing_from_extracted:
            print(f"    CRITICAL ERROR: Grid verification failed after initial placement. {len(missing_from_extracted)} words missing from grid: {', '.join(missing_from_extracted)}")
            return None

        # Verify 3: Use the dedicated verification method
        missing_from_grid = self._verify_all_words_in_grid(occupied_cells, placed_words_details)
        if missing_from_grid:
            print(f"    CRITICAL ERROR: Verification method failed after initial placement. {len(missing_from_grid)} words missing from grid: {', '.join(missing_from_grid)}")
            return None

        # --- Refinement Phase ---
        print(f"    Heuristic ({attempt_label} start): Initial placement complete. "
              f"Starting refinement phase ({HEURISTIC_REFINEMENT_PASSES} passes max)...")

        current_best_occupied_cells = occupied_cells
        current_best_placed_words_details = placed_words_details

        initial_bounds_for_refinement = self._calculate_bounds_from_occupied(current_best_occupied_cells)
        if not initial_bounds_for_refinement:
             print(f"    Heuristic ({attempt_label} start): Refinement cannot start, initial grid empty.")
             return current_best_occupied_cells, current_best_placed_words_details

        current_min_overall_score_in_refinement = self._calculate_heuristic_score(initial_bounds_for_refinement)
        print(f"      Refinement ({attempt_label} start): Initial score before refinement: {current_min_overall_score_in_refinement:.2f}")

        # Apply traditional refinement
        for refinement_pass_num in range(HEURISTIC_REFINEMENT_PASSES):
            made_improvement_in_this_pass = False
            print(f"      Refinement Pass {refinement_pass_num + 1}/{HEURISTIC_REFINEMENT_PASSES} ({attempt_label} start)...")
            
            # Use random order for refinement to avoid local minima
            words_to_try_refining = list(current_best_placed_words_details)
            random.shuffle(words_to_try_refining)

            for word_idx, placement_info_to_refine in enumerate(words_to_try_refining):
                word_str_to_refine, orig_r, orig_c, orig_dir, word_len_refine, orig_cells_map = placement_info_to_refine

                # 1. Temporarily remove this word from the current best grid
                temp_occupied_for_reval = current_best_occupied_cells.copy()
                for cell in orig_cells_map:
                    if cell in temp_occupied_for_reval:
                        del temp_occupied_for_reval[cell]
                
                temp_placed_details_for_reval = [p for p in current_best_placed_words_details if p != placement_info_to_refine]
                
                # Check if removing this word would break the grid connectivity
                intersecting_words = []
                for other_placement in temp_placed_details_for_reval:
                    other_word, _, _, _, _, other_cells = other_placement
                    for cell in orig_cells_map:
                        if cell in other_cells:
                            intersecting_words.append(other_word)
                            break
                
                # 2. Try to re-place this word, only if there are potential intersections
                if intersecting_words or len(temp_placed_details_for_reval) > 0:
                    best_re_placement_candidate = None
                    min_re_placement_score = float('inf')
                    
                    for i_char_new_word in range(word_len_refine):
                        char_from_new_word_at_i = word_str_to_refine[i_char_new_word]
                        for existing_placement in temp_placed_details_for_reval:
                            _ep_word_str, _ep_r, _ep_c, _ep_dir, _ep_len, ep_cells_map = existing_placement
                            for (exist_r, exist_c), exist_char_in_map in ep_cells_map.items():
                                if exist_char_in_map == char_from_new_word_at_i:
                                    for direction_to_try in ["across", "down"]:
                                        cand_r_val, cand_c_start_val = (
                                            (exist_r, exist_c - i_char_new_word) if direction_to_try == "across" 
                                            else (exist_r - i_char_new_word, exist_c)
                                        )
                                        
                                        # Verify this placement would create a valid intersection
                                        new_word_cells_map_re_eval = self._is_placement_valid_heuristic(
                                            word_str_to_refine, cand_r_val, cand_c_start_val, direction_to_try,
                                            temp_occupied_for_reval, is_first_word=False 
                                        )
                                        
                                        if new_word_cells_map_re_eval:
                                            # Calculate score if this re-placement is made
                                            occupied_if_re_placed = temp_occupied_for_reval.copy()
                                            occupied_if_re_placed.update(new_word_cells_map_re_eval)
                                            bounds_if_re_placed = self._calculate_bounds_from_occupied(occupied_if_re_placed)
                                            score_if_re_placed = self._calculate_heuristic_score(bounds_if_re_placed)
                                            
                                            if score_if_re_placed < min_re_placement_score:
                                                min_re_placement_score = score_if_re_placed
                                                best_re_placement_candidate = (
                                                    cand_r_val, cand_c_start_val, direction_to_try,
                                                    new_word_cells_map_re_eval, score_if_re_placed, _ep_word_str
                                                )
                
                # 3. Only apply the re-placement if it's better AND all words remain in the grid
                if best_re_placement_candidate and min_re_placement_score < current_min_overall_score_in_refinement:
                    bc_r, bc_c, bc_dir, bc_new_cells_map, bc_score, bc_intersect_word = best_re_placement_candidate
                    
                    # First create a temporary solution to verify all words remain properly placed
                    temp_best_occupied = temp_occupied_for_reval.copy()
                    temp_best_occupied.update(bc_new_cells_map)
                    
                    temp_best_details = list(temp_placed_details_for_reval)
                    new_placement_info = (word_str_to_refine, bc_r, bc_c, bc_dir, word_len_refine, bc_new_cells_map)
                    temp_best_details.append(new_placement_info)
                    
                    # Verify all words are still in this refined solution
                    missing_words = self._verify_all_words_in_grid(temp_best_occupied, temp_best_details)
                    
                    if not missing_words:
                        print(f"        Refinement ({attempt_label}): Re-placed '{word_str_to_refine}'. "
                              f"New best score: {bc_score:.2f} (was {current_min_overall_score_in_refinement:.2f}).")
                        
                        current_min_overall_score_in_refinement = bc_score
                        current_best_occupied_cells = temp_best_occupied
                        current_best_placed_words_details = temp_best_details
                        made_improvement_in_this_pass = True
                    else:
                        print(f"        Refinement ({attempt_label}): Skipped re-placement of '{word_str_to_refine}' that would lose words: {', '.join(missing_words)}")
                        # Re-add the original placement since we're skipping this refinement
                        temp_placed_details_for_reval.append(placement_info_to_refine)
                        for cell, char in orig_cells_map.items():
                            temp_occupied_for_reval[cell] = char
            
            if not made_improvement_in_this_pass:
                print(f"      Refinement ({attempt_label} start): No improvement in pass {refinement_pass_num + 1}. Stopping refinement early.")
                break
        
        # Apply LNS (Large Neighborhood Search) refinement
        lns_occupied, lns_details = self._apply_lns_refinement(
            current_best_occupied_cells, current_best_placed_words_details, attempt_label
        )
        
        lns_bounds = self._calculate_bounds_from_occupied(lns_occupied)
        if lns_bounds:
            lns_score = self._calculate_heuristic_score(lns_bounds)
            if lns_score < current_min_overall_score_in_refinement:
                print(f"    LNS refinement improved solution! Score: {lns_score:.2f} (was {current_min_overall_score_in_refinement:.2f})")
                current_best_occupied_cells = lns_occupied
                current_best_placed_words_details = lns_details
                current_min_overall_score_in_refinement = lns_score
        
        # Final verification - make sure all words are still properly placed after refinement
        # Verify 1: Check placement details
        final_placed_words_set = {placement[0] for placement in current_best_placed_words_details}
        final_missing_from_details = target_words_for_this_run_set - final_placed_words_set
        if final_missing_from_details:
            print(f"    CRITICAL ERROR: After refinement, {len(final_missing_from_details)} words are missing from placement details: {', '.join(final_missing_from_details)}")
            return None
                
        # Verify 2: Extract and check words from the final grid
        final_extracted_words = self._extract_words_from_occupied_cells(current_best_occupied_cells)
        final_missing_from_extracted = set()
        for word in target_words_for_this_run_set:
            if word not in final_extracted_words:
                final_missing_from_extracted.add(word)
                
        if final_missing_from_extracted:
            print(f"    CRITICAL ERROR: After refinement, {len(final_missing_from_extracted)} words are missing from grid extraction: {', '.join(final_missing_from_extracted)}")
            return None
                
        # Verify 3: Use the dedicated verification method
        final_missing_from_grid = self._verify_all_words_in_grid(current_best_occupied_cells, current_best_placed_words_details)
        if final_missing_from_grid:
            print(f"    CRITICAL ERROR: After refinement, {len(final_missing_from_grid)} words are missing from verification: {', '.join(final_missing_from_grid)}")
            return None
        
        # Verify no extra words (that would indicate an error in our process)
        if len(final_extracted_words) > len(target_words_for_this_run_set):
            extra_words = [word for word in final_extracted_words if word not in target_words_for_this_run_set]
            print(f"    WARNING: {len(extra_words)} extra words found in final grid: {', '.join(extra_words[:10])}...") # Limit printing for very large lists
        
        # Ensure exact word count match for target words
        # This check should be against the target_words_for_this_run_set, not all_input_words_set,
        # if _run_heuristic_core is ever called with a subset (though currently it's not designed for that).
        # For the main heuristic run, target_words_for_this_run_set will be self.all_input_words_set.
        if len(final_placed_words_set) != len(target_words_for_this_run_set): # Check against the set of words it was supposed to place
            print(f"    CRITICAL ERROR: Word count mismatch. Found {len(final_placed_words_set)} words in details but expected {len(target_words_for_this_run_set)}.")
            return None
        
        # Additional check: ensure extracted words from grid match the count of target words for this run
        if len(final_extracted_words) != len(target_words_for_this_run_set):
            print(f"    CRITICAL ERROR: Extracted word count mismatch. Extracted {len(final_extracted_words)} words from grid but expected {len(target_words_for_this_run_set)}.")
            return None


        print(f"    Heuristic ({attempt_label} start): Refinement phase complete. Final score: {current_min_overall_score_in_refinement:.2f}")
        print(f"    All {len(target_words_for_this_run_set)} target words successfully placed and verified.")
        
        return current_best_occupied_cells, current_best_placed_words_details

    def _normalize_final_grid(self, grid_letters_dict: Dict[Coord, str], R_actual: int, C_actual: int):
        """Normalizes a dict-based grid to a list-of-lists, centered."""
        if not grid_letters_dict:
            self.final_solution_grid = [[None] * MIN_WORD_LEN for _ in range(MIN_WORD_LEN)] if MIN_WORD_LEN > 0 else [[None]]
            self.final_solution_grid_size = len(self.final_solution_grid)
            return

        min_r = min(r for r, c in grid_letters_dict.keys())
        max_r = max(r for r, c in grid_letters_dict.keys())
        min_c = min(c for r, c in grid_letters_dict.keys())
        max_c = max(c for r, c in grid_letters_dict.keys())

        norm_grid_height = max_r - min_r + 1
        norm_grid_width = max_c - min_c + 1
        
        final_dim = max(norm_grid_height, norm_grid_width) # Make it square
        self.final_solution_grid_size = final_dim
        
        padded_grid: GridType = [[None] * final_dim for _ in range(final_dim)]
        
        offset_r = (final_dim - norm_grid_height) // 2
        offset_c = (final_dim - norm_grid_width) // 2

        for (r_orig, c_orig), char_val in grid_letters_dict.items():
            norm_r, norm_c = r_orig - min_r, c_orig - min_c
            if 0 <= norm_r + offset_r < final_dim and 0 <= norm_c + offset_c < final_dim:
                 padded_grid[norm_r + offset_r][norm_c + offset_c] = char_val
            else:
                 print(f"Warning: char {char_val} at ({r_orig},{c_orig}) out of bounds for final {final_dim}x{final_dim} grid during normalization.")

        self.final_solution_grid = padded_grid

    def _heuristic_initial_placement(self) -> Optional[Tuple[int, int, int, int]]:
        print("  Attempting greedy heuristic placement...")
        if not self.sorted_input_words:
            print("    Heuristic: No words to place.")
            return None
            
        best_overall_occupied_cells: Optional[Dict[Coord, str]] = None
        best_overall_bounds: Optional[Tuple[int, int, int, int]] = None
        min_overall_score = float('inf')
        
        # Try multiple heuristic attempts with different starting configurations
        max_heuristic_attempts = MAX_HEURISTIC_ATTEMPTS
        successful_placement = False
        
        # Create a list of words to shuffle for each attempt
        words_for_attempt = list(self.sorted_input_words)

        for attempt_num in range(max_heuristic_attempts):
            if attempt_num >= max_heuristic_attempts and successful_placement: # Stop if max attempts reached and we have a solution
                break
                
            print(f"\n  Heuristic Attempt #{attempt_num+1}: Testing different configuration (Total words to place: {self.original_input_word_count})")
            
            # Shuffle words for this attempt to vary the first word
            random.shuffle(words_for_attempt)
            if not words_for_attempt: # Should not happen if sorted_input_words is not empty
                continue
            first_word_str = words_for_attempt[0]
            first_word_len = len(first_word_str)

            # Randomize starting direction
            direction = random.choice(["across", "down"])
            
            # Randomize starting position more significantly
            # Allow starting coordinates to be slightly negative or positive to vary the initial canvas
            # The normalization step will center the final grid later.
            # Max initial offset could be related to average word length or a fixed small range.
            max_offset = 5 
            r0 = random.randint(-max_offset, max_offset)
            c0 = random.randint(-max_offset, max_offset)
            
            occupied_cells_attempt: Dict[Coord, str] = {}
            placed_words_details_attempt: List[PlacementInfo] = []
            
            # Use the shuffled list for the rest of the words in this attempt
            remaining_words_for_this_attempt = [w for w in words_for_attempt if w != first_word_str]
            # Ensure all words are present, including the first one, for _run_heuristic_core
            all_words_for_this_run = [first_word_str] + remaining_words_for_this_attempt
            # Ensure the order for _run_heuristic_core is somewhat consistent or uses its own sorting
            # For _run_heuristic_core, we should pass all original words and let it sort/shuffle.
            # The key change here is the *first* word's placement.

            first_word_cells_map = self._is_placement_valid_heuristic(
                first_word_str, r0, c0, direction, occupied_cells_attempt, is_first_word=True
            )
            
            if first_word_cells_map:
                occupied_cells_attempt.update(first_word_cells_map)
                placed_words_details_attempt.append(
                    (first_word_str, r0, c0, direction, first_word_len, first_word_cells_map)
                )
                
                print(f"    Attempt #{attempt_num+1}: First word '{first_word_str}' (len {first_word_len}) placed {direction.upper()} at ({r0},{c0})")
                
                # Pass all original input words to _run_heuristic_core, 
                # as it expects to attempt placing all of them.
                # The initial_placed_words_details already contains the first word.
                result_attempt = self._run_heuristic_core(
                    occupied_cells_attempt, 
                    placed_words_details_attempt, 
                    self.sorted_input_words, # Pass all original words
                    f"Attempt #{attempt_num+1}"
                )
                
                if result_attempt:
                    final_occupied, final_placed_details = result_attempt;
                    
                    # STRICT VERIFICATION: Verify all words are placed - no exceptions
                    placed_words_set = {placement[0] for placement in final_placed_details}
                    expected_words_set = set(self.all_input_words_set);
                    
                    if len(placed_words_set) != self.original_input_word_count or placed_words_set != expected_words_set:
                        missing = expected_words_set - placed_words_set
                        print(f"    Heuristic (Attempt #{attempt_num+1}): Placed only {len(placed_words_set)} of "
                              f"{self.original_input_word_count} words. Missing: {', '.join(missing)}. INSUFFICIENT.")
                        continue  # Skip to next attempt
                    
                    # Double-check with grid verification - MUST have ALL words
                    extracted_words = self._extract_words_from_occupied_cells(final_occupied)
                    
                    # Verify each input word is in the extracted words - no exceptions
                    missing_words = []
                    for word in expected_words_set:
                        if word not in extracted_words:
                            missing_words.append(word)
                    
                    if missing_words:
                        print(f"    CRITICAL ERROR: Grid verification failed! {len(missing_words)} words missing: {', '.join(missing_words)}")
                        continue  # Skip to next attempt
                    
                    # Triple verification with dedicated method
                    missing_from_verify = self._verify_all_words_in_grid(final_occupied, final_placed_details)
                    if missing_from_verify:
                        print(f"    CRITICAL ERROR: Verification method failed! {len(missing_from_verify)} words missing: {', '.join(missing_from_verify)}")
                        continue  # Skip to next attempt
                        
                    # All verification passed
                    bounds_attempt = self._calculate_bounds_from_occupied(final_occupied)
                    if bounds_attempt:
                        score_attempt = self._calculate_heuristic_score(bounds_attempt)
                        print(f"    Heuristic (Attempt #{attempt_num+1}): Succeeded with all {len(placed_words_set)} words. "
                              f"Final score: {score_attempt:.2f}")
                        
                        if score_attempt < min_overall_score:
                            min_overall_score = score_attempt
                            best_overall_occupied_cells = final_occupied
                            best_overall_bounds = bounds_attempt
                            successful_placement = True
                else:
                    print(f"    Heuristic (Attempt #{attempt_num+1}): Failed to place all words.")
            else:
                print(f"    Heuristic (Attempt #{attempt_num+1}): Failed to place first word '{first_word_str}'.")

        # Final decision - STRICT REQUIREMENT - must have placed all words
        if best_overall_occupied_cells and best_overall_bounds and successful_placement:
            print(f"\n  Heuristic: Best result chosen with score {min_overall_score:.2f}.")
            
            # FINAL VERIFICATION that all words are in the solution - three different methods
            all_words_in_solution = set(self.all_input_words_set)
            
            # Method 1: Check that all words are in placement details
            # BUGFIX: This was incorrectly trying to extract words from letters
            # final_placed_words_set = {word for placement in best_overall_occupied_cells.values() for word in placement}
            extracted_words = self._extract_words_from_occupied_cells(best_overall_occupied_cells)
            final_placed_words_set = set(extracted_words)
            
            if all_words_in_solution != final_placed_words_set:
                missing = all_words_in_solution - final_placed_words_set
                print(f"    CRITICAL ERROR: {len(missing)} words missing from solution details: {', '.join(missing)}")
                print("    Heuristic placement failed to meet fundamental constraint of placing all words.")
                self.heuristic_solution_occupied_cells = None
                return None
            
            # Method 2: Extract words directly from the grid
            verified_placed_words = self._extract_words_from_occupied_cells(best_overall_occupied_cells)
            
            # Compare each word individually and log any missing ones
            missing_words = []
            for word in all_words_in_solution:
                if word not in verified_placed_words:
                    missing_words.append(word)
                    
            if missing_words:
                print(f"    CRITICAL ERROR: {len(missing_words)} words missing from extracted grid: {', '.join(missing_words)}")
                print("    Heuristic placement failed to meet fundamental constraint of placing all words.")
                self.heuristic_solution_occupied_cells = None
                return None
                
            # Method 3: Use the dedicated verification method
            final_verification = self._verify_all_words_in_grid(best_overall_occupied_cells, 
                                                               [(word, 0, 0, "across", len(word), {}) 
                                                                for word in all_words_in_solution])
            if final_verification:
                print(f"    CRITICAL ERROR: {len(final_verification)} words missing from verification: {', '.join(final_verification)}")
                print("    Heuristic placement failed to meet fundamental constraint of placing all words.")
                self.heuristic_solution_occupied_cells = None
                return None
            
            # Further verification - check exact word count to ensure no extras
            if len(verified_placed_words) > len(all_words_in_solution):
                extra_words = [word for word in verified_placed_words if word not in all_words_in_solution]
                print(f"    WARNING: {len(extra_words)} extra words found in grid: {', '.join(extra_words)}")
            
            if len(verified_placed_words) != len(all_words_in_solution):
                print("    CRITICAL ERROR: Word count mismatch. Each word must appear exactly once.")
                self.heuristic_solution_occupied_cells = None
                return None
                
            # All verification passed - this is a valid solution with all words placed
            self.words_placed_in_final_solution = set(self.all_input_words_set)  # All words must be placed
            self.heuristic_solution_occupied_cells = copy.deepcopy(best_overall_occupied_cells)
            return best_overall_bounds
        else:
            print("\n  Heuristic: Failed to find a valid placement with all words placed.")
            self.heuristic_solution_occupied_cells = None
            return None

    def _extract_final_words(self, grid_to_extract: GridType):
        # This method now uses the final list-of-lists grid
        if not grid_to_extract or not grid_to_extract[0]: 
            self.across_words_data = []
            self.down_words_data = []
            return

        gs = len(grid_to_extract)
        self.across_words_data = []
        self.down_words_data = []
        processed_segments = set() 
        
        def get_segment_from_list_grid(r_start, c_start, direction, current_grid_ll):
            gs_ll = len(current_grid_ll)
            if not (0 <= r_start < gs_ll and 0 <= c_start < len(current_grid_ll[r_start]) and current_grid_ll[r_start][c_start] is not None):
                return None
            
            letters_ll = []
            dr_ll, dc_ll = (0,1) if direction == "across" else (1,0)

            # Backtrack to actual start
            curr_r_ll, curr_c_ll = r_start, c_start
            while 0 <= curr_r_ll - dr_ll < gs_ll and 0 <= curr_c_ll - dc_ll < len(current_grid_ll[curr_r_ll - dr_ll]) and \
                  current_grid_ll[curr_r_ll - dr_ll][curr_c_ll - dc_ll] is not None:
                curr_r_ll -= dr_ll
                curr_c_ll -= dc_ll
            
            # Collect letters forward
            start_r_ll, start_c_ll = curr_r_ll, curr_c_ll # True start
            while 0 <= curr_r_ll < gs_ll and 0 <= curr_c_ll < len(current_grid_ll[curr_r_ll]) and current_grid_ll[curr_r_ll][curr_c_ll] is not None:
                letters_ll.append(current_grid_ll[curr_r_ll][curr_c_ll])
                curr_r_ll += dr_ll
                curr_c_ll += dc_ll
            
            segment_ll = "".join(letters_ll)
            return (segment_ll, start_r_ll, start_c_ll) if len(segment_ll) >= MIN_WORD_LEN else None


        for r in range(gs):
            for c in range(gs):
                if grid_to_extract[r][c] is not None:
                    # Across words
                    if c == 0 or grid_to_extract[r][c-1] is None:
                        res = get_segment_from_list_grid(r,c,"across", grid_to_extract)
                        if res:
                            segment_word, start_r, start_c = res
                            segment_key = (segment_word, start_r, start_c, "across")
                            if segment_key not in processed_segments:
                                self.across_words_data.append((start_r, start_c, segment_word))
                                processed_segments.add(segment_key)
                                
                    # Down words
                    if r == 0 or grid_to_extract[r-1][c] is None:
                        res = get_segment_from_list_grid(r,c,"down", grid_to_extract)
                        if res:
                            segment_word, start_r, start_c = res
                            segment_key = (segment_word, start_r, start_c, "down")
                            if segment_key not in processed_segments:
                                self.down_words_data.append((start_r, start_c, segment_word))
                                processed_segments.add(segment_key)
        
        self.across_words_data.sort(key=lambda x: (x[0], x[1])) # Sort by r, then c
        self.down_words_data.sort(key=lambda x: (x[1], x[0])) # Sort by c, then r

    def _assign_word_numbers(self):
        """Assigns numbers to words in the grid according to standard crossword rules."""
        self.cell_to_number_map = {}
        current_num = 1
        
        if not self.final_solution_grid or self.final_solution_grid_size is None:
            print("Cannot assign word numbers: final solution grid is not available.")
            return

        gs = self.final_solution_grid_size
        
        # Collect all unique start coordinates of valid words
        start_coords_set: Set[Coord] = set()

        # Check across words
        for r_idx in range(gs):
            for c_idx in range(gs):
                if self.final_solution_grid[r_idx][c_idx] is not None: # Cell has a letter
                    # Is it a start of an Across word?
                    # (cell to the left is blank/boundary AND cell to the right has a letter)
                    # Also ensure the word formed is long enough by checking against across_words_data
                    is_across_start_candidate = (c_idx == 0 or self.final_solution_grid[r_idx][c_idx-1] is None) and \
                                                (c_idx + 1 < gs and self.final_solution_grid[r_idx][c_idx+1] is not None)
                    
                    if is_across_start_candidate:
                        # Verify this (r_idx, c_idx) corresponds to a word in across_words_data
                        # This ensures we only number actual words of MIN_WORD_LEN or more
                        for r_data, c_data, _ in self.across_words_data:
                            if r_data == r_idx and c_data == c_idx:
                                start_coords_set.add((r_idx, c_idx))
                                break
                                
                    # Is it a start of a Down word?
                    # (cell above is blank/boundary AND cell below has a letter)
                    is_down_start_candidate = (r_idx == 0 or self.final_solution_grid[r_idx-1][c_idx] is None) and \
                                              (r_idx + 1 < gs and self.final_solution_grid[r_idx+1][c_idx] is not None)

                    if is_down_start_candidate:
                        # Verify this (r_idx, c_idx) corresponds to a word in down_words_data
                        for r_data, c_data, _ in self.down_words_data:
                            if r_data == r_idx and c_data == c_idx:
                                start_coords_set.add((r_idx, c_idx))
                                break
        
        # Sort the unique start coordinates: top-to-bottom, then left-to-right
        sorted_start_coords = sorted(list(start_coords_set), key=lambda coord: (coord[0], coord[1]))
        
        # Assign numbers
        for r, c in sorted_start_coords:
            self.cell_to_number_map[(r, c)] = current_num
            current_num += 1
                
        print(f"Assigned {current_num-1} numbers to words in the grid.")

    def _prepare_clue_lists(self):
        """Populates self.numbered_across_clues and self.numbered_down_clues."""
        self.numbered_across_clues = []
        self.numbered_down_clues = []

        # Temporary map from (r,c,direction_str) to word_str for easier lookup
        word_map: Dict[Tuple[int, int, str], str] = {}
        for r_start, c_start, word_str in self.across_words_data:
            word_map[(r_start, c_start, "across")] = word_str
        for r_start, c_start, word_str in self.down_words_data:
            word_map[(r_start, c_start, "down")] = word_str

        # Iterate through numbered cells to build clue lists
        # Sort by number to ensure clues are ordered correctly
        sorted_numbered_cells = sorted(self.cell_to_number_map.items(), key=lambda item: item[1])

        for (r, c), number in sorted_numbered_cells:
            # Check if this number starts an Across word
            across_word_key = (r, c, "across")
            if across_word_key in word_map:
                word_str = word_map[across_word_key]
                clue = self.answer_to_clue_map.get(word_str, f"Clue for {word_str}")
                self.numbered_across_clues.append((number, word_str, clue))

            # Check if this number starts a Down word
            down_word_key = (r, c, "down")
            if down_word_key in word_map:
                word_str = word_map[down_word_key]
                clue = self.answer_to_clue_map.get(word_str, f"Clue for {word_str}")
                self.numbered_down_clues.append((number, word_str, clue))
        
        # The lists are already sorted by number due to iterating sorted_numbered_cells
        print(f"Prepared {len(self.numbered_across_clues)} across clues and {len(self.numbered_down_clues)} down clues.")

    def build(self):
        """
        Main method to build the crossword grid using only the heuristic approach.
        If the heuristic fails, an empty grid is prepared.
        PDFs are generated for the outcome.
        """
        print(f"Building crossword grid with {self.original_input_word_count} words using heuristic approach...")
        
        best_bounds = self._heuristic_initial_placement()
        
        solution_found_by_heuristic = False
        if best_bounds and self.heuristic_solution_occupied_cells:
            print(f"Heuristic placement attempt completed. Grid bounds: {best_bounds}")
            
            # Final verification of the heuristic solution
            all_words_target = set(self.all_input_words_set)
            # Extract words from the final proposed occupied cells from the heuristic
            extracted_words_from_heuristic = self._extract_words_from_occupied_cells(self.heuristic_solution_occupied_cells)
            
            missing_words_final_check = []
            for word in all_words_target:
                if word not in extracted_words_from_heuristic:
                    missing_words_final_check.append(word)
            
            if not missing_words_final_check and len(extracted_words_from_heuristic) == len(all_words_target):
                print(f"Final verification passed. All {len(all_words_target)} words confirmed present in the heuristic solution.")
                solution_found_by_heuristic = True
            else:
                if missing_words_final_check:
                    print(f"CRITICAL ERROR IN FINAL HEURISTIC VERIFICATION: {len(missing_words_final_check)} words are missing: {', '.join(missing_words_final_check)}")
                if len(extracted_words_from_heuristic) != len(all_words_target):
                     print(f"CRITICAL ERROR IN FINAL HEURISTIC VERIFICATION: Word count mismatch. Expected {len(all_words_target)}, found {len(extracted_words_from_heuristic)}.")
                print("Abandoning heuristic solution due to verification failure.")
                self.heuristic_solution_occupied_cells = None # Invalidate
                best_bounds = None # Invalidate
        else:
            print("Heuristic initial placement did not yield a candidate solution with all words.")

        if solution_found_by_heuristic and best_bounds and self.heuristic_solution_occupied_cells:
            # Use the verified heuristic solution
            min_r, max_r, min_c, max_c = best_bounds
            R_actual = max_r - min_r + 1
            C_actual = max_c - min_c + 1
            print(f"Processing heuristic solution with effective grid dimensions: {R_actual}x{C_actual}")
            
            self._normalize_final_grid(self.heuristic_solution_occupied_cells, R_actual, C_actual)
            self._extract_final_words(self.final_solution_grid) # Populates across_words_data, down_words_data
            self._assign_word_numbers() # Populates cell_to_number_map
            self._prepare_clue_lists() # Populates numbered clue lists
            
            # self.words_placed_in_final_solution is already set by _heuristic_initial_placement on success
            # self.unplaced_words_in_final_solution should be empty if all words placed
            self.unplaced_words_in_final_solution = list(self.all_input_words_set - self.words_placed_in_final_solution)

            # Verify word counts after processing
            # Note: _extract_final_words extracts from the normalized grid, which should match the heuristic's intent
            final_grid_words_count = len(self.across_words_data) + len(self.down_words_data) # This counts unique (word, start, dir)
            
            # A more direct check is if all input words are found in the extracted lists
            all_placed_in_lists = {word for _, _, word in self.across_words_data}
            all_placed_in_lists.update(word for _, _, word in self.down_words_data)

            if len(all_placed_in_lists) != self.original_input_word_count:
                print(f"WARNING: After processing, final grid lists {len(all_placed_in_lists)} unique words, but input had {self.original_input_word_count} words.")
                missing_after_processing = set(self.all_input_words_set) - all_placed_in_lists
                if missing_after_processing:
                    print(f"Missing words after final processing: {', '.join(missing_after_processing)}")
                    # This would indicate a bug in normalization or extraction if previous verifications passed.
                    # For robustness, if this happens, treat as failure.
                    solution_found_by_heuristic = False # Force empty grid
            else:
                print(f"Successfully processed heuristic solution. Final grid contains {len(all_placed_in_lists)} words.")

        if not solution_found_by_heuristic: # Handles both initial failure and post-processing failure
            print("Heuristic approach failed or solution was invalid. Preparing an empty grid.")
            grid_dim_for_empty = max(1, MIN_WORD_LEN) 
            self.final_solution_grid = [[None] * grid_dim_for_empty for _ in range(grid_dim_for_empty)]
            self.final_solution_grid_size = grid_dim_for_empty
            self.words_placed_in_final_solution = set()
            self.unplaced_words_in_final_solution = list(self.all_input_words_set)
            self.across_words_data = []
            self.down_words_data = []
            self.cell_to_number_map = {}
            self.numbered_across_clues = [] # Clear clue lists for empty grid
            self.numbered_down_clues = []   # Clear clue lists for empty grid
            print(f"Created an empty {grid_dim_for_empty}x{grid_dim_for_empty} grid.")
        
        # --- PDF Generation (common to both success and failure) ---
        # self.final_solution_grid and self.final_solution_grid_size are now always set
        if self.final_solution_grid is not None and self.final_solution_grid_size is not None:
            print("Generating PDF files for the result...")
            if self.output_grid_pdf_path_template:
                self.generate_crossword_grid_pdf(self.output_grid_pdf_path_template)
            if self.output_key_pdf_path_template:
                self.generate_crossword_key_pdf(self.output_key_pdf_path_template)
            if self.output_answers_pdf_path_template: # New PDF generation
                self.generate_crossword_answers_pdf(self.output_answers_pdf_path_template)
            print("PDF generation complete!")
        else:
            # This state should ideally not be reached due to the logic above.
            print("Error: No final grid available for PDF generation. This indicates an issue in the build logic.")

    def _draw_grid_layout_for_puzzle_and_key(self, pdf_canvas: canvas.Canvas, show_letters: bool, show_unplaced_words: bool):
        page_width, page_height = landscape(letter_pagesize)
        page_margin = 0.5 * inch # Updated margin
        notes_area_padding = 0.25 * inch # Padding between grid and notes

        if self.final_solution_grid is None or self.final_solution_grid_size is None or self.final_solution_grid_size == 0:
            gs = 0
        else:
            gs = self.final_solution_grid_size

        clue_font_size = 8 # Font size for notes/unplaced words
        clue_line_height = 10

        if gs == 0: # Handle empty grid case
            pdf_canvas.setFont(PDF_FONT_NAME, PDF_LETTER_FONT_SIZE)
            text_to_draw = "Empty Grid - No Solution Found"
            text_width = pdf_canvas.stringWidth(text_to_draw, PDF_FONT_NAME, PDF_LETTER_FONT_SIZE)
            text_x = (page_width - text_width) / 2
            text_y = page_height / 2
            pdf_canvas.drawString(text_x, text_y, text_to_draw)
            
            if show_unplaced_words and self.unplaced_words_in_final_solution:
                # Simplified unplaced words display for empty grid scenario, below the message
                unplaced_y_start = text_y - (2 * clue_line_height) - page_margin # Give some space
                # Use a wide area for unplaced words if grid is empty
                self._draw_clues_area(
                    pdf_canvas, self.unplaced_words_in_final_solution, "Unplaced Words",
                    page_margin, unplaced_y_start, page_width - 2 * page_margin, page_margin,
                    clue_font_size, clue_line_height, True, is_unplaced_list=True
                )
            return

        # Grid Area Calculations
        grid_max_draw_height = page_height - 2 * page_margin # Available height for grid

        # Minimum width for the notes text content itself
        min_notes_content_width = 1.5 * inch 
        # Maximum width the grid can occupy while leaving space for notes, padding, and right margin
        grid_max_draw_width_constraint = page_width - (2 * page_margin) - notes_area_padding - min_notes_content_width
        
        if gs == 0: # Should be caught by the empty grid check above, but as a fallback
            pdf_cell_px = CELL_PX
        else:
            # Calculate cell size to make grid fill available height
            cell_size_if_full_height = grid_max_draw_height / gs
            
            pdf_cell_px = cell_size_if_full_height

            # Check if using full height makes the grid too wide for minimal notes area
            # If grid_max_draw_width_constraint is not positive, it means page is too narrow for margins + notes.
            # In that case, we let cell_size_if_full_height dominate, and notes area will be squeezed.
            if grid_max_draw_width_constraint > 0:
                if (gs * cell_size_if_full_height) > grid_max_draw_width_constraint:
                    # Grid is too wide if it takes full height; limit by width constraint.
                    pdf_cell_px = grid_max_draw_width_constraint / gs
            
            # Apply overall max cell size (CELL_PX) as a final cap
            pdf_cell_px = min(pdf_cell_px, CELL_PX)

        total_grid_width_on_pdf = gs * pdf_cell_px
        total_grid_height_on_pdf = gs * pdf_cell_px

        pdf_grid_origin_x = page_margin
        # Center grid vertically if it doesn't use full allocated height 
        # (e.g. if CELL_PX or width constraint reduced it from full height)
        grid_y_offset = (grid_max_draw_height - total_grid_height_on_pdf) / 2
        start_y_pdf_grid_drawing = page_height - page_margin - grid_y_offset
        
        # --- Draw Grid ---
        scale_factor = pdf_cell_px / CELL_PX if CELL_PX > 0 else 1
        scaled_letter_font_size = max(4, PDF_LETTER_FONT_SIZE * scale_factor)
        scaled_number_font_size = max(4, PDF_NUMBER_FONT_SIZE * scale_factor)
        
        num_padding_x_abs = 2 
        num_padding_y_abs = 1 
        letter_baseline_adj_abs = 2
        scaled_num_padding_x = num_padding_x_abs * scale_factor
        scaled_num_padding_y = num_padding_y_abs * scale_factor
        scaled_letter_baseline_adj = letter_baseline_adj_abs * scale_factor

        pdf_canvas.setLineWidth(PDF_GRID_LINE_WIDTH)
        pdf_canvas.setStrokeColor(reportlab_colors.black)

        for r_idx in range(gs):
            for c_idx in range(gs):
                cell_x0_pdf = pdf_grid_origin_x + c_idx * pdf_cell_px
                cell_y0_pdf = start_y_pdf_grid_drawing - (r_idx + 1) * pdf_cell_px 
                letter_char = self.final_solution_grid[r_idx][c_idx]
                if letter_char is None: 
                    pdf_canvas.setFillColor(reportlab_colors.black)
                    pdf_canvas.rect(cell_x0_pdf, cell_y0_pdf, pdf_cell_px, pdf_cell_px, stroke=0, fill=1)
                    pdf_canvas.setStrokeColor(reportlab_colors.black) 
                    pdf_canvas.rect(cell_x0_pdf, cell_y0_pdf, pdf_cell_px, pdf_cell_px, stroke=1, fill=0)
                else: 
                    pdf_canvas.setFillColor(reportlab_colors.white)
                    pdf_canvas.setStrokeColor(reportlab_colors.black)
                    pdf_canvas.rect(cell_x0_pdf, cell_y0_pdf, pdf_cell_px, pdf_cell_px, stroke=1, fill=1)

                    if (r_idx, c_idx) in self.cell_to_number_map:
                        num_str = str(self.cell_to_number_map[(r_idx, c_idx)])
                        pdf_canvas.setFont(PDF_NUMBER_FONT_NAME, scaled_number_font_size)
                        pdf_canvas.setFillColor(reportlab_colors.black)
                        num_x_pdf = cell_x0_pdf + scaled_num_padding_x
                        num_y_pdf = cell_y0_pdf + pdf_cell_px - scaled_number_font_size - scaled_num_padding_y 
                        pdf_canvas.drawString(num_x_pdf, num_y_pdf, num_str)

                    if show_letters and letter_char is not None:
                        pdf_canvas.setFont(PDF_FONT_NAME, scaled_letter_font_size)
                        pdf_canvas.setFillColor(reportlab_colors.black)
                        letter_width_on_pdf = pdf_canvas.stringWidth(letter_char, PDF_FONT_NAME, scaled_letter_font_size)
                        letter_x_pdf = cell_x0_pdf + (pdf_cell_px - letter_width_on_pdf) / 2
                        letter_y_pdf = cell_y0_pdf + (pdf_cell_px - scaled_letter_font_size) / 2 + scaled_letter_baseline_adj 
                        pdf_canvas.drawString(letter_x_pdf, letter_y_pdf, letter_char)
        
        # --- Notes Area (to the right of the grid) ---
        x_notes_start = pdf_grid_origin_x + total_grid_width_on_pdf + notes_area_padding
        y_notes_start = page_height - page_margin # Align with top margin
        width_notes = page_width - x_notes_start - page_margin # To right page margin
        
        if width_notes > 0: 
            notes_title_font_size = clue_font_size + 2 # Font size for notes/unplaced words
            pdf_canvas.setFont(PDF_FONT_NAME + "-Bold", notes_title_font_size)
            pdf_canvas.drawString(x_notes_start, y_notes_start, "Notes:")
            current_y_notes = y_notes_start - (clue_line_height * 1.5) # Space for title

            if show_unplaced_words and self.unplaced_words_in_final_solution:
                self._draw_clues_area(
                    pdf_canvas, self.unplaced_words_in_final_solution, "Unplaced Words", 
                    x_notes_start, current_y_notes, width_notes, 
                    page_margin, # Bottom boundary for clues area
                    clue_font_size, clue_line_height, 
                    True, # Print "Unplaced Words" title
                    is_unplaced_list=True
                )
            # else:
            #    self._draw_wrapped_string(pdf_canvas, " ", # Empty content or placeholder
            #                              x_notes_start, current_y_notes, width_notes,
            #                              PDF_FONT_NAME, clue_font_size, clue_line_height, page_margin)

    def _draw_answers_layout(self, pdf_canvas: canvas.Canvas):
        page_width, page_height = landscape(letter_pagesize)
        page_margin = 0.5 * inch
        inter_column_block_padding = 0.25 * inch 
        inter_text_column_padding = 0.1 * inch 

        clue_font_size = 8
        clue_line_height = 10
        
        total_clue_area_width = page_width - 2 * page_margin
        # Width for one block (e.g., Across, which contains two text columns)
        width_per_block = (total_clue_area_width - inter_column_block_padding) / 2
        # Width for each individual text column within such a block
        width_per_text_column = (width_per_block - inter_text_column_padding) / 2

        y_clue_start = page_height - page_margin
        
        # --- Across Clues (Left two columns) ---
        if width_per_text_column > 0: # Check if there's any space at all
            remaining_across_clues = list(self.numbered_across_clues)
            across_title_needed = bool(remaining_across_clues)

            # Across Column 1 (leftmost)
            x_across_1 = page_margin
            current_y_col_across = y_clue_start
            if remaining_across_clues or across_title_needed: # Draw title even if no clues, then "None"
                y_after, undrawn = self._draw_clues_area(pdf_canvas, remaining_across_clues, "Across", 
                                                         x_across_1, current_y_col_across, width_per_text_column, 
                                                         page_margin, clue_font_size, clue_line_height, 
                                                         True, is_unplaced_list=False) # Always try to print "Across" title
                if y_after < current_y_col_across or not remaining_across_clues : across_title_needed = False 
                remaining_across_clues = undrawn
            
            # Across Column 2
            x_across_2 = x_across_1 + width_per_text_column + inter_text_column_padding
            current_y_col_across = y_clue_start 
            if remaining_across_clues or across_title_needed:
                 self._draw_clues_area(pdf_canvas, remaining_across_clues, "Across",
                                      x_across_2, current_y_col_across, width_per_text_column,
                                      page_margin, clue_font_size, clue_line_height,
                                      across_title_needed, is_unplaced_list=False) # Title only if not printed in col 1

        # --- Down Clues (Right two columns) ---
        if width_per_text_column > 0:
            remaining_down_clues = list(self.numbered_down_clues)
            down_title_needed = bool(remaining_down_clues)

            # Down Column 1 (starts after Across block and padding)
            x_down_1 = page_margin + width_per_block + inter_column_block_padding
            current_y_col_down = y_clue_start
            if remaining_down_clues or down_title_needed:
                y_after, undrawn = self._draw_clues_area(pdf_canvas, remaining_down_clues, "Down",
                                                         x_down_1, current_y_col_down, width_per_text_column,
                                                         page_margin, clue_font_size, clue_line_height,
                                                         True, is_unplaced_list=False) # Always try to print "Down" title
                if y_after < current_y_col_down or not remaining_down_clues: down_title_needed = False
                remaining_down_clues = undrawn

            # Down Column 2
            x_down_2 = x_down_1 + width_per_text_column + inter_text_column_padding
            current_y_col_down = y_clue_start
            if remaining_down_clues or down_title_needed:
                self._draw_clues_area(pdf_canvas, remaining_down_clues, "Down",
                                      x_down_2, current_y_col_down, width_per_text_column,
                                      page_margin, clue_font_size, clue_line_height,
                                      down_title_needed, is_unplaced_list=False) # Title only if not printed in col 1

    def _draw_grid_to_pdf_canvas(self, pdf_canvas: canvas.Canvas, show_letters: bool):
        # This method now delegates to the more specific layout method.
        # For the Key PDF (show_letters=True), we also show unplaced words.
        # For the Grid PDF (show_letters=False), we don't show unplaced words.
        if show_letters: # Key PDF
            self._draw_grid_layout_for_puzzle_and_key(pdf_canvas, show_letters=True, show_unplaced_words=True)
        else: # Grid PDF
            self._draw_grid_layout_for_puzzle_and_key(pdf_canvas, show_letters=False, show_unplaced_words=False)

    def _draw_clues_area(self, pdf_canvas: canvas.Canvas,
                         clues_to_attempt: List[Union[ClueInfo, str]], # str for unplaced words
                         title_str: str,
                         x_start: float, y_coord_start: float, area_width: float,
                         y_boundary_abs: float, # Absolute y coordinate for page bottom margin
                         font_size: float, line_height: float,
                         print_title: bool,
                         is_unplaced_list: bool = False) -> Tuple[float, List[Union[ClueInfo, str]]]:
        """
        Draws a list of clues (or unplaced words) in a specified area.
        Returns the y-coordinate after drawing and a list of clues that were not drawn.
        """
        current_y = y_coord_start
        undrawn_clues: List[Union[ClueInfo, str]] = []

        # Check if there's even space for a title and one line of clue
        min_space_needed = line_height # For one line of clue
        if print_title:
            min_space_needed += line_height * 1.5 # For title and its padding

        if current_y < y_boundary_abs + min_space_needed:
            return y_coord_start, list(clues_to_attempt)

        if print_title:
            title_font_size = font_size + 1 # Typically title is slightly larger or bolder
            pdf_canvas.setFont(PDF_FONT_NAME + "-Bold", title_font_size)
            pdf_canvas.drawString(x_start, current_y, title_str)
            current_y -= line_height * 1.5 # Adjust for title and padding
            
            # After drawing title, check if there's space for at least one line of clue
            if current_y < y_boundary_abs + line_height:
                return current_y, list(clues_to_attempt)

        pdf_canvas.setFont(PDF_FONT_NAME, font_size)
        
        items_to_process = clues_to_attempt

        # Handle "None" case if list is empty (and not unplaced mode, or unplaced list is also empty)
        is_effectively_empty = False
        if is_unplaced_list:
            if not self.unplaced_words_in_final_solution: # Check the actual source for unplaced
                is_effectively_empty = True
        elif not items_to_process: # For regular clue lists
            is_effectively_empty = True

        if is_effectively_empty:
            # Check if "None" can be drawn
            if current_y >= y_boundary_abs + line_height:
                 current_y = self._draw_wrapped_string(pdf_canvas, "None", x_start, current_y, area_width,
                                                      PDF_FONT_NAME, font_size, clue_line_height, y_boundary_abs)
            return current_y, []


        for item_idx, item_data in enumerate(items_to_process):
            clue_text_to_draw = ""
            if is_unplaced_list:
                # item_data is expected to be a word string from self.unplaced_words_in_final_solution
                word_str = str(item_data) 
                clue = self.answer_to_clue_map.get(word_str, "N/A")
                clue_text_to_draw = f"{word_str}: {clue}"
            else:
                # item_data is ClueInfo = (number, word_str, clue_text)
                number, _, clue = item_data # type: ignore 
                clue_text_to_draw = f"{number}. {clue}"

            # Check if current_y is too low for this clue's first line
            if current_y < y_boundary_abs + line_height: # Needs at least one line
                undrawn_clues.extend(items_to_process[item_idx:])
                break
            
            y_after_item = self._draw_wrapped_string(pdf_canvas, clue_text_to_draw, x_start, current_y, area_width,
                                                     PDF_FONT_NAME, font_size, line_height, y_boundary_abs)

            if y_after_item == current_y and current_y >= y_boundary_abs + line_height : 
                # String was not drawn, but current_y was high enough for a line.
                # This implies _draw_wrapped_string decided not to draw for other reasons (e.g. text too long for width, though less likely to be the sole cause of no draw)
                # or more likely, the first line of the wrapped string itself hit the boundary.
                # If _draw_wrapped_string returns original y, it means it couldn't draw the first line.
                undrawn_clues.extend(items_to_process[item_idx:])
                break 
            
            current_y = y_after_item
            
        return current_y, undrawn_clues


    def _draw_wrapped_string(self, pdf_canvas: canvas.Canvas, text: str, 
                             x: float, y: float, max_width: float, 
                             font_name: str, font_size: float, line_height: float,
                             y_boundary_abs: float) -> float: # Renamed current_margin to y_boundary_abs
        """Draws a string, wrapped to max_width. Returns the y-coordinate after drawing."""
        
        # Ensure y is not below the y_boundary_abs before starting to draw this string
        if y < y_boundary_abs + line_height : # Need space for at least one line
            return y # Return original y to indicate nothing could be drawn

        text_object = pdf_canvas.beginText(x, y)
        text_object.setFont(font_name, font_size)
        text_object.setLeading(line_height)

        words = text.split(' ')
        current_line = ""
        lines_drawn = 0
        
        new_y = y

        for word in words:
            test_line = f"{current_line} {word}".strip()
            if pdf_canvas.stringWidth(test_line, font_name, font_size) <= max_width:
                current_line = test_line
            else:
                if current_line: 
                    # Check before drawing current_line
                    if y - (lines_drawn * line_height) < y_boundary_abs + line_height: 
                        if lines_drawn == 0: # First line of the block doesn't fit
                            # text_object has not been drawn to canvas yet.
                            return new_y # Return original y
                        # Otherwise, draw what we have accumulated so far.
                        pdf_canvas.drawText(text_object) 
                        return new_y - (lines_drawn * line_height) 
                    text_object.textLine(current_line)
                    lines_drawn +=1
                current_line = word
                while pdf_canvas.stringWidth(current_line, font_name, font_size) > max_width and len(current_line) > 0:
                    current_line = current_line[:-1] # Simple truncate
                if not current_line and word: 
                    current_line = word[:max(1, int(max_width / (font_size*0.6)))] 

        if current_line:
            # Check before drawing the last line
            if y - (lines_drawn * line_height) < y_boundary_abs + line_height:
                if lines_drawn == 0: # First line of the block doesn't fit
                    return new_y 
                pdf_canvas.drawText(text_object)
                return new_y - (lines_drawn * line_height)
            text_object.textLine(current_line)
            lines_drawn +=1
        
        pdf_canvas.drawText(text_object)
        return y - (lines_drawn * line_height) # This is y_coord_after_drawing


    def generate_crossword_grid_pdf(self, path: Path):
        """Generates the blank crossword grid PDF (with numbers)."""
        c = canvas.Canvas(str(path), pagesize=landscape(letter_pagesize)) 
        c.setTitle("Crossword Grid")
        self._draw_grid_layout_for_puzzle_and_key(c, show_letters=False, show_unplaced_words=False)
        c.showPage()
        c.save()
        print(f"Blank crossword grid PDF saved to {path}")

    def generate_crossword_key_pdf(self, path: Path):
        """Generates the crossword key PDF (filled grid with numbers and answers)."""
        c = canvas.Canvas(str(path), pagesize=landscape(letter_pagesize)) 
        c.setTitle("Crossword Key")
        self._draw_grid_layout_for_puzzle_and_key(c, show_letters=True, show_unplaced_words=True)
        c.showPage()
        c.save()
        print(f"Crossword key PDF saved to {path}")

    def generate_crossword_answers_pdf(self, path: Path): # New method
        """Generates the crossword answers/clues PDF."""
        c = canvas.Canvas(str(path), pagesize=landscape(letter_pagesize))
        c.setTitle("Crossword Clues") # Title for the PDF document metadata
        self._draw_answers_layout(c)
        c.showPage()
        c.save()
        print(f"Crossword answers/clues PDF saved to {path}")


def _read_word_file(path: Path) -> List[Tuple[str, str]]:
    """Read a TSV word-file and return a list of (answer, clue) tuples."""
    try:
        with path.open("r", encoding="utf-8") as f:
            lines_to_process = f.readlines()
    except UnicodeDecodeError:
        print(f"Warning: UTF-8 decode failed for {path}; falling back to latin-1.")
        with path.open("r", encoding="latin-1") as f:
            lines_to_process = f.readlines()

    words_with_clues: List[Tuple[str, str]] = []
    for line_num, line_content in enumerate(lines_to_process, start=1):
        line = line_content.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            answer, clue = parts[0].strip(), parts[1].strip()
            if answer:
                words_with_clues.append((answer, clue if clue else f"Clue for {answer}"))
            else:
                print(f"Warning: Skipped line {line_num} (empty answer): '{line}'")
        elif len(parts) == 1 and parts[0].strip():
            answer = parts[0].strip()
            words_with_clues.append((answer, f"Clue for {answer}"))
            print(f"Warning: Line {line_num} has no clue (no tab); using default.")
        else:
            print(f"Warning: Skipped malformed line {line_num}: '{line}'")
    return words_with_clues


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a crossword-style grid from a custom word bank.",
        epilog="Example:  python generate_crossword.py --example",
    )
    parser.add_argument(
        "word_file", type=Path, nargs="?", default=None,
        help="Path to a TSV file (ANSWER<tab>CLUE).  "
             "Omit when using --example.",
    )
    parser.add_argument(
        "output_grid_pdf", type=Path, nargs="?", default=None,
        help="Output path for the blank-grid PDF.",
    )
    parser.add_argument(
        "output_key_pdf", type=Path, nargs="?", default=None,
        help="Output path for the answer-key PDF.",
    )
    parser.add_argument(
        "output_answers_pdf", type=Path, nargs="?", default=None,
        help="Output path for the clue-sheet PDF.",
    )
    parser.add_argument(
        "--example", action="store_true",
        help="Run the bundled example (config/answers_clues.tsv) and write "
             "output to the example/ directory.",
    )
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    # ---- Resolve paths (--example vs explicit) ----
    if args.example:
        word_file = CONFIG_DIR / "answers_clues.tsv"
        output_grid = args.output_grid_pdf or (EXAMPLE_DIR / "crossword_grid.pdf")
        output_key = args.output_key_pdf or (EXAMPLE_DIR / "crossword_key.pdf")
        output_ans = args.output_answers_pdf or (EXAMPLE_DIR / "crossword_answers.pdf")
    else:
        word_file = args.word_file or Path("answers_clues.tsv")
        output_grid = args.output_grid_pdf or Path("crossword_grid.pdf")
        output_key = args.output_key_pdf or Path("crossword_key.pdf")
        output_ans = args.output_answers_pdf or Path("crossword_answers.pdf")

    print("Crossword Generator starting...")

    if not word_file.exists():
        print(f"ERROR: Word file '{word_file}' not found.")
        print(f"  cwd: {Path.cwd()}")
        print("Provide a valid path, or run with --example to use the bundled word bank.")
        sys.exit(1)

    try:
        print(f"Reading words and clues from: {word_file}")
        words_with_clues = _read_word_file(word_file)

        if not words_with_clues:
            print(f"ERROR: No valid entries found in {word_file}.")
            sys.exit(1)

        print(f"Loaded {len(words_with_clues)} words/clues.")

        crossword = Crossword(words_with_clues)
        crossword.output_grid_pdf_path_template = output_grid
        crossword.output_key_pdf_path_template = output_key
        crossword.output_answers_pdf_path_template = output_ans

        print(f"Output grid  -> {output_grid}")
        print(f"Output key   -> {output_key}")
        print(f"Output clues -> {output_ans}")

        for p in (output_grid, output_key, output_ans):
            p.parent.mkdir(parents=True, exist_ok=True)

        print("Starting crossword build process...")
        crossword.build()

        print("Crossword generation finished!")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
