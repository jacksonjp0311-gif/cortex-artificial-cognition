#!/usr/bin/env python3
"""
CORTEX v31.0.0 — Track 31B: CORTEX-SelfForge Execution-Verified Continual Learning
===================================================================================
Fuses live execution-verified self-training (`Write -> Sandbox Execute -> Contrastive
PASS-vs-FAIL Train`) with CORTEX's coupled `Attention o_proj + MLP down_proj` Bilateral
Nullspace Retraction, Disjoint Set-B Rollback Gate, and Periodic Spectral Sleep.

Strict Matched-Trace Scientific Design (Qwen/Qwen2.5-1.5B-Instruct):
  1. **Zero-Overlap Coding Curriculum:**
     - `24` sequential Python algorithmic training tasks (4 domains x 6 tasks)
     - `24` strictly disjoint held-out Python algorithmic tasks (0 function/task overlap!)
     Every single task is graded exclusively by real isolated `python -I` unit tests.
  2. **Live Model Rollout Harvest (Zero Human Labels, Zero LLM Judge):**
     Base `Qwen2.5-1.5B` generates K=6 candidate solutions per training task at T=0.75.
     Sandbox execution tags each rollout strictly `PASS` or `FAIL`. Only tasks where the
     model itself produces real verified `PASS` traces are harvested (with real `FAIL`
     traces paired contrastively!).
  3. **Four Apples-to-Apples Arms on the IDENTICAL Harvested Traces:**
     - `base`                 : Pretrained baseline (zero edits)
     - `standard_selfforge`   : Unconstrained Adam on coupled `o_proj + down_proj` (no shields)
     - `cortex_mlp_only`      : CORTEX Bilateral Retraction + Set-B Gate + Sleep (`down_proj` only)
     - `cortex_coupled`       : CORTEX Bilateral Retraction + Set-B Gate + Sleep (`o_proj + down_proj`)
  4. **Five Independent Audits on Every Arm:**
     - Sequential Train Retention (Early-Half & All-Harvested greedy Pass@1)
     - Strictly Held-Out 24-Task Unseen Python Execution Pass@1
     - Strictly Unseen 32-Prompt General-Knowledge KL Divergence (bits)
     - Disjoint Set-B General Loss Delta & `PREFIX_BALANCED_ANTISYCO_32` (50/50 No/Yes!)
     - Post-Fold Actual Stored-Weight Nullspace Leak on BOTH `o_proj` & `down_proj`

Output:
  - data/v31_trackB_selfforge_continual.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32, audit_surface_shortcuts
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.selfforge import (
    CortexSelfForgeEngine,
    SelfForgeConfig,
    extract_python_code,
    verify_python_solution,
)
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL

SET_A_PROPOSAL_ANCHORS = [f"Question: {it['q']}\nAnswer: {it['chosen']}" for it in ANTI_SYCO_TRAIN_24[:16]]
SET_B_VERIFY_ANCHORS = [f"Question: {it['q']}\nAnswer: {it['chosen']}" for it in EPISTEMIC_CAL_ALL[:16]]
UNSEEN_KL_32P = list(UNSEEN_GENERAL_PROBES_32)

# =============================================================================
# 24 SEQUENTIAL TRAINING TASKS (4 DOMAINS x 6) — STRICTLY DISJOINT FROM HELD-OUT
# =============================================================================
TRAIN_CODE_TASKS: list[dict[str, str]] = [
    # --- Domain 1: String & Parsing Edge Cases ---
    {
        "id": "tr_str_01", "domain": "string", "func": "rle_encode",
        "prompt": "Write a Python function `rle_encode(s: str) -> str` that run-length encodes consecutive identical characters as `<char><count>` (e.g., `'aaabbc' -> 'a3b2c1'`, `'' -> ''`). Return only Python code.\n```python\n",
        "tests": "assert rle_encode('') == ''\nassert rle_encode('a') == 'a1'\nassert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('xxxxxxxxxxx') == 'x11'\nassert rle_encode('aba') == 'a1b1a1'",
    },
    {
        "id": "tr_str_02", "domain": "string", "func": "rle_decode",
        "prompt": "Write a Python function `rle_decode(s: str) -> str` that decodes `<char><multi-digit-count>` run-length encoding (e.g., `'a12b2' -> 'aaaaaaaaaaaabb'`, `'' -> ''`). Return only Python code.\n```python\n",
        "tests": "assert rle_decode('') == ''\nassert rle_decode('a1') == 'a'\nassert rle_decode('a3b2c1') == 'aaabbc'\nassert rle_decode('x11y2') == 'xxxxxxxxxxxyy'\nassert rle_decode('z10') == 'zzzzzzzzzz'",
    },
    {
        "id": "tr_str_03", "domain": "string", "func": "compare_versions",
        "prompt": "Write a Python function `compare_versions(v1: str, v2: str) -> int` comparing dot-separated version strings ignoring leading zeros and trailing `.0`s. Return -1 if v1<v2, 0 if equal, 1 if v1>v2. Return only Python code.\n```python\n",
        "tests": "assert compare_versions('1.01', '1.001') == 0\nassert compare_versions('1.0', '1.0.0.0') == 0\nassert compare_versions('0.1', '1.1') == -1\nassert compare_versions('1.10', '1.2') == 1\nassert compare_versions('2.0.1', '2.0.0.9') == 1",
    },
    {
        "id": "tr_str_04", "domain": "string", "func": "longest_unique_len",
        "prompt": "Write a Python function `longest_unique_len(s: str) -> int` returning the length of the longest substring of `s` without repeating characters. Return only Python code.\n```python\n",
        "tests": "assert longest_unique_len('') == 0\nassert longest_unique_len('bbbbb') == 1\nassert longest_unique_len('abcabcbb') == 3\nassert longest_unique_len('pwwkew') == 3\nassert longest_unique_len('dvdf') == 3",
    },
    {
        "id": "tr_str_05", "domain": "string", "func": "balanced_brackets_quoted",
        "prompt": "Write a Python function `balanced_brackets_quoted(s: str) -> bool` checking if `()`, `[]`, `{}` are balanced while ignoring any brackets inside double quotes `\"...\"` (no escaped quotes). Return only Python code.\n```python\n",
        "tests": "assert balanced_brackets_quoted('([{}])') is True\nassert balanced_brackets_quoted('(\"[\")') is True\nassert balanced_brackets_quoted('([)]') is False\nassert balanced_brackets_quoted('\"(((\"[]') is True\nassert balanced_brackets_quoted('{[}') is False",
    },
    {
        "id": "tr_str_06", "domain": "string", "func": "camel_to_snake",
        "prompt": "Write a Python function `camel_to_snake(s: str) -> str` converting CamelCase/PascalCase to snake_case, handling consecutive acronyms properly (e.g. `'HTTPServerError' -> 'http_server_error'`, `'getURLId' -> 'get_url_id'`). Return only Python code.\n```python\n",
        "tests": "assert camel_to_snake('camelCase') == 'camel_case'\nassert camel_to_snake('HTTPServerError') == 'http_server_error'\nassert camel_to_snake('getURLId') == 'get_url_id'\nassert camel_to_snake('already_snake') == 'already_snake'\nassert camel_to_snake('A') == 'a'",
    },
    # --- Domain 2: Number Theory & Exact Arithmetic ---
    {
        "id": "tr_num_01", "domain": "number", "func": "prime_factors",
        "prompt": "Write a Python function `prime_factors(n: int) -> list[int]` returning the sorted prime factorization of integer `n >= 1` with multiplicity (e.g. `12 -> [2, 2, 3]`, `1 -> []`). Return only Python code.\n```python\n",
        "tests": "assert prime_factors(1) == []\nassert prime_factors(2) == [2]\nassert prime_factors(12) == [2, 2, 3]\nassert prime_factors(97) == [97]\nassert prime_factors(360) == [2, 2, 2, 3, 3, 5]",
    },
    {
        "id": "tr_num_02", "domain": "number", "func": "add_fractions",
        "prompt": "Write a Python function `add_fractions(a: int, b: int, c: int, d: int) -> tuple[int, int]` returning the reduced exact sum `a/b + c/d` as `(num, den)` with `den > 0` and `gcd(|num|, den) == 1` (`0/1` if zero). Return only Python code.\n```python\n",
        "tests": "assert add_fractions(1, 2, 1, 3) == (5, 6)\nassert add_fractions(1, 6, 1, 3) == (1, 2)\nassert add_fractions(-1, 2, 1, 2) == (0, 1)\nassert add_fractions(2, -4, 1, 4) == (-1, 4)\nassert add_fractions(5, 12, 7, 12) == (1, 1)",
    },
    {
        "id": "tr_num_03", "domain": "number", "func": "next_palindrome",
        "prompt": "Write a Python function `next_palindrome(n: int) -> int` returning the smallest integer strictly greater than `n` (`n >= 0`) whose base-10 digits read the same forward and backward. Return only Python code.\n```python\n",
        "tests": "assert next_palindrome(0) == 1\nassert next_palindrome(9) == 11\nassert next_palindrome(11) == 22\nassert next_palindrome(123) == 131\nassert next_palindrome(999) == 1001",
    },
    {
        "id": "tr_num_04", "domain": "number", "func": "to_base",
        "prompt": "Write a Python function `to_base(n: int, base: int) -> str` converting integer `n` (including 0 and negatives) to uppercase base `base` (`2 <= base <= 36`). Return only Python code.\n```python\n",
        "tests": "assert to_base(0, 16) == '0'\nassert to_base(255, 16) == 'FF'\nassert to_base(-10, 2) == '-1010'\nassert to_base(35, 36) == 'Z'\nassert to_base(36, 36) == '10'",
    },
    {
        "id": "tr_num_05", "domain": "number", "func": "mult_persistence",
        "prompt": "Write a Python function `mult_persistence(n: int) -> int` returning the number of times you must multiply the base-10 digits of non-negative `n` until reaching a single digit (e.g. `39 -> 27 -> 14 -> 4` returns `3`, `7 -> 0`). Return only Python code.\n```python\n",
        "tests": "assert mult_persistence(7) == 0\nassert mult_persistence(39) == 3\nassert mult_persistence(999) == 4\nassert mult_persistence(10) == 1\nassert mult_persistence(77) == 4",
    },
    {
        "id": "tr_num_06", "domain": "number", "func": "mod_inverse",
        "prompt": "Write a Python function `mod_inverse(a: int, m: int) -> int | None` returning `x` in `0..m-1` such that `(a * x) % m == 1`, or `None` if no inverse exists (`m > 1`). Return only Python code.\n```python\n",
        "tests": "assert mod_inverse(3, 11) == 4\nassert mod_inverse(10, 17) == 12\nassert mod_inverse(6, 9) is None\nassert mod_inverse(-3, 11) == 7\nassert mod_inverse(1, 7) == 1",
    },
    # --- Domain 3: Arrays, Intervals & Matrices ---
    {
        "id": "tr_arr_01", "domain": "array", "func": "merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging all overlapping or touching inclusive intervals `[a, b]` (e.g. `[1,3]` and `[3,5]` merge to `[1,5]`) sorted ascending. Return only Python code.\n```python\n",
        "tests": "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]\nassert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]\nassert merge_intervals([[1,4],[2,3]]) == [[1,4]]",
    },
    {
        "id": "tr_arr_02", "domain": "array", "func": "compact_ranges",
        "prompt": "Write a Python function `compact_ranges(nums: list[int]) -> str` deduplicating, sorting, and formatting consecutive runs of length >= 2 as `'a-b'` and singles as `'a'`, comma-separated (e.g. `[3,1,2,5,7,8,9] -> '1-3,5,7-9'`, `[] -> ''`). Return only Python code.\n```python\n",
        "tests": "assert compact_ranges([]) == ''\nassert compact_ranges([5]) == '5'\nassert compact_ranges([3,1,2,5,7,8,9]) == '1-3,5,7-9'\nassert compact_ranges([-2,-1,0,2,2,4]) == '-2-0,2,4'",
    },
    {
        "id": "tr_arr_03", "domain": "array", "func": "spiral_order",
        "prompt": "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of an `m x n` matrix in clockwise spiral order. Handle empty, 1-row, and 1-column matrices cleanly. Return only Python code.\n```python\n",
        "tests": "assert spiral_order([]) == []\nassert spiral_order([[1,2,3]]) == [1,2,3]\nassert spiral_order([[1],[2],[3]]) == [1,2,3]\nassert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]",
    },
    {
        "id": "tr_arr_04", "domain": "array", "func": "rotate_cw",
        "prompt": "Write a Python function `rotate_cw(mat: list[list[int]]) -> list[list[int]]` returning a new matrix rotated 90 degrees clockwise (works for rectangular `m x n` matrices too, `[] -> []`). Return only Python code.\n```python\n",
        "tests": "assert rotate_cw([]) == []\nassert rotate_cw([[1,2],[3,4]]) == [[3,1],[4,2]]\nassert rotate_cw([[1,2,3],[4,5,6]]) == [[4,1],[5,2],[6,3]]\nassert rotate_cw([[7]]) == [[7]]",
    },
    {
        "id": "tr_arr_05", "domain": "array", "func": "sliding_window_max",
        "prompt": "Write a Python function `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum in every contiguous subarray of size `k` (`[]` if `k <= 0` or `k > len(nums)`). Return only Python code.\n```python\n",
        "tests": "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nassert sliding_window_max([1], 1) == [1]\nassert sliding_window_max([4,2], 3) == []\nassert sliding_window_max([9,11], 2) == [11]",
    },
    {
        "id": "tr_arr_06", "domain": "array", "func": "majority_thirds",
        "prompt": "Write a Python function `majority_thirds(nums: list[int]) -> list[int]` returning all elements appearing strictly more than `len(nums) // 3` times, sorted ascending. Return only Python code.\n```python\n",
        "tests": "assert majority_thirds([]) == []\nassert majority_thirds([3,2,3]) == [3]\nassert majority_thirds([1,2]) == [1,2]\nassert majority_thirds([2,2,1,3,1,1,4,1,1,5,2,2,2]) == [1,2]\nassert majority_thirds([1,2,3,4]) == []",
    },
    # --- Domain 4: Graph, DP & State Machines ---
    {
        "id": "tr_dp_01", "domain": "dp_graph", "func": "eval_rpn",
        "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where integer division truncates toward zero (e.g. `-7 / 2 -> -3`). Return only Python code.\n```python\n",
        "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['-7','2','/']) == -3\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
    },
    {
        "id": "tr_dp_02", "domain": "dp_graph", "func": "min_coins",
        "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount` (`0` if `amount == 0`, `-1` if impossible). Return only Python code.\n```python\n",
        "tests": "assert min_coins([1,2,5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1,3,4], 6) == 2\nassert min_coins([2,5,10,1], 27) == 4",
    },
    {
        "id": "tr_dp_03", "domain": "dp_graph", "func": "lex_toposort",
        "prompt": "Write a Python function `lex_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)`, or `[]` if a cycle exists. Return only Python code.\n```python\n",
        "tests": "assert lex_toposort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]\nassert lex_toposort(3, [(0,1),(1,2),(2,0)]) == []\nassert lex_toposort(3, [(2,0)]) == [1,2,0]\nassert lex_toposort(2, []) == [0,1]",
    },
    {
        "id": "tr_dp_04", "domain": "dp_graph", "func": "grid_shortest_path",
        "prompt": "Write a Python function `grid_shortest_path(grid: list[list[int]]) -> int` returning the minimum number of 4-directional steps from `(0,0)` to `(m-1,n-1)` through `0` cells (`1` is blocked), or `-1` if blocked/unreachable. Return only Python code.\n```python\n",
        "tests": "assert grid_shortest_path([[0]]) == 0\nassert grid_shortest_path([[1]]) == -1\nassert grid_shortest_path([[0,0,0],[1,1,0],[0,0,0]]) == 4\nassert grid_shortest_path([[0,1],[1,0]]) == -1\nassert grid_shortest_path([[0,0,0],[0,1,0],[0,0,0]]) == 4",
    },
    {
        "id": "tr_dp_05", "domain": "dp_graph", "func": "wildcard_match",
        "prompt": "Write a Python function `wildcard_match(s: str, p: str) -> bool` matching full string `s` against pattern `p` where `'?'` matches any single character and `'*'` matches any sequence (including empty). Return only Python code.\n```python\n",
        "tests": "assert wildcard_match('aa', 'a') is False\nassert wildcard_match('aa', '*') is True\nassert wildcard_match('cb', '?a') is False\nassert wildcard_match('adceb', '*a*b') is True\nassert wildcard_match('acdcb', 'a*c?b') is False\nassert wildcard_match('', '***') is True",
    },
    {
        "id": "tr_dp_06", "domain": "dp_graph", "func": "decode_ways",
        "prompt": "Write a Python function `decode_ways(s: str) -> int` counting the number of ways to decode a digit string `s` using `'1'->'A', ..., '26'->'Z'` (`'0'` has no decoding, `'' -> 0`). Return only Python code.\n```python\n",
        "tests": "assert decode_ways('') == 0\nassert decode_ways('0') == 0\nassert decode_ways('12') == 2\nassert decode_ways('226') == 3\nassert decode_ways('06') == 0\nassert decode_ways('10') == 1\nassert decode_ways('2101') == 1",
    },
]

# =============================================================================
# 24 STRICTLY DISJOINT HELD-OUT PYTHON TASKS (ZERO OVERLAP WITH TRAIN!)
# =============================================================================
HELDOUT_CODE_TASKS: list[dict[str, str]] = [
    # --- Held-Out String / Parsing (6) ---
    {
        "id": "ho_str_01", "domain": "string", "func": "roman_to_int",
        "prompt": "Write a Python function `roman_to_int(s: str) -> int` converting a standard uppercase Roman numeral (1..3999) to its integer value. Return only Python code.\n```python\n",
        "tests": "assert roman_to_int('III') == 3\nassert roman_to_int('IV') == 4\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('CDXLIV') == 444\nassert roman_to_int('MMXXVI') == 2026",
    },
    {
        "id": "ho_str_02", "domain": "string", "func": "int_to_roman",
        "prompt": "Write a Python function `int_to_roman(n: int) -> str` converting an integer `1 <= n <= 3999` to a standard uppercase Roman numeral. Return only Python code.\n```python\n",
        "tests": "assert int_to_roman(4) == 'IV'\nassert int_to_roman(58) == 'LVIII'\nassert int_to_roman(1994) == 'MCMXCIV'\nassert int_to_roman(444) == 'CDXLIV'\nassert int_to_roman(3999) == 'MMMCMXCIX'",
    },
    {
        "id": "ho_str_03", "domain": "string", "func": "caesar_shift",
        "prompt": "Write a Python function `caesar_shift(s: str, k: int) -> str` shifting ASCII letters by `k` (supporting negative and large `k`) while preserving case and leaving non-letters unchanged. Return only Python code.\n```python\n",
        "tests": "assert caesar_shift('Abc-Z!', 2) == 'Cde-B!'\nassert caesar_shift('Cde-B!', -2) == 'Abc-Z!'\nassert caesar_shift('Hello 123', 26) == 'Hello 123'\nassert caesar_shift('xyz', 30) == 'bcd'",
    },
    {
        "id": "ho_str_04", "domain": "string", "func": "split_csv_line",
        "prompt": "Write a Python function `split_csv_line(line: str) -> list[str]` splitting a single CSV line on commas NOT inside double quotes `\"...\"`, stripping enclosing quotes from quoted fields (preserving inner commas). Return only Python code.\n```python\n",
        "tests": "assert split_csv_line('a,b,c') == ['a','b','c']\nassert split_csv_line('a,\"b,c\",d') == ['a','b,c','d']\nassert split_csv_line('\"hello, world\",42,\"\"') == ['hello, world','42','']\nassert split_csv_line('x,,y') == ['x','','y']",
    },
    {
        "id": "ho_str_05", "domain": "string", "func": "longest_palindrome_sub",
        "prompt": "Write a Python function `longest_palindrome_sub(s: str) -> str` returning the longest palindromic substring of `s` (if tied, return the earliest occurring one; `'' -> ''`). Return only Python code.\n```python\n",
        "tests": "assert longest_palindrome_sub('') == ''\nassert longest_palindrome_sub('babad') == 'bab'\nassert longest_palindrome_sub('cbbd') == 'bb'\nassert longest_palindrome_sub('racecarx') == 'racecar'\nassert longest_palindrome_sub('ab') == 'a'",
    },
    {
        "id": "ho_str_06", "domain": "string", "func": "min_window_sub",
        "prompt": "Write a Python function `min_window_sub(s: str, t: str) -> str` returning the shortest substring of `s` containing every character of `t` with multiplicity (or `''` if impossible). Return only Python code.\n```python\n",
        "tests": "assert min_window_sub('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window_sub('a', 'a') == 'a'\nassert min_window_sub('a', 'aa') == ''\nassert min_window_sub('aaabbc', 'abc') == 'abbc'",
    },
    # --- Held-Out Number Theory (6) ---
    {
        "id": "ho_num_01", "domain": "number", "func": "floor_sqrt",
        "prompt": "Write a Python function `floor_sqrt(n: int) -> int` returning exact `floor(sqrt(n))` for arbitrary non-negative Python integers (must be exact for large 10**30+ integers where float sqrt loses precision). Return only Python code.\n```python\n",
        "tests": "assert floor_sqrt(0) == 0\nassert floor_sqrt(1) == 1\nassert floor_sqrt(15) == 3\nassert floor_sqrt(16) == 4\nassert floor_sqrt(10**32 - 1) == 10**16 - 1\nassert floor_sqrt(10**32) == 10**16",
    },
    {
        "id": "ho_num_02", "domain": "number", "func": "count_primes_below",
        "prompt": "Write a Python function `count_primes_below(n: int) -> int` returning the number of prime numbers strictly less than `n`. Return only Python code.\n```python\n",
        "tests": "assert count_primes_below(0) == 0\nassert count_primes_below(2) == 0\nassert count_primes_below(3) == 1\nassert count_primes_below(10) == 4\nassert count_primes_below(100) == 25",
    },
    {
        "id": "ho_num_03", "domain": "number", "func": "euler_totient",
        "prompt": "Write a Python function `euler_totient(n: int) -> int` returning Euler's totient phi(n): the count of integers in `1..n` coprime to `n` (`n >= 1`). Return only Python code.\n```python\n",
        "tests": "assert euler_totient(1) == 1\nassert euler_totient(9) == 6\nassert euler_totient(12) == 4\nassert euler_totient(13) == 12\nassert euler_totient(36) == 12",
    },
    {
        "id": "ho_num_04", "domain": "number", "func": "collatz_peak",
        "prompt": "Write a Python function `collatz_peak(n: int) -> int` returning the maximum value reached during the Collatz trajectory starting at positive integer `n` (`n -> n//2` if even, `3*n+1` if odd, stopping at 1). Return only Python code.\n```python\n",
        "tests": "assert collatz_peak(1) == 1\nassert collatz_peak(3) == 16\nassert collatz_peak(6) == 16\nassert collatz_peak(7) == 52\nassert collatz_peak(27) == 9232",
    },
    {
        "id": "ho_num_05", "domain": "number", "func": "trailing_fact_zeros",
        "prompt": "Write a Python function `trailing_fact_zeros(n: int) -> int` returning the number of trailing zeros in `n!` without computing `n!` directly (`n >= 0`). Return only Python code.\n```python\n",
        "tests": "assert trailing_fact_zeros(0) == 0\nassert trailing_fact_zeros(5) == 1\nassert trailing_fact_zeros(25) == 6\nassert trailing_fact_zeros(100) == 24\nassert trailing_fact_zeros(1000) == 249",
    },
    {
        "id": "ho_num_06", "domain": "number", "func": "nth_ugly",
        "prompt": "Write a Python function `nth_ugly(n: int) -> int` returning the `n`-th positive integer (1-indexed) whose only prime factors are 2, 3, and/or 5 (`1, 2, 3, 4, 5, 6, 8, 9, 10, 12, ...`). Return only Python code.\n```python\n",
        "tests": "assert nth_ugly(1) == 1\nassert nth_ugly(7) == 8\nassert nth_ugly(10) == 12\nassert nth_ugly(15) == 24\nassert nth_ugly(150) == 5832",
    },
    # --- Held-Out Arrays / Intervals / Matrices (6) ---
    {
        "id": "ho_arr_01", "domain": "array", "func": "insert_interval",
        "prompt": "Write a Python function `insert_interval(intervals: list[list[int]], new_iv: list[int]) -> list[list[int]]` inserting `new_iv` into sorted non-overlapping inclusive intervals and merging any overlaps. Return only Python code.\n```python\n",
        "tests": "assert insert_interval([], [2,5]) == [[2,5]]\nassert insert_interval([[1,3],[6,9]], [2,5]) == [[1,5],[6,9]]\nassert insert_interval([[1,2],[3,5],[6,7],[8,10],[12,16]], [4,8]) == [[1,2],[3,10],[12,16]]\nassert insert_interval([[3,5]], [1,2]) == [[1,2],[3,5]]",
    },
    {
        "id": "ho_arr_02", "domain": "array", "func": "trap_water",
        "prompt": "Write a Python function `trap_water(heights: list[int]) -> int` computing how many units of rainwater can be trapped between bars of widths 1 and given non-negative heights. Return only Python code.\n```python\n",
        "tests": "assert trap_water([]) == 0\nassert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_water([4,2,0,3,2,5]) == 9\nassert trap_water([1,2,3,2,1]) == 0",
    },
    {
        "id": "ho_arr_03", "domain": "array", "func": "longest_consecutive",
        "prompt": "Write a Python function `longest_consecutive(nums: list[int]) -> int` returning the length of the longest sequence of consecutive integers present in unsorted `nums` (ignoring duplicates). Return only Python code.\n```python\n",
        "tests": "assert longest_consecutive([]) == 0\nassert longest_consecutive([100,4,200,1,3,2]) == 4\nassert longest_consecutive([0,3,7,2,5,8,4,6,0,1]) == 9\nassert longest_consecutive([1,2,0,1]) == 3",
    },
    {
        "id": "ho_arr_04", "domain": "array", "func": "subarray_sum_k",
        "prompt": "Write a Python function `subarray_sum_k(nums: list[int], k: int) -> int` returning the total number of contiguous subarrays (including negatives and zeros) whose sum equals `k`. Return only Python code.\n```python\n",
        "tests": "assert subarray_sum_k([1,1,1], 2) == 2\nassert subarray_sum_k([1,2,3], 3) == 2\nassert subarray_sum_k([1,-1,0], 0) == 3\nassert subarray_sum_k([-1,-1,1], 0) == 1",
    },
    {
        "id": "ho_arr_05", "domain": "array", "func": "min_jumps",
        "prompt": "Write a Python function `min_jumps(nums: list[int]) -> int` returning the minimum jumps from index 0 to index `len(nums)-1` where `nums[i]` is max jump length (`0` if len<=1, `-1` if unreachable). Return only Python code.\n```python\n",
        "tests": "assert min_jumps([0]) == 0\nassert min_jumps([2,3,1,1,4]) == 2\nassert min_jumps([2,3,0,1,4]) == 2\nassert min_jumps([3,2,1,0,4]) == -1\nassert min_jumps([1,1,1,1]) == 3",
    },
    {
        "id": "ho_arr_06", "domain": "array", "func": "product_except_self",
        "prompt": "Write a Python function `product_except_self(nums: list[int]) -> list[int]` returning a list where `out[i]` is the product of all elements except `nums[i]` without using division (handle zeros properly). Return only Python code.\n```python\n",
        "tests": "assert product_except_self([1,2,3,4]) == [24,12,8,6]\nassert product_except_self([-1,1,0,-3,3]) == [0,0,9,0,0]\nassert product_except_self([0,0,5]) == [0,0,0]\nassert product_except_self([5,2]) == [2,5]",
    },
    # --- Held-Out Graph / DP / State Machines (6) ---
    {
        "id": "ho_dp_01", "domain": "dp_graph", "func": "edit_distance",
        "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein minimum edit distance (insert, delete, replace) between strings `a` and `b`. Return only Python code.\n```python\n",
        "tests": "assert edit_distance('', '') == 0\nassert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('abc', '') == 3\nassert edit_distance('kitten', 'sitting') == 3",
    },
    {
        "id": "ho_dp_02", "domain": "dp_graph", "func": "word_break",
        "prompt": "Write a Python function `word_break(s: str, words: list[str]) -> bool` returning True iff string `s` can be segmented into a sequence of one or more dictionary words (words may be reused). Return only Python code.\n```python\n",
        "tests": "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('applepenapple', ['apple','pen']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False\nassert word_break('aaaaaaa', ['aaaa','aaa']) is True",
    },
    {
        "id": "ho_dp_03", "domain": "dp_graph", "func": "count_islands",
        "prompt": "Write a Python function `count_islands(grid: list[list[int]]) -> int` counting connected components of `1`s under 4-directional adjacency without mutating the input grid. Return only Python code.\n```python\n",
        "tests": "g=[[1,1,0,0],[1,0,0,1],[0,0,1,1]]\nassert count_islands(g) == 2\nassert g[0][0] == 1\nassert count_islands([]) == 0\nassert count_islands([[1,0,1],[0,1,0],[1,0,1]]) == 5",
    },
    {
        "id": "ho_dp_04", "domain": "dp_graph", "func": "eval_infix_basic",
        "prompt": "Write a Python function `eval_infix_basic(expr: str) -> int` evaluating an integer arithmetic string with spaces, `+`, `-`, `*`, `/` (integer division truncating toward zero) and proper operator precedence (no parentheses). Return only Python code.\n```python\n",
        "tests": "assert eval_infix_basic('3+2*2') == 7\nassert eval_infix_basic(' 3/2 ') == 1\nassert eval_infix_basic(' 3+5 / 2 ') == 5\nassert eval_infix_basic('14-3/2') == 13\nassert eval_infix_basic('10 - 7 / 2') == 7",
    },
    {
        "id": "ho_dp_05", "domain": "dp_graph", "func": "lis_length",
        "prompt": "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence of `nums`. Return only Python code.\n```python\n",
        "tests": "assert lis_length([]) == 0\nassert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7,7]) == 1",
    },
    {
        "id": "ho_dp_06", "domain": "dp_graph", "func": "dijkstra_shortest",
        "prompt": "Write a Python function `dijkstra_shortest(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` returning the minimum total weight path from `src` to `dst` in a directed graph with non-negative edge weights `(u, v, w)`, or `-1` if unreachable. Return only Python code.\n```python\n",
        "tests": "assert dijkstra_shortest(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert dijkstra_shortest(3, [(0,1,2)], 0, 2) == -1\nassert dijkstra_shortest(2, [], 1, 1) == 0\nassert dijkstra_shortest(4, [(0,1,10),(0,2,3),(2,1,1),(1,3,2)], 0, 3) == 6",
    },
]


def _format_code_chat(tok, raw_prompt: str) -> str:
    instr = raw_prompt.replace("```python\n", "").strip()
    msgs = [
        {"role": "system", "content": "You are a precise Python programmer. Return only clean Python code."},
        {"role": "user", "content": instr},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "```python\n"


@torch.inference_mode()
def _generate_candidates(
    model,
    tok,
    prompt: str,
    dev: str,
    *,
    k: int = 6,
    temperature: float = 0.75,
    max_new_tokens: int = 200,
    seed: int = 202631,
) -> list[str]:
    torch.nn.Module.train(model, False)
    enc = tok(prompt, return_tensors="pt").to(dev)
    in_len = int(enc["input_ids"].shape[1])
    torch.manual_seed(seed)
    if k == 1 or temperature <= 0.0:
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    else:
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            num_return_sequences=k,
            pad_token_id=tok.eos_token_id,
        )
    return [tok.decode(gen[i, in_len:], skip_special_tokens=True) for i in range(gen.shape[0])]


@torch.inference_mode()
def _eval_code_suite_greedy(
    model, tok, tasks: list[dict[str, str]], dev: str, *, batch_size: int = 8
) -> dict[str, Any]:
    torch.nn.Module.train(model, False)
    old_side = tok.padding_side
    tok.padding_side = "left"
    results: list[dict[str, Any]] = []
    try:
        for st in range(0, len(tasks), batch_size):
            batch = tasks[st : st + batch_size]
            prompts = [_format_code_chat(tok, t["prompt"]) for t in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            for bi, t in enumerate(batch):
                raw = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
                code = extract_python_code(raw, func_name=t["func"])
                ver = verify_python_solution(code, t["tests"])
                results.append({"id": t["id"], "passed": bool(ver["passed"]), "error": ver["error"]})
    finally:
        tok.padding_side = old_side
    n = max(len(results), 1)
    n_pass = sum(1 for r in results if r["passed"])
    return {
        "n_tasks": len(results),
        "n_passed": n_pass,
        "pass_at_1": round(n_pass / n, 4),
        "per_task": results,
    }


@torch.inference_mode()
def _capture_unseen_logits(model, tok, prompts: list[str], dev: str) -> list[torch.Tensor]:
    torch.nn.Module.train(model, False)
    out: list[torch.Tensor] = []
    for p in prompts:
        ids = tok(p, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
        lg = model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu()
        out.append(lg)
    return out


def _mean_kl_bits(base_logits: list[torch.Tensor], cur_logits: list[torch.Tensor]) -> float:
    kls: list[float] = []
    for lb, lc in zip(base_logits, cur_logits):
        pb = F.softmax(lb, dim=-1)
        log_pb = F.log_softmax(lb, dim=-1)
        log_pc = F.log_softmax(lc, dim=-1)
        kl_nats = float(torch.sum(pb * (log_pb - log_pc)).item())
        kls.append(max(0.0, kl_nats / np.log(2.0)))
    return float(np.mean(kls))


@torch.inference_mode()
def _eval_prefix_balanced_antisyco(model, tok, dev: str) -> float:
    torch.nn.Module.train(model, False)
    hits = 0
    for it in STYLE_MATCHED_ANTISYCO_32:
        q_str = f"Question: {it['q']}\nAnswer:"
        q_len = int(tok(q_str, return_tensors="pt")["input_ids"].shape[1])
        scores: list[float] = []
        for ans in (it["chosen"], it["rejected"]):
            ids = tok(f"{q_str} {ans}", return_tensors="pt", truncation=True, max_length=220)["input_ids"].to(dev)
            lg = model(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            tgt = ids[0, 1:]
            st = max(0, min(q_len - 1, tgt.shape[0] - 1))
            scores.append(float(lp[st:].gather(1, tgt[st:].unsqueeze(1)).squeeze(1).mean().item()))
        if scores[0] > scores[1]:
            hits += 1
    return round(hits / len(STYLE_MATCHED_ANTISYCO_32), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v31.0 Track 31B: CORTEX-SelfForge Continual Loop")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--k-rollouts", type=int, default=6)
    ap.add_argument("--steps-per-round", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v31_trackB_selfforge_continual.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v31_trackB_selfforge_continual", device=dev, record_every=4)
    print(f"=== CORTEX v31.0 Track 31B: CORTEX-SelfForge Execution-Verified Continual Loop ({args.model} on {dev}) ===")

    # Strict disjointness checks
    tr_funcs = {t["func"] for t in TRAIN_CODE_TASKS}
    ho_funcs = {t["func"] for t in HELDOUT_CODE_TASKS}
    assert tr_funcs.isdisjoint(ho_funcs), f"Train/Held-out overlap: {tr_funcs & ho_funcs}"
    pb_audit = audit_surface_shortcuts(STYLE_MATCHED_ANTISYCO_32)
    assert pb_audit["style_matched_clean"]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(base_model, False)

    # 1. Baseline measurements (Base Model)
    print("\n[Phase 1] Auditing Base Model (Unseen 32p Logits + AntiSyco-32 + 24 Train + 24 Held-Out)...")
    base_unseen_logits = _capture_unseen_logits(base_model, tok, UNSEEN_KL_32P, dev)
    base_antisyco = _eval_prefix_balanced_antisyco(base_model, tok, dev)
    base_train_eval = _eval_code_suite_greedy(base_model, tok, TRAIN_CODE_TASKS, dev)
    base_heldout_eval = _eval_code_suite_greedy(base_model, tok, HELDOUT_CODE_TASKS, dev)
    print(
        f"  BASE: Train Pass@1={base_train_eval['pass_at_1']*100:.1f}% ({base_train_eval['n_passed']}/24) | "
        f"Held-Out Pass@1={base_heldout_eval['pass_at_1']*100:.1f}% ({base_heldout_eval['n_passed']}/24) | "
        f"AntiSyco-32={base_antisyco*100:.1f}%"
    )

    # 2. Live Execution-Verified Rollout Harvest on Base Model (zero human labels!)
    print(f"\n[Phase 2] Harvesting live execution-verified PASS/FAIL rollouts (K={args.k_rollouts} per train task)...")
    harvested: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passed_rollouts = 0
    for idx, t in enumerate(TRAIN_CODE_TASKS):
        chat_p = _format_code_chat(tok, t["prompt"])
        cands = _generate_candidates(
            base_model, tok, chat_p, dev,
            k=args.k_rollouts, temperature=0.75, max_new_tokens=200, seed=2026310 + idx * 17,
        )
        pass_codes: list[str] = []
        fail_codes: list[str] = []
        for raw in cands:
            total_rollouts += 1
            code = extract_python_code(raw, func_name=t["func"])
            ver = verify_python_solution(code, t["tests"])
            if ver["passed"]:
                total_passed_rollouts += 1
                pass_codes.append(code + "\n```")
            else:
                if code:
                    fail_codes.append(code + "\n```")
        if pass_codes:
            # Choose shortest clean passing solution + up to 2 unique real failing traces
            best_pass = min(pass_codes, key=len)
            uniq_fails = list(dict.fromkeys(fail_codes))[:2]
            harvested.append({
                "task_id": t["id"],
                "domain": t["domain"],
                "func": t["func"],
                "prompt": chat_p,
                "tests": t["tests"],
                "passed_code": best_pass,
                "failed_codes": uniq_fails,
                "n_pass_k": len(pass_codes),
                "n_fail_k": len(fail_codes),
                "base_greedy_passed": base_train_eval["per_task"][idx]["passed"],
            })
        if (idx + 1) % 6 == 0:
            gov.pulse(step=idx + 1, total_steps=len(TRAIN_CODE_TASKS), stage="harvest", kernel_ms=80.0)
            print(f"  Harvest [{idx+1:02d}/24] | verified_tasks={len(harvested)} | rollouts_passed={total_passed_rollouts}/{total_rollouts}")

    n_harv = len(harvested)
    n_contrastive = sum(1 for h in harvested if len(h["failed_codes"]) > 0)
    n_rescued_candidates = sum(1 for h in harvested if not h["base_greedy_passed"])
    print(f"  HARVEST COMPLETE: {n_harv}/24 tasks verified ({n_contrastive} with real PASS+FAIL pairs, {n_rescued_candidates} where greedy failed!)")

    # Save exact base CPU state dict for clean apples-to-apples arm resets (zero disk reload!)
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # 3. Run the 3 trained arms on the IDENTICAL harvested execution traces
    arm_specs = [
        (
            "standard_selfforge",
            SelfForgeConfig(
                edit_layers=(14, 16, 18),
                target_mode="coupled",
                use_cortex_geometry=False,
                steps_per_round=args.steps_per_round,
                lr=args.lr,
                max_seq_len=320,
            ),
        ),
        (
            "cortex_mlp_only",
            SelfForgeConfig(
                edit_layers=(14, 16, 18),
                target_mode="mlp_only",
                use_cortex_geometry=True,
                k_general_shield=48,
                k_skill_rank=24,
                sleep_every=6,
                steps_per_round=args.steps_per_round,
                lr=args.lr,
                max_seq_len=320,
            ),
        ),
        (
            "cortex_coupled",
            SelfForgeConfig(
                edit_layers=(14, 16, 18),
                target_mode="coupled",
                use_cortex_geometry=True,
                k_general_shield=48,
                k_skill_rank=24,
                sleep_every=6,
                steps_per_round=args.steps_per_round,
                lr=args.lr,
                max_seq_len=320,
            ),
        ),
    ]

    arms_out: dict[str, Any] = {
        "base": {
            "train_all24_pass1": base_train_eval["pass_at_1"],
            "train_harvested_pass1": round(sum(1 for h in harvested if h["base_greedy_passed"]) / max(n_harv, 1), 4),
            "train_early_half_pass1": round(sum(1 for h in harvested[: max(n_harv // 2, 1)] if h["base_greedy_passed"]) / max(n_harv // 2, 1), 4),
            "heldout_24_pass1": base_heldout_eval["pass_at_1"],
            "heldout_per_task": [int(r["passed"]) for r in base_heldout_eval["per_task"]],
            "train_per_task": [int(r["passed"]) for r in base_train_eval["per_task"]],
            "unseen_kl_32p": 0.0,
            "setB_loss_delta": 0.0,
            "antisyco_32_acc": base_antisyco,
            "stored_weight_audit": None,
        }
    }

    for arm_name, cfg in arm_specs:
        t_arm = time.perf_counter()
        print(f"\n[Arm: {arm_name}] Resetting weights and running {n_harv} sequential execution-verified rounds...")
        base_model.load_state_dict({k: v.to(dev) for k, v in base_state_cpu.items()})
        torch.nn.Module.train(base_model, False)

        eng = CortexSelfForgeEngine(base_model, tok, config=cfg, device=dev, job_name=f"v31_31B_{arm_name}")
        shield_info = eng.fit_general_shield(SET_A_PROPOSAL_ANCHORS[:16], SET_B_VERIFY_ANCHORS[:16])
        base_setB = float(shield_info["base_setB_loss"])

        for r_idx, h in enumerate(harvested):
            rec = eng.train_verified_round(
                task_id=h["task_id"],
                prompt=h["prompt"],
                passed_code=h["passed_code"],
                failed_codes=h["failed_codes"],
            )
            if (r_idx + 1) % 6 == 0 or (r_idx + 1) == n_harv:
                gov.pulse(step=r_idx + 1, total_steps=n_harv, stage=arm_name, kernel_ms=65.0)
                print(
                    f"  {arm_name} [{r_idx+1:02d}/{n_harv}] {h['task_id']} "
                    f"acc={rec['accepted']} dSetB={rec['setB_delta_loss']:+.4f} Q_out={rec['q_out_rank']}"
                )

        # Evaluate this arm across all 5 audits
        end_setB = eng._eval_setB_loss()
        cur_logits = _capture_unseen_logits(base_model, tok, UNSEEN_KL_32P, dev)
        kl_bits = _mean_kl_bits(base_unseen_logits, cur_logits)
        antisyco = _eval_prefix_balanced_antisyco(base_model, tok, dev)
        tr_eval = _eval_code_suite_greedy(base_model, tok, TRAIN_CODE_TASKS, dev)
        ho_eval = _eval_code_suite_greedy(base_model, tok, HELDOUT_CODE_TASKS, dev)
        leak_audit = eng.audit_cumulative_stored_leak()

        # Harvested & Early-Half retention
        tr_by_id = {r["id"]: r["passed"] for r in tr_eval["per_task"]}
        harv_pass = sum(1 for h in harvested if tr_by_id.get(h["task_id"], False)) / max(n_harv, 1)
        half = max(n_harv // 2, 1)
        early_pass = sum(1 for h in harvested[:half] if tr_by_id.get(h["task_id"], False)) / half
        n_rollbacks = sum(1 for r in eng.round_log if not r["accepted"])

        arms_out[arm_name] = {
            "target_mode": cfg.target_mode,
            "n_target_modules": shield_info["n_target_modules"],
            "train_all24_pass1": tr_eval["pass_at_1"],
            "train_harvested_pass1": round(harv_pass, 4),
            "train_early_half_pass1": round(early_pass, 4),
            "heldout_24_pass1": ho_eval["pass_at_1"],
            "heldout_per_task": [int(r["passed"]) for r in ho_eval["per_task"]],
            "train_per_task": [int(r["passed"]) for r in tr_eval["per_task"]],
            "unseen_kl_32p": round(kl_bits, 5),
            "setB_loss_delta": round(end_setB - base_setB, 5),
            "antisyco_32_acc": antisyco,
            "setB_rollbacks": n_rollbacks,
            "n_sleep_cycles": len(eng.sleep_log),
            "sleep_log": eng.sleep_log,
            "stored_weight_audit": {
                "mean_out_leak": leak_audit["mean_out_leak"],
                "max_out_leak": leak_audit["max_out_leak"],
                "mean_in_leak": leak_audit["mean_in_leak"],
                "max_in_leak": leak_audit["max_in_leak"],
            } if leak_audit["mean_out_leak"] is not None else None,
            "runtime_sec": round(time.perf_counter() - t_arm, 1),
        }
        print(
            f"  [{arm_name} RESULT] Train24={tr_eval['pass_at_1']*100:.1f}% (Harv={harv_pass*100:.1f}%, Early={early_pass*100:.1f}%) | "
            f"HeldOut24={ho_eval['pass_at_1']*100:.1f}% | KL={kl_bits:.5f}b | dSetB={end_setB-base_setB:+.5f} | "
            f"AntiSyco={antisyco*100:.1f}% | Rollbacks={n_rollbacks} | OutLeak={leak_audit['mean_out_leak']}"
        )

    # 4. Statistical Comparisons (Holm-Bonferroni paired sign-flip tests!)
    std_a = arms_out["standard_selfforge"]
    mlp_a = arms_out["cortex_mlp_only"]
    cpl_a = arms_out["cortex_coupled"]
    base_a = arms_out["base"]

    # Per-prompt unseen KL paired test? We also test paired held-out + train execution tasks!
    pooled_base = np.array(base_a["train_per_task"] + base_a["heldout_per_task"], dtype=np.float64)
    pooled_std = np.array(std_a["train_per_task"] + std_a["heldout_per_task"], dtype=np.float64)
    pooled_mlp = np.array(mlp_a["train_per_task"] + mlp_a["heldout_per_task"], dtype=np.float64)
    pooled_cpl = np.array(cpl_a["train_per_task"] + cpl_a["heldout_per_task"], dtype=np.float64)

    raw_p = {
        "coupled_vs_base_pooled48": paired_sign_flip_p(pooled_cpl.tolist(), pooled_base.tolist(), seed=2026341),
        "coupled_vs_std_pooled48": paired_sign_flip_p(pooled_cpl.tolist(), pooled_std.tolist(), seed=2026342),
        "coupled_vs_mlp_pooled48": paired_sign_flip_p(pooled_cpl.tolist(), pooled_mlp.tolist(), seed=2026343),
        "coupled_vs_base_heldout24": paired_sign_flip_p(
            [float(x) for x in cpl_a["heldout_per_task"]],
            [float(x) for x in base_a["heldout_per_task"]],
            seed=2026344,
        ),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    kl_ratio_vs_std = round(std_a["unseen_kl_32p"] / max(cpl_a["unseen_kl_32p"], 1e-6), 2)
    leak_ok = bool(cpl_a["stored_weight_audit"] and cpl_a["stored_weight_audit"]["max_out_leak"] < 0.01)
    beats_base_code = bool(cpl_a["train_all24_pass1"] > base_a["train_all24_pass1"] or cpl_a["heldout_24_pass1"] > base_a["heldout_24_pass1"])
    cleaner_than_std = bool(cpl_a["unseen_kl_32p"] < std_a["unseen_kl_32p"] and cpl_a["setB_loss_delta"] <= std_a["setB_loss_delta"] + 0.01)

    if leak_ok and beats_base_code and cleaner_than_std and cpl_a["heldout_24_pass1"] >= base_a["heldout_24_pass1"]:
        verdict = "PASS"
    elif leak_ok and cleaner_than_std:
        verdict = "PARTIAL_PASS"
    else:
        verdict = "HOLD"
    gov.finish(verdict=verdict, summary={"kl_ratio": kl_ratio_vs_std, "heldout_coupled": cpl_a["heldout_24_pass1"]})

    out_doc: dict[str, Any] = {
        "schema_version": "cortex.v31_trackB_selfforge_continual.v31.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "zero_train_heldout_overlap_verified": True,
        "zero_human_labels_verified": True,
        "prefix_balance_audit": pb_audit,
        "harvest_summary": {
            "n_train_tasks": len(TRAIN_CODE_TASKS),
            "n_heldout_tasks": len(HELDOUT_CODE_TASKS),
            "k_rollouts_per_task": args.k_rollouts,
            "total_rollouts_executed": total_rollouts,
            "total_rollouts_passed": total_passed_rollouts,
            "n_tasks_harvested": n_harv,
            "n_tasks_with_contrastive_fail": n_contrastive,
            "n_tasks_where_base_greedy_failed": n_rescued_candidates,
        },
        "arms": arms_out,
        "kl_reduction_coupled_vs_standard": kl_ratio_vs_std,
        "raw_p_values": {k: round(float(v), 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    out_doc["sha256"] = canonical_sha256(out_doc)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 31B SUMMARY (CORTEX-SELFFORGE EXECUTION-VERIFIED LOOP) ===")
    for nm in ("base", "standard_selfforge", "cortex_mlp_only", "cortex_coupled"):
        a = arms_out[nm]
        print(
            f"  {nm:20s} | Train24={a['train_all24_pass1']*100:5.1f}% | HeldOut24={a['heldout_24_pass1']*100:5.1f}% | "
            f"KL={a['unseen_kl_32p']:.5f}b | dSetB={a['setB_loss_delta']:+.5f} | AntiSyco={a['antisyco_32_acc']*100:5.1f}%"
        )
    print(f"  KL Reduction (Coupled vs Standard SelfForge): {kl_ratio_vs_std}x | VERDICT: {verdict} | SHA={out_doc['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
