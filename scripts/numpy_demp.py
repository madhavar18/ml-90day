"""
Day 8 — NumPy Fundamentals
WHY: Python loops carry per-element overhead from dynamic typing.
NumPy stores data as raw C memory and runs operations in compiled code.
Result: 50-200x faster for numerical computation.
"""

import numpy as np
import time
import sys

# ── SECTION 1: The problem with Python loops ──────────────────────
print("=" * 50)
print("SECTION 1: Python loop overhead")
print("=" * 50)

print(f"Python int size: {sys.getsizeof(42)} bytes")
print(f"Python list overhead: {sys.getsizeof([1,2,3,4,5])} bytes")

np_arr = np.array([1, 2, 3, 4, 5], dtype=np.int64)
print(f"NumPy int64 array (5 elements): {np_arr.nbytes} bytes")
print(f"  → {np_arr.nbytes / 5} bytes per element (vs ~28 for Python int)")

# ── SECTION 2: Benchmark ─────────────────────────────────────────
print("\n" + "=" * 50)
print("SECTION 2: Benchmark — 1 million elements")
print("=" * 50)

SIZE = 1_000_000
py_list = list(range(SIZE))
np_array = np.array(py_list)

start = time.perf_counter()
total_py = 0
for x in py_list:
    total_py += x
py_time = time.perf_counter() - start

start = time.perf_counter()
total_np = np_array.sum()
np_time = time.perf_counter() - start

print(f"Python loop:  {py_time:.4f}s")
print(f"NumPy:        {np_time:.4f}s")
print(f"Speedup:      {py_time/np_time:.0f}x")
assert total_py == total_np, "Results must match!"
print("Results match: ✓")

# ── SECTION 3: Array creation ────────────────────────────────────
print("\n" + "=" * 50)
print("SECTION 3: Creating arrays")
print("=" * 50)

a = np.array([1, 2, 3, 4, 5])
print(f"1D array: {a} | shape: {a.shape} | dtype: {a.dtype}")

matrix = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(f"2D matrix shape: {matrix.shape}")

print(f"arange(0,10,2): {np.arange(0, 10, 2)}")
print(f"linspace(0,1,5): {np.linspace(0, 1, 5)}")

np.random.seed(42)
print(f"Random 2x3:\n{np.random.rand(2, 3).round(3)}")

# ── SECTION 4: Indexing and boolean selection ─────────────────────
print("\n" + "=" * 50)
print("SECTION 4: Indexing and boolean indexing")
print("=" * 50)

scores = np.array([45, 82, 91, 37, 76, 63, 88])
print(f"Scores: {scores}")
print(f"Passing (>75): {scores[scores > 75]}")
print(f"Failing (<50): {scores[scores < 50]}")
print(f"Count passing: {(scores > 75).sum()}")

m = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(f"Row 1: {m[1, :]}")
print(f"Col 2: {m[:, 2]}")

# ── SECTION 5: Vectorised operations ─────────────────────────────
print("\n" + "=" * 50)
print("SECTION 5: Vectorised operations")
print("=" * 50)

a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
print(f"a:        {a}")
print(f"a * 2:    {a * 2}")
print(f"a ** 2:   {a ** 2}")
print(f"sqrt(a):  {np.sqrt(a).round(3)}")
print(f"log(a):   {np.log(a).round(3)}")

# ── SECTION 6: Broadcasting ───────────────────────────────────────
print("\n" + "=" * 50)
print("SECTION 6: Broadcasting")
print("=" * 50)

data = np.random.randn(5, 3)  # 5 samples, 3 features
print(f"Raw data:\n{data.round(3)}")

mean = data.mean(axis=0)   # mean per feature (column)
std = data.std(axis=0)     # std per feature
normalised = (data - mean) / std  # broadcast across all rows
print(f"Normalised mean: {normalised.mean(axis=0).round(10)}")
print(f"Normalised std:  {normalised.std(axis=0).round(3)}")

# ── SECTION 7: Reshape ────────────────────────────────────────────
print("\n" + "=" * 50)
print("SECTION 7: Reshape")
print("=" * 50)

a = np.arange(12)
print(f"Original: {a}")
print(f"(3,4):\n{a.reshape(3, 4)}")
print(f"(2,-1) → shape: {a.reshape(2, -1).shape}")

# Simulated image reshape (as in real ML pipelines)
image = np.random.rand(28, 28)
flat = image.reshape(-1)
print(f"Image {image.shape} → Flat {flat.shape} → Back {flat.reshape(28,28).shape}")

print("\n=== Day 8 complete ===")