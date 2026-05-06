# ml-90day

90-day Machine Learning journey — Python/NumPy/Pandas/PyTorch track.

## Day 8 — NumPy: Vectorisation and WHY Python won ML

### What I built
numpy_demo.py: benchmarks Python loop vs NumPy on 1M elements,
demonstrates array creation, boolean indexing, broadcasting, reshape.

### Key insight
Python loops are slow because every element is a full Python object
with type info and reference counting. NumPy stores raw C types in
contiguous memory and runs operations in compiled code — 50-200x faster.
The performance isn't a trick. It's a different memory model.

### The normalisation pattern
(data - mean) / std applies to an entire dataset in one line via
broadcasting — the same operation that would take a nested loop in Python.
This exact pattern is in every ML preprocessing pipeline.


## Day 13 — Pandas: DataFrames, EDA, Titanic dataset

### What I built
titanic_eda.ipynb: a jupyter notebook consisting of various data analysis patterns and hypothesis answered.

### Key insight
Pandas gives you the dataframe - a 2D data structure with labelled rows and columns, each column having its own type, with built-in handling for missing values.
A dataframe is a dictionary of NumPy arrays, all sharing the same index.
Actual ML starts from EDA - Exploratory Data Analysis.
EDA is not just about visualizing the data. It's about answering a hypothesis or answering a question about the data in use.
