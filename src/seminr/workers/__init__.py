"""Process-boundary plumbing for the opt-in parallel variants (Slice 19).

``spec`` serializes a fitted model's estimation inputs into picklable plain data
(interaction methods and missing/inner-weights strategies by name); ``pool``
provides the contiguous chunking and the spawn-safe ``ProcessPoolExecutor``
driver shared by the parallel bootstrap, PLSpredict, and MGA paths.
"""
