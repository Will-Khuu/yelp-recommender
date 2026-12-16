import ctypes
import os
import sys


def main() -> int:
    if sys.platform != "darwin":
        print("not macOS, skipping")
        return 0

    os.environ.pop("OMP_NUM_THREADS", None)

    import faiss
    import numpy as np
    import torch
    import xgboost
    from implicit.cpu.als import AlternatingLeastSquares
    from scipy.sparse import random

    rng = np.random.default_rng(0)
    torch.set_num_threads(4)
    matrix = torch.randn(500, 500)
    matrix @ matrix

    faiss.omp_set_num_threads(4)
    vectors = rng.random((2000, 32), dtype=np.float32)
    index = faiss.IndexFlatL2(32)
    index.add(vectors)
    index.search(vectors, 10)

    interactions = random(200, 300, density=0.1, format="csr", dtype=np.float32, random_state=0)
    als = AlternatingLeastSquares(num_threads=4, iterations=2, random_state=0)
    als.fit(interactions, show_progress=False)

    training = xgboost.DMatrix(
        rng.random((400, 32), dtype=np.float32), label=rng.integers(0, 5, size=400), nthread=4
    )
    training.set_group([10] * 40)
    xgboost.train({"objective": "rank:ndcg", "nthread": 4}, training, num_boost_round=5)

    dyld = ctypes.CDLL(None)
    dyld._dyld_image_count.argtypes = []
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    runtimes = set()
    for i in range(dyld._dyld_image_count()):
        name = dyld._dyld_get_image_name(i)
        if name is None:
            continue
        image = os.fsdecode(name)
        if os.path.basename(image) in {"libomp.dylib", "libiomp5.dylib", "libgomp.1.dylib"}:
            runtimes.add(os.path.realpath(image))
    for runtime in sorted(runtimes):
        print(runtime)
    if len(runtimes) != 1:
        print(f"expected one OpenMP runtime, found {len(runtimes)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
