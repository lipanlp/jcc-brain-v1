"""对归一化的视觉输入做稀疏随机投影，发布包仅保存定长特征。"""
from functools import lru_cache

import numpy as np

DIM = 128


@lru_cache(maxsize=12)
def _projection(size: int):
    # 固定种子使离线建库和运行时使用相同的分桶和符号。
    rng = np.random.Generator(np.random.PCG64(73))
    return rng.permutation(size), rng.choice(np.array([-1, 1], np.float32), size)


def describe(values: np.ndarray) -> np.ndarray:
    """按最后一维映射，保留批次维度，零向量不匹配任何模板。"""
    order, signs = _projection(values.shape[-1])
    a = values[..., order] * signs
    result = np.add.reduceat(a, np.arange(0, len(order), (len(order) + DIM - 1) // DIM), axis=-1)
    return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-6)
