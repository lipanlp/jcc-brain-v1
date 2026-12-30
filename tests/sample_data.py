"""可选的本地视觉回归数据不随源码发布。"""
from pathlib import Path

import numpy as np
import pytest


def samples(path: Path):
    if not path.is_file():
        pytest.skip(f"需本地视觉样本 {path.name}")
    return np.load(path, allow_pickle=False)
