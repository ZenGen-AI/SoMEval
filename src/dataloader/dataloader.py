"""
Dataset Loader

根据名称加载 datasets 目录下的数据集。
支持 arrow 和 parquet 格式。
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class DataLoader:
    """数据集加载器"""

    def __init__(self, datasets_root: Union[str, Path] = None):
        self.datasets_root = Path(datasets_root) if datasets_root else Path(__file__).parent.parent.parent / "datasets"

    def load(self, subset: str) -> List[Dict[str, Any]]:
        """加载数据集。

        支持从本地加载 arrow 或 parquet 格式。

        Args:
            subset: 子集路径，如 "ToMBench/test"

        Returns:
            数据列表
        """
        from datasets import load_from_disk, load_dataset as hf_load_dataset

        path = self.datasets_root / subset

        # 1) 直接传入单个 parquet 文件路径（如 "ToMBench/test.parquet"）
        if path.is_file() and path.suffix == ".parquet":
            logger.info(f"Loading from parquet file: {path}")
            dataset = hf_load_dataset("parquet", data_files=[str(path)], split="train")
            return dataset.to_list()

        # 2) 路径是目录：优先识别 arrow，其次识别目录内 parquet
        if path.is_dir():
            if list(path.glob("*.arrow")):
                dataset = load_from_disk(str(path))
                return dataset.to_list()

            arrow_paths = self._find_arrow_paths(path)
            if arrow_paths:
                result = []
                for arrow_path in arrow_paths:
                    dataset = load_from_disk(str(arrow_path))
                    result.extend(dataset.to_list())
                return result

            dir_parquets = sorted(path.glob("*.parquet"))
            if dir_parquets:
                logger.info(f"Loading from parquet directory: {dir_parquets}")
                dataset = hf_load_dataset(
                    "parquet",
                    data_files=[str(f) for f in dir_parquets],
                    split="train",
                )
                return dataset.to_list()

            dataset = load_from_disk(str(path))
            return dataset.to_list()

        # 3) Arrow 目录不存在：按 path.parent / path.name 查找 parquet（支持嵌套路径、单文件与多分片）
        parent_dir = path.parent
        split_name = path.name
        if parent_dir.is_dir() and split_name:
            parquet_files: List[Path] = []
            exact_file = parent_dir / f"{split_name}.parquet"
            if exact_file.is_file():
                parquet_files.append(exact_file)
            parquet_files.extend(sorted(parent_dir.glob(f"{split_name}-*.parquet")))
            if parquet_files:
                logger.info(f"Loading from parquet: {parquet_files}")
                dataset = hf_load_dataset(
                    "parquet",
                    data_files=[str(f) for f in parquet_files],
                    split="train",  # parquet加载后默认是train split
                )
                return dataset.to_list()

        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Searched for:\n"
            f"  - Arrow directory: {path}\n"
            f"  - Parquet files: {parent_dir / (split_name + '.parquet')} / {parent_dir / (split_name + '-*.parquet')}"
        )

    def load_all(self, subset_prefix: str = "") -> List[Dict[str, Any]]:
        """加载指定路径下所有的 arrow 数据集并合并。

        Args:
            subset_prefix: 子集路径前缀，如 "ExploreToM/SIP"。
                          如果为空，则加载 datasets_root 下所有数据集。

        Returns:
            合并后的数据列表

        Examples:
            # 加载所有数据集
            loader = DataLoader()
            all_data = loader.load_all()

            # 加载特定路径下的所有数据集
            data = loader.load_all("ExploreToM/SIP")
        """
        from datasets import load_from_disk

        if subset_prefix:
            search_path = self.datasets_root / subset_prefix
        else:
            search_path = self.datasets_root

        result = []
        for subset_path in self._find_arrow_paths(search_path):
            dataset = load_from_disk(str(subset_path))
            result.extend(dataset.to_list())

        return result

    def list_subsets(self) -> List[str]:
        """列出所有可用的子集路径。"""
        subsets = []
        for ds_dir in sorted(self.datasets_root.iterdir()):
            if ds_dir.is_dir() and not ds_dir.name.startswith("."):
                subsets.extend(self._find_arrow_subsets(ds_dir, ds_dir.name))
        return subsets

    def _find_arrow_subsets(self, path: Path, prefix: str) -> List[str]:
        """递归查找包含 arrow 文件的目录。"""
        subsets = []
        arrow_files = sorted(path.glob("*.arrow"))
        if arrow_files:
            subsets.append(prefix)
        for sub_dir in sorted(path.iterdir()):
            if sub_dir.is_dir():
                subsets.extend(self._find_arrow_subsets(sub_dir, f"{prefix}/{sub_dir.name}"))
        return subsets

    def _find_arrow_paths(self, path: Path) -> List[Path]:
        """递归查找包含 arrow 文件的目录，返回确定性排序的 Path 列表。"""
        arrow_paths = []
        if list(path.glob("*.arrow")):
            arrow_paths.append(path)
        for sub_dir in sorted(path.iterdir()):
            if sub_dir.is_dir():
                arrow_paths.extend(self._find_arrow_paths(sub_dir))
        return arrow_paths


def load_dataset(subset: str, datasets_root: Union[str, Path] = None) -> List[Dict[str, Any]]:
    """便捷函数：加载数据集。

    Args:
        subset: 子集路径，如 "ExploreToM/SIP/raw"
        datasets_root: 数据集根目录

    Returns:
        数据列表

    Examples:
        data = load_dataset("ExploreToM/SIP/raw")
    """
    loader = DataLoader(datasets_root)
    return loader.load(subset)


def list_subsets(datasets_root: Union[str, Path] = None) -> List[str]:
    """便捷函数：列出所有子集。"""
    loader = DataLoader(datasets_root)
    return loader.list_subsets()