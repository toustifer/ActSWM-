import time

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger
from omegaconf import open_dict

from model.utils import get_column_normalizer, get_img_preprocessor


def build_data(cfg):
    t0 = time.perf_counter()
    logger.info("Initializing HDF5Dataset with config: {}", cfg.data.dataset)
    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    logger.info("Dataset initialized in {:.2f}s; len={}", time.perf_counter() - t0, len(dataset))

    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            t_col = time.perf_counter()
            logger.info("Building normalizer for column '{}'...", col)
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)
            logger.info("Built normalizer for column '{}' in {:.2f}s", col, time.perf_counter() - t_col)
            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

        if "action_dim" not in cfg.wm:
            cfg.wm.action_dim = dataset.get_dim("action")
            logger.info("Auto-detected action_dim={} from dataset.", cfg.wm.action_dim)

    dataset.transform = spt.data.transforms.Compose(*transforms)

    total_split = float(cfg.train_split + cfg.get("val_split", 0.0) + cfg.get("test_split", 0.0))
    if abs(total_split - 1.0) > 1e-8:
        raise ValueError(
            f"train/val/test splits must sum to 1.0, got {total_split:.6f} "
            f"from train={cfg.train_split}, val={cfg.get('val_split', 0.0)}, test={cfg.get('test_split', 0.0)}"
        )

    dataset_len = len(dataset)
    test_size = int(round(dataset_len * float(cfg.get("test_split", 0.0))))
    val_size = int(round(dataset_len * float(cfg.get("val_split", 0.0))))
    train_size = dataset_len - val_size - test_size
    if train_size <= 0:
        raise ValueError(
            f"Invalid split sizes for dataset_len={dataset_len}: "
            f"train={train_size}, val={val_size}, test={test_size}"
        )

    t_split = time.perf_counter()
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set, test_set = torch.utils.data.random_split(
        dataset,
        lengths=[train_size, val_size, test_size],
        generator=rnd_gen,
    )
    logger.info(
        "Dataset split built in {:.2f}s: train={} val={} test={}",
        time.perf_counter() - t_split,
        train_size,
        val_size,
        test_size,
    )

    t_loader = time.perf_counter()
    train_loader = torch.utils.data.DataLoader(
        train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
    )
    val_loader = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    logger.info("DataLoaders constructed in {:.2f}s", time.perf_counter() - t_loader)

    if cfg.get("probe_first_batch", False):
        t_probe = time.perf_counter()
        logger.info("Probing first train batch before Lightning starts...")
        first_batch = next(iter(train_loader))
        batch_shapes = {
            key: tuple(value.shape)
            for key, value in first_batch.items()
            if torch.is_tensor(value)
        }
        logger.info(
            "First train batch loaded in {:.2f}s; shapes={}",
            time.perf_counter() - t_probe,
            batch_shapes,
        )
        del first_batch

    return {
        "dataset": dataset,
        "dataset_len": dataset_len,
        "train_set": train_set,
        "val_set": val_set,
        "test_set": test_set,
        "train_loader": train_loader,
        "val_loader": val_loader,
    }
