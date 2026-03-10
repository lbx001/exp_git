"""
train.py
--------
RT-DETR 训练入口脚本（配置文件驱动）。

功能：
  1. 从 config.yaml 读取所有配置（硬编码配置文件路径）
  2. 若 auto_prepare=true，训练前自动调用 prepare_data.py 处理数据
  3. 训练开始时将 config.yaml 副本保存到 run 目录
  4. 控制台日志同时保存到文件
  5. 早停机制：监控 mAP50，超过 patience 个 epoch 无改善即停止
  6. 保存最佳 mAP50 对应权重为 best_map50.pt

运行：
  python train.py
"""

import logging
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

# ──────────────────────────────────────────────
# 硬编码配置文件路径（不需要命令行参数）
# ──────────────────────────────────────────────
CONFIG_PATH = "config.yaml"


# ──────────────────────────────────────────────
# 全局状态（早停 callback 使用）
# ──────────────────────────────────────────────

_early_stop_state = {
    "best_map50": -1.0,
    "best_epoch": -1,
    "counter": 0,
    "patience": 50,
    "run_dir": "",
    "stop_training": False,
}


# ──────────────────────────────────────────────
# Logging 配置（同时输出到控制台 + 文件）
# ──────────────────────────────────────────────


def setup_logging(log_file: str) -> logging.Logger:
    """
    配置 logger：同时输出到 stdout 和指定日志文件。

    参数：
      log_file: 日志文件路径（所在目录必须已创建）
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    # 文件 handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger


# ──────────────────────────────────────────────
# 早停 Callbacks（利用 Ultralytics callback 机制）
# ──────────────────────────────────────────────


def on_fit_epoch_end(trainer):
    """
    每个 epoch 结束时调用：
      - 监控 mAP50(B) 指标
      - 若有改善则保存 best_map50.pt 并重置 counter
      - 超过 patience 无改善则设置 stop_training 标志
    """
    state = _early_stop_state
    metrics = trainer.metrics

    # Ultralytics 的指标键名通常为 "metrics/mAP50(B)"
    map50 = metrics.get("metrics/mAP50(B)", None)
    if map50 is None:
        # 兼容 YOLO 格式键名
        map50 = metrics.get("metrics/mAP50", None)
    if map50 is None:
        return

    epoch = trainer.epoch + 1  # Ultralytics epoch 从 0 开始

    if map50 > state["best_map50"]:
        state["best_map50"] = map50
        state["best_epoch"] = epoch
        state["counter"] = 0

        # 保存最佳权重
        best_src = Path(trainer.best)  # Ultralytics 维护的 best.pt 路径
        best_dst = Path(state["run_dir"]) / "best_map50.pt"
        if best_src.exists():
            shutil.copy2(str(best_src), str(best_dst))

        print(
            f"[EarlyStopping] ✅ 新最佳 mAP50={map50:.4f} @ epoch {epoch}，"
            f"已保存到 {best_dst}"
        )
    else:
        state["counter"] += 1
        remaining = state["patience"] - state["counter"]
        print(
            f"[EarlyStopping] mAP50={map50:.4f}（最佳={state['best_map50']:.4f} "
            f"@ epoch {state['best_epoch']}），"
            f"无改善 {state['counter']}/{state['patience']} epoch（剩余耐心 {remaining}）"
        )

        if state["patience"] > 0 and state["counter"] >= state["patience"]:
            print(
                f"[EarlyStopping] 🛑 达到早停条件：连续 {state['patience']} epoch 无改善。"
                f"最佳 mAP50={state['best_map50']:.4f} @ epoch {state['best_epoch']}。"
                f"停止训练。"
            )
            trainer.stop = True
            state["stop_training"] = True


def on_train_end(trainer):
    """训练结束时打印最终摘要。"""
    state = _early_stop_state
    print(
        f"\n[训练完成] 最佳 mAP50={state['best_map50']:.4f} @ epoch {state['best_epoch']}，"
        f"best_map50.pt 已保存到：{state['run_dir']}"
    )


# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件，返回 dict。"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"配置文件不存在：{config_path}\n"
            f"请确认 config.yaml 在当前工作目录（{os.getcwd()}）下。"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def make_run_dir(work_dir: str, name: str) -> str:
    """
    在 work_dir 下创建带时间戳的 run 目录。

    例如：work_dirs/rtdetr_l/rtdetr_train_20260129_120000
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(work_dir, f"{name}_train_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_config_to_run_dir(config_path: str, run_dir: str) -> None:
    """将配置文件副本保存到 run 目录（用于复现实验）。"""
    dst = os.path.join(run_dir, os.path.basename(config_path))
    shutil.copy2(config_path, dst)


def maybe_prepare_data(cfg: dict, logger: logging.Logger) -> str:
    """
    根据配置决定是否执行数据准备。

    返回：data.yaml 的路径（字符串）。
    """
    ds_cfg = cfg["dataset"]
    output_root = ds_cfg["output_root"]
    data_yaml = os.path.join(output_root, "data.yaml")

    auto_prepare = ds_cfg.get("auto_prepare", False)
    force_rebuild = ds_cfg.get("force_rebuild", False)

    if auto_prepare or force_rebuild or not os.path.exists(data_yaml):
        logger.info("开始数据准备流程（auto_prepare=%s, force_rebuild=%s）...", auto_prepare, force_rebuild)
        from prepare_data import prepare_data
        data_yaml = prepare_data(cfg)
        logger.info("数据准备完成，data.yaml=%s", data_yaml)
    else:
        logger.info("检测到已有 data.yaml（%s），跳过数据准备。", data_yaml)

    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"data.yaml 不存在：{data_yaml}\n"
            f"请先运行 python prepare_data.py 或设置 auto_prepare: true。"
        )
    return data_yaml


# ──────────────────────────────────────────────
# 主训练函数
# ──────────────────────────────────────────────


def main():
    # ── 加载配置 ──
    cfg = load_config(CONFIG_PATH)

    proj_cfg = cfg.get("project", {})
    ds_cfg = cfg.get("dataset", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})

    project_name = proj_cfg.get("name", "rtdetr")
    work_dir = proj_cfg.get("work_dir", "work_dirs/rtdetr")
    seed = proj_cfg.get("seed", 42)

    # ── 创建 run 目录 ──
    run_dir = make_run_dir(work_dir, project_name)

    # ── 配置 Logging ──
    log_file = os.path.join(run_dir, "train.log")
    logger = setup_logging(log_file)

    logger.info("=" * 60)
    logger.info("RT-DETR 训练启动")
    logger.info("配置文件：%s", os.path.abspath(CONFIG_PATH))
    logger.info("Run 目录：%s", run_dir)
    logger.info("=" * 60)

    # ── 保存配置文件副本到 run 目录 ──
    save_config_to_run_dir(CONFIG_PATH, run_dir)
    logger.info("配置文件副本已保存到：%s", run_dir)

    # ── 数据准备 ──
    data_yaml = maybe_prepare_data(cfg, logger)
    logger.info("使用数据集：%s", data_yaml)

    # ── 导入 Ultralytics ──
    try:
        from ultralytics import RTDETR
    except ImportError as e:
        logger.error("无法导入 ultralytics：%s", e)
        logger.error("请安装：pip install ultralytics")
        sys.exit(1)

    # ── 构建模型 ──
    yaml_path = model_cfg.get("yaml_path", "ultralytics/cfg/models/rt-detr/rtdetr-SEA.yaml")
    pretrained = model_cfg.get("pretrained_weights", "")

    if pretrained and os.path.exists(pretrained):
        logger.info("加载预训练权重：%s", pretrained)
        model = RTDETR(pretrained)
    else:
        logger.info("从配置文件初始化模型：%s", yaml_path)
        model = RTDETR(yaml_path)

    # ── 初始化早停状态 ──
    patience = train_cfg.get("patience", 50)
    _early_stop_state.update(
        {
            "best_map50": -1.0,
            "best_epoch": -1,
            "counter": 0,
            "patience": patience,
            "run_dir": run_dir,
            "stop_training": False,
        }
    )

    # ── 注册 Callbacks ──
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)

    # ── 构建训练参数 ──
    augment_cfg = train_cfg.get("augment", {})

    train_args = {
        # 基础参数
        "data": data_yaml,
        "epochs": train_cfg.get("epochs", 300),
        "batch": train_cfg.get("batch", 4),
        "imgsz": train_cfg.get("imgsz", 640),
        "workers": train_cfg.get("workers", 4),
        "device": train_cfg.get("device", "0"),
        "seed": seed,
        # 优化器
        "optimizer": train_cfg.get("optimizer", "AdamW"),
        "lr0": train_cfg.get("lr0", 0.0001),
        "lrf": train_cfg.get("lrf", 0.01),
        "momentum": train_cfg.get("momentum", 0.9),
        "weight_decay": train_cfg.get("weight_decay", 0.0001),
        # 学习率调度
        "warmup_epochs": train_cfg.get("warmup_epochs", 5),
        "warmup_momentum": train_cfg.get("warmup_momentum", 0.8),
        "warmup_bias_lr": train_cfg.get("warmup_bias_lr", 0.1),
        "cos_lr": train_cfg.get("cos_lr", True),
        # 其他
        "cache": train_cfg.get("cache", False),
        "amp": train_cfg.get("amp", True),
        # 输出目录（让 Ultralytics 在 run_dir 下保存权重）
        "project": run_dir,
        "name": "weights",
        "exist_ok": True,
        # 数据增强
        "hsv_h": augment_cfg.get("hsv_h", 0.015),
        "hsv_s": augment_cfg.get("hsv_s", 0.7),
        "hsv_v": augment_cfg.get("hsv_v", 0.4),
        "degrees": augment_cfg.get("degrees", 0.0),
        "translate": augment_cfg.get("translate", 0.1),
        "scale": augment_cfg.get("scale", 0.5),
        "shear": augment_cfg.get("shear", 0.0),
        "perspective": augment_cfg.get("perspective", 0.0),
        "flipud": augment_cfg.get("flipud", 0.0),
        "fliplr": augment_cfg.get("fliplr", 0.5),
        "mosaic": augment_cfg.get("mosaic", 1.0),
        "mixup": augment_cfg.get("mixup", 0.0),
        "copy_paste": augment_cfg.get("copy_paste", 0.0),
        "erasing": augment_cfg.get("erasing", 0.0),
    }

    logger.info("训练参数：")
    for k, v in train_args.items():
        logger.info("  %s: %s", k, v)

    # ── 开始训练 ──
    logger.info("=" * 60)
    logger.info("开始训练...")
    logger.info("=" * 60)

    try:
        results = model.train(**train_args)
        logger.info("训练完成。")
        logger.info("最佳 mAP50=%.4f @ epoch %d", _early_stop_state["best_map50"], _early_stop_state["best_epoch"])
    except Exception as e:
        logger.exception("训练过程中发生错误：%s", e)
        sys.exit(1)

    return results


if __name__ == "__main__":
    main()
