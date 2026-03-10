"""
eval.py
-------
RT-DETR 评估脚本（配置文件驱动）。

功能：
  1. 从 eval_config.yaml 读取配置（硬编码配置文件路径）
  2. 加载指定权重文件或模型配置
  3. 在验证集上运行推理，输出 mAP50、mAP50-95 等指标
  4. 可选保存评估结果图表（PR 曲线、混淆矩阵等）

运行：
  python eval.py
"""

import logging
import os
import sys

import yaml

# ──────────────────────────────────────────────
# 硬编码配置文件路径（不需要命令行参数）
# ──────────────────────────────────────────────
EVAL_CONFIG_PATH = "eval_config.yaml"


# ──────────────────────────────────────────────
# Logging 配置
# ──────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eval")


# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件，返回 dict。"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"评估配置文件不存在：{config_path}\n"
            f"请确认 eval_config.yaml 在当前工作目录（{os.getcwd()}）下。"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def print_metrics(metrics) -> None:
    """格式化打印评估指标。"""
    print("\n" + "=" * 50)
    print("评估结果摘要")
    print("=" * 50)

    # Ultralytics val() 返回的 metrics 对象
    # 尝试访问常见属性
    metric_keys = [
        ("mAP50(B)", "metrics/mAP50(B)"),
        ("mAP50-95(B)", "metrics/mAP50-95(B)"),
        ("Precision(B)", "metrics/precision(B)"),
        ("Recall(B)", "metrics/recall(B)"),
    ]

    results_dict = {}
    if hasattr(metrics, "results_dict"):
        results_dict = metrics.results_dict
    elif hasattr(metrics, "__dict__"):
        results_dict = metrics.__dict__

    for display_name, key in metric_keys:
        val = results_dict.get(key, None)
        if val is None:
            # 尝试直接属性访问
            attr = key.replace("metrics/", "").replace("(B)", "").lower()
            val = getattr(metrics, attr, None)
        if val is not None:
            print(f"  {display_name}: {val:.4f}")
        else:
            print(f"  {display_name}: N/A")

    print("=" * 50 + "\n")


# ──────────────────────────────────────────────
# 主评估函数
# ──────────────────────────────────────────────


def main():
    # ── 加载配置 ──
    cfg = load_config(EVAL_CONFIG_PATH)

    model_cfg = cfg.get("model", {})
    eval_cfg = cfg.get("eval", {})

    yaml_path = model_cfg.get("yaml_path", "")
    weights = model_cfg.get("weights", "")

    data = eval_cfg.get("data", "")
    imgsz = eval_cfg.get("imgsz", 640)
    batch = eval_cfg.get("batch", 8)
    device = eval_cfg.get("device", "0")
    conf = eval_cfg.get("conf", 0.001)
    iou = eval_cfg.get("iou", 0.7)
    save_json = eval_cfg.get("save_json", False)
    plots = eval_cfg.get("plots", True)

    logger.info("=" * 60)
    logger.info("RT-DETR 评估启动")
    logger.info("配置文件：%s", os.path.abspath(EVAL_CONFIG_PATH))
    logger.info("=" * 60)
    logger.info("模型权重：%s", weights)
    logger.info("数据集：%s", data)
    logger.info("imgsz=%d, batch=%d, device=%s", imgsz, batch, device)
    logger.info("conf=%.3f, iou=%.2f", conf, iou)

    # ── 验证参数 ──
    if not data or not os.path.exists(data):
        logger.error("数据集 data.yaml 不存在：%s", data)
        logger.error("请检查 eval_config.yaml 中的 eval.data 配置。")
        sys.exit(1)

    # ── 导入 Ultralytics ──
    try:
        from ultralytics import RTDETR
    except ImportError as e:
        logger.error("无法导入 ultralytics：%s", e)
        logger.error("请安装：pip install ultralytics")
        sys.exit(1)

    # ── 加载模型 ──
    if weights and os.path.exists(weights):
        logger.info("从权重文件加载模型：%s", weights)
        model = RTDETR(weights)
    elif yaml_path and os.path.exists(yaml_path):
        logger.info("从配置文件加载模型：%s（注意：未加载权重，结果无意义）", yaml_path)
        model = RTDETR(yaml_path)
    else:
        logger.error("模型权重文件不存在：%s", weights)
        logger.error("请检查 eval_config.yaml 中的 model.weights 配置。")
        sys.exit(1)

    # ── 运行评估 ──
    logger.info("=" * 60)
    logger.info("开始评估...")
    logger.info("=" * 60)

    try:
        metrics = model.val(
            data=data,
            imgsz=imgsz,
            batch=batch,
            device=device,
            conf=conf,
            iou=iou,
            save_json=save_json,
            plots=plots,
        )
        print_metrics(metrics)
        logger.info("评估完成。")
    except Exception as e:
        logger.exception("评估过程中发生错误：%s", e)
        sys.exit(1)

    return metrics


if __name__ == "__main__":
    main()
