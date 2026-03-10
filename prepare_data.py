"""
prepare_data.py
---------------
数据准备脚本：将 Roboflow/COCO 格式数据集处理为 Ultralytics YOLO 格式。

主要流程：
  1. 扫描 input_root 下所有子目录，合并所有 _annotations.coco.json 标注文件
  2. 按 dedup_delim（如 ".rf."）分组去重，每组只保留 1 张
  3. 按 sample_ratio 抽样（去重后执行）
  4. 按 crop 配置裁剪图像（支持 center/left/right/random），同步修正 bbox
  5. 过滤小框（min_box_area）、指定类别（whitelist/blacklist）
  6. 每张图最多保留 max_ann_per_image 个框
  7. 按 train_ratio 切分 train/val
  8. 输出 YOLO 格式 labels（归一化坐标）+ data.yaml

可独立运行：
  python prepare_data.py --config config.yaml
也可以被 train.py 调用（传入 cfg dict）。

依赖：Python 标准库 + Pillow + PyYAML（ultralytics 已包含这两个依赖）
"""

import argparse
import glob
import json
import logging
import os
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image

# ──────────────────────────────────────────────
# Logging 配置
# ──────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────


def load_coco_json(json_path: str) -> dict:
    """加载 COCO 格式标注文件，返回原始 dict。"""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_coco_datasets(
    json_paths: list[str],
    cat_id_whitelist: list[int] | None = None,
    cat_id_blacklist: list[int] | None = None,
    cat_name_blacklist: list[str] | None = None,
) -> dict:
    """
    合并多个 COCO 标注文件为统一数据集。

    类别过滤在合并时基于各文件的**原始** category_id 执行：
      - cat_id_whitelist 非空：只保留 whitelist 里的原始 ID
      - cat_id_whitelist 为空：排除 cat_id_blacklist 里的原始 ID
      - cat_name_blacklist：额外排除匹配名称的类别

    每个 json_path 旁边的目录视为图像目录（images 同级或同目录）。
    图像的绝对路径会被记录在 merged['images'][i]['abs_path'] 中。

    合并后，被保留的类别 ID 会被重新连续编号（1 开始），以避免冲突。
    """
    merged = {
        "images": [],
        "annotations": [],
        "categories": [],
    }

    cat_id_whitelist = cat_id_whitelist or []
    cat_id_blacklist = cat_id_blacklist or []
    cat_name_blacklist = cat_name_blacklist or []

    # 全局：保留的类别名 -> 新连续 ID（基于名称去重）
    cat_name_to_new_id: dict[str, int] = {}
    img_id_counter = 1
    ann_id_counter = 1

    for json_path in json_paths:
        data = load_coco_json(json_path)
        img_dir = str(Path(json_path).parent)

        # ── 确定本文件中哪些原始类别 ID 被保留 ──
        allowed_orig_ids: set[int] = set()
        for cat in data.get("categories", []):
            orig_id = cat["id"]
            cname = cat["name"]
            # 名称黑名单过滤
            if cname in cat_name_blacklist:
                continue
            # ID 白名单/黑名单过滤（使用原始 ID）
            if cat_id_whitelist:
                if orig_id not in cat_id_whitelist:
                    continue
            else:
                if orig_id in cat_id_blacklist:
                    continue
            allowed_orig_ids.add(orig_id)

        # ── 原始 ID -> 新全局 ID 映射（按名称去重） ──
        orig_id_to_new: dict[int, int] = {}
        for cat in data.get("categories", []):
            orig_id = cat["id"]
            if orig_id not in allowed_orig_ids:
                continue
            cname = cat["name"]
            if cname not in cat_name_to_new_id:
                new_id = len(cat_name_to_new_id) + 1
                cat_name_to_new_id[cname] = new_id
                merged["categories"].append({"id": new_id, "name": cname})
            orig_id_to_new[orig_id] = cat_name_to_new_id[cname]

        # ── 图像映射 ──
        old_img_id_to_new: dict[int, int] = {}
        for img in data.get("images", []):
            new_img_id = img_id_counter
            img_id_counter += 1
            old_img_id_to_new[img["id"]] = new_img_id
            abs_path = os.path.join(img_dir, img["file_name"])
            new_img = dict(img)
            new_img["id"] = new_img_id
            new_img["abs_path"] = abs_path
            merged["images"].append(new_img)

        # ── 标注映射（只保留允许类别的标注） ──
        for ann in data.get("annotations", []):
            if ann["image_id"] not in old_img_id_to_new:
                continue
            if ann["category_id"] not in orig_id_to_new:
                continue
            new_ann = dict(ann)
            new_ann["id"] = ann_id_counter
            ann_id_counter += 1
            new_ann["image_id"] = old_img_id_to_new[ann["image_id"]]
            new_ann["category_id"] = orig_id_to_new[ann["category_id"]]
            merged["annotations"].append(new_ann)

    logger.info(
        "合并完成：%d 张图像，%d 个标注，%d 个类别",
        len(merged["images"]),
        len(merged["annotations"]),
        len(merged["categories"]),
    )
    return merged


def dedup_by_delimiter(images: list[dict], delim: str, rng: random.Random) -> list[dict]:
    """
    按文件名分组去重。

    含有 delim（如 ".rf."）的文件名：取 delim 前的部分作为 key，每组随机保留 1 张。
    不含 delim 的文件名：直接以文件名（去扩展名）作为 key，每组保留 1 张。

    参数：
      images: list of image dict（包含 'file_name' 字段）
      delim:  分组分隔符，如 ".rf."；若为空则不分组去重
      rng:    随机数生成器（保证可复现）

    返回去重后的 image list。
    """
    if not delim:
        logger.info("未指定去重分隔符，跳过去重，保留全部 %d 张图像", len(images))
        return images

    groups: dict[str, list[dict]] = {}
    for img in images:
        fname = Path(img["file_name"]).name
        if delim in fname:
            key = fname.split(delim)[0]
        else:
            key = Path(fname).stem
        groups.setdefault(key, []).append(img)

    kept = []
    for key, group in groups.items():
        chosen = rng.choice(group)
        kept.append(chosen)

    logger.info(
        "去重完成：%d 组 -> 保留 %d 张图像（原 %d 张）",
        len(groups),
        len(kept),
        len(images),
    )
    return kept


def sample_images(images: list[dict], ratio: float, rng: random.Random) -> list[dict]:
    """
    按比例抽样图像。

    ratio=1.0 时返回全部；ratio<1.0 时随机抽取 max(2, int(len*ratio)) 张。
    """
    if ratio >= 1.0:
        logger.info("抽样比例为 1.0，保留全部 %d 张图像", len(images))
        return images

    n = max(2, int(len(images) * ratio))
    sampled = rng.sample(images, min(n, len(images)))
    logger.info("抽样完成：%.1f%% -> 保留 %d / %d 张图像", ratio * 100, len(sampled), len(images))
    return sampled


def filter_categories(
    annotations: list[dict],
    categories: list[dict],
    whitelist: list[int],
    blacklist: list[int],
    name_blacklist: list[str],
) -> tuple[list[dict], list[dict]]:
    """
    过滤类别：
      - whitelist 非空时：只保留 whitelist 里的 category_id
      - whitelist 为空时：排除 blacklist 里的 category_id
      - 额外排除 name_blacklist 里的类别名

    返回 (filtered_annotations, filtered_categories)
    """
    # 先构建 id -> name 映射
    id_to_name = {c["id"]: c["name"] for c in categories}

    # 按名称黑名单构建要排除的 id 集合
    name_blacklist_ids = {cid for cid, cname in id_to_name.items() if cname in name_blacklist}

    if whitelist:
        allowed_ids = set(whitelist) - name_blacklist_ids
    else:
        all_ids = set(id_to_name.keys())
        allowed_ids = all_ids - set(blacklist) - name_blacklist_ids

    filtered_anns = [a for a in annotations if a["category_id"] in allowed_ids]
    filtered_cats = [c for c in categories if c["id"] in allowed_ids]

    logger.info(
        "类别过滤：%d -> %d 个标注，保留类别 ID：%s",
        len(annotations),
        len(filtered_anns),
        sorted(allowed_ids),
    )
    return filtered_anns, filtered_cats


def filter_small_boxes(annotations: list[dict], min_area: float) -> list[dict]:
    """过滤面积小于 min_area 的标注框（bbox area = w * h）。"""
    if min_area <= 0:
        return annotations
    filtered = [a for a in annotations if a["bbox"][2] * a["bbox"][3] >= min_area]
    removed = len(annotations) - len(filtered)
    if removed:
        logger.info("小框过滤（<%.0fpx）：移除 %d 个标注", min_area, removed)
    return filtered


def limit_annotations_per_image(
    annotations: list[dict], max_per_image: int
) -> list[dict]:
    """每张图最多保留 max_per_image 个框，按 area 从大到小保留。"""
    if max_per_image <= 0:
        return annotations

    from collections import defaultdict

    by_img: dict[int, list] = defaultdict(list)
    for ann in annotations:
        by_img[ann["image_id"]].append(ann)

    result = []
    for img_id, anns in by_img.items():
        if len(anns) > max_per_image:
            anns = sorted(anns, key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)
            anns = anns[:max_per_image]
        result.extend(anns)

    removed = len(annotations) - len(result)
    if removed:
        logger.info("每图上限过滤（max=%d）：移除 %d 个标注", max_per_image, removed)
    return result


def compute_crop_offset(img_w: int, img_h: int, crop_size: int, mode: str, rng: random.Random) -> tuple[int, int]:
    """
    计算裁剪的左上角坐标 (x_offset, y_offset)。

    仅支持宽度方向裁剪（原图 2048x1536，裁剪为 1536x1536，高度不变）。
    若 crop_size > 图像宽/高，则不裁剪（offset=0）。

    mode: center / left / right / random
    """
    # X 方向（宽度）
    if crop_size >= img_w:
        x_off = 0
    elif mode == "left":
        x_off = 0
    elif mode == "right":
        x_off = img_w - crop_size
    elif mode == "random":
        x_off = rng.randint(0, img_w - crop_size)
    else:  # center（默认）
        x_off = (img_w - crop_size) // 2

    # Y 方向（高度）
    if crop_size >= img_h:
        y_off = 0
    elif mode == "left":
        y_off = 0
    elif mode == "right":
        y_off = img_h - crop_size
    elif mode == "random":
        y_off = rng.randint(0, img_h - crop_size)
    else:  # center
        y_off = (img_h - crop_size) // 2

    return x_off, y_off


def crop_image_and_annotations(
    img_path: str,
    annotations: list[dict],
    crop_size: int,
    mode: str,
    rng: random.Random,
    out_path: str,
) -> list[dict]:
    """
    裁剪图像并同步修正标注框。

    - 完全在裁剪窗口外的框被丢弃
    - 部分在窗口内的框被截断（clamp 到窗口边界）
    - 返回修正后的标注列表（bbox 坐标已平移至裁剪后图像坐标系）

    如果 img_path 不存在，记录警告并跳过图像保存，仍返回空 annotations。
    """
    if not os.path.exists(img_path):
        logger.warning("图像文件不存在，跳过：%s", img_path)
        return []

    img = Image.open(img_path)
    img_w, img_h = img.size
    out_w = min(crop_size, img_w)
    out_h = min(crop_size, img_h)

    x_off, y_off = compute_crop_offset(img_w, img_h, crop_size, mode, rng)

    # 裁剪图像
    cropped = img.crop((x_off, y_off, x_off + out_w, y_off + out_h))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cropped.save(out_path)

    # 修正标注框
    new_anns = []
    for ann in annotations:
        bx, by, bw, bh = ann["bbox"]  # COCO: x_min, y_min, w, h

        # 平移到裁剪坐标系
        bx -= x_off
        by -= y_off

        # 计算在裁剪窗口内的有效区域
        x1 = max(0.0, bx)
        y1 = max(0.0, by)
        x2 = min(float(out_w), bx + bw)
        y2 = min(float(out_h), by + bh)

        if x2 <= x1 or y2 <= y1:
            # 完全在窗口外，丢弃
            continue

        new_ann = dict(ann)
        new_ann["bbox"] = [x1, y1, x2 - x1, y2 - y1]
        new_anns.append(new_ann)

    return new_anns


def convert_to_yolo(
    annotations: list[dict],
    img_w: int,
    img_h: int,
    cat_id_to_yolo_idx: dict[int, int],
) -> list[str]:
    """
    将 COCO bbox 转换为 YOLO 格式（归一化 x_center y_center w h）。

    返回每行一个目标的字符串列表。
    """
    lines = []
    for ann in annotations:
        cat_id = ann["category_id"]
        if cat_id not in cat_id_to_yolo_idx:
            continue
        cls_idx = cat_id_to_yolo_idx[cat_id]
        bx, by, bw, bh = ann["bbox"]
        x_center = (bx + bw / 2) / img_w
        y_center = (by + bh / 2) / img_h
        w_norm = bw / img_w
        h_norm = bh / img_h
        # 裁剪为 [0, 1]，防止精度问题导致越界
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w_norm = max(0.0, min(1.0, w_norm))
        h_norm = max(0.0, min(1.0, h_norm))
        lines.append(f"{cls_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
    return lines


def write_data_yaml(output_root: str, train_path: str, val_path: str, names: list[str]) -> str:
    """生成 Ultralytics 格式的 data.yaml，返回文件路径。"""
    data = {
        "train": train_path,
        "val": val_path,
        "nc": len(names),
        "names": names,
    }
    yaml_path = os.path.join(output_root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    logger.info("data.yaml 已保存到：%s", yaml_path)
    return yaml_path


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────


def prepare_data(cfg: dict) -> str:
    """
    数据准备主函数。

    参数：
      cfg: 来自 config.yaml 的 dataset 配置 dict（以及 project 中的 seed）

    返回：
      生成的 data.yaml 的绝对路径
    """
    ds_cfg = cfg["dataset"]
    proj_cfg = cfg.get("project", {})

    input_root = ds_cfg["input_root"]
    output_root = ds_cfg["output_root"]
    force_rebuild = ds_cfg.get("force_rebuild", False)
    train_ratio = ds_cfg.get("train_ratio", 0.8)
    split_seed = ds_cfg.get("split_seed", proj_cfg.get("seed", 42))
    sample_ratio = ds_cfg.get("sample_ratio", 1.0)
    dedup_delim = ds_cfg.get("dedup_delim", ".rf.")
    annotation_globs = ds_cfg.get("annotation_globs", ["**/_annotations.coco.json"])

    cat_whitelist = ds_cfg.get("category_id_whitelist", [])
    cat_blacklist = ds_cfg.get("category_id_blacklist", [])
    cat_name_blacklist = ds_cfg.get("category_name_blacklist", [])
    max_ann_per_image = ds_cfg.get("max_ann_per_image", 200)
    min_box_area = ds_cfg.get("min_box_area", 25)

    crop_cfg = ds_cfg.get("crop", {})
    crop_enabled = crop_cfg.get("enabled", True)
    crop_size = crop_cfg.get("size", 1536)
    crop_mode = crop_cfg.get("mode", "center")
    crop_seed = crop_cfg.get("seed", split_seed)

    data_yaml_path = os.path.join(output_root, "data.yaml")

    # ── 检查是否已经处理过 ──
    if not force_rebuild and os.path.exists(data_yaml_path):
        logger.info("检测到已处理数据（%s），跳过重新处理。设置 force_rebuild=true 可强制重建。", data_yaml_path)
        return data_yaml_path

    rng = random.Random(split_seed)
    crop_rng = random.Random(crop_seed)

    # ── Step 1: 收集所有 COCO 标注文件 ──
    logger.info("Step 1: 扫描标注文件（input_root=%s）...", input_root)
    json_paths = []
    for pattern in annotation_globs:
        found = glob.glob(os.path.join(input_root, pattern), recursive=True)
        json_paths.extend(found)
    json_paths = sorted(set(json_paths))

    if not json_paths:
        raise FileNotFoundError(
            f"在 {input_root} 下未找到任何 COCO 标注文件（globs={annotation_globs}）。"
            f"请检查 input_root 和 annotation_globs 配置。"
        )
    logger.info("找到 %d 个标注文件：%s", len(json_paths), json_paths)

    # ── Step 2: 合并（同时在合并时按原始 ID 过滤类别）──
    logger.info("Step 2: 合并所有标注文件并过滤类别...")
    merged = merge_coco_datasets(
        json_paths,
        cat_id_whitelist=cat_whitelist,
        cat_id_blacklist=cat_blacklist,
        cat_name_blacklist=cat_name_blacklist,
    )

    # ── Step 4: 小框过滤 ──
    logger.info("Step 4: 过滤小框（min_area=%.0f）...", min_box_area)
    merged["annotations"] = filter_small_boxes(merged["annotations"], min_box_area)

    # ── Step 5: 每图最多 N 个框 ──
    logger.info("Step 5: 限制每图最多 %d 个标注...", max_ann_per_image)
    merged["annotations"] = limit_annotations_per_image(merged["annotations"], max_ann_per_image)

    # ── Step 6: 构建图像 -> 标注 映射 ──
    img_id_to_anns: dict[int, list] = {}
    for ann in merged["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    # 只保留有标注且图像文件存在的图像
    valid_images = []
    for img in merged["images"]:
        img_id = img["id"]
        if img_id not in img_id_to_anns:
            continue
        abs_path = img.get("abs_path", "")
        if not os.path.exists(abs_path):
            logger.debug("图像文件不存在，跳过：%s", abs_path)
            continue
        valid_images.append(img)

    logger.info("有效图像（有标注且文件存在）：%d 张", len(valid_images))

    # ── Step 7: 去重 ──
    logger.info("Step 7: 按 '%s' 去重...", dedup_delim)
    valid_images = dedup_by_delimiter(valid_images, dedup_delim, rng)

    # ── Step 8: 抽样 ──
    logger.info("Step 8: 按比例 %.2f 抽样...", sample_ratio)
    valid_images = sample_images(valid_images, sample_ratio, rng)

    # ── Step 9: 切分 train/val ──
    logger.info("Step 9: 按 train_ratio=%.2f 切分 train/val...", train_ratio)
    rng.shuffle(valid_images)
    n_train = max(1, int(len(valid_images) * train_ratio))
    train_images = valid_images[:n_train]
    val_images = valid_images[n_train:]
    logger.info("切分结果：train=%d，val=%d", len(train_images), len(val_images))

    # ── Step 10: 构建类别 ID -> YOLO index 映射 ──
    sorted_cats = sorted(merged["categories"], key=lambda c: c["id"])
    cat_id_to_yolo_idx = {c["id"]: i for i, c in enumerate(sorted_cats)}
    yolo_names = [c["name"] for c in sorted_cats]
    logger.info("YOLO 类别映射：%s", {c["name"]: cat_id_to_yolo_idx[c["id"]] for c in sorted_cats})

    # ── Step 11: 输出图像和标注 ──
    for split_name, split_imgs in [("train", train_images), ("val", val_images)]:
        img_out_dir = os.path.join(output_root, split_name, "images")
        lbl_out_dir = os.path.join(output_root, split_name, "labels")
        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(lbl_out_dir, exist_ok=True)

        logger.info("正在处理 %s 集（%d 张）...", split_name, len(split_imgs))
        processed = 0
        skipped = 0

        for img_meta in split_imgs:
            img_id = img_meta["id"]
            src_path = img_meta.get("abs_path", "")
            fname = Path(img_meta["file_name"]).name
            stem = Path(fname).stem

            anns = img_id_to_anns.get(img_id, [])

            # 确定输出图像尺寸（用于 YOLO 归一化）
            if crop_enabled:
                out_img_path = os.path.join(img_out_dir, fname)
                anns_after_crop = crop_image_and_annotations(
                    src_path, anns, crop_size, crop_mode, crop_rng, out_img_path
                )
                out_w = min(crop_size, img_meta.get("width", crop_size))
                out_h = min(crop_size, img_meta.get("height", crop_size))
                # 如果原图小于 crop_size，不做填充，直接用原始尺寸
                if os.path.exists(out_img_path):
                    with Image.open(out_img_path) as im:
                        out_w, out_h = im.size
                anns_to_write = anns_after_crop
            else:
                dst_path = os.path.join(img_out_dir, fname)
                if not os.path.exists(src_path):
                    logger.warning("图像不存在，跳过：%s", src_path)
                    skipped += 1
                    continue
                shutil.copy2(src_path, dst_path)
                out_w = img_meta.get("width", 0)
                out_h = img_meta.get("height", 0)
                if out_w == 0 or out_h == 0:
                    with Image.open(dst_path) as im:
                        out_w, out_h = im.size
                anns_to_write = anns

            # 过滤掉裁剪后仍然过小的框
            anns_to_write = filter_small_boxes(anns_to_write, min_box_area)

            if not anns_to_write:
                skipped += 1
                continue

            yolo_lines = convert_to_yolo(anns_to_write, out_w, out_h, cat_id_to_yolo_idx)
            if not yolo_lines:
                skipped += 1
                continue

            lbl_path = os.path.join(lbl_out_dir, stem + ".txt")
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n")

            processed += 1

        logger.info("%s 集处理完成：%d 张写入，%d 张跳过", split_name, processed, skipped)

    # ── Step 12: 生成 data.yaml ──
    train_images_path = os.path.abspath(os.path.join(output_root, "train", "images"))
    val_images_path = os.path.abspath(os.path.join(output_root, "val", "images"))
    write_data_yaml(output_root, train_images_path, val_images_path, yolo_names)

    logger.info("✅ 数据准备完成！输出目录：%s", output_root)
    return data_yaml_path


# ──────────────────────────────────────────────
# 命令行入口
# ──────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="数据准备脚本：COCO -> YOLO 格式")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="配置文件路径（默认：config.yaml）",
    )
    args = parser.parse_args()

    config_path = args.config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_yaml = prepare_data(cfg)
    print(f"\n数据准备完成，data.yaml 路径：{data_yaml}")


if __name__ == "__main__":
    main()
