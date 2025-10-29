import os
import re
import math
import xml.etree.ElementTree as ET
from typing import List, Tuple, Optional

import cv2
import numpy as np
from copy import deepcopy


import cairosvg

# ------------------ 基础解析工具 ------------------

_FLOAT_RE = re.compile(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"
XLINK_NS = "http://www.w3.org/1999/xlink"

def _parse_float(s: str, default=None) -> Optional[float]:
    if s is None:
        return default
    m = _FLOAT_RE.search(s)
    if not m:
        return default
    try:
        return float(m.group(0))
    except Exception:
        return default

def _style_to_dict(style_str: str) -> dict:
    out = {}
    if not style_str:
        return out
    for pair in style_str.split(';'):
        if ':' in pair:
            k, v = pair.split(':', 1)
            out[k.strip().lower()] = v.strip()
    return out

def _get_attr_or_style(elem: ET.Element, key: str) -> Optional[str]:
    if key in elem.attrib:
        return elem.attrib.get(key)
    style_map = _style_to_dict(elem.attrib.get('style', ''))
    return style_map.get(key.lower())

def _local_tag(elem: ET.Element) -> str:
    return elem.tag.split('}')[-1] if isinstance(elem.tag, str) else elem.tag

def _parse_color_to_rgb255(s: Optional[str]) -> Optional[Tuple[int,int,int]]:
    if not s:
        return None
    v = s.strip().lower()
    if v in ('none', ''):
        return None
    if v == 'black':
        return (0,0,0)
    if v == 'white':
        return (255,255,255)
    if v.startswith('#'):
        hexv = v[1:]
        if len(hexv) == 3:
            r = int(hexv[0]*2, 16)
            g = int(hexv[1]*2, 16)
            b = int(hexv[2]*2, 16)
            return (r,g,b)
        if len(hexv) == 6:
            r = int(hexv[0:2], 16)
            g = int(hexv[2:4], 16)
            b = int(hexv[4:6], 16)
            return (r,g,b)
        return None
    if v.startswith('rgb'):
        nums = re.findall(r'[\d.]+', v)
        if len(nums) >= 3:
            r = float(nums[0]); g = float(nums[1]); b = float(nums[2])
            if r <= 1 and g <= 1 and b <= 1:
                r,g,b = int(round(r*255)), int(round(g*255)), int(round(b*255))
            else:
                r,g,b = int(round(r)), int(round(g)), int(round(b))
            return (max(0,min(255,r)), max(0,min(255,g)), max(0,min(255,b)))
    return None

def _path_has_only_one_M_one_L(d: str) -> bool:
    if not d:
        return False
    letters = re.findall(r'[A-Za-z]', d)
    if any(ch.upper() not in ('M','L') for ch in letters):
        return False
    cntM = sum(ch.upper()=='M' for ch in letters)
    cntL = sum(ch.upper()=='L' for ch in letters)
    return cntM==1 and cntL==1

def _extract_ML_points(d: str) -> Optional[Tuple[Tuple[float,float], Tuple[float,float]]]:
    tokens = re.findall(r'([MLml])\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', d or '')
    if len(tokens) != 2:
        return None
    (c0, x0s, y0s), (c1, x1s, y1s) = tokens
    x0 = float(x0s); y0 = float(y0s)
    p0 = (x0, y0)
    x1 = float(x1s); y1 = float(y1s)
    if c1.islower():  # 相对 L
        p1 = (p0[0] + x1, p0[1] + y1)
    else:
        p1 = (x1, y1)
    return p0, p1

def _is_h_or_v_line(p0: Tuple[float,float], p1: Tuple[float,float]) -> Optional[str]:
    if abs(p0[0]-p1[0]) < 1e-9:
        return 'V'
    if abs(p0[1]-p1[1]) < 1e-9:
        return 'H'
    return None

# ------------------ viewBox 映射 ------------------

def _read_viewbox(root: ET.Element) -> Tuple[float,float,float,float]:
    vb = root.attrib.get('viewBox') or root.attrib.get('viewbox')
    if vb:
        nums = [float(x) for x in re.findall(r'[+-]?\d+(?:\.\d+)?', vb)]
        if len(nums) == 4:
            return nums[0], nums[1], nums[2], nums[3]
    w = _parse_float(root.attrib.get('width'), 1.0)
    h = _parse_float(root.attrib.get('height'), 1.0)
    return 0.0, 0.0, (w if w and w>0 else 1.0), (h if h and h>0 else 1.0)

def _svg_to_pixel(x: float, y: float,
                  vb: Tuple[float,float,float,float],
                  out_size: int = 512) -> Tuple[int,int]:
    minx, miny, vw, vh = vb
    px = int(round((x - minx) / vw * out_size))
    py = int(round((y - miny) / vh * out_size))
    px = max(0, min(out_size-1, px))
    py = max(0, min(out_size-1, py))
    return px, py

# ------------------ 颜色匹配（严格等式） ------------------

def _color_match_sum_strict(patch_bgr: np.ndarray, target_rgb: Tuple[int,int,int], mul: int = 3) -> bool:
    """
    严格规则：
        sum_over_patch(R+G+B) == (R_path + G_path + B_path) * mul
    注意：3×3 patch 含 9 像素，如需精确乘 9，请把 mul=9 传入。
    """
    if patch_bgr.size == 0:
        return False
    patch_rgb = patch_bgr[..., ::-1].astype(np.int64)  # BGR->RGB
    s = int(patch_rgb.sum())
    tgt = int(sum(target_rgb)) * int(mul)
    return s == tgt

def process_svg_to_outdir(svg_path: str,
                          png_path_for_check: str,
                          out_dir: str,
                          img_size_px: int = 512,
                          segment_len: float = 10.0,
                          sample_n: int = 20,  # 采样点数
                          stroke_width_required: float = 0.1,
                          length_thresh: float = 32.0,
                          rect_size: float = 0.1) -> bool:

    os.makedirs(out_dir, exist_ok=True)
    if (not os.path.exists(svg_path)) or (not os.path.exists(png_path_for_check)):
        return False

    img = cv2.imread(png_path_for_check, cv2.IMREAD_COLOR)
    if img is None:
        return False
    if img.shape[0] != img_size_px or img.shape[1] != img_size_px:
        img = cv2.resize(img, (img_size_px, img_size_px), interpolation=cv2.INTER_AREA)

    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()
    except Exception:
        return False

    ET.register_namespace('', SVG_NS)
    ET.register_namespace('inkscape', INK_NS)
    ET.register_namespace('xlink', XLINK_NS)

    viewbox = _read_viewbox(root)

    # 只选各 1 条：chosen['V'] / chosen['H'] = (el, col, hv, points)
    chosen = {'V': None, 'H': None}

    base_name = os.path.splitext(os.path.basename(svg_path))[0]

    def sample_points_for_segment(hv_flag: str, cx0: float, cy0: float, offset: float) -> List[Tuple[float, float]]:
        """offset 沿“线段方向”平移，保证采样点在原 path 上；长边沿线方向"""
        pts = []
        step = segment_len / sample_n
        half = segment_len / 2.0
        if hv_flag == 'H':
            for i in range(sample_n):
                x = cx0 - half + offset + i * step
                y = cy0
                pts.append((x, y))
        else:  # 'V'
            for i in range(sample_n):
                y = cy0 - half + offset + i * step
                x = cx0
                pts.append((x, y))
        return pts

    def get_rects(points: List[Tuple[float, float]], hv_flag: str):
        """根据方向生成与渲染一致的小矩形包围盒"""
        rects = []
        long_edge = segment_len / sample_n
        half_thin = rect_size / 2.0
        half_long = long_edge / 2.0
        for x, y in points:
            if hv_flag == 'H':
                x0 = x - half_long; y0 = y - half_thin
                x1 = x + half_long; y1 = y + half_thin
            else:  # 'V'
                x0 = x - half_thin; y0 = y - half_long
                x1 = x + half_thin; y1 = y + half_long
            rects.append((x0, y0, x1, y1))
        return rects

    def is_overlap(a, b):
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        return not (ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1)

    # 扫描 path，挑出一条 V 和一条 H
    offsets = [-1, -2, -3, 0, 1, 2, 3]

    for el in root.iter():
        if _local_tag(el) != 'path':
            continue
        d = el.attrib.get('d', '')
        if not _path_has_only_one_M_one_L(d):
            continue
        pts = _extract_ML_points(d)
        if pts is None:
            continue
        p0, p1 = pts
        hv = _is_h_or_v_line(p0, p1)
        if hv not in ('H', 'V'):
            continue

        # 已经选过该方向就跳过
        if chosen[hv] is not None:
            continue

        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L <= length_thresh:
            continue

        sw = _parse_float(_get_attr_or_style(el, 'stroke-width'))
        if sw is None or abs(sw - stroke_width_required) > 1e-6:
            continue

        stroke = _get_attr_or_style(el, 'stroke')
        col = _parse_color_to_rgb255(stroke)
        if col is None:
            fill = _get_attr_or_style(el, 'fill')
            col = _parse_color_to_rgb255(fill)
        if col is None or col == (0, 0, 0):
            continue

        cx = (p0[0] + p1[0]) / 2.0
        cy = (p0[1] + p1[1]) / 2.0

        # 为该 path 选取一个不与“已选另一方向”发生冲突的采样段
        for off in offsets:
            vec_try = sample_points_for_segment(hv, cx, cy, off)
            new_rects = get_rects(vec_try, hv)

            overlap_found = False
            other_hv = 'V' if hv == 'H' else 'H'
            if chosen[other_hv] is not None:
                _, _, prev_hv, prev_points = chosen[other_hv]
                prev_rects = get_rects(prev_points, prev_hv)
                for ra in new_rects:
                    for rb in prev_rects:
                        if is_overlap(ra, rb):
                            overlap_found = True
                            break
                    if overlap_found:
                        break

            if not overlap_found:
                chosen[hv] = (el, col, hv, vec_try)
                break

        # 若两者都已选到，立即结束
        if chosen['V'] is not None and chosen['H'] is not None:
            break

    # 必须“一竖一横”都选到
    if chosen['V'] is None or chosen['H'] is None:
        return False

    # 生成矩形：严格按顺序 —— 先竖直，再水平
    half_thin = rect_size / 2.0
    long_edge = segment_len / sample_n

    for hv in ['V', 'H']:
        el, col, hv_flag, vec_points = chosen[hv]
        fill_str = f"rgb({col[0]},{col[1]},{col[2]})"
        root.append(deepcopy(el))  # 保留原 path 的副本（如不需要可移除）
        for (x, y) in vec_points:
            rect = ET.Element(f"{{{SVG_NS}}}rect")
            if hv_flag == 'H':
                # 水平：长边沿 x，短边（height）= rect_size
                rect.set('x', f"{x - long_edge/2.0:.6f}")
                rect.set('y', f"{y - half_thin:.6f}")
                rect.set('width', f"{long_edge:.6f}")
                rect.set('height', f"{rect_size:.6f}")
            else:  # 'V'
                # 竖直：长边沿 y，短边（width）= rect_size
                rect.set('x', f"{x - half_thin:.6f}")
                rect.set('y', f"{y - long_edge/2.0:.6f}")
                rect.set('width', f"{rect_size:.6f}")
                rect.set('height', f"{long_edge:.6f}")
            rect.set('fill', fill_str)
            rect.set('stroke', 'none')
            root.append(rect)

    out_svg = os.path.join(out_dir, base_name + ".svg")
    out_png = os.path.join(out_dir, base_name + ".png")
    tree.write(out_svg, encoding='utf-8', xml_declaration=True, method='xml')

    cairosvg.svg2png(url=out_svg, write_to=out_png,
                     output_width=img_size_px, output_height=img_size_px,
                     background_color='black', dpi=1024)

    return True


def process_folder_to_outdir(in_folder: str,
                             out_folder: str,
                             img_size_px: int = 512,
                             segment_len: float = 10.0,
                             sample_n: int = 10,
                             stroke_width_required: float = 0.1,
                             length_thresh: float = 32.0,
                             rect_size: float = 0.1
                             ) -> Tuple[int, int]:
    """
    遍历输入目录所有 .svg：
      - 使用输入目录中**同名 png**（用于颜色校验）；
      - 若匹配成功：将修改后的 SVG 副本 + 渲染出的 PNG **保存到 out_folder**；
      - 若不满足条件：跳过该文件（不在 out_folder 生成副本）。
    返回：(成功生成个数, 总 SVG 数)
    """
    os.makedirs(out_folder, exist_ok=True)
    svg_files = [f for f in os.listdir(in_folder) if f.lower().endswith(".svg")]
    total = len(svg_files)
    ok_cnt = 0
    for svg_name in svg_files:
        in_svg = os.path.join(in_folder, svg_name)
        in_png = os.path.splitext(in_svg)[0] + ".png"
        ok = process_svg_to_outdir(
            svg_path=in_svg,
            png_path_for_check=in_png,
            out_dir=out_folder,
            img_size_px=img_size_px,
            segment_len=segment_len,
            sample_n=sample_n,
            stroke_width_required=stroke_width_required,
            length_thresh=length_thresh,
            rect_size=rect_size,
        )
        ok_cnt += int(ok)
    return ok_cnt, total


if __name__ == "__main__":
    ok, total = process_folder_to_outdir(
        in_folder="/media/penglab/datac/zhutangguo/img_svg_test/",
        out_folder="/home/zhutangguo/PycharmProjects/svg_research/diffvg/SVG_rect_1*3/SVG_rect_1*3_320_40_test",
        img_size_px=1024,  # 输出 PNG 尺寸
        # segment_len=23.4375,  # 中段长度
        segment_len=35.15625,  # 中段长度
        sample_n=30,  # 采样点数
        stroke_width_required=0.1,
        length_thresh=40,
        rect_size=0.1,
    )
    print(f"成功导出的文件数：{ok}/{total}")
