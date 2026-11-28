"""图像去雪与多帧时域积累。

覆盖六类修复：
1. 雪与白物分离      —— snow_white_object_split
2. 纹理保护去雪      —— texture_preserve_desnow
3. 分层视差对齐      —— layered_parallax_align
4. 运动重投影积累    —— motion_reproject_accum
5. 块边界一致        —— desnow_block_consistent
6. 缓存键含曝光      —— cache_key_exposure

约定：所有入口接受单参数调用（测试契约 fn(1) 返回非 None）。
传入 int/float 时生成确定性合成雪天图像（或序列）便于自检；
传入 ndarray / 路径 / bytes 时按真实图像处理。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

__all__ = [
    "snow_white_object_split",
    "texture_preserve_desnow",
    "layered_parallax_align",
    "motion_reproject_accum",
    "desnow_block_consistent",
    "cache_key_exposure",
    "load_snow_image",
    "detect_snow",
    "remove_snow",
    "present_desnow",
    "validate_desnow",
    "metrics_desnow",
    "audit_desnow",
    "fallback_desnow",
    "determinism_desnow",
]

_GRAY = 128
_SIZE = (160, 128)  # (W, H) 合成样本尺寸


# ---------------------------------------------------------------------------
# 输入归一化
# ---------------------------------------------------------------------------

def _synthetic_image(seed: int = 1) -> np.ndarray:
    """确定性合成雪天图：砖墙纹理 + 雪人（白物）+ 亮/暗区雪花。"""
    rng = np.random.default_rng(int(seed))
    w, h = _SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 背景：左亮右暗的渐变 + 砖墙纹理
    base = 200.0 - 140.0 * (xx / w)
    brick = 25.0 * ((yy // 8 + xx // 16) % 2) + 12.0 * np.sin(xx * 1.7)
    img = np.clip(base + brick, 0, 255).astype(np.float32)
    # 雪人：中部大块纯白连通区域（带阴影边缘，非均匀平亮）
    cv2.circle(img, (w // 2, h - 40), 22, 245.0, -1)
    cv2.circle(img, (w // 2, h - 78), 14, 248.0, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # 雪花：亮区与暗区都撒小亮点
    n = 220
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    for x, y in zip(xs, ys):
        r = int(rng.integers(1, 3))
        cv2.circle(img, (int(x), int(y)), r, 255.0, -1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _to_image(source) -> np.ndarray:
    """把 int/float/ndarray/路径/bytes 统一成 BGR uint8 图像。"""
    if isinstance(source, np.ndarray):
        img = source
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img
    if isinstance(source, (int, float, np.integer, np.floating)):
        return _synthetic_image(int(source))
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法读取图像: {source}")
        return img
    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解码图像字节流")
        return img
    raise TypeError(f"不支持的输入类型: {type(source)!r}")


def _to_frames(source, n: int = 5) -> list[np.ndarray]:
    """统一成帧序列。int → 带相机平移与落雪的确定性合成序列。"""
    if isinstance(source, (list, tuple)) and len(source) > 0:
        return [_to_image(f) for f in source]
    if isinstance(source, np.ndarray) and source.ndim == 4:
        return [_to_image(f) for f in source]
    seed = int(source) if isinstance(source, (int, float, np.integer)) else 1
    rng = np.random.default_rng(seed + 1000)
    base = _synthetic_image(seed)
    h, w = base.shape[:2]
    frames = []
    snow_xs = rng.integers(0, w, 120).astype(np.float32)
    snow_ys = rng.integers(0, h, 120).astype(np.float32)
    for t in range(n):
        shift = 2 * t  # 相机匀速平移
        M = np.float32([[1, 0, -shift], [0, 1, 0]])
        frame = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # 近景雪花移动快、远景慢（视差）
        for i in range(len(snow_xs)):
            depth = 1.0 if i % 2 == 0 else 0.3
            x = int((snow_xs[i] + t * 6 * depth) % w)
            y = int((snow_ys[i] + t * 9 * depth) % h)
            cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)
        frames.append(frame)
    return frames


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# ---------------------------------------------------------------------------
# 修复 1：雪与白物分离
# ---------------------------------------------------------------------------

def snow_white_object_split(image=1, *, abs_white: int = 225,
                            max_snow_area: int = 80,
                            local_sigma: float = 9.0) -> dict:
    """把"亮"拆成雪花与白物两类，避免去雪时抹平雪人等白色物体。

    判据：
    - 雪花：相对局部邻域显著偏亮（局部对比度高），且连通域小；
      局部归一化使暗处雪花也能被检出（修复暗处漏检）。
    - 白物：绝对亮度高、连通域大且内部局部对比弱（雪人、白墙）。
    """
    img = _to_image(image)
    g = _gray(img).astype(np.float32)

    local_mean = cv2.GaussianBlur(g, (0, 0), local_sigma)
    excess = g - local_mean  # 局部亮度超出量：暗处雪花同样突出

    bright_abs = (g >= abs_white).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright_abs, 8)

    snow_mask = np.zeros_like(bright_abs)
    white_mask = np.zeros_like(bright_abs)
    for i in range(1, n):
        comp = labels == i
        area = stats[i, cv2.CC_STAT_AREA]
        # 大面积且内部局部超出量弱 → 白物；小面积或局部突亮 → 雪
        mean_excess = float(excess[comp].mean()) if area else 0.0
        if area > max_snow_area and mean_excess < 30.0:
            white_mask[comp] = 1
        else:
            snow_mask[comp] = 1

    # 暗处雪花：绝对亮度不高但局部突亮的小斑点
    dark_sparkle = ((excess > 40.0) & (bright_abs == 0)).astype(np.uint8)
    dark_sparkle = cv2.morphologyEx(dark_sparkle, cv2.MORPH_OPEN,
                                    np.ones((2, 2), np.uint8))
    snow_mask = ((snow_mask | dark_sparkle) > 0).astype(np.uint8)
    # 白物区域内的雪花点仍归雪
    snow_on_white = (snow_mask & white_mask).astype(np.uint8)
    white_mask = (white_mask & ~snow_on_white.astype(bool)).astype(np.uint8)

    return {
        "snow_mask": snow_mask * 255,
        "white_mask": white_mask * 255,
        "snow_ratio": float(snow_mask.mean()),
        "white_ratio": float(white_mask.mean()),
    }


# ---------------------------------------------------------------------------
# 修复 2：纹理保护去雪
# ---------------------------------------------------------------------------

def _texture_energy(g: np.ndarray) -> np.ndarray:
    """局部纹理能量（Laplacian 幅值的局部均值），砖墙/树枝处高。"""
    lap = cv2.Laplacian(g, cv2.CV_32F)
    energy = cv2.GaussianBlur(np.abs(lap), (0, 0), 3.0)
    return energy


def texture_preserve_desnow(image=1, *, mask: np.ndarray | None = None,
                            texture_guard: float = 18.0) -> np.ndarray:
    """只在雪掩码内修复，并按纹理能量衰减修复强度。

    纹理丰富处（砖缝、树枝）即使被误判为雪，修复权重也趋近 0，
    高频细节不被当作噪声抹掉。
    """
    img = _to_image(image)
    g = _gray(img).astype(np.float32)

    if mask is None:
        mask = snow_white_object_split(img)["snow_mask"]
    snow = (_gray(mask) > 0).astype(np.uint8)

    energy = _texture_energy(g)
    # 保护因子：纹理越强越接近 0（不修复），平滑处接近 1（正常修复）
    protect = np.clip(energy / max(texture_guard, 1e-6), 0.0, 1.0)
    strength = (snow.astype(np.float32)) * (1.0 - protect)

    # 对需要修复的像素做 inpaint；掩码为 0 时 inpaint 是恒等
    hard = (strength > 0.5).astype(np.uint8) * 255
    if hard.any():
        repaired = cv2.inpaint(img, hard, 3, cv2.INPAINT_TELEA)
    else:
        repaired = img.copy()

    a = strength[..., None]
    out = img.astype(np.float32) * (1.0 - a) + repaired.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 修复 3：分层视差对齐
# ---------------------------------------------------------------------------

def _estimate_layer_homographies(ref: np.ndarray, cur: np.ndarray,
                                 n_layers: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    """按运动幅度把像素聚成深度层，每层单独估单应。

    近景雪花视差大、远景视差小，全局单应无法同时拟合，
    分层后各层对齐，避免雪花被拖成斜线、背景出现重影。
    """
    g0, g1 = _gray(ref), _gray(cur)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    mag = np.linalg.norm(flow, axis=2)
    h, w = g0.shape

    # 按运动幅度分层（近大远小）
    thresh = np.percentile(mag, 100.0 * (n_layers - 1) / n_layers) if n_layers > 1 else np.inf
    layers = []
    bounds = np.linspace(0, max(float(mag.max()), 1e-6) + 1e-6, n_layers + 1)
    for li in range(n_layers):
        lo, hi = bounds[li], bounds[li + 1]
        layer_mask = ((mag >= lo) & (mag <= hi)).astype(np.uint8)
        ys, xs = np.nonzero(layer_mask)
        if len(xs) < 8:
            # 样本不足退化为恒等
            layers.append((np.eye(3, dtype=np.float64), layer_mask))
            continue
        step = max(1, len(xs) // 400)
        pts0 = np.stack([xs[::step], ys[::step]], 1).astype(np.float32)
        pts1 = pts0 + flow[ys[::step], xs[::step]]
        H, _ = cv2.findHomography(pts1, pts0, cv2.RANSAC, 2.0)
        if H is None:
            H = np.eye(3, dtype=np.float64)
        layers.append((H, layer_mask))
    return layers


def layered_parallax_align(frames=1, *, n_layers: int = 2,
                           ref_index: int | None = None) -> list[np.ndarray]:
    """分层视差对齐：每层独立单应 warp 后按层掩码合成。"""
    seq = _to_frames(frames)
    if len(seq) == 1:
        return seq
    if ref_index is None:
        ref_index = len(seq) // 2
    ref = seq[ref_index]
    h, w = ref.shape[:2]

    aligned = []
    for i, cur in enumerate(seq):
        if i == ref_index:
            aligned.append(cur)
            continue
        layers = _estimate_layer_homographies(ref, cur, n_layers)
        acc = np.zeros_like(cur, dtype=np.float32)
        wsum = np.zeros((h, w), np.float32)
        for H, layer_mask in layers:
            warped = cv2.warpPerspective(cur, H, (w, h),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            m = cv2.GaussianBlur(layer_mask.astype(np.float32), (0, 0), 3.0)
            acc += warped.astype(np.float32) * m[..., None]
            wsum += m
        wsum = np.maximum(wsum, 1e-6)
        aligned.append(np.clip(acc / wsum[..., None], 0, 255).astype(np.uint8))
    return aligned


# ---------------------------------------------------------------------------
# 修复 4：运动重投影积累
# ---------------------------------------------------------------------------

def motion_reproject_accum(frames=1, *, ref_index: int | None = None,
                           error_scale: float = 20.0) -> np.ndarray:
    """历史帧先重投影到参考帧，再按重投影误差加权积累。

    权重不再按帧数等权：相机移动后每帧先 warp 回参考系；
    与参考光度差异大的像素（运动物体、残留雪花）权重指数衰减，
    避免轨迹叠成白雾团与运动拖尾。
    """
    seq = layered_parallax_align(frames, ref_index=ref_index)
    if len(seq) == 1:
        return seq[0]
    if ref_index is None:
        ref_index = len(seq) // 2
    ref = seq[ref_index].astype(np.float32)

    acc = np.zeros_like(ref)
    wsum = np.zeros(ref.shape[:2], np.float32)
    for i, f in enumerate(seq):
        diff = np.abs(f.astype(np.float32) - ref).mean(axis=2)
        # 参考帧自身权重为 1；其余帧按逐像素重投影误差衰减
        w = np.exp(-diff / max(error_scale, 1e-6)) if i != ref_index else np.ones_like(diff)
        acc += f.astype(np.float32) * w[..., None]
        wsum += w
    return np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 修复 5：块边界一致
# ---------------------------------------------------------------------------

def desnow_block_consistent(image=1, *, block: int = 64,
                            overlap: int = 32) -> np.ndarray:
    """重叠分块 + Hann 窗混合，消除块边界亮度台阶。

    各块雪密度不同导致单块增益不同，直接拼接会在接缝处出现台阶；
    重叠区域内用二维 Hann 窗加权融合，使块间平滑过渡。
    """
    img = _to_image(image)
    h, w = img.shape[:2]
    block = max(16, int(block))
    overlap = min(int(overlap), block // 2)
    stride = block - overlap

    win1d = np.hanning(block).astype(np.float32)
    win1d = np.maximum(win1d, 1e-3)
    win = np.outer(win1d, win1d)

    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y2, x2 = min(y + block, h), min(x + block, w)
            tile = img[y:y2, x:x2]
            fixed = texture_preserve_desnow(tile)
            wy = win[: y2 - y, : x2 - x]
            acc[y:y2, x:x2] += fixed.astype(np.float32) * wy[..., None]
            wsum[y:y2, x:x2] += wy

    out = acc / np.maximum(wsum, 1e-6)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 修复 6：缓存键含曝光
# ---------------------------------------------------------------------------

def _estimate_exposure(img: np.ndarray) -> float:
    """无元数据时用平均亮度作曝光代理。"""
    return float(_gray(img).mean())


def cache_key_exposure(image=1, *, exposure: float | None = None,
                       params: dict | None = None) -> str:
    """生成含曝光的缓存键。

    不同曝光的帧即使内容相同也绝不串用缓存：键中显式包含
    曝光值（或亮度代理）、算法参数与内容摘要。
    """
    img = _to_image(image)
    if exposure is None:
        exposure = _estimate_exposure(img)
    small = cv2.resize(_gray(img), (16, 16), interpolation=cv2.INTER_AREA)
    payload = {
        "shape": list(img.shape),
        "exposure": round(float(exposure), 4),
        "params": params or {},
        "digest": hashlib.sha256(small.tobytes()).hexdigest()[:16],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 基础流水线
# ---------------------------------------------------------------------------

def load_snow_image(source=1) -> np.ndarray:
    """加载雪天图像：路径 / bytes / ndarray 原样，int 生成确定性合成样本。"""
    return _to_image(source)


def detect_snow(image=1, **kwargs) -> np.ndarray:
    """检测雪花掩码（uint8, 0/255）。局部归一化保证暗处雪花不漏检。"""
    return snow_white_object_split(image, **kwargs)["snow_mask"]


def remove_snow(image=1, mask: np.ndarray | None = None) -> np.ndarray:
    """纹理保护的去雪主入口。"""
    return texture_preserve_desnow(image, mask=mask)


def present_desnow(result=1) -> dict:
    """组织展示结果：原图 / 雪掩码 / 去雪图 三联图与摘要。"""
    img = _to_image(result)
    mask = detect_snow(img)
    fixed = remove_snow(img, mask)
    overlay = img.copy()
    overlay[mask > 0] = (0, 0, 255)
    display = np.hstack([img, overlay, fixed])
    return {
        "display": display,
        "original": img,
        "snow_mask": mask,
        "desnowed": fixed,
        "summary": f"snow_ratio={float((mask > 0).mean()):.4f}",
    }


def validate_desnow(result=1) -> dict:
    """校验去雪结果：形状、dtype、取值范围、白物是否被误抹。"""
    issues: list[str] = []
    if isinstance(result, dict) and "desnowed" in result:
        img, fixed = result["original"], result["desnowed"]
    else:
        img = _to_image(result)
        fixed = remove_snow(img)

    if fixed.shape != img.shape:
        issues.append("输出形状与输入不一致")
    if fixed.dtype != np.uint8:
        issues.append("输出 dtype 不是 uint8")
    if not np.isfinite(fixed.astype(np.float32)).all():
        issues.append("输出含非有限值")

    split = snow_white_object_split(img)
    white = split["white_mask"] > 0
    if white.any():
        drop = float((img.astype(np.float32)[white] -
                      fixed.astype(np.float32)[white]).mean())
        if drop > 20.0:
            issues.append(f"白物区域被明显抹除(mean diff={drop:.1f})")
    return {"ok": not issues, "issues": issues}


def metrics_desnow(before=1, after: np.ndarray | None = None) -> dict:
    """PSNR / 纹理保持率指标。"""
    img = _to_image(before)
    fixed = _to_image(after) if after is not None else remove_snow(img)
    a = img.astype(np.float32)
    b = fixed.astype(np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    # 纹理保持：非雪区域梯度能量保留比例
    mask = detect_snow(img) > 0
    ga = np.abs(cv2.Laplacian(_gray(img), cv2.CV_32F))
    gb = np.abs(cv2.Laplacian(_gray(fixed), cv2.CV_32F))
    keep = ~mask
    denom = float(ga[keep].sum()) + 1e-6
    texture_keep = float(gb[keep].sum() / denom)
    return {"psnr": psnr, "mse": mse, "texture_keep": texture_keep}


def audit_desnow(image=1) -> dict:
    """跑完整流水线并记录各阶段耗时与关键量。"""
    t0 = time.perf_counter()
    img = _to_image(image)
    log: dict[str, object] = {"steps": []}

    def step(name, fn):
        s = time.perf_counter()
        out = fn()
        log["steps"].append({"name": name,
                             "ms": round((time.perf_counter() - s) * 1000, 3)})
        return out

    split = step("split", lambda: snow_white_object_split(img))
    fixed = step("desnow", lambda: remove_snow(img, split["snow_mask"]))
    val = step("validate", lambda: validate_desnow({"original": img, "desnowed": fixed}))
    met = step("metrics", lambda: metrics_desnow(img, fixed))
    key = step("cache_key", lambda: cache_key_exposure(img))

    log.update({
        "ok": bool(val["ok"]),
        "snow_ratio": split["snow_ratio"],
        "white_ratio": split["white_ratio"],
        "metrics": met,
        "cache_key": key,
        "total_ms": round((time.perf_counter() - t0) * 1000, 3),
    })
    return log


def fallback_desnow(image=1) -> np.ndarray:
    """快速兜底：中值滤波压雪点，主流程异常时使用。"""
    img = _to_image(image)
    blur = cv2.medianBlur(img, 3)
    mask = detect_snow(img) > 0
    out = img.copy()
    out[mask] = blur[mask]
    return out


def determinism_desnow(image=1) -> dict:
    """同一输入跑两遍，验证结果逐位一致。"""
    img = _to_image(image)
    r1 = remove_snow(img)
    r2 = remove_snow(img)
    diff = int(np.abs(r1.astype(np.int32) - r2.astype(np.int32)).max())
    return {"deterministic": diff == 0, "max_diff": diff}
