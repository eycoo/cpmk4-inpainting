"""Utilitas umum: seed deterministik, informasi perangkat, I/O citra, dan audit EXIF."""

from __future__ import annotations

import os
import platform
import random
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NRP_FRAME_PATTERN = re.compile(r"(?:^nrp[_-]|[_-]nrp$|[_-]frame$)", re.IGNORECASE)
MASK_FILE_PATTERN = re.compile(r"(?:^mask[_-]|[_-]mask$|^mask$)", re.IGNORECASE)

_EXIF_KEY_MAP = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}
_IMPORTANT_EXIF_FIELDS = (
    "Make",
    "Model",
    "DateTimeOriginal",
    "DateTime",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
    "Software",
)


def set_seed(seed: int = 42) -> None:
    """Tetapkan seed acak secara deterministik pada Python, NumPy, dan PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(preference: str = "auto") -> torch.device:
    """Pilih perangkat PyTorch berdasarkan preferensi ('auto', 'cuda', atau 'cpu')."""
    pref = preference.lower().strip()
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA diminta tetapi GPU tidak terdeteksi oleh PyTorch.")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cpu_name() -> str:
    """Nama CPU yang mudah dibaca (registry di Windows, /proc/cpuinfo di Linux)."""
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def get_device_info(device: torch.device) -> dict[str, Any]:
    """Kumpulkan spesifikasi perangkat keras dan versi pustaka untuk laporan benchmark."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": _cpu_name(),
        "opencv": cv2.__version__,
        "pytorch": torch.__version__,
        "active_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def load_image_rgb(path: Path, max_size: int | None = None) -> np.ndarray:
    """Muat citra RGB uint8 dengan koreksi orientasi EXIF dan downscale opsional."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        rgb = img.convert("RGB")
        if max_size and max_size > 0:
            w, h = rgb.size
            longest = max(w, h)
            if longest > max_size:
                scale = max_size / float(longest)
                new_w = max(16, int(round(w * scale)))
                new_h = max(16, int(round(h * scale)))
                rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def save_image_rgb(path: Path, image_rgb: np.ndarray) -> None:
    """Simpan array RGB uint8 ke file citra."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(image_rgb, 0, 255).astype(np.uint8), mode="RGB").save(path)


def inspect_exif(path: Path) -> dict[str, Any]:
    """Periksa kelengkapan metadata EXIF pada file foto asli."""
    result: dict[str, Any] = {
        "filename": path.name,
        "width": None,
        "height": None,
        "exif_tag_count": 0,
        "has_camera_info": False,
        "has_timestamp": False,
        "exif_intact": False,
        "Make": "",
        "Model": "",
        "DateTimeOriginal": "",
        "Software": "",
    }
    try:
        with Image.open(path) as img:
            result["width"], result["height"] = img.size
            raw_exif = img.getexif()
            parsed: dict[str, Any] = {}
            if raw_exif:
                for tag_id, val in raw_exif.items():
                    name = _EXIF_KEY_MAP.get(tag_id, str(tag_id))
                    parsed[name] = val
                # Read nested Exif IFD (DateTimeOriginal, ExposureTime, etc.)
                try:
                    ifd = raw_exif.get_ifd(0x8769)
                    for tag_id, val in ifd.items():
                        name = _EXIF_KEY_MAP.get(tag_id, str(tag_id))
                        parsed[name] = val
                except Exception:
                    pass

            result["exif_tag_count"] = len(parsed)
            for field in _IMPORTANT_EXIF_FIELDS:
                if field in parsed and field in result:
                    result[field] = str(parsed[field]).strip()

            result["has_camera_info"] = bool(result["Make"] or result["Model"])
            result["has_timestamp"] = bool(result["DateTimeOriginal"])
            result["exif_intact"] = result["has_camera_info"] and result["has_timestamp"]
    except Exception as exc:
        result["error"] = str(exc)
    return result


def is_nrp_frame(path: Path) -> bool:
    """Deteksi apakah file merupakan foto pendamping frame NRP (misal img_01_nrp.jpg)."""
    return bool(NRP_FRAME_PATTERN.search(path.stem))


def is_external_image(path: Path) -> bool:
    """Deteksi apakah file merupakan citra pembanding eksternal berawalan ext_."""
    return path.stem.lower().startswith("ext_")


def _strip_nrp_marker(stem: str) -> str:
    cleaned = re.sub(r"^nrp[_-]", "", stem, flags=re.IGNORECASE)
    cleaned = re.sub(r"[_-](?:nrp|frame)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower()


def discover_dataset(data_dir: Path) -> dict[str, Any]:
    """Temukan foto personal, pasangan frame NRP, dan foto eksternal di data_dir."""
    if not data_dir.exists():
        return {"personal": [], "external": [], "nrp_map": {}, "unpaired_nrp": []}

    all_images = sorted(
        p for p in data_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not MASK_FILE_PATTERN.search(p.stem)
    )

    nrp_candidates: dict[str, Path] = {}
    personal: list[Path] = []
    external: list[Path] = []

    for img_path in all_images:
        if is_external_image(img_path):
            external.append(img_path)
        elif is_nrp_frame(img_path):
            nrp_candidates[_strip_nrp_marker(img_path.stem)] = img_path
        else:
            personal.append(img_path)

    nrp_map: dict[str, Path | None] = {}
    used_keys: set[str] = set()
    for p in personal:
        key = p.stem.lower()
        if key in nrp_candidates:
            nrp_map[p.name] = nrp_candidates[key]
            used_keys.add(key)
        else:
            nrp_map[p.name] = None

    unpaired_nrp = [path for key, path in nrp_candidates.items() if key not in used_keys]
    return {
        "personal": personal,
        "external": external,
        "nrp_map": nrp_map,
        "unpaired_nrp": unpaired_nrp,
    }
