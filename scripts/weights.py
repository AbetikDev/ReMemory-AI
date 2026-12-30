"""Fetch and check the weights of DISK + LightGlue and LaMa (TZ 11.2).

Usage:
    .venv/bin/python -m scripts.weights           # download what is missing, then check
    .venv/bin/python -m scripts.weights --check   # check only, works offline
"""

from __future__ import annotations

import argparse
import sys

from vision.weights import LAMA, WEIGHTS, is_intact, weights_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="DISK + LightGlue and LaMa weights")
    parser.add_argument("--check", action="store_true", help="only check, download nothing")
    args = parser.parse_args()
    try:
        import kornia.feature  # noqa: F401
        import torch
    except ImportError:
        print("Не встановлено torch і kornia: uv pip install -r requirements-dl.lock")
        return 1

    folder = weights_dir()
    failed = False
    for weight in (*WEIGHTS, LAMA):
        if not is_intact(weight) and not args.check:
            folder.mkdir(parents=True, exist_ok=True)
            print(f"Завантаження {weight.file_name}…")
            try:
                torch.hub.download_url_to_file(
                    weight.url, str(folder / weight.file_name), hash_prefix=weight.sha256
                )
            except (OSError, RuntimeError) as exc:
                print(f"  не вдалося: {exc}")
        ok = is_intact(weight)
        failed |= not ok
        print(f"{'OK   ' if ok else 'НЕМАЄ'} {folder / weight.file_name}")
    print("Ваги пошкоджені або відсутні." if failed else "Ваги готові, аналіз працює без мережі.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
