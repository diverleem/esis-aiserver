#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E.S.I.S Plan A - Versi CLI / Headless Terminal (2 Kamera Serentak)
Entrypoint khusus mode CLI terminal ringan (siap untuk RunPod Cloud GPU & server tanpa display).
"""

import sys
import main_runpod


def run():
    if "--gui" not in sys.argv and "--cli" not in sys.argv and "--headless" not in sys.argv:
        sys.argv.append("--cli")
    main_runpod.main()


if __name__ == "__main__":
    run()
