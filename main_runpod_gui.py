#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E.S.I.S Plan A - Versi GUI Monitor (2 Kamera Serentak)
Entrypoint khusus mode GUI interaktif (OpenCV Display Window + Kontrol Keyboard).
"""

import sys
import main_runpod


def run():
    if "--cli" not in sys.argv and "--gui" not in sys.argv:
        sys.argv.append("--gui")
    main_runpod.main()


if __name__ == "__main__":
    run()
