#!/usr/bin/env python3
"""兼容入口，保持 `python3 realtime_ast.py` 可用。"""

from realtime_asr import main


if __name__ == "__main__":
    raise SystemExit(main())
