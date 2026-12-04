# `python -m unittest discover -s tests -t .` 로 실행할 때 src 를 import 경로에 넣는다.
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
