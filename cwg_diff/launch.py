"""Start the CLI from the project root, including hosts with an old system Python."""

import os
import sys


def launch(command):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_python = os.path.join(root, ".venv", "bin", "python")
    missing = sys.version_info < (3, 10)
    if not missing:
        from importlib.util import find_spec
        missing = any(find_spec(name) is None for name in ("torch", "numpy", "yaml"))
    if missing:
        if os.path.isfile(env_python) and not os.environ.get("CWG_DIFF_REEXEC"):
            os.environ["CWG_DIFF_REEXEC"] = "1"
            os.execv(env_python, [env_python] + sys.argv)
        raise SystemExit("Use Python 3.10+ and install requirements.txt in your environment.")
    os.chdir(root)
    from cwg_diff.cli import main
    main(command)
