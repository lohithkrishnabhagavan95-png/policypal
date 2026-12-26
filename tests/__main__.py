"""Run every test: python -m tests"""
import logging
import os
import tempfile

# Point all storage at a throwaway folder before anything reads these settings.
_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
for _name in ("DATA_DIR", "CHROMA_DIR", "LOG_DIR", "REPORT_DIR"):
    os.environ[_name] = os.path.join(_tmp.name, _name.lower())

from tests import test_api, test_graph  # noqa: E402

logging.disable(logging.CRITICAL)  # the failure tests log tracebacks on purpose
failed = 0
for module in (test_graph, test_api):
    for name, test in list(vars(module).items()):
        if name.startswith("test_"):
            try:
                test()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "-", type(exc).__name__, exc)
print(f"\n{failed} failed" if failed else "\nAll passed")
raise SystemExit(bool(failed))
