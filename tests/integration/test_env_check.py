from pathlib import Path

import pytest

from synapse.diagnostics import run_env_check


def test_env_check_cpu(tmp_path: Path) -> None:
    ok, report = run_env_check("cpu", out_dir=tmp_path)
    assert ok, report["checks"]
    assert Path(report["report_path"]).is_file()
    assert set(report["matmul_tflops"]) == {"fp32", "bf16"}


@pytest.mark.gpu
def test_env_check_gpu(tmp_path: Path) -> None:
    ok, report = run_env_check("cuda", out_dir=tmp_path)
    names = {c["name"]: c["passed"] for c in report["checks"]}
    assert names == {"gpu_arch_supported": True, "deterministic_training": True}
    assert ok
