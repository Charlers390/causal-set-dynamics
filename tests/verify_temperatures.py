"""Check the temperature labels against the actual grid and the reference data."""
import json
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "studies" / "Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory" / "code"))
import verify_quantization_interacting_qft_and_kms as spectral

ref = root / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/reference/cert_quantization_interacting_qft_and_kms.json"
record = json.loads(ref.read_text(encoding="utf-8"))
pole = record["hermitian_and_symbolic"]
_, _, q, a0 = spectral.solve_L6_star()
result = spectral.verify_sj_fdt_dyson_largeN_and_kms(q, a0, pole["s1"], pole["Z1"])
for T in (80, 100):
    field = f"kms_I_K_over_T2_at_T{T}"
    idx, = [j for j, t in enumerate(result["T_vals"]) if t == T]
    assert result[field] == result["I_K_over_T2"][idx]
    assert math.isclose(result[field], record["quantization_interacting_kms"][field],
                        rel_tol=1e-7, abs_tol=1e-9)
    print(T, result[field])
assert result["kms_I_K_over_T2_at_T80"] != result["kms_I_K_over_T2_at_T100"]
print("Temperature labels PASS")
