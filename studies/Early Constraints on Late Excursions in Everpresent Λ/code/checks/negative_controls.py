"""Negative controls for certificate validation and tilted path weights."""
from pathlib import Path
import json
import math
import sys
from tempfile import TemporaryDirectory

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
import verify_all as audit
from simulations import distance_screen as sim


def negative_controls():
    original = audit.DATA_DIR
    with TemporaryDirectory() as tmp:
        try:
            audit.DATA_DIR = Path(tmp)
            for name, key in [('reference_cone.json', 'p_i'), ('fixed_memory_bounds.json', 'divisor')]:
                for filename in ('reference_cone.json', 'fixed_memory_bounds.json'):
                    (audit.DATA_DIR / filename).write_bytes((original / filename).read_bytes())
                target = audit.DATA_DIR / name
                row = json.loads(target.read_bytes())
                row[key] += 1
                bad = json.dumps(row).encode()
                target.write_bytes(bad)
                try:
                    audit.check_saved()
                except AssertionError as exc:
                    assert str(exc) == name + '.' + key, str(exc)
                else:
                    raise AssertionError('Damaged file accepted: ' + name)
                assert target.read_bytes() == bad
                print('Rejected without rewriting:', name, key)
        finally:
            audit.DATA_DIR = original


class Replay:
    def __init__(self, draws):
        self.stream = iter(draws)

    def standard_normal(self, n):
        z = next(self.stream)
        assert z.shape == (n,)
        return z.copy()


def check_invalid_histories():
    u = np.linspace(-math.log(10001.),0.,400)
    matter = np.full(3,.143)
    baryons = np.full(3,.02237)
    draws = np.zeros((len(u),3))
    draws[0,0] = -20.
    draws[1,1] = -1000.
    for mode, tau in (("M1_Sorkin",2.),("M2_OU",4.)):
        for second in (False,True):
            h, ok, fraction, _, vol = sim.simulate_coupled_batch(
                u,matter,baryons,.1,tau,mode,Replay(draws),
                conditional_endpoint=second,return_volume=True)
            np.testing.assert_array_equal(ok,[False,False,True])
            assert np.isnan(h[0]).all() and np.isfinite(h[1,0]) and np.isnan(h[1,1:]).all()
            assert np.isnan(fraction[:2]).all() and np.isnan(vol[:2]).all()
            good = sim.compute_screen_observables(u,h[ok],matter[ok],baryons[ok])
            assert np.isfinite(good["chi2_total"]).all()
            try:
                sim.compute_screen_observables(u,h,matter,baryons)
            except ValueError as exc:
                assert "completed expanding histories" in str(exc)
                print("Rejected unfiltered failed histories",mode,second)
            else:
                raise AssertionError("A failed history received a score")
    for bad in (baryons, np.array([np.nan]), np.array([.15])):
        try:
            sim.compute_screen_observables(u,h[ok],matter[ok],bad)
        except ValueError as exc:
            assert "densit" in str(exc)
            print("Rejected inconsistent density input",bad)
        else:
            raise AssertionError("Inconsistent densities accepted")


def check_tilt():
    u = np.linspace(-math.log(10001.), 0., 400)
    mu = .1
    mask = u >= -math.log(11.)
    x = np.random.default_rng(74193).standard_normal((len(u), 32))
    shifted = x.copy()
    shifted[mask] += mu
    # Include paths that fail before receiving any shifted draws.
    x[0, 0] = shifted[0, 0] = -10.
    base = (u, np.full(32, .143), np.full(32, .02237), .06, 4., 'M2_OU')
    for mode in (False, True):
        h, ok, omega, logw = sim.simulate_coupled_batch(
            *base, Replay(x), tilt_mu=mu, conditional_endpoint=mode)
        ref = sim.simulate_coupled_batch(
            *base, Replay(shifted), conditional_endpoint=mode)
        assert ok.any() and not ok[0] and logw[0] == 0
        for observed, expected in zip((h, ok, omega), ref[:3]):
            np.testing.assert_array_equal(observed, expected)
        z = shifted[mask][:, ok]
        logratio = .5 * ((z-mu)**2 - z**2).sum(axis=0)
        np.testing.assert_allclose(logw[ok], logratio, rtol=0., atol=2e-13)
        print('Shifted path replay and log density ratio passed:', mode, int(ok.sum()))


def check_refinement():
    data = json.loads((audit.DATA_DIR / "grid_refinement.json").read_bytes())
    from copy import deepcopy
    audit.check_refinement(data)
    for group, key, reason in [("volume","rows","refined counts"),("volume","changes","paired changes"),
                               ("scale","both_completed","shared completions")]:
        changed = deepcopy(data)
        if group == "volume":
            row = next(x for x in changed[group] if x["tau"]==1 and x["alpha"]==.06)
            if key=="rows":
                row[key][1]["counts"][2] += 1
            else:
                row[key][0]["loss"] += 1
        else:
            next(x for x in changed[group] if x["tau"]==4 and x["nodes"]==3200)[key] += 1
        with np.testing.assert_raises_regex(AssertionError,reason):
            audit.check_refinement(changed)
        print("Rejected changed",reason)


def check_bridge_overlap():
    original = audit.DATA_DIR
    with TemporaryDirectory() as tmp:
        try:
            audit.DATA_DIR = Path(tmp)
            for name in ("volume_clock.json","grid_refinement.json"):
                (audit.DATA_DIR/name).write_bytes((original/name).read_bytes())
            path = audit.DATA_DIR/"grid_refinement.json"
            for field in ("bridge_mean","bridge_se","discord_vs_fine"):
                data = json.loads((original/path.name).read_bytes())
                data["volume"][0]["rows"][0][field] += 1 if field=="discord_vs_fine" else 1e-6
                path.write_text(json.dumps(data),encoding="utf8")
                try:
                    audit.check_grids()
                except AssertionError as err:
                    assert str(err)==("paired discordance" if field=="discord_vs_fine" else field)
                    print("Rejected inconsistent reference-grid statistic:",field)
                else:
                    raise AssertionError("Altered bridge statistic accepted")
        finally:
            audit.DATA_DIR = original


def check_caps():
    from certificates import check_printed_bounds as verifier
    rows = verifier.results()
    verifier.checked_numbers(rows)
    for i in range(2):
        for j in range(4):
            changed = [list(row) for row in rows]
            changed[i][j] -= 1
            with np.testing.assert_raises(AssertionError):
                verifier.checked_numbers(changed)
            print("Rejected changed numerator", i, j)


def check_memory_table():
    from copy import deepcopy
    from certificates import fixed_memory_integer as verifier
    text = (audit.ROOT/"reference/table_values.txt").read_text(encoding="utf8")
    saved = json.loads((audit.DATA_DIR / "fixed_memory_bounds.json").read_bytes())
    rows = verifier.compute()
    verifier.check_outputs(rows, text, saved)

    def reject(source, data, why):
        try:
            verifier.check_outputs(rows, source, data)
        except AssertionError as err:
            assert str(err) == why, (why, err)
            print("Rejected fixed-memory change:", why)
        else:
            raise AssertionError("Accepted altered " + why)

    for old, new, why in [
        ("Relaxed ($z=10^6, r=0.4$)", "Relaxed ($z=10^7, r=0.4$)", "memory regime"),
        (r"3.25\times 10^{-38}", r"3.24\times 10^{-38}", "memory rounding"),
        (r"3.25\times 10^{-38}", r"3.26\times 10^{-38}", "memory rounding"),
    ]:
        assert old in text
        reject(text.replace(old,new,1), saved, why)
    for field, why in [("fixed_tau","memory numerator"),("worst_cell_index","memory cell"),
                       ("uniform_tau","auxiliary numerator"),("D_upper","memory metadata")]:
        data = deepcopy(saved)
        row = data["baseline"]
        if isinstance(row[field], dict):
            row[field]["1"] -= 1
        else:
            row[field] = 0
        reject(text, data, why)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    from certificates import one_sided_integer as cert
    data = cert.load(audit.DATA_DIR/"distances_scaled.json")
    cert.verify(data)
    name = "extreme_fm099_Oreq050_z1e9"
    data["sensitivity_bounds"][name]["parameters"]["L_tot_deterministic_iv_upper"] = cert.Q("167.2544838580469")
    try:
        cert.verify(data)
    except AssertionError as err:
        assert str(err) == name
        print("Rejected inward-rounded time window:", name)
    else:
        raise AssertionError("Accepted inward-rounded time window")
    check_bridge_overlap()
    # Three disjoint singleton sets cannot fit on two eligible paths.
    # Every pair is separately feasible and the three distances form a triangle.
    audit.check_three_arrivals(3, (1,1,1), (0,0,0))
    try:
        audit.check_three_arrivals(2, (1,1,1), (0,0,0))
    except AssertionError as exc:
        assert str(exc)=="infeasible arrival triples"
        print("Rejected impossible triple of arrival sets")
    else:
        raise AssertionError("Accepted impossible triple")
    check_refinement()
    check_tilt()
    check_invalid_histories()
    negative_controls()
    check_caps()
    check_memory_table()
