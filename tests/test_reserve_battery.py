import datetime as dt

import eaopack as eao
import numpy as np
import pandas as pd
import pytest

from eaopack.assets import ReserveBattery

T, TOL = 48, 1e-4
CAP, SIZE, EFF = 10.0, 20.0, 0.95


def run(pf=30.0, pp=10.0, pn=5.0, start=10.0, fcr_hours=0.25, fcr_volume=None, **kw):
    power, fcr, pos, neg = (eao.assets.Node(n)
                            for n in ("power", "fcr", "srl_pos", "srl_neg"))
    bat = ReserveBattery("bat", power, node_fcr=fcr, node_srl_pos=pos,
                         node_srl_neg=neg, fcr_hours=fcr_hours, size=SIZE,
                         cap_in=CAP, cap_out=CAP, eff_in=EFF, eff_out=EFF,
                         start_level=start, end_level=start, **kw)
    assets = [bat, eao.assets.SimpleContract(
        name="market", nodes=power, price="power", min_cap=-100, max_cap=100)]
    assets += [eao.assets.SimpleContract(
        name="sale_" + n.name, nodes=n, price=n.name, min_cap=-1000,
        max_cap=0, freq="4h") for n in (fcr, pos, neg)]
    if fcr_volume is not None:      # fix the FCR volume
        assets[2].min_cap = assets[2].max_cap = -fcr_volume
    portf = eao.portfolio.Portfolio(assets)
    t0 = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(t0, t0 + dt.timedelta(hours=T), freq="h")
    h = np.arange(T)
    prices = {"power": 85 + 40 * np.sin(2 * np.pi * (h - 8) / 24),
              "fcr": np.full(T, pf), "srl_pos": np.full(T, pp),
              "srl_neg": np.full(T, pn)}
    op = portf.setup_optim_problem(prices, tg)
    res = op.optimize()
    assert not isinstance(res, str), res
    d = eao.io.extract_output(portf, op, res, prices)["dispatch"]
    x = d.filter(regex=r"^bat \(power\)").sum(axis=1).to_numpy()
    r = {n: d[f"bat ({n})"].to_numpy() for n in ("fcr", "srl_pos", "srl_neg")}
    return x, r, bat.fill_level(op, res)


@pytest.mark.parametrize("fcr_price", [0.0, 30.0, 500.0])
def test_power_and_soc_limits(fcr_price):
    x, r, soc = run(pf=fcr_price)
    up = r["fcr"] + r["srl_pos"]
    down = r["fcr"] + r["srl_neg"]
    assert np.all(x + up <= CAP + TOL) and np.all(x - down >= -CAP - TOL)
    e_up = (0.25 * r["fcr"] + 1.0 * r["srl_pos"]) / EFF
    e_down = (0.25 * r["fcr"] + 1.0 * r["srl_neg"]) * EFF
    for level in (soc, np.r_[10.0, soc[:-1]]):       # end and start of step
        assert np.all(level >= e_up - TOL)
        assert np.all(level <= SIZE - e_down + TOL)
    for series in r.values():                        # 4h products
        blocks = series.reshape(-1, 4)
        assert np.allclose(blocks, blocks[:, :1], atol=TOL)


def test_high_fcr_price_gives_full_fcr():
    x, r, _ = run(pf=10_000, pp=0, pn=0)
    assert np.allclose(r["fcr"], CAP, atol=TOL)
    assert np.allclose(x, 0, atol=TOL)


def test_long_fcr_duration_limits_offer():
    # 2h per MW. First block starts with 10 MWh; later blocks may shift the level,
    # but energy needed up plus room needed down must fit into the battery
    _, r, _ = run(pf=10_000, pp=0, pn=0, fcr_hours=2.0)
    assert np.allclose(r["fcr"][:4], 10 * EFF / 2, atol=TOL)
    assert r["fcr"].max() <= SIZE / (2 * (1 / EFF + EFF)) + TOL


def test_empty_battery_cannot_offer_fcr_in_first_block():
    _, r, _ = run(pf=10_000, pp=0, pn=0, start=0.0)
    assert np.allclose(r["fcr"][:4], 0, atol=TOL)


def test_battery_min_and_max_level_are_respected():
    _, r, soc = run(pf=10_000, pp=0, pn=0, min_level=9.0, max_level=11.0)
    assert np.all(soc >= 9 - TOL) and np.all(soc <= 11 + TOL)
    assert r["fcr"][:4].max() <= (10 - 9) * EFF / 0.25 + TOL
    assert r["fcr"].max() <= (11 - 9) / (0.25 * (1 / EFF + EFF)) + TOL


def test_without_reserve_nodes_it_is_a_plain_battery():
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=8), freq="h")
    kw = dict(size=SIZE, cap_in=CAP, cap_out=CAP, eff_in=EFF, eff_out=EFF)
    node = eao.assets.Node("power")
    a = ReserveBattery("bat", node, **kw).setup_optim_problem({}, tg)
    b = eao.assets.Battery("bat", node, **kw).setup_optim_problem({}, tg)
    assert np.allclose(a.l, b.l) and np.allclose(a.u, b.u)
    assert a.A.shape == b.A.shape and a.cType == b.cType


@pytest.mark.parametrize("share", [0.0, 0.5, 0.8, 1.0])
def test_max_share_reserve(share):
    _, r, _ = run(pf=10_000, pp=0, pn=0, max_share_reserve=share)
    assert r["fcr"].max() <= share * CAP + TOL
    assert np.allclose(r["fcr"], share * CAP, atol=TOL)


def test_max_share_reserve_out_of_range():
    with pytest.raises(AssertionError):
        run(max_share_reserve=1.2)


@pytest.mark.parametrize("share", [0.5, 0.8, 1.0])
@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_fcr_blocks_power_linearly(share, fraction):
    x, r, _ = run(pp=0, pn=0, max_share_reserve=share, fcr_volume=fraction * share * CAP)
    assert np.allclose(r["fcr"], fraction * share * CAP, atol=TOL)
    assert np.abs(x).max() == pytest.approx((1 - fraction) * CAP, abs=1e-3)


def test_all_reserve_products_block_power():
    x, r, _ = run(max_share_reserve=0.8)
    up, down = r["fcr"] + r["srl_pos"], r["fcr"] + r["srl_neg"]
    assert np.all(x + up / 0.8 <= CAP + TOL) and np.all(-x + down / 0.8 <= CAP + TOL)
    assert up.max() <= 8 + TOL and down.max() <= 8 + TOL


def test_serialization_round_trip():
    power, fcr = eao.assets.Node("power"), eao.assets.Node("fcr")
    bat = ReserveBattery("bat", power, node_fcr=fcr, max_share_reserve=0.8,
                         size=SIZE, cap_in=CAP, cap_out=CAP, eff_in=EFF)
    new = eao.serialization.from_json(eao.serialization.to_json(bat))
    assert (new.size, new.cap_in, new.eff_in, new.max_share_reserve) == (SIZE, CAP, EFF, 0.8)
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=8), freq="h")
    a, b = bat.setup_optim_problem({}, tg), new.setup_optim_problem({}, tg)
    assert np.allclose(a.A.toarray(), b.A.toarray()) and np.allclose(a.u, b.u)


def test_extract_output_charge_is_zero_without_energy():
    power, fcr = eao.assets.Node("power"), eao.assets.Node("fcr")
    bat = ReserveBattery("bat", power, node_fcr=fcr, size=SIZE, cap_in=CAP,
                         cap_out=CAP, start_level=10, end_level=10)
    sale = eao.assets.SimpleContract(name="sale", nodes=fcr, price="fcr",
                                     min_cap=-100, max_cap=0, freq="4h")
    portf = eao.portfolio.Portfolio([bat, sale])
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=8), freq="h")
    prices = {"fcr": np.full(8, 10.0)}
    op = portf.setup_optim_problem(prices, tg)
    out = eao.io.extract_output(portf, op, op.optimize(), prices)
    assert out["dispatch"]["bat (fcr)"].min() > CAP - TOL
    iv = out["internal_variables"][["bat_charge", "bat_discharge"]].astype(float)
    assert np.allclose(iv, 0, atol=TOL)


def levels(kind, values, tg_times):
    """the same limit as str (price key) or dict"""
    if kind == "str":
        return "lim", {"lim": values}
    end = tg_times[1:].append(pd.DatetimeIndex([tg_times[-1] + pd.Timedelta("1h")]))
    return {"start": tg_times.to_pydatetime(), "end": end.to_pydatetime(),
            "values": values}, {}


def run_levels(min_level=None, max_level=None, data=None, pf=30.0, reserve=True):
    power, fcr = eao.assets.Node("power"), eao.assets.Node("fcr")
    bat = ReserveBattery("bat", power, node_fcr=fcr if reserve else None,
                         size=SIZE, cap_in=CAP, cap_out=CAP, eff_in=EFF,
                         eff_out=EFF, start_level=10, end_level=10,
                         min_level=min_level, max_level=max_level)
    assets = [bat, eao.assets.SimpleContract(
        name="market", nodes=power, price="power", min_cap=-100, max_cap=100)]
    if reserve:
        assets.append(eao.assets.SimpleContract(
            name="sale", nodes=fcr, price="fcr", min_cap=-100, max_cap=0, freq="4h"))
    portf = eao.portfolio.Portfolio(assets)
    t0 = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(t0, t0 + dt.timedelta(hours=T), freq="h")
    h = np.arange(T)
    prices = {"power": 85 + 40 * np.sin(2 * np.pi * (h - 8) / 24),
              "fcr": np.full(T, pf), **(data or {})}
    op = portf.setup_optim_problem(prices, tg)
    res = op.optimize()
    assert not isinstance(res, str), res
    d = eao.io.extract_output(portf, op, res, prices)["dispatch"]
    r = d["bat (fcr)"].to_numpy() if reserve else np.zeros(T)
    return res.value, r, bat.fill_level(op, res)


TIMES = pd.date_range("2027-01-04", periods=T, freq="h")
LOW = np.where(np.arange(T) // 12 % 2, 6.0, 1.0)    # steps every 12h
HIGH = np.where(np.arange(T) // 12 % 2, 18.0, 14.0)


@pytest.mark.parametrize("kind", ["str", "dict"])
def test_time_dependent_levels(kind):
    if kind == "str":
        lo, hi, data = "lo", "hi", {"lo": LOW, "hi": HIGH}
    else:
        lo, hi, data = levels(kind, LOW, TIMES)[0], levels(kind, HIGH, TIMES)[0], {}
    _, r, soc = run_levels(lo, hi, data, pf=200.0)
    assert r.max() > 0
    assert np.all(soc - r * 0.25 / EFF >= LOW - TOL)
    assert np.all(soc + r * 0.25 * EFF <= HIGH + TOL)
    # start of step: limit of the previous step
    before = np.r_[10.0, soc[:-1]]
    assert np.all(before - r * 0.25 / EFF >= np.r_[LOW[:1], LOW[:-1]] - TOL)
    assert np.all(before + r * 0.25 * EFF <= np.r_[HIGH[:1], HIGH[:-1]] + TOL)


def test_float_str_and_dict_give_the_same_result():
    flat = np.full(T, 4.0)
    as_dict, _ = levels("dict", flat, TIMES)
    v = [run_levels(4.0)[0], run_levels("lo", data={"lo": flat})[0],
         run_levels(as_dict)[0]]
    assert v == pytest.approx([v[0]] * 3, rel=1e-3)


def test_unused_reserve_does_not_tighten_time_dependent_levels():
    data = {"lo": LOW, "hi": HIGH}
    with_node = run_levels("lo", "hi", data, pf=0.0)[0]
    plain = run_levels("lo", "hi", data, reserve=False)[0]
    assert with_node == pytest.approx(plain, rel=1e-3)


def test_gap_in_max_level_dict_defaults_to_size():
    part, _ = levels("dict", np.full(12, 12.0), TIMES[:12])
    explicit = np.r_[np.full(12, 12.0), np.full(T - 12, SIZE)]
    power, fcr = eao.assets.Node("power"), eao.assets.Node("fcr")
    t0 = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(t0, t0 + dt.timedelta(hours=T), freq="h")
    ops = [ReserveBattery("bat", power, node_fcr=fcr, size=SIZE, cap_in=CAP,
                          cap_out=CAP, max_level=m).setup_optim_problem(
               {"hi": explicit}, tg) for m in (part, "hi")]
    assert np.allclose(ops[0].u, ops[1].u) and np.allclose(ops[0].b, ops[1].b)


def test_extract_output_with_dict_input_and_coarser_asset():
    part, _ = levels("dict", np.full(T, 1.0), TIMES)
    value, r, soc = run_levels(min_level=part)     # sale contract has freq="4h"
    assert np.all(soc >= 1 - TOL)


@pytest.mark.parametrize("kw", [{}, {"no_simult_in_out": True}, {"max_share_reserve": 0.8}])
def test_exclusive_energy_or_reserve(kw):
    x, r, soc = run(pf=12.0, pp=4.0, pn=2.0, exclusive=True, **kw)
    offered = r["fcr"] + r["srl_pos"] + r["srl_neg"]
    assert np.all(np.minimum(np.abs(x), offered) <= TOL)
    assert offered.max() > 0 and np.abs(x).max() > 0
    # a reserve offer blocks energy in its whole 4h block
    busy = offered.reshape(-1, 4).max(axis=1) > TOL
    assert np.allclose(x.reshape(-1, 4)[busy], 0, atol=TOL)


def test_exclusive_is_serialized():
    bat = ReserveBattery("bat", eao.assets.Node("power"), exclusive=True,
                         node_fcr=eao.assets.Node("fcr"), size=SIZE)
    assert eao.serialization.from_json(eao.serialization.to_json(bat)).exclusive


@pytest.mark.parametrize("exclusive", [False, True])
def test_battery_without_negative_node(exclusive):
    power, pos = eao.assets.Node("power"), eao.assets.Node("srl_pos")
    bat = ReserveBattery("bat", power, node_srl_pos=pos, exclusive=exclusive,
                         size=SIZE, cap_in=CAP, cap_out=CAP)
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=8), freq="h")
    op = bat.setup_optim_problem({}, tg)
    plain = eao.assets.Battery("bat", power, size=SIZE, cap_in=CAP,
                               cap_out=CAP).setup_optim_problem({}, tg)
    extra = 8 * (2 if exclusive else 1)             # r_pos, (y)
    assert len(op.c) == len(plain.c) + extra
    assert set(op.mapping["var_name"]) - set(plain.mapping["var_name"]) == (
        {"res_srl_pos", "bool_reserve"} if exclusive else {"res_srl_pos"})
    assert [n.name for n in bat.nodes] == ["power", "srl_pos"]
