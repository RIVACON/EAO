import datetime as dt

import eaopack as eao
import numpy as np
import pytest

from eaopack.assets import ReserveLink

T, TOL, COST = 48, 1e-5, 80.0


def synthetic(pos_level=15.0, neg_level=6.0, seed=1):
    rng = np.random.default_rng(seed)
    h = np.arange(T)
    return {
        "power": 85 + 40 * np.sin(2 * np.pi * (h - 8) / 24) + rng.normal(0, 8, T),
        "cost": np.full(T, COST),
        "srl_pos": pos_level * rng.uniform(0.5, 1.5, T),
        "srl_neg": neg_level * rng.uniform(0.5, 1.5, T),
    }


def run(prices, p_min=-10.0, p_max=10.0, reserve=True, **link_kw):
    unit_n, power, pos, neg = (eao.assets.Node(n)
                               for n in ("unit", "power", "srl_pos", "srl_neg"))
    assets = [
        eao.assets.SimpleContract(name="unit", nodes=unit_n, price="cost",
                                  min_cap=min(p_min, 0), max_cap=p_max),
        ReserveLink("link", unit_n, power, p_min, p_max,
                    reserve_pos=[pos] if reserve else [],
                    reserve_neg=[neg] if reserve else [], **link_kw),
        eao.assets.SimpleContract(name="market", nodes=power, price="power",
                                  min_cap=-100, max_cap=100),
    ]
    if reserve:
        assets += [eao.assets.SimpleContract(
            name=f"sale_{n.name}", nodes=n, price=n.name,
            min_cap=-1000, max_cap=0, freq="4h") for n in (pos, neg)]
    pf = eao.portfolio.Portfolio(assets)
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=T), freq="h")
    op = pf.setup_optim_problem(prices, tg)
    res = op.optimize()
    assert not isinstance(res, str), res
    disp = eao.io.extract_output(pf, op, res, prices)["dispatch"]
    zero = np.zeros(T)
    x = disp["link (power)"].to_numpy()
    r_pos = disp["link (srl_pos)"].to_numpy() if reserve else zero
    r_neg = disp["link (srl_neg)"].to_numpy() if reserve else zero
    return res.value, x, r_pos, r_neg, disp


CASES = [
    dict(mode="exclusive"),
    dict(mode="exclusive", neg_from_dispatch=True),
    dict(mode="headroom"),
    dict(mode="headroom", p_min=4.0),
]


@pytest.mark.parametrize("case", CASES)
def test_reserve_constant_in_4h_blocks_and_energy_hourly(case):
    _, x, r_pos, r_neg, _ = run(synthetic(), **case)
    for r in (r_pos, r_neg):
        assert np.allclose(r.reshape(-1, 4), r.reshape(-1, 4)[:, :1], atol=TOL)
    assert np.ptp(x) > 0


@pytest.mark.parametrize("case", CASES)
def test_nodes_balance_and_limits(case):
    p_min = case.get("p_min", -10.0)
    _, x, r_pos, r_neg, d = run(synthetic(), **case)
    assert np.allclose(d["unit (unit)"], x, atol=TOL)
    assert np.allclose(d["link (srl_pos)"], -d["sale_srl_pos (srl_pos)"], atol=TOL)
    assert np.allclose(d["link (srl_neg)"], -d["sale_srl_neg (srl_neg)"], atol=TOL)
    assert np.all(r_pos >= -TOL) and np.all(r_neg >= -TOL)
    assert np.all(x + r_pos <= 10 + TOL) or case["mode"] == "exclusive"
    assert np.all(x >= min(p_min, 0) - TOL) and np.all(x <= 10 + TOL)


@pytest.mark.parametrize("neg_from_dispatch", [False, True])
def test_exclusive_blocks_energy_against_reserve(neg_from_dispatch):
    _, x, r_pos, r_neg, _ = run(synthetic(), neg_from_dispatch=neg_from_dispatch)
    assert r_pos.max() > 0
    assert np.all(np.abs(x[r_pos > TOL]) <= TOL)
    if neg_from_dispatch:
        assert np.all(r_neg <= x + 10 + TOL)
    else:
        assert np.all(np.abs(x[r_neg > TOL]) <= TOL)


def test_headroom_with_min_load():
    _, x, r_pos, r_neg, _ = run(synthetic(), mode="headroom", p_min=4.0)
    on = x > TOL
    assert np.all(x[on] >= 4 - TOL)
    assert np.all(r_neg <= np.where(on, x - 4, 0) + TOL)
    assert np.all(r_pos <= np.where(on, 10 - x, 0) + TOL)


@pytest.mark.parametrize("case", CASES)
def test_worthless_reserve_equals_energy_only_value(case):
    prices = synthetic(0.0, 0.0)
    with_res = run(prices, **case)[0]
    without = run(prices, reserve=False, **case)[0]
    assert with_res == pytest.approx(without, rel=1e-3)


def test_very_high_reserve_price_gives_full_reserve():
    _, x, r_pos, r_neg, _ = run(synthetic(10_000, 10_000))
    assert np.allclose(x, 0, atol=TOL)
    assert np.allclose(r_pos, 10, atol=TOL) and np.allclose(r_neg, 10, atol=TOL)


def test_more_options_do_not_reduce_value():
    prices = synthetic()
    strict = run(prices)[0]
    assert run(prices, neg_from_dispatch=True)[0] >= strict * (1 - 1e-3)
    assert run(prices, reserve=False)[0] <= strict * (1 + 1e-3)


def test_exclusive_rejects_must_run_unit():
    with pytest.raises(AssertionError):
        run(synthetic(), p_min=4.0, mode="exclusive")


@pytest.mark.parametrize("case", CASES)
def test_optim_problem_is_consistent(case):
    nodes = [eao.assets.Node(n) for n in ("unit", "power", "srl_pos", "srl_neg")]
    kw = {"p_min": -10.0, **case}
    link = ReserveLink("link", nodes[0], nodes[1], p_max=10.0,
                       reserve_pos=[nodes[2]], reserve_neg=[nodes[3]], **kw)
    start = dt.datetime(2027, 1, 4)
    op = link.setup_optim_problem(
        {}, eao.assets.Timegrid(start, start + dt.timedelta(hours=5), freq="h"))
    n = len(op.c)
    assert len(op.l) == len(op.u) == op.A.shape[1] == n
    assert op.A.shape[0] == len(op.b) == len(op.cType)
    # portfolio relies on: every variable mapped, first appearance in order
    assert list(op.mapping.index.unique()) == list(range(n))
    assert not op.mapping.loc[op.mapping["type"] == "d", "node"].isna().any()


def test_serialization_round_trip():
    a, b, pos = (eao.assets.Node(n) for n in ("unit", "power", "srl_pos"))
    link = ReserveLink("link", a, b, -5.0, 10.0, reserve_pos=[pos], wacc=0.05)
    new = eao.serialization.from_json(eao.serialization.to_json(link))
    assert (new.p_min, new.p_max, new.wacc) == (-5.0, 10.0, 0.05)
    assert [n.name for n in new.nodes] == ["unit", "power", "srl_pos"]


def build_ops(mode, **reserve):
    a, b = eao.assets.Node("unit"), eao.assets.Node("power")
    link = ReserveLink("link", a, b, -10.0, 10.0, mode=mode, **reserve)
    start = dt.datetime(2027, 1, 4)
    tg = eao.assets.Timegrid(start, start + dt.timedelta(hours=8), freq="h")
    return link, link.setup_optim_problem({}, tg)


@pytest.mark.parametrize("mode", ["exclusive", "headroom"])
@pytest.mark.parametrize("neg", [{}, {"reserve_neg": None}, {"reserve_neg": []},
                                 {"reserve_neg": [None]}])
def test_negative_node_is_optional(mode, neg):
    pos = eao.assets.Node("srl_pos")
    link, op = build_ops(mode, reserve_pos=[pos], **neg)
    n_groups = 3 if mode == "exclusive" else 2      # x, r_pos, (y)
    assert len(op.c) == n_groups * 8
    assert "res_neg" not in set(op.mapping["var_name"])
    assert [n.name for n in link.nodes] == ["unit", "power", "srl_pos"]


@pytest.mark.parametrize("mode", ["exclusive", "headroom"])
def test_positive_node_is_optional(mode):
    _, op = build_ops(mode, reserve_neg=[eao.assets.Node("srl_neg")])
    assert "res_pos" not in set(op.mapping["var_name"])


def test_reserve_nodes_as_single_node_or_list():
    pos, neg = eao.assets.Node("srl_pos"), eao.assets.Node("srl_neg")
    single, a = build_ops("exclusive", reserve_pos=pos, reserve_neg=neg)
    listed, b = build_ops("exclusive", reserve_pos=[pos], reserve_neg=[neg])
    assert [n.name for n in single.nodes] == [n.name for n in listed.nodes]
    assert np.allclose(a.A.toarray(), b.A.toarray()) and np.allclose(a.u, b.u)
    new = eao.serialization.from_json(eao.serialization.to_json(single))
    assert [n.name for n in new.reserve_pos] == ["srl_pos"]
