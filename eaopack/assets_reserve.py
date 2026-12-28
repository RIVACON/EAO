"""Assets to market reserve capacity (FCR, SRL) alongside energy"""

import inspect

import numpy as np
import pandas as pd
import scipy.sparse as sp

from eaopack.assets_basic import Asset
from eaopack.assets_decentral_power import Battery
from eaopack.basic_classes import Node
from eaopack.optimization import OptimProblem


class ReserveLink(Asset):
    """Lossless link from a unit node to the power node; source of reserve capacity"""

    def __init__(self, name: str, node_unit: Node, node_power: Node, p_min, p_max,
                 reserve_pos=None, reserve_neg=None, mode: str = "exclusive",
                 neg_from_dispatch: bool = False, start=None, end=None,
                 wacc: float = 0.0):
        """
        Args:
            name (str): unique asset name
            node_unit (Node): private node of the unit
            node_power (Node): power flows from node_unit to node_power
            p_min, p_max (float, str, dict): operating range [MW] used for reserve
            reserve_pos (Node or list, optional): one node per positive product
            reserve_neg (Node or list, optional): one node per negative product.
                        Not given: no variables and restrictions for that direction
            mode (str): "exclusive": energy OR reserve per time step
                        (needs p_min <= 0 <= p_max)
                        "headroom": pos <= p_max - x, neg <= x - p_min;
                        p_min > 0 adds an on/off decision
            neg_from_dispatch (bool): exclusive mode only, neg <= x - p_min
            start, end, wacc: as for Asset

        Reserve variables are in MW (node balance in MW*h, prices in EUR/MW/h).
        Product blocks: set freq="4h" on the reserve sale contract.
        Not modelled: state of charge, max_share_reserve (see ReserveBattery).
        """

        def as_list(nodes):  # None, a single Node or a list of Nodes
            if isinstance(nodes, Node):
                return [nodes]
            return [n for n in (nodes or []) if n is not None]

        reserve_pos, reserve_neg = as_list(reserve_pos), as_list(reserve_neg)
        nodes = [node_unit, node_power, *reserve_pos, *reserve_neg]
        super().__init__(name=name, nodes=nodes, start=start, end=end, wacc=wacc)
        self.node_unit, self.node_power = node_unit, node_power
        self.reserve_pos, self.reserve_neg = reserve_pos, reserve_neg
        assert mode in ("exclusive", "headroom"), "unknown mode"
        self.p_min, self.p_max = p_min, p_max
        self.n_pos, self.n_neg = len(reserve_pos), len(reserve_neg)
        self.mode, self.neg_from_dispatch = mode, neg_from_dispatch

    def setup_optim_problem(self, prices=None, timegrid=None, costs_only=False):
        if timegrid is not None:
            self.set_timegrid(timegrid)
        tg = self.timegrid.restricted
        T, dt = tg.T, tg.dt
        p_min = self.make_vector(self.p_min, prices)
        p_max = self.make_vector(self.p_max, prices)
        assert np.all(p_min <= p_max), "p_min > p_max"
        exclusive = self.mode == "exclusive"
        if exclusive:
            assert np.all(p_min <= 0) and np.all(p_max >= 0), \
                "exclusive mode needs p_min <= 0 <= p_max"
        lo, hi = p_min * dt, p_max * dt               # energy per time step

        ### variables, T each:  x (energy), one r [MW] per reserve node, binary y
        # y: exclusive -> 1 = reserve mode;  headroom -> 1 = unit on
        has_y = exclusive or np.any(p_min > 0)
        n_res = self.n_pos + self.n_neg
        n_groups = 1 + n_res + int(has_y)
        x, y = 0, n_groups - 1
        pos = range(1, 1 + self.n_pos)
        neg = range(1 + self.n_pos, 1 + n_res)

        c = np.zeros(n_groups * T)                    # link has no costs
        if costs_only:
            return c
        l, u = c.copy(), c.copy()
        l[:T], u[:T] = np.minimum(lo, 0), np.maximum(hi, 0)
        u[T:(1 + n_res) * T] = np.tile(p_max - np.minimum(p_min, 0), n_res)
        if has_y:
            u[y * T:] = 1

        ### restrictions A, b, cType: one block of T rows each
        r_pos = {g: dt for g in pos}                  # sum(r_pos) * dt
        minus_r_neg = {g: -dt for g in neg}
        if exclusive:
            restr = [({x: 1, y: hi}, hi, "U"),        # x <= p_max (1-y)
                     ({x: 1, y: lo}, lo, "L")]        # x >= p_min (1-y)
            if pos:
                restr.append(({**r_pos, y: -hi}, 0, "U"))  # r_pos <= p_max y
            if neg and self.neg_from_dispatch:
                restr.append(({x: 1, **minus_r_neg}, lo, "L"))
            elif neg:                                 # r_neg <= -p_min y
                restr.append(({**{g: dt for g in neg}, y: lo}, 0, "U"))
        elif has_y:
            restr = [({x: 1, **r_pos, y: -hi}, 0, "U"),
                     ({x: 1, **minus_r_neg, y: -lo}, 0, "L")]
        else:
            restr = [({x: 1, **r_pos}, hi, "U"),
                     ({x: 1, **minus_r_neg}, lo, "L")]

        A = sp.vstack([sp.hstack([sp.diags(coef.get(g, 0) * np.ones(T))
                                  for g in range(n_groups)])
                       for coef, _, _ in restr]).tocsr()
        b = np.hstack([rhs * np.ones(T) for _, rhs, _ in restr])
        cType = "".join(kind * T for _, _, kind in restr)

        ### mapping: index = variable number. A variable may have several rows
        def rows(group, node, var_name, disp_factor=1.0, type="d"):
            return pd.DataFrame(
                {"time_step": tg.I, "node": node, "asset": self.name, "type": type,
                 "var_name": var_name, "disp_factor": disp_factor,
                 "bool": type == "i"},
                index=group * T + np.arange(T))

        node_unit, node_power = self.nodes[0].name, self.nodes[1].name
        mapping = [rows(x, node_unit, "disp", -1.0),  # x leaves the unit node
                   rows(x, node_power, "disp")]       # ... and enters power
        for g, node in zip([*pos, *neg], self.nodes[2:]):
            var_name = "res_pos" if g in pos else "res_neg"
            mapping.append(rows(g, node.name, var_name, dt))    # MW * dt
        if has_y:                                     # internal, in no node balance
            mapping.append(rows(y, np.nan, "bool_reserve", type="i"))

        return OptimProblem(c=c, l=l, u=u, A=A, b=b, cType=cType,
                            mapping=pd.concat(mapping))


class ReserveBattery(Battery):
    """Battery that stacks energy, FCR (symmetric) and optionally SRL capacity"""

    def __init__(self, name: str, nodes: Node, node_fcr: Node = None,
                 node_srl_pos: Node = None, node_srl_neg: Node = None,
                 fcr_hours: float = 0.25, srl_hours: float = 1.0,
                 max_share_reserve: float = 1.0, exclusive: bool = False,
                 **kwargs):
        """
        Args:
            name (str): unique asset name
            nodes (Node): power node (one only)
            node_fcr (Node): node for FCR, None = not offered
            node_srl_pos (Node): node for positive SRL, None = not offered
            node_srl_neg (Node): node for negative SRL, None = not offered
            fcr_hours (float): energy to hold per MW FCR, in each direction [h]
            srl_hours (float): energy to hold per MW SRL [h]
            max_share_reserve (float): 0..1. Per direction the total reserve R is
                limited to R_max = share * capacity (cap_out up, cap_in down).
                R_max blocks all power in that direction, linear in between:
                x + R_up / share <= cap_out,  -x + R_down / share <= cap_in
            exclusive (bool): per time step either energy OR reserve (binary).
                With 4h products one reserve offer blocks energy in the whole block.
                max_share_reserve still limits the offered volume
            **kwargs: all further arguments of eao.assets.Battery, among them
                min_level, max_level (float, str, dict): fill level limits, also
                    for reserve. str: key in prices. dict: start/end/values.
                    Read with Asset.make_vector

        Reserve variables are in MW (node balance in MW*h, prices in EUR/MW/h).
        Product blocks: set freq="4h" on the reserve sale contract.
        Not modelled: activation energy, bid sizes, price acceptance risk.
        """
        assert 0 <= max_share_reserve <= 1, "max_share_reserve must be within 0..1"
        offered = [n.name for n in (node_fcr, node_srl_pos, node_srl_neg) if n]
        if isinstance(nodes, list):  # deserialization passes all nodes back
            nodes = [n for n in nodes if n.name not in offered]
        super().__init__(name=name, nodes=nodes, **kwargs)
        assert self.freq is None, "set freq on the reserve contract instead"
        assert len(self.nodes) == 1, "one power node only"
        self.node_fcr = node_fcr
        self.node_srl_pos, self.node_srl_neg = node_srl_pos, node_srl_neg
        self.fcr_hours, self.srl_hours = fcr_hours, srl_hours
        self.max_share_reserve = max_share_reserve
        self.exclusive = exclusive
        # (node, upwards, downwards, hours)
        self.products = [p for p in [(node_fcr, 1, 1, fcr_hours),
                                     (node_srl_pos, 1, 0, srl_hours),
                                     (node_srl_neg, 0, 1, srl_hours)] if p[0]]
        self.nodes = self.nodes + [p[0] for p in self.products]

    def setup_optim_problem(self, prices=None, timegrid=None, costs_only=False):
        # Storage reads a second node as "discharge node": show it the power node only
        all_nodes, self.nodes = self.nodes, self.nodes[:1]
        try:
            op = super().setup_optim_problem(prices, timegrid)
        finally:
            self.nodes = all_nodes
        tg = self.timegrid.restricted
        if tg.T == 0:  # battery not active in the optimization window
            return np.array([]) if costs_only else op
        T, dt = tg.T, tg.dt
        n, K = len(op.c), len(self.products)
        if K == 0:  # no reserve offered: a plain battery
            return op.c if costs_only else op
        c = np.hstack((op.c, np.zeros(K * T)))
        if costs_only:
            return np.hstack((c, np.zeros(T))) if self.exclusive else c

        def vec(value, default=0.0):
            return self.make_vector(value, prices, default_value=default)

        cap_in, cap_out = vec(self.cap_in), vec(self.cap_out)
        size = vec(self.size)
        soc_min = vec(self.min_level)
        # same conventions as Storage: gaps in max_level default to size
        soc_max = (size if self.max_level is None
                   else vec(self.max_level, default=size[0]))
        start = vec(self.start_level)[0]

        ### pick the battery's own variables
        def pick(var_names):
            m = op.mapping[op.mapping["var_name"].isin(var_names)]
            m = m.sort_values("time_step", kind="stable")
            row = np.searchsorted(tg.I, m["time_step"])
            return sp.csr_matrix((np.ones(len(m)), (row, m.index)), shape=(T, n))

        disp = pick(["disp", "disp_in", "disp_out"])  # net discharge per step
        soc = pick(["fill_level"])                    # level at END of step
        prev = sp.eye(T, k=-1) @ soc                  # level at START of step
        first = np.zeros(T)
        first[0] = start                              # constant, not a variable
        # limits belong to the END of a step (as in Storage): the start of step t
        # is the end of step t-1 and keeps that limit
        prev_min = np.r_[soc_min[:1], soc_min[:-1]]
        prev_max = np.r_[soc_max[:1], soc_max[:-1]]

        ### reserve columns: factor * r for each product
        def res(factors):
            return sp.hstack([sp.diags(f * np.ones(T)) for f in factors])

        up = [p[1] for p in self.products]
        down = [p[2] for p in self.products]
        e_up = res([p[1] * p[3] / self.eff_out for p in self.products])
        e_down = res([p[2] * p[3] * self.eff_in for p in self.products])

        # MW of power blocked by 1 MW of reserve (share 0: reserve is zero anyway)
        share = self.max_share_reserve
        block = 1 / share if share > 0 else 1.0

        restr = []
        if any(up):  # positive direction: only if a product offers upwards
            restr += [
                # power: energy plus blocked power within capacity
                (disp, res([u * block * dt for u in up]), cap_out * dt, "U"),
                # total reserve
                (0 * disp, res(up), share * cap_out, "U"),
                # min SoC: enough energy to deliver, at start and end of step
                (soc, -e_up, soc_min, "L"),
                (prev, -e_up, prev_min - first, "L")]
        if any(down):  # negative direction
            restr += [
                (disp, -res([d * block * dt for d in down]), -cap_in * dt, "L"),
                (0 * disp, res(down), share * cap_in, "U"),
                # max SoC: enough room to take in
                (soc, e_down, soc_max, "U"),
                (prev, e_down, prev_max - first, "U")]
        A_new = sp.vstack([sp.hstack((own, r)) for own, r, _, _ in restr])
        A_old = sp.hstack((op.A, sp.csr_matrix((op.A.shape[0], K * T))))

        ### mapping for the new variables
        mapping = op.mapping.copy()
        if "bool" not in mapping:
            mapping["bool"] = False
        new = [pd.DataFrame({"time_step": tg.I, "node": node.name, "asset": self.name,
                             "type": "d", "var_name": "res_" + node.name,
                             "disp_factor": dt, "bool": False},
                            index=n + k * T + np.arange(T))
               for k, (node, *_) in enumerate(self.products)]

        r_max = np.hstack([share * (np.minimum(cap_in, cap_out) if u and d
                                    else cap_out if u else cap_in)
                           for u, d in zip(up, down)])
        l = np.hstack((op.l, np.zeros(K * T)))
        u = np.hstack((op.u, r_max))
        A = sp.vstack((A_old, A_new)).tocsr()
        b = np.hstack([op.b] + [rhs for _, _, rhs, _ in restr])
        cType = op.cType + "".join(k * T for _, _, _, k in restr)
        mapping = pd.concat([mapping] + new)

        ### exclusivity: binary y per step, 1 = reserve mode
        if self.exclusive:
            eye = sp.identity(T, format="csr")
            zero = sp.csr_matrix((T, T))

            def blk(own, r_block, y_coef):
                r = [eye if j == r_block else zero for j in range(K)]
                return sp.hstack([own] + r + [sp.diags(y_coef * np.ones(T))])

            none = sp.csr_matrix((T, n))
            rows = [  # energy within [-cap_in, cap_out] * (1 - y)
                    (blk(disp, None, cap_out * dt), cap_out * dt, "U"),
                    (blk(disp, None, -cap_in * dt), -cap_in * dt, "L")]
            # each reserve product only if y = 1
            rows += [(blk(none, k, -r_max[k * T:(k + 1) * T]), np.zeros(T), "U")
                     for k in range(K)]
            A = sp.vstack([sp.hstack((A, sp.csr_matrix((A.shape[0], T))))]
                          + [m for m, _, _ in rows]).tocsr()
            b = np.hstack([b] + [rhs for _, rhs, _ in rows])
            cType += "".join(k * T for _, _, k in rows)
            c = np.hstack((c, np.zeros(T)))
            l = np.hstack((l, np.zeros(T)))
            u = np.hstack((u, np.ones(T)))
            mapping = pd.concat([mapping, pd.DataFrame(
                {"time_step": tg.I, "node": np.nan, "asset": self.name, "type": "i",
                 "var_name": "bool_reserve", "disp_factor": 1.0, "bool": True},
                index=n + K * T + np.arange(T))])

        return OptimProblem(c=c, l=l, u=u, A=A, b=b, cType=cType, mapping=mapping)


# eaopack serializes the arguments named in the signature: add those of Battery
_own = inspect.signature(ReserveBattery.__init__).parameters
_base = inspect.signature(Battery.__init__).parameters
ReserveBattery.__init__.__signature__ = inspect.Signature(
    [p for p in _own.values() if p.kind != p.VAR_KEYWORD]
    + [p.replace(kind=p.KEYWORD_ONLY) for k, p in _base.items() if k not in _own])
