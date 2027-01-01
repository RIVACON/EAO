import datetime as dt
import sys
import unittest
from os.path import dirname, join

import numpy as np

sys.path.append(join(dirname(__file__), ".."))
import eaopack as eao


class MinTakeTests(unittest.TestCase):

    def test_min_take_scaled_to_active_interval(self):
        """min_take refers to the full horizon, but the contract starts later:
        the required volume is scaled down accordingly"""
        start, start_contract, end = (dt.date(2021, 1, d) for d in (1, 3, 10))
        node = eao.assets.Node("testNode")
        timegrid = eao.assets.Timegrid(start, end, freq="h")
        contract = eao.assets.Contract(
            name="SC",
            price="price",
            nodes=node,
            start=start_contract,
            min_cap=0.0,
            max_cap=10.0,
            min_take={"start": start, "end": end, "values": 20},
        )
        market = eao.assets.SimpleContract(
            name="m", nodes=node, min_cap=-1000.0, max_cap=1000.0
        )
        portf = eao.portfolio.Portfolio([contract, market])
        prices = {"price": np.ones(timegrid.T)}
        op = portf.setup_optim_problem(prices, timegrid=timegrid)
        res = op.optimize()
        out = eao.io.extract_output(portf, op, res, prices)
        share = (end - start_contract) / (end - start)
        self.assertAlmostEqual(out["dispatch"]["SC"].sum(), 20 * share, 5)


if __name__ == "__main__":
    unittest.main()
