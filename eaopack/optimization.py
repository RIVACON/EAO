import numpy as np
import pandas as pd
import datetime as dt
import os
from typing import Union, List, Dict
import scipy.sparse as sp


class Results:
    def __init__(
        self,
        value: Union[float, None],
        x: Union[np.array, None],
        duals: Union[dict, None],
    ):
        """collection of optimization results

        Args:
            value (float): value of optimized target function
            x (np.array): optimal values of variables
            duals (dict): dual values for  constraints. Dict with constraint types as keys (mostly interesting 'N' for nodes)
        """
        self.value = value
        self.x = x
        self.duals = duals


class OptimProblem:

    def __init__(
        self,
        c: np.ndarray,
        l: np.ndarray,
        u: np.ndarray,
        A: Union[np.ndarray, None] = None,
        b: Union[np.ndarray, None] = None,
        cType: Union[str, None] = None,
        mapping: Union[pd.DataFrame, None] = None,
        map_nodal_restr: Union[list, None] = None,
    ):
        """Formulated optimization problem. LP problem.

        Args:
            c (np.array): cost vector
            l (np.array): lower bound (per time step)
            u (np.array): upper bound (per time step)
            A (np.array): restriction matrix. Optional. Defaults to None (no restrictions given)
            b (np.array): bound of restriction. Optional. Defaults to None (no restrictions given)
            cType (str - one letter per restriction): Logic to define type of restriction: U-pper, L-ower, S-equal or other
                                                      here specific types may be defined:
                                                         sum of dispatch at node zero: N
                                                      Optional. Defaults to None (no restrictions given)
            mapping (pd.DataFrame): Mapping of variables to 'asset', 'node', 'type' ('d' - dispatch and 'i' internal variable) and 'time_step'
            map_nodal_restr (list): Mapping to identify node and timepoint for duals in the solution of the LP
        """
        self.c = c  # cost vector
        self.l = l  # lower bound
        self.u = u  # upper bound
        self.A = A  # restriction matrix
        self.b = b  # restriction result vector
        self.cType = cType  # GLPK type of restriction (le, ge, ...)
        self.mapping = mapping
        self.map_nodal_restr = map_nodal_restr
        assert not np.isnan(
            c.sum()
        ), "nan value in optim problem. Check input data -- c"
        assert not np.isnan(
            l.sum()
        ), "nan value in optim problem. Check input data -- l"
        assert not np.isnan(
            u.sum()
        ), "nan value in optim problem. Check input data -- u"
        if not b is None:
            assert not np.isnan(
                b.sum()
            ), "nan value in optim problem. Check input data -- b"

    @property
    def is_MIP(self) -> Union[bool, None]:
        """return flag, whether op is LP or MIP
        - None if not set up yet
        - True if MIP (there are binary/integer variables)
        - False if no binary/integer variables"""
        if self.mapping is None:
            flag = None
        elif "bool" in self.mapping.columns:
            flag = any(self.mapping["bool"])
        else:
            flag = False
        return flag

    def optimize(
        self,
        target="value",
        samples=None,
        interface: str = "cvxpy",
        solver=None,
        make_soft_problem=False,
        solver_params=None,
        n_threads=None,
    ) -> Union[Results, str]:
        """optimize the optimization problem

        Args:
            target (str): Target function. Defaults to 'value' (maximize DCF).
                                           Alternative: 'robust', maximizing the minimum DCF across given price samples
            samples (List): Samples to be used in specific optimization targets
                            - Robust optimization: list of costs arrays (maximizing minimal DCF)
            interface (str, optional): Chosen interface architecture. Defaults to 'cvxpy'. "ortools" also possible.
            solver (str, optional): Solver for interface. Defaults to None, in which case HIGHS or SCIP are utilized (currently best experience)
                                    choose "CVXPY" to let CVXPY decide (with interface "cvxpy")
                                    Note: CVXPY is used as interface to solvers. See details on solvers here:  https://www.cvxpy.org/tutorial/solvers/index.html
            make_soft_problem (bool, optional): If true, relax the boolean variables and allow float values instead. Defaults to False
            n_threads (int, None, optional): Number of threads to be used. Defaults to None (parameter not set, use standard)
        """
        assert np.all(
            self.l <= self.u
        ), "Error. Lower bounds must be smaller or equal to upper bounds"
        map = self.mapping.copy()  # abbreviation

        # relaxing MIP to LP simply by forcing all boolean variables to be continuous
        if make_soft_problem:
            map["bool"] = False
        isMIP = False
        if "bool" in map:
            my_bools = map.loc[
                (~map.index.duplicated(keep="first")) & (map["bool"])
            ].index.values.tolist()
            if len(my_bools) == 0:
                my_bools = False
            else:
                isMIP = True  ### !!! Need to change solver
        else:
            map["bool"] = False
            my_bools = False

        if interface == "cvxpy":
            import cvxpy as CVX

            ########### default solver. For MIPs setting SCIP as default solver - currently best experience
            if solver is None:
                if isMIP:
                    # Check for a specific solver
                    if "HIGHS" in CVX.installed_solvers():
                        solver = "HIGHS"
                    else:
                        solver = "SCIP"
            elif solver.upper() == "CVXPY":
                solver = None  # let CVXPY decide

            # reformulate boolean var list - backwards compatibility due to change in CVXPY
            if isMIP:
                if CVX.__version__ >= "1.6":
                    my_bools = (my_bools,)
                else:
                    my_bools = [(bb,) for bb in my_bools]

            # Construct the problem
            x = CVX.Variable(self.c.shape, boolean=my_bools)
            ##### put together constraints
            constr_types = (
                {}
            )  # dict to remember constraint type and numbering to extract duals
            I_eq = self.u == self.l
            # lower and upper bound  constraints # 0 & 1
            constraints = []
            counter_constr_type = 0
            if any(~I_eq):
                constraints += [x[~I_eq] <= self.u[~I_eq], x[~I_eq] >= self.l[~I_eq]]
                constr_types["bound_u"] = counter_constr_type  # first CVX constraint
                counter_constr_type += 1
                constr_types["bound_l"] = counter_constr_type
                counter_constr_type += 1
            if any(I_eq):
                constraints += [x[I_eq] == self.l[I_eq]]
                constr_types["bound_eq"] = counter_constr_type
                counter_constr_type += 1

            if not self.A is None:
                # print(f"len(b)={len(self.b)}, len(cType)={len(self.cType)}, A.shape={self.A.shape}")
                assert (
                    (len(self.b) == len(self.cType))
                    and (len(self.b) == self.A.shape[0])
                    and (len(self.u) == self.A.shape[1])
                )
                # UPPER limit
                my_type = "U"
                # identify rows
                myRows = [mya == my_type for mya in self.cType]
                self.A = self.A.tolil()  # check - necessary? Leftover?
                if any(myRows):
                    constr_types[my_type] = counter_constr_type
                    counter_constr_type += 1
                    myRows = np.asarray(myRows)
                    AU = self.A[myRows, :]
                    bU = np.asarray(self.b)
                    bU = bU[myRows]
                    constraints = constraints + [
                        AU @ x <= bU
                    ]  # matrix/vector multiplication in CVXPY notation
                # LOWER limit
                my_type = "L"
                myRows = [mya == my_type for mya in self.cType]
                if any(myRows):
                    constr_types[my_type] = counter_constr_type
                    counter_constr_type += 1
                    myRows = np.asarray(myRows)
                    AL = self.A[myRows, :]
                    bL = np.asarray(self.b)
                    bL = bL[myRows]
                    constraints = constraints + [AL @ x >= bL]
                # EQUAL constraints
                my_type = "S"
                myRows = [mya == my_type for mya in self.cType]
                if any(myRows):
                    constr_types[my_type] = counter_constr_type
                    counter_constr_type += 1
                    myRows = np.asarray(myRows)
                    AS = self.A[myRows, :]
                    bS = np.asarray(self.b)
                    bS = bS[myRows]
                    constraints = constraints + [AS @ x == bS]

                # Nodal constraints (special interpretation, but essentially type EQUAL)
                my_type = "N"
                myRows = [mya == my_type for mya in self.cType]
                if any(myRows):
                    constr_types[my_type] = counter_constr_type
                    counter_constr_type += 1
                    myRows = np.asarray(myRows)
                    AN = self.A[myRows, :]
                    bN = np.asarray(self.b)
                    bN = bN[myRows]
                    constraints = constraints + [AN @ x == bN]

            # Target function - alternatives possible
            if target.lower() == "value":
                objective = (
                    -self.c.T @ x
                )  # @ is the matrix/vector multiplication in CVXPY notation
            elif target.lower() == "robust":
                assert not samples is None  # need samples
                if isinstance(samples[0], (float, int)):
                    raise ValueError(
                        "For robust optimization, samples must be list of arrays "
                    )
                # (1) new variable, representing the minimum DCF
                DCF_min = CVX.Variable(1)
                # (2) each price sample represents a new restriction DCF_sample >= DCF_min
                for myc in samples:
                    constraints = constraints + [
                        -myc.T @ x >= DCF_min
                    ]  # sign: maximize negative costs
                objective = DCF_min
            else:
                raise NotImplementedError(
                    "Target function -- " + target + " -- not implemented"
                )
            prob = CVX.Problem(CVX.Maximize(objective), constraints)

            if solver is None:
                if n_threads is None:
                    prob.solve()
                else:
                    prob.solve(threads=n_threads)
            else:
                inst_solv = CVX.installed_solvers()
                if not solver in inst_solv:
                    raise ValueError(
                        "Solver "
                        + solver
                        + " not installed. Installed solvers are: "
                        + str(inst_solv)
                    )
                if n_threads is None:
                    prob.solve(solver=getattr(CVX, solver))
                else:
                    prob.solve(solver=getattr(CVX, solver), threads=n_threads)
            if prob.status == "optimal":
                # print("Status: " +prob.status)
                # print('Portfolio Value: ' +  '% 6.0f' %prob.value)

                if not isMIP:
                    # collect duals in dictionary according to cTypes
                    myduals = {}
                    for myt in constr_types:
                        myduals[myt] = constraints[constr_types[myt]].dual_value
                else:
                    myduals = None
                results = Results(value=prob.value, x=x.value, duals=myduals)
                if target.lower() == "robust":
                    # in case of robust target, the optimized value is the minimum
                    results.value = -sum(x.value * self.c)
            elif prob.status == "optimal_inaccurate":
                print("Optimum found, but inaccurate: " + prob.status)
                results = "inaccurate"
            else:
                print("Optimization not successful: " + prob.status)
                results = "not successful"
        elif interface == "ortools":
            from ortools.linear_solver import pywraplp

            if solver is None:
                solver = "SCIP"
            solver_ = pywraplp.Solver.CreateSolver(solver)
            if not solver_:
                raise Exception("Something went wrong when creating the solver.")

            # Create variables:
            infinity = solver_.infinity()
            x = {}
            for j in range(len(self.l)):
                if isMIP and any(map.loc[[j]]["bool"] == True):
                    if self.u[j] != 1 or self.l[j] != 0:
                        x[j] = solver_.IntVar(self.l[j], self.u[j], "x[%i]" % j)
                    else:
                        x[j] = solver_.BoolVar("x[%i]" % j)
                else:
                    x[j] = solver_.NumVar(self.l[j], self.u[j], "x[%i]" % j)

            if not self.A is None:
                assert (
                    (len(self.b) == len(self.cType))
                    and (len(self.b) == self.A.shape[0])
                    and (len(self.u) == self.A.shape[1])
                )
                self.A = self.A.tolil()

                for i in range(len(self.A.rows)):
                    if self.cType[i] == "U":
                        constraint = solver_.RowConstraint(-infinity, self.b[i], "")
                    elif self.cType[i] == "L":
                        constraint = solver_.RowConstraint(self.b[i], infinity, "")
                    elif self.cType[i] == "S" or self.cType[i] == "N":
                        constraint = solver_.RowConstraint(self.b[i], self.b[i], "")
                    else:
                        raise ValueError(
                            "Unknown ctype " + self.cType[i] + "at position " + str(i)
                        )
                    for j in range(len(self.A.rows[i])):
                        constraint.SetCoefficient(
                            x[self.A.rows[i][j]], self.A.data[i][j]
                        )

            # Set objective
            objective = solver_.Objective()
            for j in range(len(self.c)):
                objective.SetCoefficient(x[j], -self.c[j])
            objective.SetMaximization()

            print(f"Solving with {solver_.SolverVersion()}")

            # solver_.set_solver_specific_parameters({})
            if solver_params is not None:
                solver_.SetSolverSpecificParametersAsString(solver_params)
            status = solver_.Solve()
            if status == pywraplp.Solver.OPTIMAL:
                print("Optimal solution found.")
                x_value = np.array([x[j].solution_value() for j in range(len(self.l))])
                results = Results(
                    value=solver_.Objective().Value(), x=x_value, duals=None
                )
            elif status == pywraplp.Solver.FEASIBLE:
                print(
                    "A feasible solution was found, but we don't know if it's optimal."
                )
                x_value = np.array([x[j].solution_value() for j in range(len(self.l))])
                results = Results(
                    value=solver_.Objective().Value(), x=x_value, duals=None
                )
            elif status == pywraplp.Solver.INFEASIBLE:
                print("The problem is infeasible.")
                results = "infeasible"
            else:
                print("Optimization not successful: " + str(status))
                results = "not successful"
        else:
            raise NotImplementedError(
                "Interface - " + str(interface) + " -not implemented"
            )

        return results


class SplitOptimProblem(OptimProblem):
    def __init__(self, ops, mapping):
        """Collection of consecutive OptimProblems

        Args:
            ops: List of OptimProblems
            mapping (pd.DataFrame): Mapping of all result variables to 'asset', 'node', 'type' ('d' - dispatch and 'i' internal variable) and 'time_step'
        """
        self.ops = ops
        self.mapping = mapping
        self.c = np.hstack([op.c for op in ops])
        if not ops[0].map_nodal_restr is None:
            self.map_nodal_restr = []
            for op in ops:
                self.map_nodal_restr += op.map_nodal_restr
        else:
            self.map_nodal_restr = None

    def optimize(self, *args, **kwargs) -> Results:
        """Optimize all OptimProblems in self.ops and piece the results together in one Result"""
        res = Results(0, np.array([]), None)
        for op in self.ops:
            res_tmp = op.optimize(*args, **kwargs)
            if isinstance(res_tmp, str):
                return res_tmp  # return only "infeasible" message
            else:
                res.value += res_tmp.value
            res.x = np.hstack((res.x, res_tmp.x))
            if res_tmp.duals:
                if res.duals:
                    for key in res_tmp.duals:
                        if res.duals[key] is not None:
                            if res_tmp.duals[key] is None:
                                res.duals[key] = None
                            else:
                                res.duals[key] = np.hstack(
                                    (res.duals[key], res_tmp.duals[key])
                                )
                else:
                    res.duals = res_tmp.duals
        return res
