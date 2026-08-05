# https://ww2.mathworks.cn/help/matlab/matlab-engine-for-python.html?s_tid=CRUX_lftnav

import matlab.engine
import numpy as np
import os
from pathlib import Path
# generate data according to parameters
import deepxde.utils as utils
path = os.path.abspath(os.path.dirname(__file__))
solver_root = Path(__file__).resolve().parents[1] / "solver_sources" / "solver"

@utils.timing
def gen_data_param(equation, param):
    """
    Args:
        equation: string, name of equation
        param: dict, parameters of equation
        solver_type: string, "numerical" or "analytical"
        dir: path to save data
    Returns:
        sol: solution of equation
    """
    eng = matlab.engine.start_matlab()
    if equation == "LotkaVolterra":

        print(path)
        eng.cd(str(solver_root / "LotkaVolterra"), nargout=0)

        try:
            U = param["U"]
            R = param["R"]
        except KeyError:
            raise KeyError("U or R not specified for LotkaVolterra equation")
        if not isinstance(U, float) or U > 500 or U < 50:
            raise ValueError("U should be a float between 50 and 500")
        if not isinstance(R, float) or R > 20 or R < 5:
            raise ValueError("R should be a float between 5 and 20")

        sol, time = eng.sol_LotkaVolterra(U, R, nargout=2)
        print("LotkaVolterra equation with U = %.2e, R = %.2e solved, time cost = %.2f s" % (U, R, time))
        return sol

    elif equation == "Burgers":
        eng.cd(str(solver_root / "Burgers"), nargout=0)

        try:
            nu = param["nu"]
        except KeyError:
            raise KeyError("nu not specified for Burgers equation")
        if not isinstance(nu, float) or nu > 1 or nu < 0.001:
            raise ValueError("nu should be a float between 0.001 and 1")

        sol, time = eng.sol_Burgers(nu, nargout=2)
        print("Burgers equation with nu = %.2e solved, time cost = %.2e s" % (nu, time))
        return np.array(sol)

    elif equation == "AllenCahn":
        eng.cd(str(solver_root / "DiffusionReaction"), nargout=0)

        try:
            nu = param["nu"]
            rho = param["rho"]
        except KeyError:
            raise KeyError("nu or rho not specified for AllenCahn equation")
        if not isinstance(nu, float) or nu > 1 or nu < 0.001:
            raise ValueError("nu should be a float between 0.001 and 1")
        if not isinstance(rho, float) or rho > 10 or rho < 1:
            raise ValueError("rho should be a float between 1 and 10")

        sol, time = eng.sol_DiffusionReaction1d(nu, rho, nargout=2)
        print("AllenCahn equation with nu = %.2e, rho = %.2e solved, time cost = %.2f s" % (nu, rho, time))
        return np.array(sol)

    elif equation == "NS_Cylinder":
        # 先传回网格点上的值，再用python程序插值
        # U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
        # eng.cd(r'../solver/Cylinder', nargout=0)
        eng = matlab.engine.connect_matlab()
        try:
            mu = param["mu"]
            u_max = param["u_max"]
            radius = param["radius"]
        except KeyError:
            raise KeyError("mu or u_max or radius not specified for NS_Cylinder equation")

        if not isinstance(mu, float) or mu > 0.1 or mu < 0.001:
            raise ValueError("mu should be a float between 0.001 and 0.1")
        if not isinstance(u_max, float) or u_max > 1 or u_max < 0.1:
            raise ValueError("u_max should be a float between 0.1 and 1")
        if not isinstance(radius, float) or radius > 0.25 or radius < 0.05:
            raise ValueError("radius should be a float between 0.05 and 0.25")

        sol, time = eng.sol_Cylinder(mu, u_max, radius, nargout=2)
        print ("NS_Cylinder equation with mu = %.2e, u_max = %.2e, radius = %.2e solved, time cost = %.2e s" % (mu, u_max, radius, time))
        return sol

    elif equation == "poisson2d":
        eng = matlab.engine.connect_matlab()
        eng.cd(r'C:\Users\Wayne\.comsol\v60\llmatlab', nargout=0)
        try:
            mu1 = param["mu1"]
            mu2 = param["mu2"]
            k = param["k"]
            A = param["A"]
        except KeyError:
            raise KeyError("mu or k or A not specified for poisson2d equation")

        sol, file_name = eng.poisson2d(mu1, mu2, k, A, nargout=2)
        print ("poisson2d equation with mu1 = %.2e, mu2 = %.2e, k = %.2e, A = %.2e solved, file saved to %s" % (mu1, mu2, k, A, file_name))
        return sol
    else:
        raise NotImplementedError("Solvers not implemented for equation: %s" % equation)


if __name__ == "__main__":


    # # Burgers nu in [0.01, 1.0]
    # nu_candidate = np.linspace(0.01, 1.0, 100)
    # dir = "./Burgers/data/"
    # for nu in nu_candidate:
    #     param = dict()
    #     param["nu"] = nu
    #     sol = gen_data_param("Burgers", param)
    #     file_name = dir + "Burgers_nu_%.2e" % nu
    #     np.save(file_name, sol)
    #     print("Data saved to %s" % file_name)

    # AllenCahn nu in [0.001, 0.1], rho in [1, 10]
    # nu_candidate = np.linspace(0.001, 0.1, 100)
    # rho_candidate = np.linspace(1., 10., 19)
    # dir = "./Allen-Cahn/data/"
    # for nu in nu_candidate:
    #     for rho in rho_candidate:
    #         param = dict()
    #         param["nu"] = nu
    #         param["rho"] = rho
    #         file_name = dir + "AllenCahn_nu_%.2e_rho_%.2e" % (nu, rho)
    #         if not os.path.exists(file_name + ".npy"):
    #             sol = gen_data_param("AllenCahn", param)
    #             np.save(file_name, sol)
    #             print("Data saved to %s" % file_name)

    # # poisson2d, mu1 in [1, 2], mu2 in [3, 4], k in [5, 10], A in [5, 15]
    # mu1_candidate = np.linspace(1, 2, 3)
    # mu2_candidate = np.linspace(3, 4, 3)
    # k_candidate = np.linspace(5, 10, 3)
    # A_candidate = np.linspace(5, 15, 3)
    # dir = "./Poisson/data/"
    # for mu1 in mu1_candidate:
    #     for mu2 in mu2_candidate:
    #         for k in k_candidate:
    #             for A in A_candidate:
    #                 param = dict()
    #                 param["mu1"] = mu1
    #                 param["mu2"] = mu2
    #                 param["k"] = k
    #                 param["A"] = A
    #                 file_name = dir + "Poisson_mu1_%.2e_mu2_%.2e_k_%.2e_A_%.2e" % (mu1, mu2, k, A)
    #                 if not os.path.exists(file_name + ".npy"):
    #                     sol = gen_data_param("poisson2d", param)
    #                     np.save(file_name, sol)
    #                     print("Data saved to %s" % file_name)



    # param = dict()
    # param["nu"] = 0.01
    # param["rho"] = 5.0
    # sol = gen_data_param("AllenCahn", param)

    # param["U"] = 100.0
    # param["R"] = 10.0
    # sol = gen_data_param("LotkaVolterra", param)

    # param["mu"] = 0.001
    # param["u_max"] = 1.0
    # param["radius"] = 0.2
    # sol = gen_data_param("NS_Cylinder", param)

    pass


