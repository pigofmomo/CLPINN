from .geometry_1d import Interval
from .geometry_2d import Rectangle
from .geometry_3d import Cuboid
from .geometry_nd import Hypercube

import numpy as np

class Parameter1D(Interval):
    def __init__(self, parameter_min, parameter_max):
        super(Parameter1D, self).__init__(parameter_min, parameter_max)
        self.grid_points = None

    def get_corner_points(self):
        # corner_points = self.uniform_boundary_points(2)
        # corner_points_aligned = align_grid(self.grid_points, corner_points)
        # if corner_points.shape[0] == 2:
        #     return corner_points_aligned
        # else:
        #     raise ValueError("The number of corner points is not 2")
        return np.array([[self.l],
                         [self.r]])

    # 2d np array
    def set_grid_points(self, grid_points):
        self.grid_points = grid_points

    def random_grid_points(self, num_points):
        assert self.grid_points.shape[
                   0] >= num_points, "The number of grid points is less than the number of random points"
        random_idxs = np.random.choice(self.grid_points.shape[0], num_points, replace=False)
        return self.grid_points[random_idxs, :]

    def uniform_grid_points(self, num_points):
        param1 = np.linspace(self.l, self.r, num=num_points)[:, np.newaxis]
        param1_aligned = align_grid(self.grid_points, param1)
        return param1_aligned

class Parameter2D(Rectangle):
    def __init__(self, parameter_min, parameter_max):
        super(Parameter2D, self).__init__(parameter_min, parameter_max)
        self.grid_points = None

    def get_corner_points(self):
        return np.array([[self.xmin[0], self.xmin[1]],
                         [self.xmax[0], self.xmin[1]],
                         [self.xmin[0], self.xmax[1]],
                         [self.xmax[0], self.xmax[1]]])

    # 2d np array
    def set_grid_points(self, grid_points1, grid_points2):
        self.grid_points1 = grid_points1
        self.grid_points2 = grid_points2
        self.grid_points = np.array(np.meshgrid(self.grid_points1, self.grid_points2)).T.reshape(-1, 2)


    def random_grid_points(self, num_points):
        assert self.grid_points.shape[
                   0] >= num_points, "The number of grid points is less than the number of random points"
        random_idxs = np.random.choice(self.grid_points.shape[0], num_points, replace=False)
        return self.grid_points[random_idxs, :]

    def uniform_grid_points(self, num_points):
        num_points_1d = np.ceil(np.sqrt(num_points)).astype(int)

        param1 = np.linspace(self.xmin[0], self.xmax[0], num=num_points_1d)[:, np.newaxis]
        param1_aligned = align_grid(self.grid_points1, param1)

        param2 = np.linspace(self.xmin[1], self.xmax[1], num=num_points_1d)[:, np.newaxis]
        param2_aligned = align_grid(self.grid_points2, param2)

        uniform_points = np.array(np.meshgrid(param1_aligned, param2_aligned)).T.reshape(-1, 2)
        return uniform_points



class Parameter3D(Cuboid):
    def __init__(self, parameter_min, parameter_max):
        super(Parameter3D, self).__init__(parameter_min, parameter_max)
        self.grid_points = None

    def get_corner_points(self):
        return np.array([[self.xmin[0], self.xmin[1], self.xmin[2]],
                         [self.xmax[0], self.xmin[1], self.xmin[2]],
                         [self.xmin[0], self.xmax[1], self.xmin[2]],
                         [self.xmax[0], self.xmax[1], self.xmin[2]],
                         [self.xmin[0], self.xmin[1], self.xmax[2]],
                         [self.xmax[0], self.xmin[1], self.xmax[2]],
                         [self.xmin[0], self.xmax[1], self.xmax[2]],
                         [self.xmax[0], self.xmax[1], self.xmax[2]]])

    def set_grid_points(self, grid_points1, grid_points2, grid_points3):
        self.grid_points1 = grid_points1
        self.grid_points2 = grid_points2
        self.grid_points3 = grid_points3
        self.grid_points = np.array(np.meshgrid(self.grid_points1, self.grid_points2, self.grid_points3)).T.reshape(-1, 3)

    def random_grid_points(self, num_points):
        assert self.grid_points.shape[0] >= num_points, "The number of grid points is less than the number of random points"
        random_idxs = np.random.choice(self.grid_points.shape[0], num_points, replace=False)
        return self.grid_points[random_idxs, :]

    def uniform_grid_points(self, num_points):
        num_points_1d = np.ceil(np.power(num_points, 1/3)).astype(int)

        param1 = np.linspace(self.xmin[0], self.xmax[0], num=num_points_1d)[:, np.newaxis]
        param1_aligned = align_grid(self.grid_points1, param1)

        param2 = np.linspace(self.xmin[1], self.xmax[1], num=num_points_1d)[:, np.newaxis]
        param2_aligned = align_grid(self.grid_points2, param2)

        param3 = np.linspace(self.xmin[2], self.xmax[2], num=num_points_1d)[:, np.newaxis]
        param3_aligned = align_grid(self.grid_points3, param3)

        uniform_points = np.array(np.meshgrid(param1_aligned, param2_aligned, param3_aligned)).T.reshape(-1, 3)
        return uniform_points

class ParameterND(Hypercube):
    def __init__(self, parameter_min, parameter_max):
        super(ParameterND, self).__init__(parameter_min, parameter_max)
        self.grid_points = None
        self.dim = len(parameter_min)

    def get_corner_points(self):
        corner_num = 2 ** self.dim
        param_min = np.array(self.xmin)[:, np.newaxis]
        param_max = np.array(self.xmax)[:, np.newaxis]
        param = np.hstack((param_min, param_max))
        param_list = []
        for i in range(self.dim):
            param_i = param[i, :]
            param_list.append(param_i)

        corner_points = np.array(np.meshgrid(*param_list)).T.reshape(-1, self.dim)
        corner_points_aligned = align_grid(self.grid_points, corner_points)
        if corner_points.shape[0] == corner_num:
            return corner_points_aligned
        else:
            raise ValueError("The number of corner points is not 8")

    def set_grid_points(self, *grid_points):
        self.grid_points_list = list(grid_points)
        self.grid_points = np.array(np.meshgrid(*self.grid_points_list)).T.reshape(-1, self.dim)

    def random_grid_points(self, num_points):
        assert self.grid_points.shape[0] >= num_points, "The number of grid points is less than the number of random points"
        random_idxs = np.random.choice(self.grid_points.shape[0], num_points, replace=False)
        return self.grid_points[random_idxs, :]

    def uniform_grid_points(self, num_points):
        num_points_1d = np.ceil(np.power(num_points, 1/self.dim)).astype(int)
        param_aligned = []
        for i in range(self.dim):
            param_i = np.linspace(self.xmin[i], self.xmax[i], num=num_points_1d)[:, np.newaxis]
            param_aligned_i = align_grid(self.grid_points_list[i], param_i)
            param_aligned.append(param_aligned_i)

        uniform_points = np.array(np.meshgrid(*param_aligned)).T.reshape(-1, self.dim)
        return uniform_points


def align_grid(grid_points, select_points):
    align_points = select_points.copy()
    for i in range(select_points.shape[0]):
        select_point = select_points[i, :]
        dist = np.linalg.norm(grid_points - select_point, axis=1)
        idx = np.argmin(dist, axis=0)
        align_points[i, :] = grid_points[idx, :]

    return align_points
