""" Test for euler module
"""

import math

from itertools import product, permutations

import numpy as np

from transforms3d import euler
from transforms3d.euler import (euler2mat, mat2euler, euler2quat, quat2euler,
                     euler2axangle, axangle2euler, EulerFuncs)
from transforms3d import taitbryan as tb

from transforms3d.tests.samples import euler_tuples, euler_mats

from numpy.testing import assert_almost_equal


def test_euler_axes():
    # Test there and back with all axis specs
    aba_perms = [(v[0], v[1], v[0]) for v in permutations('xyz', 2)]
    axis_perms = list(permutations('xyz', 3)) + aba_perms
    for (a, b, c), mat in zip(euler_tuples, euler_mats):
        for rs, axes in product('rs', axis_perms):
            ax_spec = rs + ''.join(axes)
            conventioned = [EulerFuncs(ax_spec)]
            if ax_spec in euler.__dict__:
                conventioned.append(euler.__dict__[ax_spec])
            mat = euler2mat(a, b, c, ax_spec)
            a1, b1, c1 = mat2euler(mat, ax_spec)
            mat_again = euler2mat(a1, b1, c1, ax_spec)
            assert_almost_equal(mat, mat_again)
            quat = euler2quat(a, b, c, ax_spec)
            a1, b1, c1 = quat2euler(quat, ax_spec)
            mat_again = euler2mat(a1, b1, c1, ax_spec)
            assert_almost_equal(mat, mat_again)
            ax, angle = euler2axangle(a, b, c, ax_spec)
            a1, b1, c1 = axangle2euler(ax, angle, ax_spec)
            mat_again = euler2mat(a1, b1, c1, ax_spec)
            assert_almost_equal(mat, mat_again)
            for obj in conventioned:
                mat = obj.euler2mat(a, b, c)
                a1, b1, c1 = obj.mat2euler(mat)
                mat_again = obj.euler2mat(a1, b1, c1)
                assert_almost_equal(mat, mat_again)
                quat = obj.euler2quat(a, b, c)
                a1, b1, c1 = obj.quat2euler(quat)
                mat_again = obj.euler2mat(a1, b1, c1)
                assert_almost_equal(mat, mat_again)
                ax, angle = obj.euler2axangle(a, b, c)
                a1, b1, c1 = obj.axangle2euler(ax, angle)
                mat_again = obj.euler2mat(a1, b1, c1)
                assert_almost_equal(mat, mat_again)


def test_with_euler2mat():
    # Test against Tait-Bryan implementation
    for a, b, c in euler_tuples:
        tb_mat = tb.euler2mat(a, b, c)
        gen_mat = euler2mat(a, b, c, 'szyx')
        assert_almost_equal(tb_mat, gen_mat)


def test_euler2mat():
    # Test mat creation from random angles and round trip
    ai, aj, ak = (4 * math.pi) * (np.random.random(3) - 0.5)
    for ax_specs in euler._AXES2TUPLE.items():
        for ax_spec in ax_specs:
            R = euler2mat(ai, aj, ak, ax_spec)
            bi, bj, bk = mat2euler(R, ax_spec)
            R2 = euler2mat(bi, bj, bk, ax_spec)
            assert_almost_equal(R, R2)


def test_mat2euler():
    # Test mat2euler function
    angles = (4 * math.pi) * (np.random.random(3) - 0.5)
    for axes in euler._AXES2TUPLE.keys():
       R0 = euler2mat(axes=axes, *angles)
       R1 = euler2mat(axes=axes, *mat2euler(R0, axes))
       assert_almost_equal(R0, R1)


def test_names():
    assert euler.__dict__['physics'] == euler.__dict__['rzxz']


def test_euler2quat_inplace():
    """https://github.com/matthew-brett/transforms3d/pull/48"""
    angle = np.array(1.0)
    euler2quat(angle, 0, 0)
    np.testing.assert_allclose(angle, 1.0)
    euler2quat(0, angle, 0)
    np.testing.assert_allclose(angle, 1.0)
    euler2quat(0, 0, angle)
    np.testing.assert_allclose(angle, 1.0)


def test_quat2euler_near_gimbal_lock():
    # https://github.com/matthew-brett/transforms3d/issues/78
    # A quaternion whose pitch is within ~1e-12 of pi/2 used to give
    # angles rebuilding a rotation that differed by ~1e-4, because
    # mat2euler took the regular branch and read the first/third
    # angles from matrix entries of magnitude ~1e-12 carrying
    # rounding error of order eps.
    from transforms3d.quaternions import quat2mat
    q = np.array([float.fromhex(h) for h in
                  ['-0x1.1d23f677ada8cp-2', '-0x1.4cc8e9025ee6bp-1',
                   '0x1.1d23f677b0680p-2', '-0x1.4cc8e9025dd8ap-1']])
    angles = quat2euler(q, 'sxyz')
    rebuilt = euler2mat(*angles, 'sxyz')
    assert np.abs(rebuilt - quat2mat(q)).max() < 1e-7


def test_mat2euler_near_gimbal_lock_all_axes():
    # For every axis convention, rotations with the middle angle
    # within 1e-13..1e-6 of the singular value should rebuild to
    # within about sqrt(eps), via both quat2euler and mat2euler on
    # the quaternion-derived matrix.
    from transforms3d.quaternions import quat2mat
    rng = np.random.default_rng(42)
    for axes, (_, _, repetition, _) in euler._AXES2TUPLE.items():
        for _ in range(50):
            ai, ak = rng.uniform(-np.pi, np.pi, 2)
            delta = 10 ** rng.uniform(-13, -6) * rng.choice([-1, 1])
            if repetition:
                aj = rng.choice([0.0, np.pi]) + delta
            else:
                aj = rng.choice([-1, 1]) * np.pi / 2 + delta
            q = euler2quat(ai, aj, ak, axes)
            mat = quat2mat(q)
            for angles in (quat2euler(q, axes), mat2euler(mat, axes)):
                rebuilt = euler2mat(*angles, axes)
                assert np.abs(rebuilt - mat).max() < 1e-7, axes
