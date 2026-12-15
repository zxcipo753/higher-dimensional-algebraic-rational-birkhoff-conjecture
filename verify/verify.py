#!/usr/bin/env python3
"""Selected identities and examples for the algebraic and rational Birkhoff paper.

Run python3 verify/verify.py with SymPy installed. Explicit checks also run
under python3 -O. The thirteen suites illustrate parts of the proofs.

 1. Triaxial bracket identities, flat reflection and tangency, two curved pencils.
 2. A fixed-center flex jet, the cusp factorization and auxiliary substitutions.
 3. Caustic slopes, rank-two and rank-three compatibility, sample graph derivatives.
 4. Normal and curve calculations, upper half-space columns and a frame example.
 5. Rotational tangency, flat brackets and ambient ranks in dimensions 3 to 5.
 6. Kernel pairs and rank loss at three complex asymptotic flags on quadrics.
 7. Angular momenta at sample complex flexes in flat dimensions 3 and 4.
 8. Reflection, bracket and rank loss at a Clifford torus ruling.
 9. Gcd and signs on Suite 6's flat pencil, and quadratic odd-part divisibility.
10. Recentered slope and intercept jets at fixed centers in R^3, S^3, H^3 and H^4.
11. An umbilic determinant and a cancellation assuming the graph equation.
12. Tangent ranks at three points of projective quadrics in P^4.
13. Stereographic and chord identities, wedges and two hyperplane contractions.

The two-fold obstruction, rational reconstruction from chords and global
continuation are proved in the paper. These computations do not certify them.
"""
import time
import sympy as sp


def check(condition, message="Symbolic check failed"):
    """Raise on failure even when Python removes assert statements."""
    if not condition:
        raise AssertionError(message)


def check_hyperbolic_center(point, dual_metric, normal):
    """Test a projective position and a tangent covector in dual metrics."""
    check(dual_metric[0, 0] == -1 and dual_metric[1:, 1:].is_positive_definite)
    check(point[0] > 0 and (point.T * dual_metric.inv() * point)[0] < 0,
          "The hyperbolic center must be future timelike")
    check((normal.T * point)[0] == 0, "The tangent plane must contain the center")
    check((normal.T * dual_metric * normal)[0] > 0, "The normal must be spacelike")


def poly_trunc(expr, eps, order):
    """Fast polynomial truncation in eps up to eps^(order-1)."""
    p = sp.Poly(sp.expand(expr), eps)
    return sum(c * eps**k for (k,), c in p.terms() if k < order)


def rat_series(num, den, eps, order):
    """Fast formal power series expansion of num/den in eps up to eps^(order-1),
    assuming den(eps=0) != 0."""
    n_p = sp.Poly(sp.expand(num), eps)
    d_p = sp.Poly(sp.expand(den), eps)
    d0 = d_p.nth(0)
    check(d0 != 0)
    inv_d0 = sp.Integer(1) / d0
    d_coeffs = [d_p.nth(k) for k in range(order)]
    n_coeffs = [n_p.nth(k) for k in range(order)]
    c = []
    for k in range(order):
        s = n_coeffs[k]
        for j in range(1, k + 1):
            if d_coeffs[j] != 0:
                s -= d_coeffs[j] * c[k - j]
        c.append(sp.expand(s * inv_d0))
    return sum(c[k] * eps**k for k in range(order))


def suite_01_triaxial_quadrics():
    print("[Suite 01] Triaxial brackets, flat ellipsoid and two curved pencils...")

    x, y, z, vx, vy, vz, lam = sp.symbols("x y z vx vy vz lam")
    a, b, c = sp.Integer(5), sp.Integer(3), sp.Integer(2)
    vAv = vx**2 / (a - lam) + vy**2 / (b - lam) + vz**2 / (c - lam)
    xAx = x**2 / (a - lam) + y**2 / (b - lam) + z**2 / (c - lam)
    xAv = x * vx / (a - lam) + y * vy / (b - lam) + z * vz / (c - lam)
    P_conf = sp.expand(sp.cancel((vAv * (1 - xAx) + xAv**2) * (a - lam) * (b - lam) * (c - lam)))
    poly_l = sp.Poly(P_conf, lam)
    check(sp.simplify(poly_l.nth(2) - (vx**2 + vy**2 + vz**2)) == 0)
    F1 = -sp.simplify(poly_l.nth(1))
    F2 = sp.simplify(poly_l.nth(0))

    for F in (F1, F2):
        check(sp.simplify(vx * sp.diff(F, x) + vy * sp.diff(F, y) + vz * sp.diff(F, z)) == 0)
    pb = sum(
        sp.diff(F1, q) * sp.diff(F2, p) - sp.diff(F1, p) * sp.diff(F2, q)
        for q, p in [(x, vx), (y, vy), (z, vz)]
    )
    check(sp.simplify(pb) == 0)

    nx, ny, nz = x / a, y / b, z / c
    nn = nx**2 + ny**2 + nz**2
    vn = vx * nx + vy * ny + vz * nz
    sub_ref = {vx: vx - 2 * vn * nx / nn, vy: vy - 2 * vn * ny / nn, vz: vz - 2 * vn * nz / nn}
    mod_E = sp.Poly(x**2 - (5 - sp.Rational(5, 3) * y**2 - sp.Rational(5, 2) * z**2), x)
    for F in (F1, F2):
        diff_ref = sp.numer(sp.together(F.subs(sub_ref, simultaneous=True) - F))
        check(sp.rem(sp.Poly(diff_ref, x), mod_E).is_zero)

    F2_TE = sp.cancel(F2.subs({vx: -5 * (y * vy / 3 + z * vz / 2) / x}))
    check(sp.rem(sp.Poly(sp.numer(sp.together(F2_TE)), x), mod_E).is_zero)

    X0, X1, X2, X3 = sp.symbols("X0 X1 X2 X3")
    V0, V1, V2, V3 = sp.symbols("V0 V1 V2 V3")
    Xvec = [X0, X1, X2, X3]
    Vvec = [V0, V1, V2, V3]
    for eps_s in (sp.Integer(1), sp.Integer(-1)):
        sig = [eps_s, sp.Integer(1), sp.Integer(1), sp.Integer(1)]
        # The incidence coefficient sig[0]/as_q[0] is -1/7 for both signs.
        as_q = [-7 * eps_s, sp.Integer(2), sp.Integer(3), sp.Integer(5)]
        expr_gen = sp.Integer(0)
        for i in range(4):
            for j in range(i + 1, 4):
                Lij = Xvec[i] * Vvec[j] - Xvec[j] * Vvec[i]
                prod_other = sp.Integer(1)
                for k in range(4):
                    if k != i and k != j:
                        prod_other *= (as_q[k] - lam)
                expr_gen += sig[i] * sig[j] * Lij**2 * prod_other
        poly_s = sp.Poly(sp.expand(expr_gen), lam)
        J2, J1, J0 = poly_s.nth(2), poly_s.nth(1), poly_s.nth(0)
        XX = sum(sig[i] * Xvec[i] ** 2 for i in range(4))
        VV = sum(sig[i] * Vvec[i] ** 2 for i in range(4))
        XV = sum(sig[i] * Xvec[i] * Vvec[i] for i in range(4))
        check(sp.expand(J2 - (XX * VV - XV**2)) == 0)

        # Use an actual projective center and keep the second column arbitrary.
        point = sp.Matrix([sp.sqrt(70), 2, 3, 5])
        metric = sp.diag(*sig)
        normal = sp.Matrix([sig[i] * point[i] / as_q[i] for i in range(4)])
        N = metric * normal
        NN = normal.dot(N)
        check(normal.dot(point) == 0 and NN > 0)
        if eps_s == -1:
            check_hyperbolic_center(point, metric, normal)
            check(point.dot(metric * point) == -32 and NN == sp.Rational(11, 7))
        V = sp.Matrix(Vvec)
        reflected = V - 2 * normal.dot(V) * N / NN
        at_point = dict(zip(Xvec, point))
        J = expr_gen.subs(at_point)
        check(sp.expand(J.subs(dict(zip(Vvec, reflected)), simultaneous=True) - J) == 0)
        V0_tang = -sum(normal[i] * Vvec[i] for i in range(1, 4)) / normal[0]
        check(sp.expand(J0.subs(at_point).subs(V0, V0_tang)) == 0)
        pb_s = sum(
            sig[i] * (sp.diff(J1, Xvec[i]) * sp.diff(J0, Vvec[i]) - sp.diff(J1, Vvec[i]) * sp.diff(J0, Xvec[i]))
            for i in range(4)
        )
        check(sp.expand(pb_s) == 0)

    print("  PASS")


def suite_02_fixed_flex_jet_and_cusp():
    print("[Suite 02] Fixed-center flex jet, cusp factorization and auxiliary identities...")

    eps, t, A, K, f12, f22, c4 = sp.symbols("eps t A K f12 f22 c4")
    g11, g12, g22 = sp.symbols("g11 g12 g22")
    x1, x2 = sp.symbols("x1 x2")
    detg = g11 * g22 - g12**2
    Ginv = sp.Matrix([
        [K, 0, 0, 0],
        [0, g22 / detg, -g12 / detg, 0],
        [0, -g12 / detg, g11 / detg, 0],
        [0, 0, 0, 1],
    ])
    f = x1**3 + f12 * x1 * x2 + f22 * x2**2 + c4 * x1**4
    P = sp.Matrix([1, x1, x2, f])
    P_hit = P.subs({x1: eps * t, x2: 0})
    f1 = sp.diff(f, x1).subs({x1: eps * t, x2: 0})
    f2 = sp.diff(f, x2).subs({x1: eps * t, x2: 0})
    a0 = sp.expand(eps * t * f1 - P_hit[3])
    alpha = sp.Matrix([a0, -f1, -f2, 1])
    V = sp.Matrix([0, 1, 0, eps**2 * A])
    num = (alpha.T * V)[0]
    den = (alpha.T * Ginv * alpha)[0]
    Vp_raw = V - 2 * (num / den) * (Ginv * alpha)
    Vp_proj = Vp_raw - Vp_raw[0] * P_hit
    a_prime = sp.series(Vp_proj[3] / Vp_proj[1], eps, 0, 3).removeO()
    a2_prime = sp.series(Vp_proj[2] / Vp_proj[1], eps, 0, 3).removeO()
    b_prime = sp.series(P_hit[3] - a_prime * (eps * t), eps, 0, 4).removeO()
    check(sp.simplify(a_prime - eps**2 * (6 * t**2 - A)) == 0)
    check(sp.simplify(a2_prime) == 0)
    check(sp.simplify(b_prime - eps**3 * (t**3 - (6 * t**2 - A) * t)) == 0)

    x_p = sp.Symbol("x_p")
    C_poly = 4 * (3 * t**2 + x_p) ** 3 - 27 * (-2 * t**3 - t * x_p) ** 2
    check(sp.expand(C_poly - x_p**2 * (9 * t**2 + 4 * x_p)) == 0)

    # Auxiliary substitutions only. The paper gives the positive-weight argument.
    z, Av = sp.symbols("z Av")
    u_A = (1 - Av) ** 2 / Av**3
    up_A = (Av - 5) ** 2 / (6 - Av) ** 3
    check(sp.simplify(u_A.subs(Av, 6 - Av) - up_A) == 0)
    Av_of_z = 6 / (z + 1)
    check(sp.simplify((6 / (6 - Av_of_z) - 1) - 1 / z) == 0)
    g_z = sp.factor(216 * u_A.subs(Av, Av_of_z))
    check(sp.expand(g_z - (z + 1) * (z - 5) ** 2) == 0)
    check(sp.expand(g_z - 32 - (z - 1) ** 2 * (z - 7)) == 0)
    check(sp.simplify(sp.diff(g_z, z).subs(z, 1)) == 0)
    p_sym, m_sym, r_sym = sp.symbols("p m r")
    lhs_log = sp.diff(r_sym * sp.log(z - 7), z).subs(z, 1)
    rhs_log = sp.diff((3 * p_sym + m_sym - 3 * r_sym) * sp.log(z) + r_sym * sp.log(1 - 7 * z), z).subs(z, 1)
    check(sp.simplify(rhs_log - lhs_log - (3 * p_sym + m_sym - sp.Rational(5, 3) * r_sym)) == 0)
    print("  PASS")


def suite_03_asymptotic_caustic_cone_and_darboux_pick():
    print("[Suite 03] Caustic slope expansion and sample graph equations...")

    eps, s, s0, s1 = sp.symbols("eps s s0 s1")
    q2, q3, q4, l1, h2, c_lam = sp.symbols("q2 q3 q4 l1 h2 c_lam")
    t = eps * s
    f_lam = eps**2 * (1 + l1 * t + h2 * t**2) + c_lam * eps**4 + q2 / 2 * t**2 + q3 / 6 * t**3 + q4 / 24 * t**4
    tang_eq = sp.expand(s * sp.diff(f_lam, s) - f_lam)
    tang_sub = sp.expand(tang_eq.subs(s, s0 + eps * s1))
    eq_e2 = sp.Poly(tang_sub, eps).nth(2)
    eq_e3 = sp.Poly(tang_sub, eps).nth(3)
    check(sp.simplify(eq_e2 - (q2 * s0**2 / 2 - 1)) == 0)
    s1_sol = sp.solve(eq_e3, s1)[0]
    a_ser = sp.series(f_lam.subs(s, s0 + eps * s1_sol) / (eps * (s0 + eps * s1_sol)), eps, 0, 3).removeO()
    a_e1 = sp.simplify(sp.Poly(a_ser, eps).nth(1).subs(s0**2, 2 / q2))
    a_e2 = sp.simplify(sp.Poly(a_ser, eps).nth(2).subs(s0**2, 2 / q2))
    check(sp.simplify(a_e1 + a_e1.subs(s0, -s0)) == 0)
    sum_e2 = sp.factor(sp.simplify(a_e2 + a_e2.subs(s0, -s0)))
    check(sp.simplify(sum_e2 - 2 * (3 * l1 * q2 + q3) / (3 * q2)) == 0)

    for rk in (2, 3):
        A_mat = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"A{i}{j}"))
        B_diag = [1] * rk + [0] * (3 - rk)
        eqs = []
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        val = (
                            (A_mat[l, i] - A_mat[i, l]) * (B_diag[j] if j == k else 0)
                            + A_mat[l, j] * (B_diag[i] if i == k else 0)
                            - A_mat[i, j] * (B_diag[l] if l == k else 0)
                            + A_mat[l, k] * (B_diag[i] if i == j else 0)
                            - A_mat[i, k] * (B_diag[l] if l == j else 0)
                        )
                        if val != 0:
                            eqs.append(val)
        sol = sp.solve(eqs, list(A_mat), dict=True)
        check(len(sol) == 1)
        A_solved = A_mat.subs(sol[0])
        b_val = A_solved[0, 0]
        check(A_solved == sp.diag(*[b_val * d_i for d_i in B_diag]))

    x1, x2, x3 = sp.symbols("x1 x2 x3")
    L_aff = 1 + 2 * x1 - x2 + 3 * x3
    Q_aff = x1**2 + 3 * x1 * x2 + 2 * x2**2 + x3**2
    f_q = (-L_aff + sp.sqrt(L_aff**2 + 4 * Q_aff)) / 2
    g_q = sp.sqrt(L_aff**2 + 4 * Q_aff)
    vars3 = [x1, x2, x3]
    p_vec = [-sp.diff(g_q, v) / g_q for v in vars3]
    B_m = [[sp.diff(f_q, u, v) for v in vars3] for u in vars3]
    for i, j, k in [(0, 0, 0), (0, 0, 1), (0, 1, 2), (1, 2, 2)]:
        check(sp.simplify(
            sp.diff(f_q, vars3[i], vars3[j], vars3[k])
            - (p_vec[i] * B_m[j][k] + p_vec[j] * B_m[i][k] + p_vec[k] * B_m[i][j])
        ) == 0)
    print("  PASS")


def suite_04_curve_and_frame_examples():
    print("[Suite 04] Curve, upper half-space and frame examples...")

    tau, sigma, c2 = sp.symbols("tau sigma c2")
    n0, n1, n2 = sp.symbols("n0 n1 n2")
    ref_n = sp.expand(2 * (1 - sigma * tau**2 / 2) * n0 - (n0 + tau * n1 + tau**2 / 2 * n2))
    curve_back = sp.expand(n0 + (-tau + c2 * tau**2) * n1 + tau**2 / 2 * n2)
    eq_tau2 = sp.Poly(ref_n - curve_back, tau).nth(2)
    check(sp.simplify(sp.solve(eq_tau2, n2)[0] - (-sigma * n0 - c2 * n1)) == 0)

    s, a, b, c, d = sp.symbols("s a b c d")
    u_sol = (a * s + b - s**2) / (2 * s - a)
    x_sub = s + u_sol
    z_sub = s**3 + 3 * s**2 * u_sol
    eq_z = sp.Poly(sp.numer(sp.together(z_sub - (c * x_sub + d))), s)
    check(sp.solve(eq_z.coeffs(), [a, b, c, d], dict=True) == [])

    w1, w2, m, t0, wY, ZY, x1, x2, n1, n2, lam_p = sp.symbols("w1 w2 m t0 wY ZY x1 x2 n1 n2 lam_p")
    R = sp.Symbol("R", positive=True)
    s_act = w1**2 + w2**2
    c1 = t0 * w1 + (m / s_act) * w2
    c2_v = t0 * w2 - (m / s_act) * w1
    cY = ZY + t0 * wY
    check(sp.simplify(c1 * w2 - c2_v * w1 - m) == 0)
    check(sp.simplify((c1 * w1 + c2_v * w2) / s_act - t0) == 0)
    X_h = sp.Matrix([1, c1**2 + c2_v**2 + cY**2 + R**2, c1, c2_v, cY])
    Xp_h = sp.Matrix([0, 2 * (c1 * w1 + c2_v * w2 + cY * wY), w1, w2, wY])

    def lor(U, V):
        return -sp.Rational(1, 2) * (U[0] * V[1] + U[1] * V[0]) + U[2] * V[2] + U[3] * V[3] + U[4] * V[4]

    position_norm = sp.simplify(lor(X_h, X_h))
    check(position_norm == -R**2 and position_norm < 0)
    check(sp.simplify(lor(X_h, Xp_h)) == 0)
    check(sp.simplify((lor(Xp_h, Xp_h) - 1).subs(wY**2, 1 - w1**2 - w2**2)) == 0)
    wn = w1 * n1 + w2 * n2
    w1p = w1 - 2 * wn * n1
    w2p = w2 - 2 * wn * n2
    check(sp.rem(sp.Poly(sp.expand(w1p**2 + w2p**2 - s_act), n2), sp.Poly(n1**2 + n2**2 - 1, n2)).is_zero)
    t0_in = (x1 * w1 + x2 * w2) / s_act - lam_p
    t0_out = (x1 * w1p + x2 * w2p) / s_act - lam_p
    check(sp.diff(sp.simplify(t0_out - t0_in), lam_p) == 0)

    t_rot = sp.Symbol("t_rot")
    c_t = (t_rot + 1 / t_rot) / 2
    s_t = (t_rot - 1 / t_rot) / (2 * sp.I)
    e1 = sp.Matrix([sp.Rational(2, 3), sp.Rational(2, 3), sp.Rational(1, 3)])
    e2 = sp.Matrix([sp.Rational(-2, 3), sp.Rational(1, 3), sp.Rational(2, 3)])
    n_vec = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), sp.Integer(0)])
    R_n = sp.eye(3) - 2 * n_vec * n_vec.T
    f1, f2 = R_n * e1, R_n * e2
    g_e1 = c_t * e1 + s_t * e2
    g_e2 = -s_t * e1 + c_t * e2
    L_in = e1.cross(e2)
    L_out = f1.cross(f2)
    check(sp.simplify(L_out + R_n * L_in) == sp.zeros(3, 1))
    check(sp.simplify(R_n * g_e1 - (c_t * f1 + s_t * f2)) == sp.zeros(3, 1))
    check(sp.simplify(R_n * g_e2 - (-s_t * f1 + c_t * f2)) == sp.zeros(3, 1))
    ep = e1 + sp.I * e2
    em = e1 - sp.I * e2
    check(sp.simplify((ep.T * ep)[0]) == 0)
    check(sp.simplify((em.T * em)[0]) == 0)
    check(sp.simplify((ep.T * em)[0] - 2) == 0)
    check(sp.simplify((t_rot * ep)[0] * ((1 / t_rot) * em)[0] - (1 - L_in[0] ** 2)) == 0)

    y2 = sp.Integer(3)
    w_vec = sp.Matrix([sp.Rational(-4, 5), sp.Rational(3, 5), sp.Integer(0)])
    check((w_vec.T * n_vec)[0] == 0)

    def eval_P_poly(u_p, u_m):
        u1 = (u_p + u_m) / 2
        u2 = (u_p - u_m) / (2 * sp.I)
        return (u1.T * w_vec)[0] ** 2 + (u1.T * n_vec)[0] ** 2 * y2 - (u2.T * w_vec)[0] ** 2

    P_in_t = sp.expand(eval_P_poly(t_rot * ep, (1 / t_rot) * em))
    P_out_t = sp.expand(eval_P_poly(t_rot * (R_n * ep), (1 / t_rot) * (R_n * em)))
    check(sp.simplify(P_out_t - P_in_t) == 0)
    C2_in = sp.simplify(P_in_t.coeff(t_rot, 2))
    C2_out = sp.simplify(P_out_t.coeff(t_rot, 2))
    check(C2_in != 0 and sp.simplify(C2_out - C2_in) == 0)
    P_swap_in_t = sp.expand(eval_P_poly(t_rot * em, (1 / t_rot) * ep))
    P_swap_out_t = sp.expand(eval_P_poly(t_rot * (R_n * em), (1 / t_rot) * (R_n * ep)))
    D2_in = sp.simplify(P_swap_in_t.coeff(t_rot, 2))
    D2_out = sp.simplify(P_swap_out_t.coeff(t_rot, 2))
    check(sp.simplify(D2_out - D2_in) == 0)
    check(sp.simplify(C2_out * D2_out - C2_in * D2_in) == 0)

    s_dist = sp.Symbol("s_dist", positive=True)
    check(sp.limit(sp.sin(s_dist) / s_dist, s_dist, 0) == 1)
    check(sp.limit(sp.sinh(s_dist) / s_dist, s_dist, 0) == 1)
    print("  PASS")


def suite_05_rotation_ranks():
    print("[Suite 05] Rotational tangency, brackets and ambient ranks in d = 3, 4, 5...")
    for d in (3, 4, 5):
        xs = sp.symbols(f"x1:{d+1}")
        vs = sp.symbols(f"v1:{d+1}")
        r2 = sum(xs[i] ** 2 for i in range(d - 1))
        nvec = [4 * r2 * xs[i] for i in range(d - 1)] + [4 * xs[d - 1] ** 3]
        for i in range(d - 1):
            for j in range(i + 1, d - 1):
                check(sp.expand(xs[i] * nvec[j] - xs[j] * nvec[i]) == 0)

        L_list = [xs[i] * vs[j] - xs[j] * vs[i] for i in range(d - 1) for j in range(i + 1, d - 1)]
        subs_pt = {xs[i]: i + 1 for i in range(d - 1)}
        subs_pt.update({vs[i]: (i + 1) ** 2 + 1 for i in range(d - 1)})
        subs_pt[xs[d - 1]] = 0
        subs_pt[vs[d - 1]] = 1
        free_vars = list(xs[: d - 1]) + list(vs[: d - 1])
        J_mat = sp.Matrix([[sp.diff(L, var).subs(subs_pt) for var in free_vars] for L in L_list])
        check(J_mat.rank() == 2 * d - 5)

        casimirs = [
            sum((xs[i] * vs[j] - xs[j] * vs[i]) ** 2 for i in range(k) for j in range(i + 1, k))
            for k in range(2, d)
        ]
        for a_i in range(len(casimirs)):
            for b_i in range(a_i + 1, len(casimirs)):
                pb_ab = sum(
                    sp.diff(casimirs[a_i], xs[m]) * sp.diff(casimirs[b_i], vs[m])
                    - sp.diff(casimirs[a_i], vs[m]) * sp.diff(casimirs[b_i], xs[m])
                    for m in range(d)
                )
                check(sp.expand(pb_ab) == 0)
        J_cas = sp.Matrix([[sp.diff(C, var).subs(subs_pt) for var in free_vars] for C in casimirs])
        check(J_cas.rank() == d - 2)
    print("  PASS")


def suite_06_symplectic_kernel_pair_ellipsoids():
    print("[Suite 06] Symplectic kernel pair (V, W) & rank loss on 3D ellipsoids (R^3, S^3, H^3)...")

    a, b, c = sp.Rational(2), sp.Rational(3), sp.Rational(5)
    P0 = sp.Matrix([sp.Integer(1), sp.Integer(1), sp.sqrt(sp.Rational(5, 6))])
    A_mat = sp.diag(1 / a, 1 / b, 1 / c)
    check(sp.simplify((P0.T * A_mat * P0)[0] - 1) == 0)

    grad0 = A_mat * P0
    n0_norm = sp.sqrt((grad0.T * grad0)[0])
    n0 = sp.simplify(grad0 / n0_norm)
    t1 = sp.Matrix([-grad0[1], grad0[0], 0])
    t2 = grad0.cross(t1)
    s_sym = sp.Symbol("s")
    v_cand = t1 + s_sym * t2
    s_sol = sp.solve(sp.simplify((v_cand.T * A_mat * v_cand)[0]), s_sym)[0]
    v_raw = sp.simplify(v_cand.subs(s_sym, s_sol))
    v_nsq = sp.simplify((v_raw.T * v_raw)[0])
    check(v_nsq != 0)
    v0 = sp.simplify(v_raw / sp.sqrt(v_nsq))
    check(sp.simplify((v0.T * n0)[0]) == 0)
    check(sp.simplify((v0.T * A_mat * v0)[0]) == 0)
    check(sp.simplify((v0.T * v0)[0] - 1) == 0)

    Dn_v0 = sp.simplify(A_mat * v0 / n0_norm - grad0 * (v0.T * A_mat * grad0)[0] / n0_norm**3)
    check(sp.simplify((Dn_v0.T * n0)[0]) == 0)
    check(sp.simplify((Dn_v0.T * v0)[0]) == 0)

    u1, u2, u3, q1, q2, q3 = sp.symbols("u1 u2 u3 q1 q2 q3")
    u_vec = sp.Matrix([u1, u2, u3])
    q_vec = sp.Matrix([q1, q2, q3])
    lam = sp.Symbol("lam")
    a_list = [a, b, c]
    expr_euc_lam = (
        sum(
            (u_vec[i] * q_vec[j] - u_vec[j] * q_vec[i]) ** 2 * (a_list[3 - i - j] - lam)
            for i in range(3)
            for j in range(i + 1, 3)
        )
        - sum(u_vec[i] ** 2 * sp.Mul(*(a_list[k] - lam for k in range(3) if k != i)) for i in range(3))
    )
    poly_lam = sp.Poly(sp.expand(expr_euc_lam), lam)
    check(poly_lam.degree() == 2)
    F1_euc, F2_euc = poly_lam.nth(1), poly_lam.nth(0)

    pb_euc = sum(sp.diff(F1_euc, q_vec[i]) * sp.diff(F2_euc, u_vec[i]) - sp.diff(F1_euc, u_vec[i]) * sp.diff(F2_euc, q_vec[i]) for i in range(3))
    check(sp.expand(pb_euc) == 0)
    u_refl = u_vec - 2 * (u_vec.T * n0)[0] * n0
    subs_P0 = {q1: P0[0], q2: P0[1], q3: P0[2]}
    subs_refl = {q1: P0[0], q2: P0[1], q3: P0[2], u1: u_refl[0], u2: u_refl[1], u3: u_refl[2]}
    check(sp.simplify(F1_euc.subs(subs_refl, simultaneous=True) - F1_euc.subs(subs_P0)) == 0)
    check(sp.simplify(F2_euc.subs(subs_refl, simultaneous=True) - F2_euc.subs(subs_P0)) == 0)

    u2_norm = u1**2 + u2**2 + u3**2
    vars6 = [q1, q2, q3, u1, u2, u3]
    subs_flex = {q1: P0[0], q2: P0[1], q3: P0[2], u1: v0[0], u2: v0[1], u3: v0[2]}
    J_F_unit = sp.Matrix([[sp.simplify(sp.diff(F / u2_norm, var).subs(subs_flex)) for var in vars6] for F in [F1_euc, F2_euc]])
    V_vec = sp.Matrix([0, 0, 0, n0[0], n0[1], n0[2]])
    W_vec = sp.Matrix([-n0[0], -n0[1], -n0[2], Dn_v0[0], Dn_v0[1], Dn_v0[2]])
    check(sp.simplify(J_F_unit * V_vec) == sp.zeros(2, 1))
    check(sp.simplify(J_F_unit * W_vec) == sp.zeros(2, 1))
    check(sp.simplify((sp.Matrix([0, 0, 0]).T * Dn_v0 - n0.T * (-n0))[0] - 1) == 0)
    check(J_F_unit.rank() == 1)

    P_sym = sp.Matrix(sp.symbols("P0 P1 P2 P3"))
    U_sym = sp.Matrix(sp.symbols("U0 U1 U2 U3"))
    vars8 = list(P_sym) + list(U_sym)

    for kappa in (1, -1):
        g_mat = sp.diag(kappa, 1, 1, 1)
        A4 = sp.diag(-1, 2, 3, 5)
        if kappa == 1:
            P0_4 = sp.Matrix([sp.sqrt(sp.Rational(109, 144)), sp.Rational(1, 3), sp.Rational(1, 4), sp.sqrt(sp.Rational(5, 72))])
        else:
            P0_4 = sp.Matrix([sp.Rational(5, 4), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 4)])
        check(sp.simplify((P0_4.T * g_mat * P0_4)[0] - kappa) == 0)
        check(sp.simplify((P0_4.T * A4 * P0_4)[0]) == 0)
        if kappa == -1:
            check_hyperbolic_center(P0_4, g_mat, A4 * P0_4)

        n_raw = g_mat.inv() * A4 * P0_4
        n_norm = sp.sqrt((n_raw.T * g_mat * n_raw)[0])
        n0_4 = sp.simplify(n_raw / n_norm)

        t1_4, t2_4 = sp.Matrix.vstack(P0_4.T * g_mat, n0_4.T * g_mat).nullspace()
        v_cand4 = t1_4 + s_sym * t2_4
        s_sol4 = sp.solve(sp.simplify((v_cand4.T * A4 * v_cand4)[0]), s_sym)[0]
        v_raw4 = sp.simplify(v_cand4.subs(s_sym, s_sol4))
        v0_4 = sp.simplify(v_raw4 / sp.sqrt(sp.simplify((v_raw4.T * g_mat * v_raw4)[0])))
        Dn4 = sp.simplify(g_mat.inv() * A4 * v0_4 / n_norm - n_raw * (v0_4.T * A4 * g_mat.inv() * A4 * P0_4)[0] / n_norm**3)

        D_eigs = [g_mat[i, i] / A4[i, i] for i in range(4)]
        expr_conf = sum(
            g_mat[i, i]
            * g_mat[j, j]
            * (P_sym[i] * U_sym[j] - P_sym[j] * U_sym[i]) ** 2
            * sp.Mul(*(D_eigs[k] - lam for k in range(4) if k != i and k != j))
            for i in range(4)
            for j in range(i + 1, 4)
        )
        poly_c = sp.Poly(sp.expand(expr_conf), lam)
        I1_c, I2_c = poly_c.nth(1), poly_c.nth(0)

        pb_c = sum(g_mat[i, i] * (sp.diff(I1_c, P_sym[i]) * sp.diff(I2_c, U_sym[i]) - sp.diff(I1_c, U_sym[i]) * sp.diff(I2_c, P_sym[i])) for i in range(4))
        check(sp.expand(pb_c) == 0)

        U_refl4 = U_sym - 2 * (U_sym.T * g_mat * n0_4)[0] * n0_4
        s_in = {P_sym[i]: P0_4[i] for i in range(4)}
        s_out = {**s_in, **{U_sym[i]: U_refl4[i] for i in range(4)}}
        check(sp.simplify(I1_c.subs(s_out, simultaneous=True) - I1_c.subs(s_in)) == 0)
        check(sp.simplify(I2_c.subs(s_out, simultaneous=True) - I2_c.subs(s_in)) == 0)

        subs_f4 = {**{P_sym[i]: P0_4[i] for i in range(4)}, **{U_sym[i]: v0_4[i] for i in range(4)}}
        J4 = sp.Matrix([[sp.simplify(sp.diff(F, var).subs(subs_f4)) for var in vars8] for F in [I1_c, I2_c]])
        V4 = sp.Matrix([0, 0, 0, 0] + list(n0_4))
        W4 = sp.Matrix(list(-n0_4) + list(Dn4))
        check(sp.simplify(J4 * V4) == sp.zeros(2, 1))
        check(sp.simplify(J4 * W4) == sp.zeros(2, 1))
        check(sp.simplify((sp.zeros(4, 1).T * g_mat * Dn4 - n0_4.T * g_mat * (-n0_4))[0] - 1) == 0)
        S0_orth = sp.Matrix.vstack(P0_4.T * g_mat, v0_4.T * g_mat).nullspace()
        T_basis = sp.Matrix.hstack(
            sp.Matrix.vstack(S0_orth[0], sp.zeros(4, 1)),
            sp.Matrix.vstack(S0_orth[1], sp.zeros(4, 1)),
            sp.Matrix.vstack(sp.zeros(4, 1), S0_orth[0]),
            sp.Matrix.vstack(sp.zeros(4, 1), S0_orth[1]),
        )
        check(sp.simplify(J4 * T_basis).rank() == 1)

    print("  PASS")
    return F1_euc, F2_euc, subs_P0, u1, u2, u3, u_refl


def suite_07_complex_flex_sharpness():
    print("[Suite 07] Angular momenta at complex flexes in R^3 and R^4...")

    t_s = sp.Symbol("t")
    x, y, z = sp.symbols("x y z")
    q1, q2, q3, u1, u2, u3 = sp.symbols("q1 q2 q3 u1 u2 u3")
    vars6 = [q1, q2, q3, u1, u2, u3]

    F_rev = x**2 + y**2 + z**2 + z**4 - 3
    P_rev = sp.Matrix([1, 0, 1])
    g_at = sp.Matrix([2, 0, 6])
    H_at = sp.diag(2, 2, 14)
    n_rev_norm = sp.sqrt(40)
    n_rev = g_at / n_rev_norm
    v_r = sp.Matrix([3, 4 * sp.I, -1]) / sp.sqrt(-6)
    f_line = sp.expand(F_rev.subs({x: P_rev[0] + t_s * v_r[0], y: P_rev[1] + t_s * v_r[1], z: P_rev[2] + t_s * v_r[2]}))
    check(f_line.coeff(t_s, 0) == 0 and f_line.coeff(t_s, 1) == 0 and f_line.coeff(t_s, 2) == 0 and f_line.coeff(t_s, 3) != 0)
    Dn_r = sp.simplify(H_at * v_r / n_rev_norm - g_at * (v_r.T * H_at * g_at)[0] / n_rev_norm**3)
    Lz = q1 * u2 - q2 * u1
    subs_r = {q1: 1, q2: 0, q3: 1, u1: v_r[0], u2: v_r[1], u3: v_r[2]}
    J_Lz = sp.Matrix([[sp.simplify(sp.diff(Lz, var).subs(subs_r)) for var in vars6]])
    check(sp.simplify(J_Lz * sp.Matrix([0, 0, 0] + list(n_rev)))[0] == 0)
    check(sp.simplify(J_Lz * sp.Matrix(list(-n_rev) + list(Dn_r)))[0] == 0)
    check(J_Lz.rank() == 1)

    x1, x2, x3, x4, v1, v2, v3, v4 = sp.symbols("x1 x2 x3 x4 v1 v2 v3 v4")
    F4_surf = x1**2 + x2**2 + x3**2 + x4**2 + x4**4 - 3
    g4_at = sp.Matrix([2, 0, 0, 6])
    H4_at = sp.diag(2, 2, 2, 14)
    n4_norm = sp.sqrt(40)
    n4_rev = g4_at / n4_norm
    v4_r = sp.Matrix([3, sp.I * sp.sqrt(17), 1, -1]) / sp.sqrt(-6)
    f4_line = sp.expand(F4_surf.subs({x1: 1 + t_s * v4_r[0], x2: t_s * v4_r[1], x3: t_s * v4_r[2], x4: 1 + t_s * v4_r[3]}))
    check(all(f4_line.coeff(t_s, j) == 0 for j in range(3)) and f4_line.coeff(t_s, 3) != 0)
    Dn4_r = sp.simplify(H4_at * v4_r / n4_norm - g4_at * (v4_r.T * H4_at * g4_at)[0] / n4_norm**3)
    L12, L13, L23 = x1 * v2 - x2 * v1, x1 * v3 - x3 * v1, x2 * v3 - x3 * v2
    pb_12_13 = sum(sp.diff(L12, xi) * sp.diff(L13, vi) - sp.diff(L12, vi) * sp.diff(L13, xi) for xi, vi in zip([x1, x2, x3, x4], [v1, v2, v3, v4]))
    check(sp.expand(pb_12_13 - L23) == 0)
    vars8_r4 = [x1, x2, x3, x4, v1, v2, v3, v4]
    subs4_r = {x1: 1, x2: 0, x3: 0, x4: 1, v1: v4_r[0], v2: v4_r[1], v3: v4_r[2], v4: v4_r[3]}
    J_L = sp.Matrix([[sp.simplify(sp.diff(L, var).subs(subs4_r)) for var in vars8_r4] for L in [L12, L13, L23]])
    check(sp.simplify(J_L * sp.Matrix([0, 0, 0, 0] + list(n4_rev))) == sp.zeros(3, 1))
    check(sp.simplify(J_L * sp.Matrix(list(-n4_rev) + list(Dn4_r))) == sp.zeros(3, 1))
    orth4 = v4_r.T.nullspace()
    T_G0_4 = sp.Matrix.hstack(
        *[sp.Matrix.vstack(w, sp.zeros(4, 1)) for w in orth4],
        *[sp.Matrix.vstack(sp.zeros(4, 1), w) for w in orth4],
    )
    check(sp.simplify(J_L * T_G0_4).rank() == 3)
    print("  PASS")


def suite_08_clifford_torus_S3():
    print("[Suite 08] Non-convex nonsingular quadric on S^3 (Clifford torus)...")

    P_sym = sp.Matrix(sp.symbols("P0 P1 P2 P3"))
    U_sym = sp.Matrix(sp.symbols("U0 U1 U2 U3"))
    vars8 = list(P_sym) + list(U_sym)

    g_S3 = sp.eye(4)
    A_clif = sp.diag(1, 1, -1, -1)
    P_clif = sp.Matrix([sp.Rational(1, 2)] * 4)
    check((P_clif.T * g_S3 * P_clif)[0] == 1 and (P_clif.T * A_clif * P_clif)[0] == 0)
    n_clif = A_clif * P_clif
    check((n_clif.T * n_clif)[0] == 1 and (n_clif.T * P_clif)[0] == 0)
    v_clif = sp.Matrix([sp.Rational(1, 2), sp.Rational(-1, 2), sp.Rational(1, 2), sp.Rational(-1, 2)])
    check((v_clif.T * P_clif)[0] == 0 and (v_clif.T * n_clif)[0] == 0)
    check((v_clif.T * v_clif)[0] == 1 and (v_clif.T * A_clif * v_clif)[0] == 0)
    Dn_clif = A_clif * v_clif
    J01 = P_sym[0] * U_sym[1] - P_sym[1] * U_sym[0]
    J23 = P_sym[2] * U_sym[3] - P_sym[3] * U_sym[2]
    check(sum(sp.diff(J01, P_sym[i]) * sp.diff(J23, U_sym[i]) - sp.diff(J01, U_sym[i]) * sp.diff(J23, P_sym[i]) for i in range(4)) == 0)
    U_r_clif = U_sym - 2 * (U_sym.T * n_clif)[0] * n_clif
    s_cl_in = {P_sym[i]: P_clif[i] for i in range(4)}
    s_cl_out = {**s_cl_in, **{U_sym[i]: U_r_clif[i] for i in range(4)}}
    check(sp.expand(J01.subs(s_cl_out, simultaneous=True) - J01.subs(s_cl_in)) == 0)
    check(sp.expand(J23.subs(s_cl_out, simultaneous=True) - J23.subs(s_cl_in)) == 0)
    subs_clif = {**{P_sym[i]: P_clif[i] for i in range(4)}, **{U_sym[i]: v_clif[i] for i in range(4)}}
    J_clif = sp.Matrix([[sp.diff(F, var).subs(subs_clif) for var in vars8] for F in [J01, J23]])
    check(J_clif * sp.Matrix([0, 0, 0, 0] + list(n_clif)) == sp.zeros(2, 1))
    check(J_clif * sp.Matrix(list(-n_clif) + list(Dn_clif)) == sp.zeros(2, 1))
    S_cl_orth = sp.Matrix.vstack(P_clif.T, v_clif.T).nullspace()
    T_cl = sp.Matrix.hstack(
        sp.Matrix.vstack(S_cl_orth[0], sp.zeros(4, 1)),
        sp.Matrix.vstack(S_cl_orth[1], sp.zeros(4, 1)),
        sp.Matrix.vstack(sp.zeros(4, 1), S_cl_orth[0]),
        sp.Matrix.vstack(sp.zeros(4, 1), S_cl_orth[1]),
    )
    check((J_clif * T_cl).rank() == 1)
    print("  PASS")


def suite_09_plucker_coprimality_and_plus_one(F1_euc, F2_euc, subs_P0, u1, u2, u3, u_refl):
    print("[Suite 09] Gcd and reflection signs on Suite 6's Euclidean pencil...")

    A_pl = sp.expand((F1_euc + 2 * F2_euc).subs(subs_P0))
    B_pl = sp.expand((F1_euc - 3 * F2_euc).subs(subs_P0))
    check(sp.gcd(A_pl, B_pl) == 1)
    check(sp.simplify(A_pl.subs({u1: u_refl[0], u2: u_refl[1], u3: u_refl[2]}, simultaneous=True) - A_pl) == 0)
    check(sp.simplify(B_pl.subs({u1: u_refl[0], u2: u_refl[1], u3: u_refl[2]}, simultaneous=True) - B_pl) == 0)
    c00, c01, c02, c11, c12, c22 = sp.symbols("c00 c01 c02 c11 c12 c22")
    Q_gen = c00 * u1**2 + c01 * u1 * u2 + c02 * u1 * u3 + c11 * u2**2 + c12 * u2 * u3 + c22 * u3**2
    Q_anti = sp.expand(Q_gen - Q_gen.subs(u3, -u3))
    check(sp.rem(Q_anti, u3, u3) == 0)
    print("  PASS")


def suite_10_formal_moving_flex_law():
    print("[Suite 10] Recentered flex jets at fixed centers in R^3, S^3, H^3 and H^4...")

    t, X, eps, tau, A_sym = sp.symbols("t X eps tau A")
    # This offset keeps the graph center in the hyperbolic chart.
    al_val, be_val, t_star_val = sp.Rational(1, 5), sp.Rational(1, 35), sp.Rational(1, 3)
    c_adj = sp.Symbol("c_adj")
    f_gen = (
        t * X
        + c_adj * X**2
        + t**3
        + sp.Rational(1, 2) * t**2 * X
        + sp.Rational(1, 3) * t * X**2
        + sp.Rational(1, 4) * X**3
        + sp.Rational(1, 5) * t**4
    )
    h_gen = f_gen.subs(X, be_val + al_val * t)
    c_adj_sol = sp.solve(sp.diff(h_gen, t, 2).subs(t, t_star_val), c_adj)[0]
    f_exact = sp.expand(f_gen.subs(c_adj, c_adj_sol))
    f_t_fn, f_X_fn = sp.diff(f_exact, t), sp.diff(f_exact, X)

    h_exact = f_exact.subs(X, be_val + al_val * t)
    mu_val = sp.Rational(sp.diff(h_exact, t, 3).subs(t, t_star_val), 6)
    check(sp.diff(h_exact, t, 2).subs(t, t_star_val) == 0 and mu_val != 0)
    X_star_val = be_val + al_val * t_star_val
    y_star_val = h_exact.subs(t, t_star_val)
    a_star_val = sp.diff(h_exact, t).subs(t, t_star_val)
    b_star_val = y_star_val - a_star_val * t_star_val
    check(f_t_fn.subs({t: t_star_val, X: X_star_val}) != 0)
    check(f_X_fn.subs({t: t_star_val, X: X_star_val}) != 0)
    check((t_star_val * f_t_fn + X_star_val * f_X_fn - f_exact).subs({t: t_star_val, X: X_star_val}) != 0)

    G_tang = sp.Matrix([[sp.Rational(2, 3), sp.Rational(1, 4)], [sp.Rational(1, 4), sp.Rational(5, 3)]])
    dt2, dt3 = sp.symbols("dt2 dt3")

    for kappa in (0, 1, -1):
        G4 = sp.zeros(4, 4)
        G4[0, 0] = kappa
        G4[1:3, 1:3] = G_tang
        G4[3, 3] = 1

        t_eps = t_star_val + eps * tau
        X_eps = be_val + al_val * t_eps
        y_eps = poly_trunc(f_exact.subs({t: t_eps, X: X_eps}), eps, 5)
        a_inc = a_star_val + eps**2 * A_sym
        b_inc = sp.expand(y_eps - a_inc * t_eps)
        B0_inc = poly_trunc(b_inc - b_star_val + t_star_val * (a_inc - a_star_val), eps, 4)
        check(sp.expand(B0_inc - eps**3 * (mu_val * tau**3 - A_sym * tau)) == 0)

        P_eps = sp.Matrix([1, t_eps, X_eps, y_eps])
        U_inc = sp.Matrix([0, 1, al_val, a_inc])
        ft_e = poly_trunc(f_t_fn.subs({t: t_eps, X: X_eps}), eps, 4)
        fX_e = poly_trunc(f_X_fn.subs({t: t_eps, X: X_eps}), eps, 4)
        nu_eps = sp.Matrix([poly_trunc(t_eps * ft_e + X_eps * fX_e - y_eps, eps, 4), -ft_e, -fX_e, sp.Integer(1)])
        check(poly_trunc((nu_eps.T * P_eps)[0], eps, 4) == 0)
        if kappa == -1:
            check_hyperbolic_center(P_eps.subs(eps, 0), G4, nu_eps.subs(eps, 0))

        N_eps = G4 * nu_eps
        num_r = poly_trunc((nu_eps.T * U_inc)[0], eps, 4)
        den_r = poly_trunc((nu_eps.T * N_eps)[0], eps, 4)
        coeff_r = rat_series(2 * num_r, den_r, eps, 4)
        U_ref = sp.Matrix([poly_trunc(U_inc[i] - coeff_r * N_eps[i], eps, 4) for i in range(4)])
        U_aff = sp.Matrix([poly_trunc(U_ref[i] - U_ref[0] * P_eps[i], eps, 4) for i in range(4)])
        check(U_aff[0] == 0)

        al_ref = rat_series(U_aff[2], U_aff[1], eps, 4)
        a_ref = rat_series(U_aff[3], U_aff[1], eps, 4)
        be_ref = poly_trunc(X_eps - al_ref * t_eps, eps, 4)
        b_ref = poly_trunc(y_eps - a_ref * t_eps, eps, 4)
        check(sp.Poly(sp.expand(al_ref - al_val), eps).nth(2) != 0)

        t_s_ref = t_star_val + eps**2 * dt2 + eps**3 * dt3
        h_ref_expr = f_exact.subs(X, be_ref + al_ref * t)
        h_ref_tt_ser = poly_trunc(sp.diff(h_ref_expr, t, 2).subs(t, t_s_ref), eps, 4)
        sol_dt2 = sp.solve(sp.Poly(h_ref_tt_ser, eps).nth(2), dt2)[0]
        sol_dt3 = sp.solve(sp.Poly(sp.expand(h_ref_tt_ser.subs(dt2, sol_dt2)), eps).nth(3), dt3)[0]
        t_s_ref_exact = t_star_val + eps**2 * sol_dt2 + eps**3 * sol_dt3

        y_s_ref = poly_trunc(h_ref_expr.subs(t, t_s_ref_exact), eps, 4)
        a_s_ref = poly_trunc(sp.diff(h_ref_expr, t).subs(t, t_s_ref_exact), eps, 4)
        b_s_ref = poly_trunc(y_s_ref - a_s_ref * t_s_ref_exact, eps, 4)

        A0_ref = poly_trunc(a_ref - a_s_ref, eps, 3)
        B0_ref = poly_trunc(b_ref - b_s_ref + t_s_ref_exact * (a_ref - a_s_ref), eps, 4)
        check(sp.expand(A0_ref - eps**2 * (6 * mu_val * tau**2 - A_sym)) == 0)
        check(sp.expand(B0_ref - eps**3 * (mu_val * tau**3 - (6 * mu_val * tau**2 - A_sym) * tau)) == 0)

    X2, X3 = sp.symbols("X2 X3")
    al2_v, al3_v = sp.Rational(1, 5), sp.Rational(-1, 6)
    be2_v, be3_v = sp.Rational(1, 7), sp.Rational(1, 8)
    t4_star = sp.Rational(1, 4)
    f4_gen = t * X2 + c_adj * X2**2 + sp.Rational(1, 2) * X3**2 + t * X3 + t**3 + sp.Rational(1, 3) * t**2 * X2 + sp.Rational(1, 4) * X2 * X3**2
    h4_gen = f4_gen.subs({X2: be2_v + al2_v * t, X3: be3_v + al3_v * t})
    c4_sol = sp.solve(sp.diff(h4_gen, t, 2).subs(t, t4_star), c_adj)[0]
    f4_ex = sp.expand(f4_gen.subs(c_adj, c4_sol))
    h4_ex = f4_ex.subs({X2: be2_v + al2_v * t, X3: be3_v + al3_v * t})
    mu4 = sp.Rational(sp.diff(h4_ex, t, 3).subs(t, t4_star), 6)
    check(sp.diff(h4_ex, t, 2).subs(t, t4_star) == 0 and mu4 != 0)
    a4_s = sp.diff(h4_ex, t).subs(t, t4_star)

    G5 = sp.Matrix([
        [-1, 0, 0, 0, 0],
        [0, sp.Rational(3, 2), sp.Rational(1, 5), sp.Rational(-1, 7), 0],
        [0, sp.Rational(1, 5), sp.Rational(4, 3), sp.Rational(1, 3), 0],
        [0, sp.Rational(-1, 7), sp.Rational(1, 3), sp.Rational(5, 4), 0],
        [0, 0, 0, 0, 1],
    ])
    t4_e = t4_star + eps * tau
    X2_e, X3_e = be2_v + al2_v * t4_e, be3_v + al3_v * t4_e
    y4_e = poly_trunc(f4_ex.subs({t: t4_e, X2: X2_e, X3: X3_e}), eps, 5)
    a4_inc = a4_s + eps**2 * A_sym
    P5_e = sp.Matrix([1, t4_e, X2_e, X3_e, y4_e])
    U5_inc = sp.Matrix([0, 1, al2_v, al3_v, a4_inc])
    f4t_e = poly_trunc(sp.diff(f4_ex, t).subs({t: t4_e, X2: X2_e, X3: X3_e}), eps, 4)
    f42_e = poly_trunc(sp.diff(f4_ex, X2).subs({t: t4_e, X2: X2_e, X3: X3_e}), eps, 4)
    f43_e = poly_trunc(sp.diff(f4_ex, X3).subs({t: t4_e, X2: X2_e, X3: X3_e}), eps, 4)
    nu5_e = sp.Matrix([poly_trunc(t4_e * f4t_e + X2_e * f42_e + X3_e * f43_e - y4_e, eps, 4), -f4t_e, -f42_e, -f43_e, sp.Integer(1)])
    check_hyperbolic_center(P5_e.subs(eps, 0), G5, nu5_e.subs(eps, 0))
    N5_e = G5 * nu5_e
    c5_r = rat_series(2 * poly_trunc((nu5_e.T * U5_inc)[0], eps, 4), poly_trunc((nu5_e.T * N5_e)[0], eps, 4), eps, 4)
    U5_r = sp.Matrix([poly_trunc(U5_inc[i] - c5_r * N5_e[i], eps, 4) for i in range(5)])
    U5_aff = sp.Matrix([poly_trunc(U5_r[i] - U5_r[0] * P5_e[i], eps, 4) for i in range(5)])
    al2_r = rat_series(U5_aff[2], U5_aff[1], eps, 4)
    al3_r = rat_series(U5_aff[3], U5_aff[1], eps, 4)
    a4_r = rat_series(U5_aff[4], U5_aff[1], eps, 4)
    be2_r = poly_trunc(X2_e - al2_r * t4_e, eps, 4)
    be3_r = poly_trunc(X3_e - al3_r * t4_e, eps, 4)
    b4_r = poly_trunc(y4_e - a4_r * t4_e, eps, 4)
    check(sp.Poly(sp.expand(al2_r - al2_v), eps).nth(2) != 0)

    t4_s_r = t4_star + eps**2 * dt2 + eps**3 * dt3
    h4_r_ex = f4_ex.subs({X2: be2_r + al2_r * t, X3: be3_r + al3_r * t})
    h4_tt_ser = poly_trunc(sp.diff(h4_r_ex, t, 2).subs(t, t4_s_r), eps, 4)
    s4_dt2 = sp.solve(sp.Poly(h4_tt_ser, eps).nth(2), dt2)[0]
    s4_dt3 = sp.solve(sp.Poly(sp.expand(h4_tt_ser.subs(dt2, s4_dt2)), eps).nth(3), dt3)[0]
    t4_s_exact = t4_star + eps**2 * s4_dt2 + eps**3 * s4_dt3
    y4_sr = poly_trunc(h4_r_ex.subs(t, t4_s_exact), eps, 4)
    a4_sr = poly_trunc(sp.diff(h4_r_ex, t).subs(t, t4_s_exact), eps, 4)
    b4_sr = poly_trunc(y4_sr - a4_sr * t4_s_exact, eps, 4)
    check(sp.expand(poly_trunc(a4_r - a4_sr, eps, 3) - eps**2 * (6 * mu4 * tau**2 - A_sym)) == 0)
    check(sp.expand(poly_trunc(b4_r - b4_sr + t4_s_exact * (a4_r - a4_sr), eps, 4) - eps**3 * (mu4 * tau**3 - (6 * mu4 * tau**2 - A_sym) * tau)) == 0)

    x_c = sp.Symbol("x_c")
    check(sp.expand(4 * (3 * tau**2 + x_c) ** 3 - 27 * (-2 * tau**3 - tau * x_c) ** 2 - x_c**2 * (9 * tau**2 + 4 * x_c)) == 0)
    print("  PASS")


def suite_11_umbilic_quadrics_and_pde():
    print("[Suite 11] Umbilic determinant and cancellation using the cubic equation...")

    lam_u, kap_u, c0_u, c1_u = sp.symbols("lam_u kap_u c0_u c1_u")
    g_u = sp.diag(kap_u, 1, 1, 1)
    Cf = sp.Matrix([kap_u * c0_u, c1_u, 0, 0])
    Q_umb = Cf * Cf.T - kap_u * lam_u**2 * g_u
    det_Q = sp.expand(Q_umb.det().subs(c1_u**2, 1 + kap_u * lam_u**2 - kap_u * c0_u**2))
    for kv in (1, -1):
        check(sp.simplify(det_Q.subs(kap_u, kv) - (-kv * lam_u**2) ** 4 * kv * (-1 / (kv * lam_u**2))) == 0)

    p_s = sp.symbols("p1 p2 p3")
    B_s = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"B{min(i,j)}{max(i,j)}"))
    f1_s = sp.symbols("f1 f2 f3")
    g_sym, a_sym = sp.symbols("g_s a_s")
    for i in range(3):
        for j in range(3):
            for k in range(3):
                f_ijk = p_s[i] * B_s[j, k] + p_s[j] * B_s[i, k] + p_s[k] * B_s[i, j]
                l_i = -p_s[i] * g_sym - a_sym * f1_s[i]
                d3Q = sp.expand(l_i * B_s[j, k] + a_sym * B_s[j, k] * f1_s[i] - p_s[j] * g_sym * B_s[i, k] - p_s[k] * g_sym * B_s[i, j] + g_sym * f_ijk)
                check(d3Q == 0)
    print("  PASS")


def suite_12_quadric_rank_formula():
    print("[Suite 12] Tangent ranks at three points on quadrics in P^4...")

    for r_A, A_test, p_test in [
        (5, sp.diag(-1, 1, 2, 3, 4), sp.Matrix([sp.sqrt(10), 1, 1, 1, 1])),
        (4, sp.diag(-1, 1, 2, 3, 0), sp.Matrix([sp.sqrt(6), 1, 1, 1, 0])),
        (3, sp.diag(-1, 1, 2, 0, 0), sp.Matrix([sp.sqrt(3), 1, 1, 0, 0])),
    ]:
        check(sp.simplify((p_test.T * A_test * p_test)[0]) == 0)
        check(A_test * p_test != sp.zeros(5, 1))
        Ap_orth = (p_test.T * A_test).nullspace()
        M_sel = p_test
        tang_basis = []
        for w in Ap_orth:
            cand = sp.Matrix.hstack(M_sel, w)
            if cand.rank() > M_sel.rank():
                M_sel = cand
                tang_basis.append(w)
        check(len(tang_basis) == 3)
        B_tang = sp.Matrix.hstack(*tang_basis)
        II_mat = sp.simplify(B_tang.T * A_test * B_tang)
        check(II_mat.rank() == r_A - 2)
    print("  PASS")


def suite_13_chords_and_plucker_contractions():
    print("[Suite 13] Chord identities and projective contractions in S^3 and H^3...")

    s1, s2, s3, t1_c, t2_c, t3_c, gXY_s = sp.symbols("s1 s2 s3 t1 t2 t3 gXY")
    for kappa in (1, -1):
        g_m = sp.diag(kappa, 1, 1, 1)
        r2_s = s1**2 + s2**2 + s3**2
        den_s = (1 + r2_s) if kappa == 1 else (1 - r2_s)
        num_s = sp.Matrix([1 - r2_s if kappa == 1 else 1 + r2_s, 2 * s1, 2 * s2, 2 * s3])
        check(sp.expand((num_s.T * g_m * num_s)[0] - kappa * den_s**2) == 0)
        check(sp.expand(gXY_s - kappa * gXY_s * kappa) == 0)
        check(sp.expand(kappa - 2 * kappa * gXY_s**2 + (kappa**2) * (gXY_s**2) * kappa - kappa * (1 - gXY_s**2)) == 0)

        X_pt = num_s / den_s
        Y_pt = X_pt.subs({s1: t1_c, s2: t2_c, s3: t3_c})
        samp = {
            s1: sp.Rational(1, 5),
            s2: sp.Rational(1, 7),
            s3: sp.Rational(1, 11),
            t1_c: sp.Rational(1, 3),
            t2_c: sp.Rational(-1, 4),
            t3_c: sp.Rational(1, 9),
        }
        Xs, Ys = X_pt.subs(samp), Y_pt.subs(samp)
        if kappa == -1:
            for point in (Xs, Ys):
                check(point[0] > 0 and point.dot(g_m * point) == -1)
        gXY_v = (Xs.T * g_m * Ys)[0]
        wXY_s = Ys - kappa * gXY_v * Xs
        wYX_s = Xs - kappa * gXY_v * Ys
        check((wXY_s.T * g_m * Xs)[0] == 0)
        check((wXY_s.T * g_m * wXY_s)[0] == kappa * (1 - gXY_v**2))

        def wedge(av, bv):
            return [sp.simplify(av[i] * bv[j] - av[j] * bv[i]) for i in range(4) for j in range(i + 1, 4)]

        check(wedge(Xs, wXY_s) == wedge(Ys, -wYX_s))
        # These are projective cuts. X_0 = 0 misses the hyperbolic chart.
        h1_v = sp.Matrix([1, 0, 0, 0])
        h2_v = sp.Matrix([0, 0, 0, 1])
        v1_int = (h1_v.T * Xs)[0] * Ys - (h1_v.T * Ys)[0] * Xs
        v2_int = (h2_v.T * Xs)[0] * Ys - (h2_v.T * Ys)[0] * Xs
        check((h1_v.T * v1_int)[0] == 0 and (h2_v.T * v2_int)[0] == 0)
        w_orig = wedge(Xs, Ys)
        w_int = wedge(v1_int, v2_int)
        ratios = [sp.simplify(w_int[k] / w_orig[k]) for k in range(6) if w_orig[k] != 0]
        check(len(set(ratios)) == 1 and ratios[0] != 0)
    print("  PASS")


def main():
    t0 = time.time()
    suite_01_triaxial_quadrics()
    suite_02_fixed_flex_jet_and_cusp()
    suite_03_asymptotic_caustic_cone_and_darboux_pick()
    suite_04_curve_and_frame_examples()
    suite_05_rotation_ranks()
    F1_euc, F2_euc, subs_P0, u1, u2, u3, u_refl = suite_06_symplectic_kernel_pair_ellipsoids()
    suite_07_complex_flex_sharpness()
    suite_08_clifford_torus_S3()
    suite_09_plucker_coprimality_and_plus_one(F1_euc, F2_euc, subs_P0, u1, u2, u3, u_refl)
    suite_10_formal_moving_flex_law()
    suite_11_umbilic_quadrics_and_pde()
    suite_12_quadric_rank_formula()
    suite_13_chords_and_plucker_contractions()
    print(f"\nAll 13 suites passed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
