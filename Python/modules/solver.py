import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import cg, LinearOperator

from .kernel import bl_apply_fft, SELF


# =========================================================================
# HELPER: Tilt displacement vector (sign-agnostic reference)
# =========================================================================
def build_tilt_displacement(P, G):
    """
    Dimensionless misalignment profile  u_tilt_i = -[ (x_i/d) Lambda_xz + (y_i/d) Lambda_yz ],
    shifted by a CONSTANT so that max_{i in A0} u_tilt_i = 0 over the INITIAL active set A0.
    Hence u0 is the displacement of the first-contact (most stretched) fibril, for any sign of Lambda,
    any patch shape and any defect position.  The constant is fixed once (A0 is never updated).
    """
    X, Y = G['coords'][:, 0], G['coords'][:, 1]          # coordinates in units of d
    raw = -(X * P['Lambda_xz'] + Y * P['Lambda_yz'])
    return raw - raw[G['mask_active']].max()


# =========================================================================
# LINEAR SYSTEM  C f = u   restricted to the attached set
# =========================================================================
class _LinearSystem:
    """Solves C_AA f = rhs for the currently attached set A, in 'matrix' or 'fft' mode."""

    def __init__(self, P, G, K):
        self.G, self.K = G, K
        self.matrix = P['method'].lower() == 'matrix'
        self.pcg_rtol = P.get('pcg_rtol', 1e-10)
        self.pcg_maxiter = P.get('pcg_maxiter', 1000)
        self.n_solves = 0
        self.pcg_iters = []            # iterations of every PCG solve
        self.pcg_failures = 0

    # ---- dense mode ------------------------------------------------------
    def _solve_dense(self, att, rhs_list):
        idx = np.flatnonzero(att)
        pos = np.searchsorted(self.K['map_active_indices'], idx)
        C_sub = self.K['C_matrix'][np.ix_(pos, pos)]
        try:                                   # Cholesky: one factorisation for all right-hand sides,
            cf = cho_factor(C_sub, check_finite=False)   # and a free positive-definiteness test
        except np.linalg.LinAlgError as e:
            raise RuntimeError("Compliance matrix is not positive definite (Cholesky failed). "
                               "Check graded stiffness / parameters.") from e
        out = []
        for r in rhs_list:
            f = np.zeros(self.G['N_grid'])
            f[idx] = cho_solve(cf, r[idx], check_finite=False)
            out.append(f)
        self.n_solves += len(rhs_list)
        return out

    # ---- FFT + PCG mode --------------------------------------------------
    def _solve_pcg(self, att, rhs_list, x0_list):
        G, K = self.G, self.K
        idx = np.flatnonzero(att)
        n = len(idx)
        ah, Cfib = K['alpha_hat'], K['C_fib']

        def A_fun(f):
            F = np.zeros(G['N_grid']); F[idx] = f
            return (ah * bl_apply_fft(F, G, K) + Cfib * F)[idx]

        A = LinearOperator((n, n), matvec=A_fun, dtype=float)
        dterm = Cfib[idx] + ah * SELF
        M = LinearOperator((n, n), matvec=lambda r: r / dterm, dtype=float)

        out = []
        for r, x0 in zip(rhs_list, x0_list):
            count = [0]
            def cb(_):
                count[0] += 1
            b = r[idx]
            if not np.any(b):                      # trivial right-hand side
                out.append(np.zeros(G['N_grid'])); continue
            f, info = cg(A, b, x0=None if x0 is None else x0[idx],
                         rtol=self.pcg_rtol, atol=0.0, maxiter=self.pcg_maxiter, M=M, callback=cb)
            self.pcg_iters.append(count[0])
            if info != 0:
                self.pcg_failures += 1
                warnings.warn(f"PCG did not converge (info={info}, {count[0]} iterations, n={n}).")
            full = np.zeros(G['N_grid']); full[idx] = f
            out.append(full)
        self.n_solves += len(rhs_list)
        return out

    def solve(self, att, rhs_list, x0_list=None):
        if self.matrix:
            return self._solve_dense(att, rhs_list)
        if x0_list is None:
            x0_list = [None] * len(rhs_list)
        return self._solve_pcg(att, rhs_list, x0_list)


# =========================================================================
# Main solver
# =========================================================================
def solver(P, G, K):
    """
    Module 3: Event-driven quasi-static pull-off.

    For a fixed attached set A the response is linear: f(u0) = u0*f_flat + f_tilt.
    Loop:
      1. solve for f_flat, f_tilt on A (warm-started);
      2. if some fibril is overloaded at the current u0 (avalanche): detach the MOST LOADED one
         (or its ties) at fixed u0 and re-solve -- no simultaneous removal of several overloaded
         fibrils unless P['avalanche']='batch';
      3. otherwise advance u0 to the next detachment, record the pre-event force, and detach.
    The force history stores BOTH the pre-event and the post-avalanche value at each event
    displacement, so that a straight-line plot reproduces the true sawtooth.

    Options (P): 'avalanche' ('sequential' | 'batch'), 'tol_event' (1e-7), 'pcg_rtol' (1e-10),
                 'pcg_maxiter' (1000), 'f_c' (reporting cap, see below).
    Output S: u_history, F_history (normalised by N0 f_max), F_history_active (by N_active f_max),
              F_max, u_at_Fmax, n_events, n_solves, pcg_iters, cap_active, f_min_seen, Lambda.

    Optional snapshots (P['snapshots'] = True; used by the application figures): the force field f_i/f_max of
    three states is stored in S['snap'][early|peak|drop], each a dict with
      'u' : displacement u0/u_ref of the state       'F' : normalized force F/(N0 f_max)
      'f' : [N_grid] f_i/f_max (NaN if the fibril is not attached)      'att' : [N_grid] attached mask
    early : state at u0 = P['snap_early'] (absolute); if None/NaN, at u0 = P['snap_early_frac'] (default 1)
            times the displacement of the first detachment (default: onset of the first detachment)
    peak  : pre-event state of the maximum force
    drop  : pre-event state of the avalanche with the largest force drop AFTER the peak (= peak if none)

    Buckling cap: P['f_c'] only modifies the REPORTED force (post-processing heuristic); the
    equilibrium is not re-solved with buckled fibrils.  S['cap_active'] tells whether it ever acted.
    """
    print(f"Solver: Starting event-driven loop ({P['method']} mode)...")
    tol = P.get('tol_event', 1e-7)
    batch = P.get('avalanche', 'sequential').lower() == 'batch'
    f_c = P.get('f_c', -np.inf)
    N0, Nact = G['N0'], G['N_active']

    u_tilt = build_tilt_displacement(P, G)
    u_flat = np.ones(G['N_grid'])

    Lam = np.hypot(P['Lambda_xz'], P['Lambda_yz'])      # stretch difference between neighboring fibrils / u_ref (Lambda = d~ s tan(theta))
    print(f"Solver: misalignment Lambda = d~ s tan(theta) = {Lam:.4g} per fibril spacing")

    LS = _LinearSystem(P, G, K)
    att = ~G['mask_passive']
    u = 0.0
    u_hist, F_hist, F_hist_act = [0.0], [0.0], [0.0]
    cap_active, f_min_seen, terminated_early = False, np.inf, False
    f_flat_prev = f_tilt_prev = None
    in_aval = False

    # Optional snapshots of the force field (see docstring)
    snap_on = bool(P.get('snapshots', False))
    snap = dict(early=None, peak=None, drop=None)
    snap_pre, snap_Fpk, snap_best_drop = None, -np.inf, 0.0
    u_early = P.get('snap_early', None)
    u_early = np.nan if u_early is None else float(u_early)
    early_frac = P.get('snap_early_frac', 1.0)

    def make_snap(u_, f, att_):
        return dict(u=u_, F=np.nan, f=f, att=att_)

    def track(f_cur):
        # lowest force over the states visited after the first advance (pre-event, intermediate avalanche
        # states, post-avalanche).  If it is >= f_c, the linear solution coincides with the nonlinear
        # (buckling) solution at every one of these states.
        nonlocal cap_active, f_min_seen
        fm = f_cur[att].min()
        f_min_seen = min(f_min_seen, fm)
        if np.isfinite(f_c) and fm < f_c:
            cap_active = True

    def report(f_cur):
        f = f_cur[att].copy()
        if np.isfinite(f_c):
            f[f < f_c] = f_c          # reporting heuristic only
        return f.sum()

    def record(u_, Fsum):
        u_hist.append(u_); F_hist.append(Fsum / N0); F_hist_act.append(Fsum / Nact)

    while att.any():
        # --- 1. two linear systems on the current attached set (superposition) ---
        f_flat, f_tilt = LS.solve(att, [u_flat, u_tilt], [f_flat_prev, f_tilt_prev])
        f_flat_prev, f_tilt_prev = f_flat, f_tilt

        f_cur = u * f_flat + f_tilt
        fmax = f_cur[att].max()
        if in_aval:
            track(f_cur)

        if fmax < 1.0 - tol:
            # --- stable at the current u0 ---
            if in_aval:                       # close the avalanche: post-detachment force at fixed u0
                record(u, report(f_cur)); in_aval = False
                if snap_on and snap_pre['F'] - F_hist[-1] > snap_best_drop:     # largest drop after the peak
                    snap_best_drop = snap_pre['F'] - F_hist[-1]; snap['drop'] = snap_pre
            # --- 3. next event ---
            valid = att & (f_flat > np.finfo(float).eps)
            if not valid.any():               # guard: no fibril can be loaded further
                warnings.warn("No attached fibril carries positive flat-pull force: stopping. "
                              "Check positive definiteness of the compliance operator.")
                terminated_early = True
                break
            crit = np.full(G['N_grid'], np.inf)
            crit[valid] = (1.0 - f_tilt[valid]) / f_flat[valid]
            u_prev = u
            u = max(crit.min(), u)
            if snap_on and snap['early'] is None:   # early state: exact, since f is linear in u0 between events
                if np.isnan(u_early):
                    u_early = early_frac * u
                if u_prev <= u_early <= u:
                    snap['early'] = make_snap(u_early, u_early * f_flat + f_tilt, att.copy())
            f_cur = u * f_flat + f_tilt
            track(f_cur)
            record(u, report(f_cur))          # pre-event force
            in_aval = True
            fmax = f_cur[att].max()
            if snap_on:
                snap_pre = make_snap(u, f_cur, att.copy()); snap_pre['F'] = F_hist[-1]
                if snap_pre['F'] > snap_Fpk:    # new peak: only drops after it count
                    snap_Fpk = snap_pre['F']; snap['peak'] = snap_pre; snap['drop'] = None; snap_best_drop = 0.0

        # --- 2. detach (always at least the most loaded fibril, plus its ties) ---
        if batch:
            sel = att & (f_cur >= 1.0 - tol)
        else:
            sel = att & (f_cur >= fmax * (1.0 - tol))
        att = att & ~sel

    if in_aval and not att.any():
        record(u, 0.0)                        # everything detached: post-avalanche force is zero
        if snap_on and snap_pre['F'] > snap_best_drop:
            snap['drop'] = snap_pre

    S = dict(u_history=np.array(u_hist), F_history=np.array(F_hist),
             F_history_active=np.array(F_hist_act))
    i = int(np.argmax(S['F_history']))
    S['F_max'], S['u_at_Fmax'] = S['F_history'][i], S['u_history'][i]
    S.update(n_events=len(u_hist) // 2, n_solves=LS.n_solves, pcg_iters=np.array(LS.pcg_iters),
             pcg_failures=LS.pcg_failures, cap_active=cap_active, f_min_seen=f_min_seen,
             Lambda=Lam, terminated_early=terminated_early)
    if snap_on:
        if snap['drop'] is None:
            snap['drop'] = snap['peak']
        if snap['early'] is None:
            warnings.warn(f"Early snapshot not reached (u0 = {u_early:g} > last event): S['snap']['early'] is None.")
        for k, s_ in snap.items():
            if s_ is not None:     # store the force field of attached fibrils only, normalized by f_max
                f_ = np.full(G['N_grid'], np.nan); f_[s_['att']] = s_['f'][s_['att']]
                fr = s_['f'].copy()
                if np.isfinite(f_c):
                    fr[fr < f_c] = f_c
                s_['F'] = fr[s_['att']].sum() / N0
                s_['f'] = f_
        S['snap'] = snap
    msg = f"Solver: Finished. F_max = {S['F_max']:.4f} (F/N0 fmax) at u = {S['u_at_Fmax']:.4f}"
    if len(LS.pcg_iters):
        msg += f" | PCG iterations: mean {np.mean(LS.pcg_iters):.1f}, max {np.max(LS.pcg_iters)}"
    print(msg)
    if cap_active:
        warnings.warn(f"Linear solution violates the buckling bound f_c = {f_c:g} (min f = {f_min_seen:.3g}) "
                      "at some event state. f_c only modifies the REPORTED force (equilibrium is not re-solved): "
                      "results are approximate.")
    elif np.isfinite(f_c):
        print(f"Solver: buckling bound never violated at event states (min f = {f_min_seen:.3g} >= f_c): "
              f"linear solution is exact for the buckling model.")
    return S
