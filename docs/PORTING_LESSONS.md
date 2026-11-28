# Porting lessons — FESOM2 → JAX

A **living log** of experiences, gotchas, and hard-won facts from porting FESOM2
to JAX. Mirrors the C/Kokkos "lesson log" discipline. **Rule: append to this file
whenever a session/task surfaces something non-obvious** — a config that differs
from the docs, a sign/index/association-order trap, an AD subtlety, a fidelity
surprise, or a "this cost me an hour" fact. One entry = one lesson. Keep entries
short and concrete; link the source file + line. Newest phase at the bottom.

Format per entry: **[area] one-line claim.** Then *why it matters* + *how to apply*.
Cite the C source (`file:line`) or dump probe that proves it.

---

## Cross-cutting (apply everywhere)

- **[fidelity] Bit-identity to C is impossible; target tolerance classes.** Scatters
  (`segment_sum`) and global reductions reassociate FP sums and JAX does not preserve
  C's edge/element order. Target: **~1e-15** for map/gather kernels, **~1e-12** for
  scatter/reduction kernels. Do *not* chase a scatter discrepancy below ~1e-12 — it is
  reassociation, not a bug (`port_kokkos/docs/SCATTER_STRATEGY.md`). This costs nothing
  for AD (a scatter's gradient is a gather).

- **[verify] Always truncate the JAX probe column to the record's `nlevels` before
  diffing.** The dump drops below-bottom padding; a full-length compare fails on the
  tail. Node → `nlevels_nod2D`; element → `nlevels`. `verify.compare_column` does this.

- **[masks] Layer vs interface validity is a two-class distinction, not one.** Layer
  fields (T,S,ρ,p,u,v,pgf) valid `k ∈ [ulevels-1, nlevels-1)` (exclusive bottom);
  interface fields (bvfreq,w,Kv,Av) valid `k ∈ [ulevels-1, nlevels-1]` (inclusive, one
  deeper). Use `node_/elem_ × layer/iface_mask` from `mesh.py`. Getting this wrong
  shows up as a wrong/zero value at exactly the bottom level in the probe diff
  (`fesom_eos.c:93-208`). Concretely in the substep-1 dump: density/pressure are 0 at
  index `nlevels-1` (masked layer tail) while bvfreq is *nonzero* there (interface
  bottom-pad) — same column, different last-level behaviour.

- **[constants] Use the truncated π = 3.14159265358979, not `jnp.pi`.** `RAD`, `OMEGA`,
  cyclic length all derive from it; full-precision π seeds ~1e-13 into every rotation
  and breaks gates. Already in `config.py`. Verified `config.py` ↔ `fesom_constants.h`
  match for PI, RAD, DENSITY_0=1030, G=9.81, R_EARTH=6367500, OMEGA.

- **[mesh] `nl = 48` globally for pi.** FRESH_START's "nl≈23" is the per-node count.
  Size every node/elem column to `nl=48`. Export is **already 0-based** (no 1→0
  conversion); `edge_tri`/`edge_up_dn_tri` use `−1` for boundary (masked by
  `ops.scatter_add`).

- **[probes] Node probes are 1-based gids; JAX index = gid − 1.** Pinned node gids
  `1001,1500,2000,2500,3000`; element probes = first incident cell `1757,2656,3688,
  4604,5575`. Element records carry the *element* gid, node records the node gid.

- **[golden-rule] Preserve the exact math + load-bearing association order, but express
  it as vectorized `ops.py` array ops.** Not a literal loop-by-loop translation; do not
  simplify the physics. When in doubt, dump the C value at a probe and match it.

---

## Phase 0 — Foundations

- **[env] Levante env is mamba `fesom-jax`, jax 0.10.1 x64, A100.** Use
  `/work/ab0995/a270088/mambaforge/envs/fesom-jax/bin/python` for ALL python/pytest
  (NOT base conda). Login-node `cuInit 303` warning is the benign GPU-absent fallback;
  `JAX_PLATFORMS=cpu` silences it. Phase 2 is pure JAX → CPU is fine.

- **[oracle] The per-substep oracle is the *C-port* dump writer (Path A), not the
  Fortran shim.** `fesom2_port/src/fesom_dump.c` (branch `jax-mesh-export`) dumps node
  **and** element fields at the exact JAX config, so JAX↔C diffs are pure FP
  reassociation. The pre-existing Fortran dump uses a realistic stratified IC +
  KPP/opt_visc5 → **not** per-substep comparable; climate-level cross-check only.

## Phase 1 — Mesh & State

- **[pytree] `Mesh`/`State` are frozen dataclasses registered via
  `register_dataclass`.** For `Mesh`, the 31 arrays are leaves and the 7 scalar counts
  are static meta (they fix shapes + `segment_sum` segment counts → must be Python
  ints, not traced). For `State`, every field is a data leaf.

- **[AD] The two AD gates that matter were proven in Phase 1:** scatter transpose ==
  gather (analytic vjp), and TDMA grad == central FD (≤1e-6). Reuse `ops.scatter_add`
  (masked `segment_sum`, −1→0 in fwd **and** grad) and `ops.tdma` (two `lax.scan`
  sweeps) — do not re-derive.

## Phase 2 — Minimal forward step on pi

- **[IC] ⚠️ The pi reference dump is NOT a constant T=10/S=35 IC — it is constant +
  a Gaussian T-blob.** `fesom_main.c:744-753` adds `fesom_ic_tracer_T_blob` on top of
  the constant IC whenever no PHC path is given (the dump run gives none). The blob:
  centre (lon0,lat0)=(−45°,40°) geographic, σ_h=10°, σ_z=300 m, amp=+5 °C, added
  **additively** to T on every wet layer, with a **4σ horizontal cutoff** (`if r²_h >
  16: continue`) and a small-circle `cos(lat0)` correction (`fesom_ic.c:82-129`). S
  stays 35. **Consequence:** any kernel whose verification depends on T/S (EOS at
  substep 1, hence pressure → PGF → momentum → everything downstream) must reproduce
  the blob, not the bare constant. Probe 1001 sits inside the blob (stratified →
  bvfreq≠0); probe 3000 is outside (T=10, bvfreq=0). The constant-IC claim in
  `REFERENCE_RUNS.md`/the plan is the *base*; the blob is the actual field. *(Found
  while starting Task 2.1: density[0] differed across probes and bvfreq was nonzero —
  impossible under a truly constant IC.)*

- **[IC] T/S are effectively frozen over the 10 dumped steps.** Constant S and a
  smooth T-blob under analytical-wind-only forcing (no heat/water flux) drive only weak
  flow; density at substep 1 is identical to ~5 digits across steps 1–10. So substep-1
  EOS fields are step-independent in this config — a convenient but weak (no horizontal
  T/S evolution) gate. Horizontal-variation stress comes later (FCT / CORE2).

- **[eos] The substep-1 N² smoother (`fesom_smooth_nod3D`, single sweep) is an
  element→node area-weighted patch average; the dump's bvfreq is POST-smooth.** Per
  element el and level nz∈[ulevels[el]-1, nlevels[el]-1], scatter
  `area_el·(bv[v0]+bv[v1]+bv[v2])` to all 3 vertices; divide node sums by `3·Σarea`.
  The element's level range is always ⊆ its vertices' ranges (node nlevels = MAX over
  cells, ulevels = MIN), so the per-element clamp = `elem_iface_mask` and no extra
  node-side level clamp is needed (`fesom_eos.c:226-277`, `fesom_step.c:92`). Scatter
  class → ~1e-12. **Verified load-bearing**: raw N² *fails* the probe gate (rel ~1.1),
  smoothed *passes* (rel ~3e-16) — always test that a "decorative-looking" smoothing
  pass actually moves the field at the probe before trusting a green gate.

- **[eos] A pointwise map kernel can match C *bit-for-bit* (max|Δ|=0), not just
  ~1e-15.** The JM-EOS `density` column matched the dump exactly — Horner-form
  polynomial, identical constants, no scatter/reduction to reassociate. Useful
  expectation: for a pure pointwise map, a *nonzero* diff signals a real bug (wrong
  constant/association), not FP noise. `pressure` (a downward cumsum) lands at ~1e-11
  abs / 1e-16 rel — the sequential integration, near-exact. (Task 2.1, `eos.py`.)

- **[eos/AD] The unused `nz=0` N² level is a div-by-zero → NaN-gradient trap.** N²[nz]
  needs the `nz-1` layer; at `nz=0` there is none. A naive `0/0` there produces NaN
  that `jnp.where`-masking does NOT stop in the *backward* pass (NaN·0 = NaN). Fix:
  edge-replicate the level shift so ρ_up==ρ_dn at nz=0 (→ N²=0) and set the unused
  `zdiff[0]=1` to keep the divide finite. General rule: make masked-off lanes compute a
  *finite* value, don't rely on the forward mask to hide a NaN. (`eos.py:_shift_down`.)

- **[eos] N² surface/bottom interface padding vectorizes as a clip-gather.** C does
  `bvfreq[nzmin]=bvfreq[nzmin+1]; bvfreq[nzmax]=bvfreq[nzmax-1]`. Equivalent to
  `take_along_axis(bv, clip(arange(nl), nzmin+1, nzmax-1))` then mask to
  `node_iface_mask` — one op, per-node bounds, no scatter. (`eos.py:pressure_bv`.)

- **[pgf] Element dumps verify element kernels DIRECTLY — ignore the plan's older
  "indirect via ssh_rhs" hedges.** The C dump writer (Path A) records `pgf_x/y`,
  `uv_rhs`, `uv`, `Av` at element probes (first cell incident to each node probe:
  1757/2656/3688/4604/5575). PGF matched at all 5 to ~1e-20 abs (`gather` class).
  (Task 2.2, `pgf.py`.)

- **[verify] For fields whose tail values decay to numerical zero (~1e-20), the
  *relative* error is meaningless — the `atol` floor is what gates.** PGF deep-level
  diffs showed rel ~1e+287 (tiny-abs ÷ tinier-c) yet PASS because `|Δ|≤atol+rtol·|c|`
  with atol=1e-14 covers them. This is exactly why the gate is the isclose form, not a
  pure relative test. Don't panic at a huge `rel=` in the report if `max|Δ|` is ~atol.

- **[pp/masks] PP/convection write a THIRD level-range class: interior interfaces
  `[nzmin+1, nzmax)`.** Not the layer range `[nzmin,nzmax)` and not the full interface
  range `[nzmin,nzmax]` — `Kv`/`Av` are left **0** at the surface (`nzmin`) and bottom
  (`nzmax`) interfaces because the PP loops run `nz` from `nzmin+1` to `<nzmax`. The
  dump confirms: `Kv=[0, 1e-5, …, 1e-5, 0]`. Build this mask as
  `(k>=ulevels) & (k<nlevels-1)`; don't reuse `iface_mask`. (`fesom_pp.c:105`.)

- **[pp] The 3-loop order is load-bearing — compute the dimensionless `factor` ONCE.**
  C overwrites `Kv` with `factor = shear²/(shear²+5·max(N²,0)+1e-14)`, builds
  `Av = mix·mean(factor²)+A_ver` from THAT, *then* overwrites `Kv = mix·factor³+K_ver`.
  Av uses `factor²`, Kv uses `factor³` — if you compute Av from the final Kv you get
  the wrong viscosity. In JAX: compute `factor`, derive both from it. (`fesom_pp.c:62-145`.)

- **[verify/method] A step-1 dump gate is WEAK for any kernel that depends on
  velocity** — uv=0 at rest, so PP's shear path, momentum advection, etc. collapse to
  trivial background. Exercise the dormant path with a **synthetic-input unit test
  against an independent (loop-based, different-code-path) reference**, plus a
  later-step re-verification once the full `step()` exists (Task 2.11). A green step-1
  gate alone does NOT mean the kernel is right. (Tasks 2.3, 2.4 both hit this:
  momentum at rest collapses to `uv_rhs = −dt·pgf`.)

- **[momentum] The AB-slot read/overwrite order is load-bearing.** `compute_vel_rhs`
  (i) shifts the **OLD** `uv_rhsAB` into `uv_rhs` (`ab1·AB_old`), then (iii) **overwrites**
  `uv_rhsAB` with this step's Coriolis `(v·ff, −u·ff)`, then advection **adds** into that
  NEW slot, then assembly reads the NEW slot. In JAX: keep `AB_old` (input) and build a
  fresh `AB_new`; never alias. (`fesom_momentum.c:82-119`.)

- **[momentum] Momentum advection (momadv_opt=2) is TWO scatters, not one.** Vertical:
  element→node area-weighted interface-velocity scatter, ×`w_e`, then −d/dz over
  `3·hnode`. Horizontal: an **antisymmetric edge→node** scatter (`n1 += flux`,
  `n2 −= flux` — scatter `[+flux,−flux]` to `edges`). Then /`areasvol`, then
  vertex→element area·mean/3. The edge-replicated down-shift `0.5(u[j]+u[j−1])`
  *automatically* yields the C's surface term `u[0]` at `j=0` (since 0.5(u0+u0)=u0) —
  no special-case needed for non-cavity. (`fesom_momentum.c:156-271`.)

- **[verify/method] For an intricate multi-scatter kernel, transcribe the C loops
  verbatim into a numpy reference and diff against it with SYNTHETIC nonzero inputs.**
  Far stronger than the (rest-trivial) dump gate, and a different code path so shared
  bugs are unlikely. The momentum reference (~90 lines, loop-for-loop) caught nothing
  here only because the vectorization was right — but it's the gate that *would* catch a
  sign/index slip in the edge scatter. (Task 2.4, `test_momentum.py::_ref`.)

- **[AD] Use the double-`where` "safe sqrt" for any `sqrt(x)` that can hit x=0 —
  forward-identical, gradient finite.** `safe = where(x>0, x, 1); return where(x>0,
  sqrt(safe), 0)`. Plain `sqrt(0)` is fine forward but its grad is `1/(2·0)=∞`, and a
  downstream `where`/`max` that masks the value does NOT mask the NaN in the backward
  pass. The flow-aware biharmonic viscosity depends on `|∇u|=sqrt(|du|²)` (kink at
  rest) — without safe-sqrt the *whole* gradient is NaN at uv=0. Verified with a
  no-NaN-grad-at-rest test. Same pattern already used in `eos.py` for the unused N²
  level. (Task 2.5, `momentum.py:_safe_sqrt`.)

- **[visc] The biharmonic `visc_filt_bidiff` is two edge→element antisymmetric
  scatters with a shared per-edge `coef`.** Stage 1 builds the flow-aware Laplacian
  `U_c/V_c` at elements (`U_c[el1]-=u1·coef`, `+=` at el2); stage 2 scatters
  `-dt·coef·(U_c[el1]-U_c[el2])/area` back into `uv_rhs`. INTERIOR edges only (both
  `el1,el2≥0`) — boundary edges contribute nothing (the −1 sentinel + the level
  mask both zero them). Per-edge level range is the OVERLAP
  `[max(ulevels)-1, min(nlevels)-1)`, not either element's own range.
  (`fesom_momentum.c:654-762`.)

- **[forcing] ⚠️ The wind stress `impl_vert_visc` reads is DOUBLE-AVERAGED, not the
  raw cos pattern.** `set_analytical` writes the raw element stress AND an
  area-weighted node average; then `oce_fluxes_mom` (`fesom_ice_coupling.c:256`, run
  EVERY step before the ocean step via `fesom_main.c:983`, even with no ice — the ice
  blend is a no-op at `a_ice=0`) OVERWRITES the element stress with the **simple mean
  of the 3 vertices' node stresses**. So: raw elem → area-weighted node → simple-mean
  elem. Feeding the raw stress is a ~5e-4 surface-velocity error. A cross-module
  dependency hiding in the *ice* coupling file — easy to miss. (`forcing.py`, Task 2.6.)

- **[verify/diag] When ONE velocity component fails at ONE row and the other passes,
  the matrix/solve is correct and that component's FORCING is wrong.** The TDMA `v`
  matched the dump exactly while `u` failed only at the surface row — instantly
  localizing the bug to the u-only surface wind stress (not the solve, geometry, or
  drag). Per-component, per-row failure structure is a precise debugging signal.
  (Task 2.6.)

- **[tdma] Pad the per-column TDMA to full `nl` with `(b=1, a=c=0, d=0)` below the
  bottom → those rows solve to 0 and don't corrupt the real system.** The bottom valid
  row has `c=0` (no downward coupling) and the first pad row has `a=0` (no upward
  coupling), so `ops.tdma` over all `nl` rows gives the same answer as the C's
  `[nzmin,nzmax)` loop. Phase-2 simplifications that made this tractable: `w_i=0`
  (advective tridiagonal terms vanish) and no partial cells (`zbar_n=zbar`, `Z_n=Z`
  globally, computed once and broadcast). (`momentum.py:impl_vert_visc`, Task 2.6.)

- **[ssh/solver] ⚠️ The C CG stops at a LOOSE `soltol=1e-5`, so the dumped `d_eta` is
  the EARLY-STOPPED iterate — NOT the converged solution.** On pi `cond(S)≈800`, so PCG
  hits `‖r‖<soltol·‖b‖` in just **3 iterations** (residuals `[65, 1.0, 0.015]` vs
  `rtol=0.197`); the early iterate is ~2e-9 from the exact `S⁻¹b`. **Consequence: to
  match the dump you MUST replicate the C PCG (same static `S`, same MITgcm
  preconditioner, same `x0`, same stop) — converging *tight* gives a DIFFERENT `d_eta`
  (off ~2e-10 @ probe 1001, rel 2.5e-6 → fails the gate).** The replicated 3-iter PCG
  matches the dump to **~1e-18**. The huge residual margin (iter 2 is 5× above, iter 3
  is 13× below the threshold) makes the iteration count robust to `segment_sum`
  reassociation. *(The plan's "≤1e-12" gate is met by `d_eta`; the early-stop replication
  is what makes it possible.)* (`fesom_ssh.c:407-412,484`, Task 2.7.)

- **[ssh/AD] `custom_linear_solve` cleanly decouples a dump-matching forward from an
  accurate gradient via SEPARATE `solve`/`transpose_solve`.** Reverse-mode AD uses ONLY
  `transpose_solve` for the cotangent, so: forward `solve` = early-stopped PCG (matches
  the dump), `transpose_solve` = *tight* PCG → the gradient is the clean implicit-diff
  `S⁻¹·x̄` regardless of the loose forward stop. Verified: AD cotangent == an independent
  tight `S⁻¹w` (rel 2e-14) == central-FD, and is finite. The forward value and the
  gradient genuinely have different fidelity needs (dump-match vs accuracy); don't force
  one solver to serve both. (`ssh.solve_ssh`, Task 2.7.)

- **[ssh/precond] The MITgcm symmetric preconditioner is LOAD-BEARING — test that a
  Jacobi variant FAILS the dump.** Because the dump is the early-stopped iterate, the
  preconditioner (which shapes the Krylov path) directly changes `d_eta`. Zeroing the
  19336 off-diagonal `pr` entries (→ Jacobi) shifts `d_eta` by 2.9e-10 @ probe 1001 →
  fails the dump. Same discipline as the bvfreq-smoother: prove the "looks like a detail"
  pass actually moves the gated field. `pr[diag]=1/diag`, `pr[off]=−0.5·(S[r,c]/diag_r)/
  (diag_r+diag_c)` — off-diagonal, applied as a sparse matvec, not a diagonal scaling.
  (`fesom_ssh.c:239-253`, `ssh.ssh_precond`, Task 2.7.)

- **[ssh/rhs] `ssh_rhs` is a near-cancelling transport divergence → its abs floor is
  upstream `du` amplified by geometry (`dx·helem ~ 1e7`), NOT the ssh_rhs scatter.** The
  wind-forced convergence is a small residual of large opposing edge fluxes (~1e4), so at
  cancellation nodes (probe 1500: value 1.13) the abs diff vs the dump is ~5e-9 (rel ~4e-9)
  while at constructive nodes (probe 1001: value 2.8e4) it's rel ~1e-14. A
  numpy-*sequential* reference AND `segment_sum` both land ~5e-9 vs the dump — same floor,
  so it's the shared upstream `du` (~1e-12 rel) ×`dx·helem`, not the scatter order. Gate at
  **atol 1e-7**, not 1e-12; the relative error at cancellation nodes is meaningless.
  (`ssh.compute_ssh_rhs`, Task 2.7.)

- **[ssh/static-op] In linfs the stiffness operator is STATIC: the "−g·dt·α·hbar" factor
  uses the FIXED `zbar` depths, never the evolving `hbar`.** `depth = zbar[nlevels-1] −
  zbar[0] < 0` IS the `−hbar` (full static column depth); the positive `factor=g·dt·α·θ`
  carries the magnitude. So `update_stiff_mat_ale` is gated off (`fesom_ssh.c:9-12`), the
  operator is assembled ONCE (host scipy COO→CSR → a `segment_sum` matvec reused every
  step), and AD is clean (the operator carries no differentiable/evolving dependence — the
  whole `d(d_eta)/d(params)` path is through the rhs). Per-step rebuild is a Phase-5/zlevel
  concern. (`fesom_ssh.c:120-145`, `ssh.build_ssh_operator`, Task 2.7.)

- **[ssh/warmstart] The C warm-starts the CG from the previous step's `d_eta` (it's never
  zeroed between steps — only inited at `fesom_ic.c:57`).** Step-1 `x0=0` (a clean *linear*
  solve, ideal for `custom_linear_solve`). For step ≥2 the warm start makes the
  early-stopped iterate depend on `x0`, which would make the inner `solve` non-linear; keep
  it linear by folding the warm start into the rhs (`b_eff = b − A·stop_gradient(x0)`, solve
  `δ` from 0, return `x0+δ`). The *solution* is `x0`-independent — only the early-stop
  iterate isn't — so `stop_gradient(x0)` is correct. Exact warm-start dump-matching at step
  ≥2 (the C's stop threshold uses the original `‖b‖`) is finalized with the full `step()` in
  Task 2.11. (`ssh.solve_ssh`, Task 2.7.)

- **[hbar] ⚠️ `compute_hbar`'s `ssh_rhs_old` IS `compute_ssh_rhs` with `uv_rhs=0` and
  `alpha=1` — reuse it, don't re-port.** Substep 11's transport divergence
  (`fesom_momentum.c:796-830`) is the byte-identical antisymmetric edge→node scatter as
  substep 8 (`fesom_ssh.c:261`); the *only* differences are it uses the bare **new** velocity
  `u` (not `u+u_rhs`) and drops the `alpha` factor (`alpha=1`). So
  `ssh_rhs_old = compute_ssh_rhs(mesh, uv, zeros_like(uv), helem, alpha=1.0)` is exact. Edge
  range is `myDim_edge2D` (the C warns the `+eDim` double-count → CG NaN ~step 85-95 in MPI)
  but for single-rank pi `myDim_edge2D == edge2D == 8986`, so the all-edges JAX scatter is
  identical. (`ssh.compute_hbar`, Task 2.8.)

- **[hbar/fidelity] A downstream `÷ (large area)` RESTORES tight fidelity that the
  intermediate scatter lost — gate the OUTPUT, not the noisy intermediate.** `hbar =
  hbar_old + ssh_rhs_old·dt / areasvol[n,0]`. `ssh_rhs_old` is the *same* near-cancelling
  transport-divergence scatter as `ssh_rhs` (abs floor ~1e-7, amplified by `dx·helem~1e7`),
  yet `hbar` matches the dump to **~1e-17 absolute** — because `areasvol ~ 1e9–1e12 m²`
  divides that amplified error right back down (`1e-7·100/1e10 ~ 1e-15`). So the substeps
  10–12 dump gates are TIGHT (uv ~2e-17, hbar/eta_n ~1e-17), unlike the loose `ssh_rhs` gate
  (atol 1e-7). Moral: don't inherit an upstream field's loose tolerance — re-measure at the
  gated field; a `÷area`/average can recover map-class fidelity. (`ssh.compute_hbar`, Task 2.8.)

- **[update_vel] The SSH-gradient correction `(Fx,Fy)=∇N·(−gθdt·d_eta)` is BAROTROPIC
  (uniform over the column) and `uv` ACCUMULATES (`uv += du + F`).** `Fx,Fy` are a single
  per-element scalar added to *every* layer `nz∈[nzmin,nzmax)` (broadcast over `nz`), unlike
  the per-level increment `du` (`fesom_momentum.c:496-500`). At step 1 `uv=0` so this is the
  first wind-driven velocity (~1e-3 surface); at step ≥2 it increments the carried `uv`. uv
  matched the dump ~2e-17 (gather class) since both `du` (~1e-17) and the replicated
  early-stop `d_eta` (~1e-18) are near-exact. `d_eta` is *read* here, not consumed — it stays
  as the next step's CG warm-start `x0`. (`momentum.update_vel`, Task 2.8.)

- **[eta_n] With `SSH_ALPHA=1` the eta_n blend collapses to `eta_n = hbar` exactly** (the
  dump confirms `eta_n == hbar` at every probe). `eta_n = α·hbar + (1−α)·hbar_old`
  (`fesom_step.c:257-268`); the `(1−α)·hbar_old` term vanishes at `α=1` (same shape as the
  `ssh_rhs`'s `(1−α)·ssh_rhs_old` blend). Keep the blend form for generality, but in Phase 2
  `eta_n` is a renamed copy of the post-update `hbar`. Only non-cavity nodes
  (`ulevels_nod2D==1`, all of pi) are written; cavity nodes keep their prior `eta_n`.
  (`ssh.eta_n_update`, Task 2.8.)

- **[ale] ⚠️ `w` (substep 13) is the PER-LEVEL sibling of the ssh_rhs/hbar scatter —
  reuse the flux, keep it per-level, then reverse-cumsum + ÷area.** Same antisymmetric
  edge→node `(v·dx − u·dy)·helem` transport divergence as `compute_ssh_rhs`/`compute_hbar`
  (`alpha=1`, bare new `uv`, no AB-velocity), but NOT summed over levels — keep the
  `[edge,nl]` term, scatter `[+c,−c]→[n1,n2]` per level, then (3) a reverse bottom→top
  cumulative sum, then (4) ÷ area. (`fesom_ale.c:104-187`, `ale.compute_w`, Task 2.9.)

- **[ale] ⚠️ Stage-4 divides by `mesh.area` (upper-edge scalar CV area), NOT `areasvol`
  (which `compute_hbar` used) — they are DIFFERENT arrays.** Easy to grab the wrong one
  since both are `[nod2D,nl]` CV-area fields and the surrounding code (hbar) just used
  `areasvol`. The C is explicit: `w /= mesh->area[FESOM_NODE3D(n,nz,nl)]` with the
  `if (a>0)` guard → mirror as `safe_area = where(area>0, area, 1.0)` (AD-finite; the only
  nonzero `w` lanes are `[nzmin,nzmax)` where `area>0`, so it's exact). (`fesom_ale.c:178`,
  Task 2.9.)

- **[ale] The full reverse suffix-sum `lax.cumsum(div, axis=1, reverse=True)` == the C's
  bounded `for nz=nzmax-1..nzmin: w[nz]+=w[nz+1]` loop — for free.** Because the per-level
  scatter is masked to `elem_layer_mask` and every element's layer range ⊆ its vertices'
  node range (node nlevels=MAX, ulevels=MIN over cells), `div` is already 0 at and below
  each node's bottom interface `nzmax` — so the suffix-sum naturally preserves the no-flux
  BC `w[nzmax]=0` and equals the bounded loop. Mask the final `w` with `node_iface_mask` to
  zero a cavity node's suffix-sum spill above `nzmin` (a no-op for non-cavity pi, but
  correct in general). Verified `w[nzmax]==0` exactly at every node. (`ale.compute_w`, Task 2.9.)

- **[ale/fidelity] Like `hbar`, the ÷area (1e9–1e12 m²) crushes the near-cancelling
  divergence floor — `w` matches the dump ~4e-20 on CPU (a TIGHT, hbar-class gate), not the
  loose ssh_rhs-class ~1e-7.** Even though the per-level `div` carries the same amplified
  cancellation floor as `ssh_rhs` (`dx·helem~1e7`), the reverse cumsum's partial
  cancellation + the ÷area divide it back to ~1e-20. Step 1 is a REAL gate (post-`update_vel`
  `uv` is the first wind-driven ~1e-3 velocity → `w` ~1e-6, non-trivial). Synthetic O(0.1)
  uv vs a numpy loop ref agrees to ~1e-18 (rel ~3e-16); `w` is LINEAR in `uv` so AD==central
  FD exactly and is finite at uv=0. Gate at `W_ATOL=1e-12` (hbar precedent, GPU-safe).
  (`test_ale.py`, Task 2.9.)

- **[ale] `hnode_new = hnode` bit-for-bit in linfs (dh/dt=0, a memcpy) — confirms
  `State.rest().hnode` (the `zbar_3d_n` differences) EQUALS the C's static `hnode` exactly.**
  The substep-13 node dump of `hnode_new` matched `State.rest().hnode` to max|Δ|=0 at all 5
  probes (top layer 5 m, deepest ~250 m). The `helem` recompute + `hnode = hnode_new` commit
  is `fesom_ale_commit_thickness` = substep **16** (Task 2.10), NOT substep 13 — the plan's
  Task-2.9 "and helem" wording predates the substep map; 2.9 is strictly `w`+`hnode_new`.
  (`fesom_ale.c:10-16`, `ale.thickness_linfs`, Task 2.9.)

- **[ale/config] `use_wsplit=0` in Phase 2 ⇒ `w_e = w`, `w_i = 0` (no vertical-velocity
  split).** `fesom_ale_compute_wvel_split` (`fesom_ale.c:241`) reduces to a copy when
  `use_wsplit=0` (`fesom_constants.h:56`, off for the linfs reference runs — the split was
  what seeded a Fortran day-92 blow-up). So the `w` from substep 13 IS `w_e` (read by tracer
  advection, Task 2.10) and `w_i=0` confirms the Task-2.6 `impl_vert_visc` simplification
  (`w_i=0` ⇒ advective tridiagonal terms drop). `cfl_z`/`w_e`/`w_i`/`wvel_split` have no
  substep-13 dump → ported when consumed (Task 2.10/2.11), not here. (Task 2.9.)

## Phase 2 — tracers (Task 2.10, substeps 15–16)

- **[tracers/upwind] The horizontal upwind flux's 5 level-"zones" collapse to a masked
  per-element sum.** The C (`adv_tra_hor_upw1`, `fesom_tracer_adv.c:212`) splits each edge's
  column into 5 zones (el1-only-above / el2-only-above / both / el1-only-below /
  el2-only-below) purely to walk the union of the two cells' level ranges — vectorized this
  is just `vflux = mask₁·flux₁ + mask₂·flux₂` per level (each masked to `elem_layer_mask`).
  ⚠️ The per-element flux is the **NEGATION** of `compute_w`/`compute_ssh_rhs`'s term: el1
  uses `(u·dy₁ − v·dx₁)·h`, el2 `(v·dx₂ − u·dy₂)·h`. Upwind face value
  `-½(T₁(vflux+|vflux|) + T₂(vflux−|vflux|))` (the `|vflux|` is an AD kink, finite-grad).
  (`tracer_adv.adv_flux_hor`, Task 2.10.)

- **[tracers] Advection fluxes use `ttfAB` (AB2-extrapolated), but the ALE reconstruction
  updates `values` (T).** `init_tracers_AB_one` (`fesom_tracer_adv.c:174`) computes
  `ttfAB = -(0.5+ε)·valuesold + (1.5+ε)·values` (ε=0.1) and saves `valuesold := values`. At
  **step 1** `valuesold == values` (`ic` sets `T_old=T`) ⇒ `ttfAB == T`. Functional JAX:
  `advect_one` returns `(T_new, T_old_new=T)`; the caller sets the next step's `T_old`. The
  edge-replicated `T_above = T[nz-1]` makes the unified vertical formula reproduce the C's
  surface flux `-w·T·area` at `nzmin` (½·2w·T). (`tracer_adv`, Task 2.10.)

- **[tracers/constant] ⚠️ A constant tracer is preserved EXACTLY (bit-exact 0.0 on CPU) —
  this is the discrete-continuity consistency, and the reason `S=35` is the clean step-1
  gate.** The vertical divergence (via `w` = reverse-cumsum of the horizontal transport
  divergence ÷area, so `w·area` reconstructs that very divergence) and the direct horizontal
  edge scatter **cancel bit-exactly** because both reuse `ops.scatter_add` on the same edges
  with exactly-negated per-edge values. (GPU may leave ~1e-12 if the two `segment_sum`s
  reassociate differently — gate `S` at `kind="scatter"`.) (`test_tracers.py`, Task 2.10.)

- **[tracers/dump] ⚠️ The C dump runs FCT; this port runs UPWIND. `S=35` (constant) matches
  the dump bit-for-bit; `T` (the blob) differs by ~3e-7 = the limited antidiffusive flux —
  the tight `T` match is a Phase-4 (FCT) gate.** So gate `S` vs the dump (tight), verify
  upwind `T` against an independent numpy loop reference (bit-exact) + the constant-tracer
  property, and only *bound* `T` vs the dump (`< 1e-5`). This **corrects** the REFERENCE_RUNS
  "at step 1 the field is horizontally constant" claim — the **T-blob is not constant**; only
  `S` is. (`test_tracers.py`, Task 2.10.)

- **[tracers/diff] The vertical tracer diffusion is `impl_vert_visc`'s per-NODE 1-unknown
  sibling**, with two differences: an extra `area[iface]/areasvol[layer]` geometric ratio on
  the off-diagonals, and a **`hnode_new` mass diagonal** (`b = -a - c + hnode_new`, vs
  momentum's `+1`). Phase-2 reductions (all verified): `gm=NULL` ⇒ no Redi `K33`; `do_wimpl=0`;
  `bc_surface=0` (analytical forcing ⇒ zero heat/water/virtual-salt/relax-salt flux); `sw_3d=0`
  (`USE_SW_PENE` is gated on `use_jra`, off for analytical — `fesom_main.c:992`); full-cell linfs
  ⇒ `Z_n=Z`. Conserves `Σ areasvol·hnode·T` to ~1e-16; reuse `ops.tdma`.
  (`tracer_diff.impl_vert_diff_one`, `fesom_tracer_diff.c:85`, Task 2.10.)

- **[tracers/diff/AD] ⚠️ The `Z`-padding's exact 0 poisons `d/d(Kv)` (0·inf = NaN) — replace
  `dZ==0` with 1.** `Zp = concat([Z, Z[-1:]])` makes `dZ_dn[nl-2] = Z[nl-2]−Z[nl-2] = 0` at an
  always-masked lane; `c_full = …/dZ_dn` is `inf`/`NaN` there, which the forward `where`
  masks but whose **infinite local derivative × the where's 0 cotangent = NaN** in the
  backward pass (the masked value is finite, the *gradient* is not). Fix:
  `dZ = where(dZ==0, 1, dZ)` so the masked lanes are finite both ways. Same class as the eos
  unused-N²-level trap; `impl_vert_visc` has the same latent pattern but its `bot`-zeroing
  dodges it. Diffusion is linear in T (AD==FD) and `d/d(Kv)` matches FD where resolvable
  (FD underflows at the ~1e-5 gradient entries). (`tracer_diff`, Task 2.10.)

- **[ale] `commit_thickness` (substep 16) = `hnode:=hnode_new` + `helem = ⅓Σ_vertices hnode`.**
  Both static in linfs: the `hnode` node dump is bit-for-bit (like substep-13 `hnode_new`) and
  the recomputed `helem` equals `State.rest().helem` exactly. (`fesom_ale.c:18`,
  `ale.commit_thickness`, Task 2.10.)

## Phase 2 — assembled step() (Task 2.11, GATE 2)

- **[step/warmstart] ⚠️ The CG warm-start measures the residual against the ORIGINAL
  `‖ssh_rhs‖`, NOT the deflated `‖b_eff‖` — this is the step-≥2 fidelity the ssh lesson
  deferred to 2.11.** `solve_ssh` folds the warm start into `b_eff = ssh_rhs − A·x0` and
  solves δ from 0, but the C's early-stop threshold is `soltol·‖ssh_rhs‖`. Since the inner
  residual `b_eff − A·δ_k` equals the full residual `ssh_rhs − A·(x0+δ_k)`, passing
  `rtol_abs = soltol·‖ssh_rhs‖/√N` to the inner PCG replicates the C's warm-started
  early-stop exactly (a good warm start ⇒ `b_eff` already below threshold ⇒ 0 iters ⇒
  `d_eta=x0`); deriving rtol from `‖b_eff‖` over-converges. **Verified LOAD-BEARING:** step-2
  `d_eta` matches the dump 3–3000× better warm-started than from `x0=0`. (`ssh.solve_ssh`
  `rtol_abs`, Task 2.11.)

- **[step/multistep] ⚠️ A TIGHT multi-step dump match is impossible with upwind — `T`
  diverges ~3e-7 at step 1 (upwind vs the dump's FCT) and cascades via `density` into every
  T-dependent field at step ≥2** (density ~6e-8 → momentum/SSH ~1e-10, `ssh_rhs` ~1e-2 after
  the `dx·helem~1e7` amplification). So **step 1 is the tight integration gate** (one `step()`
  reproduces ALL per-kernel substep gates at the probes — confirms the order + threading),
  and step ≥2 is gated by INVARIANTS instead: `S` stays **exactly 35** (constant-tracer
  preservation — a sensitive AB2/threading check, a bug corrupts it), rest-state to machine
  precision, climate-close SSH/velocity, 100-step stability. The tight multi-step `T/S` match
  is a Phase-4 (FCT) gate. (`test_step_pi.py`, Task 2.11.)

- **[step/threading] The between-step bookkeeping (the whole point of 2.11):** `hbar_old`
  saved before `compute_hbar` overwrites `hbar`; `d_eta` carried as the next CG warm-start
  (**never zeroed between steps** — `fesom_main.c:570`'s `memset(d_eta)` is a one-time
  `do_sanity` CG self-test, NOT the time loop); `uv_rhsAB` (momentum) and `T_old`/`S_old`
  (tracers, from `advect_one`) are the AB2 histories; `eta_n`/`w_e` feed `compute_vel_rhs`
  **lagged** (previous step's). `is_first_step` only flips the AB2 `ff_step` (1.0 vs 1.6).
  (`step.step`, `fesom_step.c`, Task 2.11.)

- **[step/rest] Rest state (constant T/S, NO blob, zero wind) stays at rest to machine
  precision** (`max|uv|`~2e-16 after 5 steps; T/S exactly constant). Constant T/S ⇒
  horizontally constant density (depth-varying but identical per column) ⇒ PGF=0 ⇒ no flow;
  advection/diffusion of a constant field = 0. The fundamental no-spurious-flow gate — use a
  **zero** `stress_surf` (the analytical wind is nonzero). (`test_step_pi.py`, Task 2.11.)

- **[step/jit] XLA FMA-contracts the EOS density polynomial ⇒ the jitted step's `density`
  shifts ~1e-13 from the eager bit-exact value — past the `map` gate (1e-14).** So the TIGHT
  bit-exact step-1 gates run on **eager** `step()`; the jitted `step_jit` (the production /
  `lax.scan` entry, `static_argnames=(dt, is_first_step)` ⇒ 2 compiled variants) matches eager
  to ~1e-12 (FMA level), which is fine for the loose multi-step/stability gates. 100 steps:
  `max|uv|`~0.075, `|eta|`~0.35 m, no NaN, `S` exactly 35. (`step.step_jit`/`run`, Task 2.11.)

## Phase 3 — AD smoke test (Tasks 3.1/3.2, GATE 3)

- **[ad/eos] ⚠️ The `bvfreq` (N²) bottom-padding `1/zdiff` is a BACKWARD-ONLY NaN trap —
  the forward gate passed for two phases while the gradient was NaN.** `zdiff = Zd − Zp` is
  exactly 0 at **two** unused interfaces: the surface (`k=0`, edge-replicated) AND the
  **bottom padding** (`Zp = concat([Z, Z[-1:]])` duplicates `Z[-1]` in its tail ⇒
  `zdiff[bottom]=0`). `1/zdiff=inf` there ⇒ `bv[:,bottom]=inf` in the *forward* pass, but the
  output `take_along_axis(bv, clip(k,lo,hi))` **clips those lanes away**, so the forward
  bvfreq (and every Phase-0..2 gate) is correct. The backward pass, however, computes
  `0·inf = NaN` (the masked lane's 0 cotangent × the inf local derivative) and it flows to
  `d(loss)/d(T)` at exactly the `nl-2`/`nl-1` columns of *every* node (= 2·nod2D = 6280 lanes
  on pi). The old fix `zdiff.at[0].set(1.0)` only patched the surface. Fix:
  `zdiff = where(zdiff==0, 1, zdiff)` (covers both; forward unchanged — the lanes are clipped
  out). Same class as `tracer_diff`'s `where(dZ==0,1,dZ)` and the eos unused-`nz=0` trap; the
  rule "make masked-off lanes compute a FINITE value, don't trust the forward mask to hide a
  backward NaN" bit a THIRD time. (`eos.pressure_bv`, Task 3.2.)

- **[ad/method] ⚠️ `d/d(scalar param)` being finite does NOT prove `d/d(field)` is finite —
  the IC-field gradient is the strictly stronger masked-NaN probe.** `d(loss)/d(k_ver)` was
  finite (and FD-correct!) while `d(loss)/d(T₀)` was NaN, because the NaN lived in the
  `T₀→eos→bvfreq` backward at the masked lanes, and `k_ver` enters **additively** downstream
  (`Kv = mix·factor³ + k_ver` ⇒ `d/dk_ver` only needs `d(loss)/d(Kv)`, never `d(Kv)/d(bvfreq)`),
  so it never traverses the poisoned sub-path. Earlier per-kernel grad checks differentiated
  w.r.t. T at a *single wet node* and missed it. **Always include a `grad` w.r.t. a full IC
  field (incl. the below-bottom padding) — it is the test that catches these.** (Task 3.2.)

- **[scan/checkpoint] `integrate` (run step 1 eagerly with `is_first_step=True`, then
  `lax.scan` steps 2..N with `is_first_step=False` baked in) == the Phase-2 `run` loop
  BIT-IDENTICAL, and `jax.checkpoint` is forward-transparent (on==off exactly).** The
  `is_first_step`-outside-the-scan pattern keeps the scan body uniform with no traced bool;
  closing over the loop-invariant `mesh`/`op`/`stress_surf`/`params` keeps the carry minimal
  (just `State`). `scan(jax.checkpoint(body))` differentiates correctly for closed-over
  tracers (`scan` hoists them as consts and sums their per-step cotangents), so
  `d(loss)/d(params)` accumulates over the window. Forward `integrate==run` to ~4e-19 (uv),
  0.0 elsewhere; checkpoint on/off forward Δ = 0.0; same gradient with/without checkpoint.
  (`integrate.py`, Task 3.1.)

- **[ad/fd] The end-to-end FD floor is set by the loss's INTERMEDIATE-SUM magnitude (mean
  SST ~10 ⇒ ~`eps·10` round-off), NOT by AD accuracy — and the plateau is at LARGE `h`.**
  `d(mean SST)/d(k_ver)` is ~−2.6e-3, so the FD signal `g·2h·k₀` at `k₀=1e-5,h=1e-4` is
  ~5e-12 vs a ~3e-15 round-off floor (SNR ~1700 ⇒ rel ~1.5e-4, marginal). Because the loss is
  very *smooth/near-linear* in `k_ver` (tiny truncation), the sweep's best `h` is the LARGEST
  (1e-3), and rel error *grows* as `h→0` (round-off): `[h=1e-3→6e-7, 1e-4→1e-5, 1e-5→1e-4,
  1e-6→2e-3, 1e-7→5e-3]`. Two robust levers (both keep the gradient identical): evaluate at a
  larger background `k_ver` (1e-4 ⇒ plateau 6e-7; 1e-3 ⇒ 4e-7) to lift the signal off the
  floor, and/or a longer window. Subtracting a constant from the loss does NOT help (the
  round-off is baked into the mean before the subtract). So the gate asserts the **plateau**
  (min over the `h`-sweep) at a signal-lifted `k_ver=1e-4`, and only checks finite+sign+loose
  -FD at the physical `k_ver=1e-5`. (`test_gradient.py`, Task 3.2.)

- **[ad/ml-hook] The differentiable-parameter seam = a `Params` pytree threaded
  `step(...,params) → pp.mixing_pp(...,k_ver,a_ver)`, with `params=None ⇒ Params.defaults()`
  (the config constants) — numerically transparent (the 274-test suite stays bit-identical).**
  This is the first concrete ML-hook (Phase 7 swaps the PP mixing for an NN here; its weights
  join `Params`). `k_ver` routes through the CG `custom_linear_solve` *across* steps
  (k_ver→Kv→diffusion→T→[next step]density→…→ssh_rhs→CG); `a_ver` routes through it *within* a
  step (a_ver→Av→impl_vert_visc→du→ssh_rhs→CG) — both FD-confirmed, so the implicit-diff
  transpose solve is proven on the assembled model. (`params.py`, `pp.py`, Task 3.2.)

- **[scan/memory] Checkpointing is LOAD-BEARING for the backward pass — N=200 pi backward is
  4.23 GB checkpointed vs 48.7 GB (OOM on A100-40) without.** Reverse-mode through the N-step
  loop needs O(N · per-step intermediates) un-checkpointed; XLA's `hlo_rematerialization`
  couldn't get it below 28 GiB and tried to alloc 48.7 GiB → `RESOURCE_EXHAUSTED`. With
  per-step `jax.checkpoint` it is O(N · `State` carry) ≈ 4.23 GB (13% of the A100-40), compile
  +run 26 s. For *much* longer windows switch to nested/policy checkpointing (O(√N)); per-step
  remat suffices to N≥200. (`scripts/debug/phase3_grad_memory.py`, GPU job 25378918, Task 3.1.)

- **[xla] The host-assembled static scatters (mesh indices baked as constants) trigger XLA
  constant-folding warnings (`scatter-add … taking > 2s`) at compile — benign, ~5 s each.**
  The grad-of-scan compile constant-folds a few `f64[3140,48,2]` scatter-adds with constant
  index operands; it's a compile-time/runtime trade-off, not a correctness issue (the run is
  correct and fast). Ignore the `slow_operation_alarm` lines. (GPU job 25378918, Task 3.1.)

## Phase 4 — FCT (Task 4.1, GATE-4 forward)

- **[ic] ⚠️⚠️ THE bug that ate the session: the C's step-1 `valuesold` (AB2 `T_old`) is the
  **pre-blob base constant T=10**, NOT the blob field.** `fesom_ic_tracers_constant` sets only
  `values` (`fesom_ic.c:62`); `valuesold` is `calloc`'d to 0 (`fesom_tracers.c:17`). Then
  `fesom_main.c:721` runs a rest-state `advect_one(T)` *sanity check* whose `init_tracers_AB_one`
  saves `valuesold = values = 10` — and ONLY THEN (`:748`) is the blob added to `values`. So at
  step 1, `T_old=10` (base), `values=10+blob`, and the AB2 extrapolation is
  `ttfAB = -(0.5+ε)·10 + (1.5+ε)·(10+blob)`, **not** `ttfAB = values`. Our `ic.initial_state`
  set `T_old=T` (the blob) — wrong. **This was mis-attributed for two phases as the
  "upwind−FCT gap" (~3e-7).** It contaminated BOTH upwind and FCT at step 1; the FCT `T` dump
  match jumps from 3.4e-7 → **1.8e-15** once `T_old` is the base. `S` (constant) is insensitive
  (a constant tracer is preserved for any `S_old`), which is why `S=35` matched all along and
  hid the bug. Fix: `ic.py` sets `T_old`/`S_old` to the masked pre-blob base. **Lesson: at step
  1, `T_old` need not equal `T`; chase a "gap" to its first principles before labelling it a
  scheme difference.** (`ic.py`, Task 4.1.)

- **[verify/method] ⚠️ A "faithful port" that matches your own numpy reference can STILL be
  wrong — they can share an INPUT bug. Dump the C's intermediates.** JAX FCT == numpy-C-ref
  FCT to ~1e-10 (stage-by-stage), and BOTH disagreed with the dump by 3e-7. The shared error
  was not in the formula (verified the qr4c against the C *and* the Fortran `oce_adv_tra_ver.F90`
  line-for-line — identical) but in the `ttfAB` *input* (the `T_old` bug above). The decisive
  move: add temporary `fesom_dump_record_node` calls in the C for the FCT intermediates
  (`fct_LO`, `adv_flux_ver` after the limiter) right after the T-advection (before S overwrites
  the scratch), rebuild, run with `FESOM_NO_TRDIFF=1` (isolates advection from diffusion). The
  C's `adf_v[surface] = -5.6e4` while ours was 0 (at step 1 `ttfAB=values` ⇒ surface adf=0) —
  working backward `adf=-(ttfAB-values)·W·area` gave `T_old=10`, cracking it. (Task 4.1.)

- **[fct] The FCT structure: `T_new = LO + limited(HO − LO)`. LO fluxes use `values` (T), HO
  uses `ttfAB`, the element/up-dn gradient uses `values`.** Driver `fesom_tracer_advect_one_fct`
  (`:1199`): (2) LO upwind fluxes from **values** (NOT ttfAB — unlike the upwind-only driver);
  (3) `compute_fct_LO` = the upwind ALE solution; (4) HO with `init_zero=0` ⇒ `adf := HO − LO`
  (horizontal MFCT 3rd-order `num_ord=0`, vertical QR4C 4th-order `num_ord=1`); (5) Zalesak
  limit; (6) `flux2dtracer_fct` adds the LO transition `-T·hnode + LO·hnode_new` + the limited
  antidiff divergence; (8) reconstruct. The algebra collapses to `T_new = LO + antidiff_div/
  areasvol/hnode_new`. For pi: no cavities (`ulevels≡1`), single rank (`myDim_edge2D==edge2D`).
  (`tracer_adv.advect_one_fct`, Task 4.1.)

- **[fct] A constant tracer is preserved by FCT (the gradients vanish ⇒ HO==LO, antidiff=0).**
  `tracer_gradient_elements` of a constant is 0 (∑∂N/∂x = 0, partition-of-unity), so the MFCT
  reconstruction `Tmean1=Tmean2=const` ⇒ HO flux == LO flux ⇒ `adf=0`, and the limiter clips
  nothing ⇒ `T_new = LO = const`. This is why `S=35` is the clean bit-for-bit FCT gate, exactly
  as in upwind. (Task 4.1.)

- **[fct/AD] The Zalesak limiter is differentiated as a SUBGRADIENT (option a) — finite & NaN
  -safe because the C's `flux_eps=1e-16` floors every limiter ratio.** `min(1, fct_ttf_max/
  (fct_plus·dt/area/hnode + flux_eps))` is always finite (`fct_plus≥0` ⇒ denom `≥ flux_eps`);
  when the antidiff flux vanishes the ratio is large-but-finite and `min` picks the constant 1
  with a 0 cotangent on a *finite* value — no `0·inf`. The `±bignumber=±1e3` padding (a2) is
  finite, so the `max`/`min`/`segment_max`/`segment_min` reductions never see inf. So unlike the
  CG (which needed a separate tight `transpose_solve`), the limiter needs NO special AD
  machinery — the forward `flux_eps` is the whole fix. Plateau `d(SST)/d(k_ver)` = 5.7e-7
  (≈ the upwind 5.9e-7 — the limiter is inactive in the smooth blob, so the subgradient == FD
  there). Decision + rejected alternatives (b smooth-relax, c stop_gradient) documented in
  `docs/LIMITER_GRADIENTS.md`. (`tracer_adv.zalesak_limit`, Task 4.1.)

- **[fct/qr4c] The vertical 4th-order QR4C `Z`-stencil denominators vanish at the bottom-pad
  level (`Zp=concat([Z,Z[-1:]])` ⇒ `Z[nz-1]−Z[nz]=0`) — guard with `where(d==0,1,d)` (the
  recurring masked-divide rule, 4th time).** The masked-out interior formula is unused forward
  but `0·inf=NaN` in the backward pass without the guard. Same class as the eos `bvfreq` and
  `tracer_diff` `1/zdiff` traps. (`tracer_adv._z_stencil`/`adv_flux_ver_ho`, Task 4.1.)

- **[fct/method] Test the limiter where it's ACTIVE — the dump's smooth step-1 leaves it
  inactive.** The real blob is well-resolved ⇒ no overshoots ⇒ the limiter clips nothing ⇒ the
  dump verifies only the HO flux, not the min/max/sign-select limiter logic. Added a synthetic
  **sharp tracer + ×5000 velocity** test vs the numpy FCT reference that forces the limiter to
  bind — the strong check for the limiter branch. (`test_FCT_limiter_active_vs_numpy_reference`,
  Task 4.1.)

- **[fct/diff] Fixing `T_old` also closed the deferred Phase-2 tight multi-step `T/S` gate AND
  dump-verified the blob diffusion.** With FCT + the IC fix, `step()`'s substep-15 `T` matches
  the committed dump to 1.8e-15 (was the "Phase-4 deferred" gate), and the step-2 SSH fields
  (`d_eta`/`hbar`/`eta_n`) — which cascaded the old `T` error through density — now match to
  <1e-11 (was gated loose at 1e-7). The vertical tracer diffusion on a *non-constant* field
  (only ever property-tested in Phase 2) is now confirmed correct by the tight `T` dump match.
  (`test_step_pi.py`, Task 4.1.)

## Phase 4 — opt_visc7 verify + wsplit (Task 4.2)

- **[verify/method] ⚠️ "Ported AND tested" ≠ "every coefficient regime tested" — check the
  branch-selection statistics, not just that the test is green.** The opt_visc=7 flow-aware
  biharmonic was fully ported in Task 2.5, but its flow-aware branch was effectively unverified:
  a diagnostic (run `step()` 10 steps, count edges with `max(γ1·|du|, γ2·|du|²) > γ0`) showed
  **0 flow-aware-active edges at every dump step** — pi's edge-velocity differences grow only
  8e-5→8e-4, all ≪ the |du|>0.03 γ1-onset, so the dump can ONLY ever test the constant-γ0
  biharmonic. The existing `_synthetic` test (uv amp 0.1) *did* reach the γ1 branch (51% of
  edges) but **never** the quadratic γ2 (needs |du|>γ1/γ2=0.351; synthetic max 0.219). Moral:
  when a kernel has data-dependent branches, instrument which branch the test inputs actually
  exercise; a passing test over a too-mild input silently skips a code path. Fix: a strong-flow
  (~2 m/s) synthetic test that binds BOTH branches, with an explicit `assert g2_wins.sum() > 0`.
  (`test_momentum.test_visc_filter_flow_aware_branches_vs_reference`, Task 4.2.)

- **[config] `use_wsplit=0` in the pi/CORE2-d1800 reference config (`fesom_constants.h:56`), so
  `w_e=w, w_i=0` IS the dump-matching path — porting the split is CORE2-readiness, not pi
  correctness.** The vertical-velocity CFL splitter was disabled in the reference runs (it seeded
  a Fortran day-92 barotropic blow-up). Two consequences: (1) the step-1 substep-15 `T` 1.8e-15
  match already *proved* `w_e=w` (tracer advection reads `w_e`); (2) pi's max `cfl_z`~1e-4 ≪
  maxcfl=1.0, so the split would be the identity even if turned on at pi velocities. So
  `compute_wvel_split` is ported faithfully but its active branch is verified only via a
  synthetic super-critical CFL vs the numpy ref — wiring it into `step()` is numerically
  transparent (every gate + the gradient plateau 5.70e-7 unchanged). ⚠️ The implicit part `w_i`
  feeds `impl_vert_visc`'s advective tridiagonal terms, which the Phase-2 kernel drops under the
  `w_i=0` simplification — re-enabling those is a Phase-5 item, gated on `use_wsplit=1`.
  (`ale.compute_wvel_split`, `step.py`, Task 4.2.)

- **[ale/cfl] `cfl_z` is an interface field built from BOTH adjacent layers' `|w|·dt/h` — the
  "above" layer must be ZERO-padded at the surface (not edge-replicated).** The C accumulates
  per layer onto its top (`+=|w[nz]|·dt/h[nz]`) and bottom (`+=|w[nz+1]|·dt/h[nz]`) interfaces,
  so `cfl_z[i] = |w[i]|·dt·(1/h[i] + 1/h[i-1])` with the surface/bottom interfaces getting one
  term. Vectorized: `below = inv_h` (layer i), `above = shift_down_zero(inv_h)` (layer i-1, 0 at
  i=0 since no layer is above the surface). Using the momentum `_shift_down` (edge-replicate)
  here would wrongly double-count the surface layer. The `dt/h` divide is AD-guarded with the
  usual `where(h>0, h, 1)` masked-finite pattern. (`ale.compute_cfl_z`, `fesom_ale.c:204`, Task 4.2.)

- **[verify/method] A rest-trivial element gate becomes a real gate at step ≥2 once the
  trajectory is dump-tight.** The substep-6 `uv_rhs` (viscosity) dump gate was trivial at step 1
  (uv=0 ⇒ the biharmonic adds nothing, substep6==substep5). With FCT making the multi-step
  trajectory tight (Task 4.1), reconstructing substeps 1–6 from the post-step-1 state and
  comparing to the step-2 dump gives a real end-to-end viscosity gate — matched **~1e-17**
  (gather class; the small wind-driven velocities keep it in the constant-γ0 regime, ~1e-9
  viscous contribution). General: deferred "trivial-at-rest" element gates unlock at the first
  nonzero-flow step *after* the trajectory is verified tight against the dump.
  (`test_step_pi.test_step2_uv_rhs_visc_matches_dump`, Task 4.2.)

- **[step/stability] pi 1000 steps (dt=100, full physics) is stable in ~48 s, and the
  vertical CFL stays ≪ maxcfl over the whole window (max `cfl_z`=2.8e-3 ≪ 1.0) — so the
  use_wsplit=0 config is self-consistent long-window, not just at the dump's 10 steps.** The
  jitted `run` amortizes compile so 1000 steps cost ~2.5× the 100-step test, not 10× (~48 s vs
  ~20 s). Over 1000 steps: no NaN, max|uv|=0.17, max|eta|=0.63 m, **S exactly 35** (bit-exact —
  the strongest long-window AB2/threading regression guard), T∈[10.0,14.98]. The AD gate is NOT
  re-run at 1000 steps (the model is mildly chaotic via scatter reassociation — long windows sit
  on the FD chaos floor; `test_gradient.py` stays at N=20 by design). "Climate-close to C" at
  1000 steps stays **indirect** (no C 1000-step pi snapshot — the dump is 10 steps); the tight
  step-1..10 FCT dump match + S-exact + boundedness are the stand-in. (`test_step_pi.py`, Task 4.3.)

## Phase 5 — CORE2 (scoping + pre-port guards)

- **[scope] ⚠️ The C port is a DELIBERATELY SIMPLIFIED FESOM: linfs-only, full-cell, no
  cavities — match THAT, not real-FESOM/Fortran features the parent outline mentions.** The
  parent plan's Phase-5 outline listed "zlevel ALE / local-zstar / partial cells / re-enable
  w_i" — **none exist in the C port** (`fesom_ale.c` is linfs-only; the zlevel algorithm is
  only in the Fortran `oce_ale.F90`; `fesom_mesh.c:617-634` sets `zbar_3d_n[n,nz]=zbar[nz]`
  with no `Z_3d_n`; `use_wsplit=0` + FCT ⇒ `w_i≡0`). FRESH_START §14.7 even says
  `which_ALE='zlevel'` **"but we will use linfs."** Per the golden rule the C port governs:
  **Phase 5 = pi physics (PP/linfs/FCT/opt_visc7) on the CORE2 mesh + PHC IC + JRA55/SSS/runoff.**
  zstar/partial-cells are future and need C-side work first. *Lesson: when the plan outline
  and the C reference disagree, the C reference wins — verify against it before proposing
  scope, don't propagate the outline.* (Caught when a research read showed `fesom_ale.c`
  linfs-only; user flagged the zlevel error directly.)

- **[mesh/orientation] ⚠️ Triangle orientation is the pi↔CORE2 trap — CW is a CHECKED
  load-time invariant now, not an assumption.** The C `orient_cw` (`fesom_mesh.c:430-459`)
  computes `r = bx*cy − by*cx` (cyclic-wrapped) and swaps v2↔v3 whenever `r>0`, forcing
  **every** triangle CW, and runs at `fesom_mesh_read:1193` **before** any geometry is
  derived (`elem_area`@1219, `gradient_sca`@~1230). So both pi and CORE2 export in the same
  CW convention; `elem_area` is `abs` (orientation-free) and `edge_cross_dxdy` is
  centroid-based (orientation-free) — the only orientation-sensitive exported array is
  `gradient_sca` (post-swap ⇒ CW). CORE2's RAW mesh is ~all CCW (~244654/244659 swapped,
  FRESH_START §4); historically a missing swap ⇒ wrong SSH-stiffness sign ⇒ the
  Aleutian-Trench blow-up (§11/§14.8). Added `mesh.check_cw_orientation` + a `load_mesh`
  guard (raises on any `r≥0`) + tests; **pi verified 5839/5839 CW**. This makes a bad CORE2
  export fail loudly at load (Task 5.1) instead of diverging mid-run. (`mesh.py`,
  `test_mesh.py`, this session.)

- **[scope/discipline] ⚠️ Don't invent a "modeling choice" where the rule is "port the C
  exactly."** Phase-5 SSS/runoff was first framed as "match C-literal vs FRESH_START §9's
  shorthand" — a false choice (same error-class as the zlevel slip). The C `fesom_sss_runoff.c`
  mirrors the Fortran sbc and is validated (no SSS problems), so the discipline is a faithful
  1:1 port gated by the dump; §9's `water_flux += (S−Sclim)·v` / `−= runoff` is a *simplified
  description*, not an alternative. (In the no-ice Phase-5 path runoff enters only via the
  global-mean balance — the local term is in ice thermo, off here; the dump gate confirms
  JAX == the C-port-no-ice run.) *Lesson: FRESH_START is a description; the C port is the
  spec. No menu — port it and verify by dump.* (Task 5.5; user flagged.)

- **[mesh/CORE2] The CORE2 mesh port was genuinely ZERO JAX-code — the design held.**
  `load_mesh('data/mesh_core2')` worked unchanged: it reads `nl` from `meta.txt` and the four
  ragged masks already encode per-node variable depth (the only real pi→CORE2 mesh
  difference); full-cell ⇒ global `zbar`/`Z` stays valid so eos/ssh/pp/ale need nothing.
  `test_mesh_core2.py` (12) reuses the pi structural invariants verbatim + pins CORE2 counts
  (nod2D=126858, elem2D=244659, edge2D=371644, nl=48). The export at `npes==1` is cheap
  (job 25386129: 17 s, peak **5.6 GB** — the 32 G request was overkill, 8 G would do; NL is
  read from `aux3d.out`, not compile-time, so the same `build/fesom_port` exports pi and
  CORE2). (Task 5.1.)

- **[mesh/orientation] Empirical confirmation: CORE2 `orient_cw` swapped 244654/244659
  elements to CW** (job log) — exactly FRESH_START §4. So CORE2's raw mesh really is ~all
  CCW and the C normalization is load-bearing; the `check_cw_orientation` guard added to
  `load_mesh` re-verifies it survived export→load (CORE2: all 244659 CW). This is the
  concrete payoff of making CW a checked invariant rather than an assumption. (Task 5.1.)

- **[perf] ⚠️ An EAGER `step()` on CORE2 is ~32 s/step on CPU (~160× pi for ~40× the nodes
  — super-linear, the CG + eager/host-scatter overhead).** So CORE2 rest-state/smoke tests
  use a small step count, and real CORE2 correctness/stability work (Task 5.7) must use the
  **jitted** `run`/`integrate` (amortized compile) and/or GPU — not eager. `build_ssh_operator`
  itself is cheap on CORE2 (0.3 s; host scipy COO for ~1.5M entries). The CORE2 rest-state
  gate (`test_step_core2.py`) confirms `step()` produces no spurious flow on the big mesh
  (max|uv|=1.8e-14, T/S bit-exact) — but note PGF=0 at rest doesn't test the `gradient_sca`
  *sign* (constant field ⇒ Σ∂N=0 regardless); that's exercised by the non-rest dump gate in
  Task 5.7. (Task 5.1.)

- **[env] The fesom-jax env had NO Python NetCDF reader (netCDF4/xarray/h5py all missing);
  the PHC + forcing files are NetCDF-4/HDF5 (scipy.io can't read them).** Installed
  **netCDF4 via the env pip** (user-approved): `…/envs/fesom-jax/bin/python -m pip install
  netCDF4`. numpy (2.4.6) and jax (0.10.1, x64) **unchanged**. ⚠️ A benign
  `RuntimeWarning: numpy.ndarray size changed … Expected 16 … got 96` appears on `import
  netCDF4` (its wheel was built against an older numpy ABI) — harmless, the data path is
  correct (PHC matched the C to ~1e-14). Avoided **numba** (it pins numpy and could break
  jax) by doing the GS extrap in optimized pure Python. (Task 5.2.)

- **[phc/ic] The PHC IC is a faithful numpy port that matches the C to ~1e-14 (MAP class —
  no scatter, so near-bit-exact like the EOS).** `phc_ic.load_phc_ic` mirrors `fesom_phc.c`
  for npes=1/no-cavity: cyclic-pad lon, per-node bilinear bracket (`binarysearch_d` ported
  literally — bracket indices match the C **exactly**), bilinear-horizontal + linear-vertical
  interp onto `mesh.Z`, then `extrap_nod3D` + vertical fill + `ptheta`. The IC is
  **non-differentiable setup** (host numpy, not JAX), cached to `data/ic_core2/{T,S}_ic.npy`;
  `phc_initial_state` injects it via `dataclasses.replace`. (Task 5.2.)

- **[phc/extrap] ⚠️ The land-extrapolation is SEQUENTIAL Gauss-Seidel (order-dependent) and
  must be replicated as such — a Jacobi pass gives different values.** Each dummy ocean node
  is filled ONCE with the mean of neighbours valid *at fill time*; a node filled earlier in a
  sweep (lower index) is visible to later nodes that same sweep (`fesom_phc.c:318-342`). The
  faithful + fast port: per layer, collect dummy nodes in **ascending index order**, sweep
  updating the column **in place**, drop filled nodes, repeat until no progress (no numba
  needed — only the few-thousand coastal dummies are iterated). Post-load surface matched the
  C to ~1e-14 ⇒ the GS order was reproduced exactly. (Task 5.2.)

- **[phc/verify] The C `phc_dump_*` is SURFACE-ONLY — the vertical interp + deep `ptheta`
  are NOT directly gated by it.** `phc_dump_preextrap` (gid,T,S,bilin_i,bilin_j,lon,lat) and
  `phc_dump_postload` (gid,T,S) cover only level 0 (where `ptheta`'s pressure ≈|Z[0]|~2.5 m is
  near-zero). So `test_phc_ic` gates the surface tightly + checks the full field is physical;
  the deep column is verified indirectly by the Task-5.7 per-substep density/EOS gate. Add a
  full-column C dump for a few probes if 5.7 shows a depth mismatch. Also: `T_old`/`S_old`
  (step-1 AB2 history) is provisionally = the PHC field; the exact `valuesold` is finalized in
  5.7 against the dump (cf. the pi `T_old` base-vs-blob lesson). (Task 5.2.)

## Phase 5 — JRA55 forcing reader (Task 5.3)

- **[jra/fidelity] ⚠️⚠️ THE Task-5.3 trap: the C time-interp `field = rdate·coef_a + coef_b`
  CATASTROPHICALLY CANCELS, so a ~1e-13 reassociation in the bilinear gather blows up to ~1e-8
  in the interpolated field — the gather must be BIT-IDENTICAL to the C, not just "1e-13
  close."** `nc_time` is in **Julian days since year 0001** (~2.436e6 for 1958), and
  `coef_b = d1 − coef_a·nc_time[t0]`, so `field = rdate·coef_a + coef_b` subtracts two ~2.4e6
  numbers to get an O(1) result — a ~`coef_a·nc_time·eps` ≈ `164·2.4e6·2.2e-16` ≈ 1e-7 abs
  rounding floor. BOTH C and JAX incur it, but they land on *different* sides unless `d1`/`d2`
  (hence `coef_a`/`coef_b`) are bit-identical. My first gather folded `1/denom` into the weights
  (`Σ wₖsₖ`, `wₖ=dxₖdyₖ/denom`) — algebraically equal to the C's `(Σ sₖ·dxₖ·dyₖ)/denom` but
  ~1e-13 off by reassociation → the interp field came out **~6e-8** off the C (and the error
  *correlated with* `|coef_a|`, max error at the max-`coef_a` node — the smoking gun). Fix:
  compute each corner term as **`(s·dx)·dy` in the C's multiply order**, sum A→D left-to-right,
  **divide the sum by `denom` at the end** (store per-corner `dx,dy` + a per-node `denom`, not a
  folded weight). Result: the 6 scalar fields are **bit-exact (max|diff|=0 over all 126858
  nodes, both dates)**; only the wind carries ~3.5e-15 (the g2r `sin`/`cos`). *Lesson: when a
  downstream formula cancels large numbers, the usual "fold the constant in" optimization is
  WRONG — the division placement is load-bearing; replicate the C's exact op order.*
  (`jra55._build_stencil`/`_gather`, `fesom_jra55.c:480-516`, Task 5.3.)

- **[jra/method] The verification recipe that surfaced it: a step-1 *boundary* dump alone is a
  WEAK gate — add an *interior* dump that exercises genuine time interpolation.** At (day1,sec0)
  `rdate < nc_time[0]` ⇒ the `t_indx` boundary branch sets `coef_a=0`, so `field = d1` (just the
  bilinear gather, no cancellation) — it matched at ~1e-13 even with the folded-weight gather,
  hiding the bug. The (day100, 12:00) interior dump (genuine 2-slice interp + a `getcoeffld`
  cache refresh) is where the cancellation bites and the ~6e-8 error showed. The C dump job
  writes BOTH (`FESOM_JRA_DUMP_DIR` + `FESOM_JRA_DUMP_DAY`/`_SEC`). General: for any
  time/space-interpolated reader, gate at an *interior* point, not just the t=0 boundary where
  the scheme degenerates. (`jobs/jax_jra_dump_core2.sh`, `dump_jra_fields` in `fesom_main.c`,
  Task 5.3.)

- **[jra/traps] Three literal-parity traps the port had to honor (all dump-confirmed).**
  (1) **Field order is uas,vas,huss,rsds,rlds,tas,prra,prsn** — `tas` (air temp) is the **6th**
  field, NOT 3rd (`fesom_jra55.h:50`); a naïve alphabetical/physical ordering silently swaps
  T_air with humidity. (2) **Interp on GEOGRAPHIC coords, rotate the wind AFTER** — the bilinear
  bracket uses `geo_coord_nod2D/RAD` (deg, only a `<0`→`+360` wrap, no `>360` wrap unlike PHC),
  but the (uas,vas) result is then `fesom_vector_g2r`-rotated into the **model** frame (Euler
  50/15/−90); scalars are NOT rotated. (3) **Per-field mid-interval time shift** (`nm_nc_tmid=0`):
  instantaneous fields (uas/tas) are sampled on the 3-h marks, flux fields (prra) on the
  half-marks, and the shift `nc_time[i]=½(t[i+1]+t[i])` gives each field its **own** `nc_time`,
  so `getcoeffld` is per-field (not shared) even though the *spatial* stencil is shared (all 8
  files share one 640×320 grid → build the gather once). (`jra55.py`, `fesom_jra55.c`, Task 5.3.)

- **[jra/config] `flip_lat = 0` for JRA55-do v1.4.0** — `lat` is stored **ascending**
  (−89.57→89.57), so the C's north→south flip (`fesom_jra55.c:270`) is inert here. The reader
  implements it faithfully anyway (per-field, applied to both `nc_lat` and each data slice) so a
  future N→S-stored field still works; just don't expect the flip path to be exercised by the
  CORE2 gate. `Nlon=640+2=642` (cyclic halo), `Nlat=320`, `Ntime=2920` (3-hourly), cal=gregorian.
  (Task 5.3.)

- **[jra/scope] The reader is host-numpy, non-differentiable SETUP (like `phc_ic`) — the
  differentiable SST→flux / current→stress seam is the bulk (Task 5.4), not here.** Output is 8
  per-node physics-unit arrays (`u_wind`/`v_wind` rotated, `Tair` °C, `prec_*` m/s) that become
  per-step *device constants*. A simple per-field `getcoeffld` cache (refresh only when `rdate`
  leaves `[nc_time[t_indx], nc_time[t_indx_p1]]`, `fesom_jra55_step:651`) avoids re-reading the
  640×320 slices every step; the cache is a pure optimization (no effect on the result — the
  coefficients depend only on `rdate`'s bracket, not on call history, so a fresh reader == a
  sequentially-advanced one). netCDF4 reads use `set_auto_maskandscale(False)` to get the raw
  float32 the C's `nc_get_vara_float` sees (JRA has no scale/offset; bit-exact promotion to f64).
  (`jra55.JRA55Reader`, Task 5.3.)

## Phase 5 — L&Y09 open-water bulk formulae (Task 5.4)

- **[bulk/AD] ⚠️⚠️ "Drop the early break, run a fixed N, the result is IDENTICAL" was WRONG —
  it is a small but real, bounded divergence, and the sub-plan's "post-convergence iters are
  no-ops" claim is corrected.** The L&Y09 Monin-Obukhov coefficient loop (`ncar_ocean_fluxes_mode`,
  `fesom_bulk.c:89-172`) does **not** robustly converge at near-calm nodes: the C production
  breaks on `|Δcd|/(cd+1e-8)<1e-4`, but that "convergence" is a transient slowdown, so continuing
  to a fixed 5 iters lands elsewhere. Measured on CORE2 (year 1958): **`ch` differs by up to ~88%**
  fixed-5-vs-early-break at the calmest tropical nodes (`cd`/`ce` up to ~4.5%). The saving grace is
  it's **physically bounded**: `ch`/`ce` only enter the `ug`-scaled sensible/latent terms, so the
  heat_flux impact is **≤7.2 W/m² at ~4 nodes** (mean ~2e-4; <0.1 W/m² for 126848/126858 nodes),
  stress ≤~4e-3 N/m². *Decision: JAX runs fixed-5 (the AD-safe analog of the C's ≤5-iter cap — a
  data-dependent `while`-break is not reverse-mode differentiable), and is verified against a
  **fixed-5** C dump, not the early-break production. The residual vs production is this bounded,
  documented effect.* *Lesson: never assume "iterate-to-fixed-point" tolerates extra iterations —
  a capped non-convergent solver (M-O, sea-ice EVP, some EOS inversions) gives genuinely different
  answers per iteration count; measure the divergence, bound its PHYSICAL impact (not the raw
  coefficient %), and make the reference match your iteration scheme.* (`forcing.ncar_ocean_fluxes_mode`,
  `test_forcing.test_earlybreak_drop_is_physically_bounded`, Task 5.4.)

- **[bulk/method] The fix: a `fixed_iters` env-gated C dump so JAX-fixed-5 is compared to
  C-fixed-5 (apples-to-apples), separately bounding fixed-5-vs-production.** Added an
  `int fixed_iters` param to the C `ncar_ocean_fluxes_mode` (skips the break) + a `fesom_bulk_dump`
  (gated `FESOM_BULK_DUMP_DIR`) that runs fixed-5 and dumps `cd/ce/ch + heat_flux/water_flux/
  stress_node + elem stress`, **plus** the early-break `cd_eb/ce_eb/ch_eb` columns and the exact
  `T_oc` (so the JAX forward gate is fed the C's own SST and isolates the bulk from the ~1e-14
  PHC-IC residual). Result: **JAX-fixed-5 == C-fixed-5 to ~1e-17 (cd/ce/ch), ~6e-13 (heat_flux),
  ~5e-16 (stress)** over all 126858 nodes — essentially bit-exact (MAP-class, like the EOS). For
  Task 5.7 the matched per-substep reference must set `FESOM_BULK_FIXED_ITERS=1` or the calm-node
  coefficients won't match. (`fesom_bulk_dump`, `jax_bulk_dump_core2.sh`, Task 5.4.)

- **[bulk/AD] The AD-safe rewrite of `x2 = sqrt(|1−16ζ|); if(x2<1) x2=1` is
  `sqrt(max(|1−16ζ|,1))` — bit-identical to the C AND smooth through the ζ=1/16 singularity.**
  The naïve port hits `sqrt(0)` at ζ=1/16 (inf derivative ⇒ `0·inf` NaN backward even though the
  forward floors x2 to 1). Folding the floor INSIDE the sqrt argument (`max(arg,1)`) means: for
  arg≥1 it's `sqrt(arg)` (==C, and arg≥1 ⇒ ζ away from 1/16 ⇒ the abs is smooth there); for arg<1
  it's the constant `sqrt(1)=1` (==C's floor, gradient 0). One expression kills the kink, the abs
  kink, AND matches the C exactly — cleaner than a double-`where` safe-sqrt. The relative-wind `u`
  and stress `mag` still need the double-`where` safe-sqrt (their `sqrt(Δu²)` arg vanishes when
  wind==current, and that lane IS on the `current→stress` gradient path). The `copysign` step
  selectors (cd_n10 hi/lo-wind switch, the stab switch) are ported **literally** via `jnp.copysign`
  (gradient 0, exact at ±0) — not `where(>0)`, which mishandles `−0.0`. (`forcing._psi`/`_safe_speed`/
  `_cd_n10`, `fesom_bulk.c:99-160`, Task 5.4.)

- **[bulk/fidelity] The deliberate Fortran wind mismatch is load-bearing and was preserved.**
  The exchange coefficients (`ncar_ocean_fluxes_mode`) and the wind stress use the **relative**
  wind `|u_atm − u_ocn|` (floored at 0.3); but `obudget`'s `ug` (the sensible/latent multiplier)
  uses the **absolute** wind `|u_atm|` (`fesom_bulk.c:283`, mirroring `ice_thermo_oce.F90`). A
  synthetic-current dump mode (`current_mode=1`, an 8-entry exact-decimal table indexed by
  `(gid−1)%8`, reproduced bit-for-bit in JAX) exercises this: it moves the coefficients/stress via
  the relative wind while `ug` stays absolute, and validates the `current→stress` feedback that the
  zero-current IC state can't (uvnode=0 at setup). Also: `albw=0.1` (CORE2 `namelist.ice`, NOT the
  LY2004 0.066), bulk gravity `9.80` (NOT config.G=9.81), and `heat_flux = qns − qsr` is the
  bulk_compute output **before** shortwave-penetration removal (a Task-5.6 step; `USE_SW_PENE=1` in
  the C). (`forcing.bulk_surface_fluxes`/`obudget`, Task 5.4.)

- **[workflow] Cheap C dump jobs schedule far faster on `-p compute --time≤30:00` (debug QOS)
  than on `-p shared`.** The bulk dump sat minutes pending on `shared` (Priority); resubmitted to
  `compute` with a 30-min walltime it started in ~16 s (DKRZ Levante's short-walltime compute jobs
  land in the fast debug/devel QOS). Use `-p compute --nodes=1 --ntasks=1 --time=00:30:00 -A ab0995`
  (drop `--mem` — compute nodes are exclusive) for the 17–25 s mesh/IC/dump jobs. (User-flagged;
  `jax_bulk_dump_core2.sh`, Task 5.4.) [[fesom-jax-port]]

- **[workflow] Large generated artifacts go on `/work`, not `/home`** (user standing rule).
  `port_jax/data/` (499 M: mesh export, IC, C dumps) was moved to
  `/work/ab0995/a270088/port_jax/data` with a `data → /work/...` **symlink** at the repo root, so
  all relative-path code (`Path(__file__).parents[2]/"data"`) and the C job scripts (which write to
  `/home/.../data/...`) transparently land on `/work`. `.gitignore` needs **both** `/data` (the
  symlink) and `/data/` (a plain dir) — the trailing-slash form alone does not ignore a symlink.
  (User-flagged, Task 5.4.)

## Phase 5 — SSS restoring + CORE2 runoff (Task 5.5)

- **[sss/fill] ⚠️ The 30-cell missing-value fill is JACOBI (reads the ORIGINAL field), NOT
  sequential Gauss-Seidel like PHC's `extrap_nod3D` — so it VECTORIZES.** The C copies
  `ncdata → ncdata_temp` first, and every missing cell reads its neighbours from
  `ncdata_temp` (never modified during the fill loop), so fills do **not** cascade ⇒
  order-independent. A `scipy.ndimage.uniform_filter` box-mean (expand `k=1..30`, fill each
  cell at the SMALLEST k whose `(2k+1)²` window — clamped at the grid edge with
  `mode='constant',cval=0`, NOT cyclic — holds ≥1 valid cell) reproduces it. The `/count`
  crushes the box-sum reassociation: **105148/126858 SSS nodes bit-exact, ~35 coastal
  fill-bracket nodes ~1e-12** (the window straddles a land-extrapolated cell). Contrast PHC's
  extrap which *is* sequential GS and had to be replicated in index order (Task 5.2). *Lesson:
  read whether a fill reads from a frozen copy (Jacobi → vectorize) or in-place (GS → replicate
  order) before porting it.* (`sss_runoff._fill_missing_expand`, `fesom_sss_runoff.c:207-239`.)

- **[sss/interp] `interp_2d_field` is a THIRD distinct bilinear routine — lat CLAMPS, lon
  CYCLIC-WRAPS — not the JRA `extrp`-flag stencil nor PHC's ±halo padding.** Out-of-range
  latitude pins to the boundary grid value (clamp `y`, weight 1 on the edge node); out-of-range
  longitude wraps across the 0/360 seam with gap `lon[0]+(360−lon[last])` (here 1.0° between
  359.5 and 0.5). Ported as `clip(y)+searchsorted` (lat) + a 3-branch in-range/below/above
  select (lon); the corner blend keeps the C's `(s·rt_lon1+s·rt_lon2)·rt_lat` order. **Runoff
  bit-exact, SSS bit-exact at the 105k ocean-bracket nodes** ⇒ the bracket+blend is exact for
  any node not touching a filled cell. Each forcing reader has its own interpolation routine —
  do not assume one stencil fits all. (`sss_runoff._interp_2d_field`, `fesom_sss_runoff.c:34-113`.)

- **[sss/fidelity] The salt/water balance matched the C to ~1e-20 — the global-mean's
  ÷`ocean_area` crushes the reduction back to MAP-class (the hbar/w ÷area lesson again).**
  `virtual_salt = S_top·water_flux − ⟨·⟩`, `⟨x⟩ = Σ(x·areasvol_surf)/ocean_area`. Fed the C's
  own `S_top`/`water_flux`, the multiply is bit-exact; the only JAX↔C difference is the
  area-weighted global mean. The integral `Σ(x·area)` ~1e9 (x~1e-6, area~3e9, ×1.3e5 nodes) so
  the ~1e-7 sum reassociation, ÷`ocean_area`=3.6e14, lands at **~1e-21**. So a reduction
  divided by a huge constant area gates TIGHT (~1e-20), not at the loose 1e-12 reduction floor —
  measure at the output. The flux math is fed the dump's own inputs (apples-to-apples, like the
  bulk's `T_oc`), isolating it from the reader. (`sss_runoff.sss_runoff_fluxes`,
  `test_sss_runoff.py`, `fesom_sss_runoff.c:382-440`.)

- **[sss/config] ⚠️ `ref_sss_local=1` (rsss = LOCAL S_top, not 34.7) + NO legacy month +1 —
  both are C-comment-documented traps; port them, don't reinvent.** The CORE2 namelist sets
  `ref_sss_local=.true.`, so the virtual-salt reference salinity is the per-node surface
  salinity, NOT the constant `ref_sss=34.7` (using 34.7 over-strengthens the flux where SSS is
  low → Arctic freshwater bias — `fesom_sss_runoff.c:298-307`). And the monthly SSS read fires
  on the FIRST step of the new month (where `month_now` is already M+1), so there is **no `+1`**
  (the legacy Fortran fired on the LAST step of month M and added +1; keeping it would skip a
  month — `:351-359`). `surf_relax_S = 10/(60·3600·24) = 1.929e-6 s⁻¹`. (Task 5.5.)

- **[sss/method] The month-CROSSING dump (m4 = Apr/day100) is the real gate; m1 (Jan/day1)
  alone is the trivial first-month case.** Same shape as the JRA interior-vs-boundary lesson:
  m1 just reads SALT month 1 at the first step. The m4 dump steps jra to day100 (April),
  **recomputes the bulk** `water_flux`, and reads SALT **month 4** — exercising a different SSS
  slice + a different (April) bulk input, confirming the reader picks the right month and the
  flux math handles the seasonal target. The C `fesom_sss_runoff_dump` saves+restores
  `water_flux` (the one field the step both reads and writes in place) so two month dumps in one
  run stay independent. (`jax_sss_dump_core2.sh`, `fesom_main.c` SSS-dump block, Task 5.5.)

## Phase 5 — wire surface BCs + assemble CORE2 forcing (Task 5.6)

- **[ice/scope] ⚠️⚠️ The C "no ice" run is NOT ice-free — it keeps a STATIC `a_ice` mask
  that gates the surface fluxes.** `fesom_ice_initial_state` (`fesom_ice.c`, called
  `fesom_main.c:792`) sets `a_ice = 0.9` wherever **(non-cavity & the PHC IC SST < 0)** — and
  with `FESOM_NO_ICE_DYN/ADV/THERMO=1` the ice model never runs, so that mask is *frozen* for
  the whole run (37089/126858 nodes on CORE2). It has **two** couplings in the no-ice path:
  (1) **shortwave penetration is skipped where `a_ice>0`** (`fesom_bulk.c:381-382` —
  `cal_shortwave_rad`); (2) **the wind stress is blended** `stress = ice_drag·a_ice +
  atm·(1−a_ice)` with `ice_drag = ρ·Cd·|u_ice−u_w|·(u_ice−u_w)`, `u_ice=0` (static),
  `u_w = uvnode[:,0]`, `ρ·Cd = FESOM_DENSITY_0·cd_oce_ice = 1030·5.5e-3` (`fesom_ice_coupling.c:
  234-264`, `oce_fluxes_mom`). The **bulk itself does NOT gate on `a_ice`** (open-water fluxes
  everywhere — verified: at an ice node the C heat_flux == the JAX open-water bulk). `ocean2ice`
  runs even with ice off (so `u_w` updates each step → a step≥2 current→stress drag), but
  thermo/`oce_fluxes` are skipped (so heat/water/salt are the bulk+sss values). **User decision
  (2026-06-06): match the C — replicate the static mask** (not truly-ice-free). Symptom that
  found it: JAX (assuming `a_ice=0`) mismatched the C heat_flux by **122 W/m²** at an Antarctic
  node (the visible band `0.486·shortwave` it wrongly added under ice). *Lesson: "ice off" in a
  coupled model rarely means `a_ice≡0` — grep every `a_ice` reader before assuming ice-free.*
  (`surface_forcing.ice_ic_aice`/`compute_surface_fluxes`, Task 5.6.)

- **[tracers/T_old] ⚠️ The CORE2 step-1 `T_old`/`S_old` (AB2 `valuesold`) is the CONSTANT
  BASE 10/35, NOT the PHC field — the exact analog of the pi blob `T_old` trap.** The C order
  (`fesom_main.c`): set `values = const 10/35` (`:413`) → run the rest-sanity `advect_one`
  which saves `valuesold = values = 10/35` (`:724-756`, via `init_tracers_AB_one`) → **then**
  `fesom_phc_load_ic` overwrites `values = PHC` but leaves `valuesold` (`:778`). So at step 1
  `ttfAB = −(0.5+ε)·base + (1.5+ε)·PHC`, not `PHC`. `phc_initial_state` had `T_old=T=PHC` →
  corrupted the step-1 FCT advection: post-step `T` was off **2.4e-3** (a *large fraction of the
  one-step tendency*, surface-concentrated with an opposite-sign dipole at level 1). Fix:
  `T_old = masked base 10`, `S_old = masked base 35`. *Lesson (3rd time, pi+CORE2): at step 1
  `T_old ≠ T`; the IC's `valuesold` is whatever the last pre-IC-overwrite `advect_one` saved.*
  (`phc_ic.phc_initial_state`, Task 5.6.)

- **[bulk/fixed-iters] ⚠️ `FESOM_BULK_FIXED_ITERS=1` was honored ONLY by `fesom_bulk_dump`,
  NOT by the time-loop `fesom_bulk_compute` (hardcoded `fixed_iters=0` = early-break).** So the
  per-substep dump captured the *production early-break* bulk while JAX runs the AD-safe fixed-5
  loop → at the non-convergent calm/cold nodes (Task 5.4) the heat_flux diverged **1.6e-4 W/m²**
  (2.5e-7 rel on a 633 W/m² flux at an extreme-stability Arctic node). NOT an input difference:
  the PHC SST matched 3.5e-15 and a 1e-13 wind perturbation only moved heat_flux 6e-12 (×60).
  Fix: env-gate `fesom_bulk_compute` on `FESOM_BULK_FIXED_ITERS` too (`fesom_bulk.c:250-263,283`).
  After it, heat_flux → **1.1e-13**. *Lesson: when a fidelity flag exists, grep that EVERY code
  path which feeds the gate honors it — a dump-only flag silently leaves the real kernel on the
  production branch.* (`fesom_bulk.c`, Task 5.6.)

- **[forcing/method] The step-1 integrated `T`/`S` dump match is the COMPREHENSIVE CORE2 gate
  — bit-exact (~7e-15) once all three bugs above are fixed.** Post-step `T`/`S` is the end of
  the step and depends on every upstream kernel (EOS/PGF/PP/momentum/CG-SSH/ALE/FCT/vert-diff)
  AND the new surface BCs, so a tight match validates the whole assembled step in one number —
  no need for per-substep dynamics gates at 5.6 (those, with calibrated tolerances, are 5.7).
  Verified bit-exact: density 2.3e-13, bvfreq 1e-16, Kv 0.0, uv ~1e-10, d_eta ~2e-9 (CORE2 CG
  takes 43 iters vs pi's 3 → more reassociation), `w` 4e-12, **post-step T 7.1e-15 / S 2.1e-14**;
  multi-step T/S stay ~1e-9 over steps 2-3 (the loop-carried jra date + AB2 + step≥2 ice drag
  thread correctly). (`test_core2_step.py`, Task 5.6.)

- **[runoff/scope] ⚠️ Runoff is INERT in the Phase-5 no-ice config — by the C's DESIGN, not a
  bug. It works fully in the ice-on run.** The C routes runoff through **sea-ice thermo**, not
  the standalone sbc (`fesom_sss_runoff.c:376-380` "Phase C3b: removed runoff subtraction;
  runoff is now folded into `ice->flx_fw` inside `fesom_therm_ice`; subtracting again would
  double-count"). Ice-ON path: `runoff → fesom_ice_thermo.c:318 prec=rain+runo+snow(1−A) →
  :509 flx_fw → fesom_ice_coupling.c:139 water_flux=−flx_fw → :391 virtual_salt=rsss·water_flux
  → bc_S` (river-mouth freshening that advects — what makes runoff "work"). With
  `FESOM_NO_ICE_THERMO=1` (Phase 5) that block is gated off, so `water_flux` stays the **bulk
  evap−prec** (no runoff), `virtual_salt = rsss·(evap−prec)`, and the balance
  `water_flux += ⟨water_flux+runoff⟩` is inert in linfs (the only `water_flux` consumers are the
  **non-linfs** `ssh_rhs`/ALE paths, `fesom_ssh.c:322-324`). ⇒ runoff has zero effect on the
  Phase-5 trajectory (a known salty coastal/Arctic bias). **The port is faithful** (dump:
  `virtual_salt` ~1e-20). *Lesson: trace where a forcing's LOCAL term actually lives before
  declaring it "works/doesn't work" — runoff's local door is ice thermo, so "ice off" silently
  removes it.* (User-flagged; user decision = keep matching the no-ice C run, with the Phase-6
  activation plan locked.) (Task 5.6.)

- **[runoff/phase6] Runoff "comes online" for free once Phase 6 ports the ice freshwater
  budget — the reader + balance are done and the seam is pure.** No Phase-5 runoff code needs
  revisiting: `sss_runoff.runoff_node` (reader, bit-exact) + `sss_runoff_fluxes(water_flux, …,
  runoff_node, …)` (the balance, **pure in `water_flux`**) are already in place. Phase 6 only
  adds (a) `fesom_ice_thermodynamics` folding runoff into `flx_fw`, (b) `fesom_ice_oce_fluxes`
  setting `water_flux=−flx_fw`; then `surface_forcing.compute_surface_fluxes`'s ice-on branch
  feeds `−flx_fw` (incl. runoff) into the EXISTING `sss_runoff_fluxes` instead of the bulk's
  `evap−prec`. Verify ice-on with the dump recipe at river-mouth nodes; no double-count if the
  C3b design is followed (runoff in `flx_fw`, sbc local-term stays removed). Full spec:
  sub-plan "Runoff handoff to Phase 6". (Task 5.6.)

- **[ad/forcing] The surface forcing adds three differentiable seams into the tracer/momentum
  eqns, all AD-safe by construction.** `bc_T = −dt·heat_flux/vcpw` (SST→heat_flux via the bulk),
  `bc_S = dt·(virtual_salt+relax_salt)` (SST→water_flux→virtual_salt + S_top→relax_salt), and
  the ice-ocean drag `current→stress` (safe-sqrt for `|u_w|` at `u_w=0`). `sw_3d` is a per-step
  forcing **constant** (depends only on JRA shortwave + chl climatology + geometry, not state),
  so it carries no AD path — only its additive `swsurf_W` on `heat_flux` matters, and that's a
  constant offset (preserves `d(heat_flux)/d(SST)`). `cal_shortwave_rad`'s data-dependent break
  (aux<1e-5) vectorizes as a cumulative-OR mask (no monotonicity assumption). The chl reader is
  the SAME `read_other_NetCDF` routine as SSS (Sweeney = the C default; constant chl=0.1 is the
  `FESOM_CHL_SOURCE=None` seam). (`tracer_diff.py`/`forcing.cal_shortwave_rad`, Task 5.6.)

## Phase 5 — matched C dump run + CORE2 stability (Task 5.7)

- **[stability/scope] ⚠️⚠️ "No ice" is numerically stable for ~1 week, then the UNBOUNDED
  high-lat SUPERCOOLING destabilizes the dynamics — a PHYSICAL limitation (the C supercools +
  tracks JAX identically through the verified ~day 2.3 window), not a numerical bug.** The
  Phase-5 no-ice CORE2 run (PHC IC + JRA55 + SSS/runoff, dt=500)
  is numerically clean for **days 1–7** (no NaN; max|vel| ≤ ~1.9 m/s < 3; |SSH| ≤ ~2.8 m < 5;
  the Aleutian-Trench node 94122 stays warm ~3.2 °C and calm). But with no sea ice to cap
  high-latitude heat loss, SST **supercools monotonically without bound**: −1.9 (IC) → −5.8
  (day 1) → −16.5 (day 5) → −22.8 (day 8). Once SST drops below ~−20 °C the JM-EOS is being
  evaluated far outside its valid range, the spurious density field drives spurious convection,
  and at **model day ~8.1 (step 1399) max|vel| finally crosses 3 m/s**. This is the *anticipated*
  no-ice failure mode (sub-plan risk #1 / FRESH_START §15 "SST < −2 without ice"), NOT a port
  error. **The matched C arbiter supercools + tracks JAX identically through the verified window
  (~day 2.3 / step 396; see next lesson — the longer C run was cancelled, so the day-8 figures
  are JAX's, shared by the mechanism)** ⇒ the C does NOT numerically blow up at this config
  either, so the Task-5.7 "if the C itself blows up, ice must move to Phase 5" finding did
  **not** trigger — ice stays Phase 6, and a physically realistic SST simply needs
  the ice cap. *Lesson: distinguish numerical stability (bounded vel/SSH/CG, no NaN) from
  thermodynamic realism (SST in range); a no-ice ocean is the former for ~a week and never the
  latter at high latitudes.* (`scripts/archive/core2_stability_run.py`, Task 5.7.)

- **[stability/method] The matched C arbiter run is the decisive truth-teller: JAX tracks the C
  to 3 sig figs on the bulk min/max diagnostics, even though individual elements diverge
  chaotically.** Running the C at the IDENTICAL config (`FESOM_MIX_SCHEME=PP FESOM_NO_GMREDI=1
  FESOM_NO_ICE_*=1 FESOM_BULK_FIXED_ITERS=1`, dt=500) with the per-step monitor
  (`FESOM_PRINT_EVERY`) gives a step-by-step reference for SST-range / max|uv| / max|eta|.
  JAX vs C at step 216 (1.25 d): **SST_min −6.60 = −6.60, max|uv| 1.389 ≈ 1.39, max|eta| 2.715 ≈
  2.71** — agreement to ~3 sig figs, *despite* the per-element chaotic divergence (the step-1
  bit-exact match degrades to ~1e-6 by step 3). The reason: **min/max reductions are robust
  observables of the forced large-scale response** (the supercooling, the geostrophic
  adjustment), which both models share, while the FP/CG-iteration chaos lives in the small-scale
  detail that the reductions don't see. *Lesson: to cross-validate a chaotic multi-step
  trajectory you cannot bit-compare, gate on robust global reductions (range, max-speed) against
  the matched reference — they track far longer than any pointwise field.* (`jobs/jax_core2_stability.sh`,
  `core2_stability_run.py`, Task 5.7.)

- **[dynamics/calibration] Step-1 per-substep DYNAMICS are bit-exact-class (~1e-15); the spread
  blows to ~1e-6 by step 3 — and the 5.6 "uv~1e-10/d_eta~2e-9" was the steps-2/3 evolution, not
  step 1.** Because JAX and C start from the IDENTICAL PHC IC (incl. the `T_old`=base trap), every
  step-1 substep input matches and the only spread is FP reassociation: measured at the 7 probes,
  pgf/Av/hnode ~0..1e-17, uv_rhs/uv/d_eta/eta_n/hbar/w ~1e-16..8e-15 (all bit-exact-class). From
  step 2 the **discrete CG iteration count** (CORE2 takes 32–43 iters; a ±1-iteration difference
  near the residual tolerance makes the solutions jump apart) + the FCT limiter amplify the
  ~1e-15 to ~2.6e-8 (d_eta) / ~2.8e-7 (uv) at step 2, ~1e-7 / ~2e-6 at step 3 — bounded, not
  growing catastrophically. Two large-magnitude intermediates need scaled tolerances: `ssh_rhs`
  (~1e5, transport-divergence ×area/dt) and `pressure` (~5e5, hydrostatic integral) match to
  ~1e-11 *relative* (4.9e-7 / 2.2e-10 absolute). *Lesson: a per-substep gate is only "tight" at
  step 1 where inputs are shared; downstream of a chaotic solver, calibrate to the accumulated
  spread, and use relative tolerances for the big intermediate fields.*
  (`tests/test_core2_step.py::test_step1_dynamics_per_substep`, Task 5.7.)

- **[dump/layout] The C dump pairs each NODE probe with its incident ELEMENT gid — element
  fields land at element gids, node fields at node gids.** `fesom_dump.c` records, per probe,
  the node fields (T/S/density/Kv/pressure/d_eta/eta_n/hbar/ssh_rhs/w/hnode) at the node gid AND
  the element fields (pgf_x/y, Av, uv_rhs_u/v, uv_u/v) at `s_elem_gid` (an incident triangle's
  global id). On the CORE2 dump the 7 node probes `{1001,33778,43828,61202,66921,79663,94122}`
  came with 7 element probes `{307,747,25954,61526,99096,110065,154575}` (one >nod2D, the
  give-away that they are element ids). So the dynamics gate compares `uv[gid−1,:,comp]` at the
  ELEM probes, not the node probes — getting this wrong silently compares the wrong cells.
  (`tests/test_core2_step.py::_emaxabs`, Task 5.7.)

- **[perf] Jitted CORE2 step: GPU ~0.06 s, CPU ~3 s, eager ~32 s.** The jitted `step_jit` is
  ~10× faster than eager on CPU and **~500×** on an A100 — a 10-model-day run (1728 steps) is a
  ~2-minute GPU job (incl. ~48 s mesh+IC+forcing host build + a one-time compile of the two AB2
  step variants). Per-step host-sync of a handful of scalar diagnostics (NaN / SST-range /
  max|vel| / max|eta| / Aleutian node) is cheap enough to monitor every step and pinpoint the
  exact destabilization step. The single-rank C reference is much slower (~4.6 s/step) — it is
  an MPI code run on 1 rank — so for the C arbiter cap the run or give it a non-debug QOS.
  (`scripts/archive/core2_stability_gpu.sh`, Task 5.7.)

## Phase 5 — CORE2-slice gradient gate (Task 5.8, GATE 5)

- **[ad/scope] ⚠️⚠️ The multi-step FORCED CORE2 trajectory is genuinely NON-SMOOTH in the
  physics parameters — a clean FD↔AD plateau is only well-posed in SMOOTH regimes, NOT over
  the full forced model.** pi's clean `d(mean SST)/d(k_ver)` plateau (5.70e-7) works because
  the smooth Gaussian blob keeps the FCT Zalesak limiter AND the convective adjustment
  (`max(N²,0)` / instabmix) **dormant**. Under real CORE2 forcing (PHC fronts +
  supercooling-driven convection) those kinks are **active**, so the loss is genuinely
  non-smooth in `k_ver` at the FD scale: the N=20 `d(mean SST)/d(k_ver)` FD does **not**
  plateau (AD=+33.5; FD swings −15.1 → +6.4 → +222 → +37 across h=1e-2…1e-6; min rel 9.7e-2).
  The AD is a valid **(sub)gradient** (the smallest-h FD ≈ +37 is the closest); FD *across* a
  kink ≠ the slope. So the quantitative FD↔AD gate runs where the assembled model **is**
  smooth: **N=1** `d(mean SST)/d(k_ver)` (plateau **7.5e-10**) — at step 1 `uv=0` ⇒ the PP
  shear term vanishes ⇒ `Kv = k_ver` *additively* on stable columns (the convective mask is
  fixed by the IC density, so `k_ver` can't move it) — plus the isolated bulk seams + the
  linear-solve residual. The multi-step CG/FCT/EOS machinery is pi-proven (identical code) and
  AD-safe on CORE2 (the masked-NaN probe). *Lesson: re-validating a gradient by FD needs a
  smooth regime; a forced realistic trajectory exercises kinks (flux limiters, convective
  adjustment) that a synthetic smooth IC hides — match the FD regime to what is smooth, and
  lean on the (sub)gradient + masked-NaN finiteness for the non-smooth full model. This is the
  long-anticipated "model is mildly chaotic ⇒ test_gradient stays short/smooth" lesson, now
  shown to be STRONG (not mild) under real forcing.* (`scripts/archive/core2_grad_gate.py` [1]/[4],
  job 25394380, Task 5.8.)

- **[ad/observable] ⚠️ To FD-probe a sub-path's gradient the observable must actually DEPEND
  on the parameter — the barotropic SSH `d_eta` is PHYSICALLY INSENSITIVE to `a_ver`
  (`d(Σd_eta²)/d(a_ver) ≈ −7e-17`, correctly ~0, AD agrees — not a bug).** `d_eta` solves the
  *depth-integrated* transport divergence (set by the wind stress + bathymetry); `a_ver` only
  redistributes momentum **vertically**, conserving the column integral, so `d_eta ⊥ a_ver`.
  And `k_ver` doesn't reach the CG in one step (it enters the *final* vertical diffusion,
  downstream of the solve). So no obvious single-step param-gradient probes the CG transpose on
  CORE2. Verify the CG implicit-diff **directly by the residual**: for `f(b)=½‖S⁻¹b‖²`,
  `∇f = S⁻¹·d_eta`, so the AD cotangent must SOLVE `S·g_ad = d_eta` — `‖S·g_ad − d_eta‖/‖d_eta‖
  = 8.8e-14` confirms the tight transpose reached the true `S⁻¹` on the 40×-bigger CORE2 matrix.
  A residual check is **strictly stronger** than matching another run of the same `_pcg` (a
  non-converging / wrong-preconditioner solver passes *that*). *Lesson: choose a parameter the
  observable depends on; verify a linear solver's implicit-diff by the residual `S·g − cotangent`,
  not a parameter sweep.* (`test_gradient_core2.test_grad_cg_transpose_core2`, Task 5.8.)

- **[ad/bulk-seam] The NEW Phase-5 differentiable forcing seams are AD-correct to ~1e-11
  (FD↔AD), well-conditioned because the bulk is a per-node pure map.** `d(Σheat_flux)/d(SST)`
  plateau **5.3e-11** (physical sign **+**: warmer ocean ⇒ more heat loss ⇒ larger upward
  `heat_flux`), `d(Σstress)/d(u_current)` **3.6e-12**. Sum the directional derivative over a
  SMOOTH node subset (`|SST−Tair|>1`, `1<|Δu|<30`): the bulk has kinks at SST=Tair (the initial
  `stab` switch), **ζ_u≈0** (the in-loop neutral `stab` switch + the `ψ` branch flip), u10=33
  (drag switch) and Δu=0 (the safe-sqrt); nodes straddling a kink corrupt the large-h FD
  (rel ~4e-3 at h=1e-2), but the straddler count scales with h, so the **min-over-h plateau**
  lands kink-free at h≈1e-6. *Lesson: for a kinky per-node map, take the directional FD over a
  smooth node subset and sweep h — the plateau lives at the small-h end where the straddlers
  vanish.* (`test_forcing.test_ad_vs_fd_heat_flux_sst` / `_stress_current`, Task 5.8.)

- **[ad/memory] The checkpointed N=20 CORE2 backward peaks at 37.8 GB on an A100 — fits the
  80 GB card (59%); on a 40 GB card it's at the limit (drop to ~N=10 or use O(√N) nesting).**
  (pi N=200 was 4.23 GB; CORE2 ≈ 40× nodes × 1/10 the steps ⇒ ~9× ⇒ ~38 GB, consistent.) The
  masked-NaN probe `d(mean SST)/d(T₀)` at N=20 is finite everywhere, **exactly 0** on the
  below-bottom masked lanes and nonzero (5.5e-3) on wet — the strong AD-safety gate now on the
  *assembled CORE2 model* (the new bulk seams + the eos/tracer_diff/FCT masked-divide guards in
  one backward). ⚠️ A login/CPU node could **not** hold even the N=4 T₀ backward (the process
  was killed) → this is a GPU-only gate; the CPU suite runs the N=1 masked-NaN probe.
  (`scripts/archive/core2_grad_gate.py` [3], job 25394380, Task 5.8.)

# Phase 6 — Sea Ice (sub-plan `docs/plans/20260606-fesom-jax-phase6-seaice.md`)

## Task 6.1 — ice state + cold-start IC + IceConfig

- **[state] σ11/σ12/σ22 are PROGNOSTIC elastic-memory, NOT per-step scratch — they must be
  carried in `State` across ocean steps.** The EVP subcycle's stress update reads the *prior*
  σ (`si1 = det1·(σ11 + σ22 + dte·r1)`, `fesom_ice_evp.c:126-130`) and `EVPdynamics` only
  zeros `inv_areamass/inv_mass/rhs_a/rhs_m` at the top (`:265-270`) — **never σ**. So σ
  persists from the previous ocean step (the "elastic" memory of EVP). It joins
  `a_ice/m_ice/m_snow/u_ice/v_ice/t_skin` as carried ice state. *Lesson: before adding an ice
  field to `State`, check whether the C re-initializes it each step or carries it — σ and
  t_skin (the Newton warm-start) carry; eps/ice_strength/the velocity rhs are per-step
  scratch.* (`fesom_jax/state.py`, Task 6.1.)

- **[config] ⚠️ `Tevp_inv = 3.0/ice_dt` is the `ice_setup` value (`fesom_ice.c:233`), NOT the
  `evp_rheol_steps/ice_dt` written in the `fesom_ice_types.h:177` comment.** The comment is
  stale; the code overrides it in setup (`Tevp_inv = 3.0/ice_dt`, with `ice_dt=500` ⇒ 0.006).
  Also `dte = ice_dt/evp_rheol_steps` and `det1=det2=1/(1+0.5·Tevp_inv·dte)`. Encoded as
  `IceConfig` derived properties so the one definition is the C setup value. *Lesson: when a C
  struct comment and the setup code disagree, the SETUP code wins — grep the `*_setup`/`init`
  for the actual assignment, don't trust the type-declaration comment.* (`fesom_jax/ice.py`
  `IceConfig.Tevp_inv`, Task 6.1.)

- **[state/inert] Adding the 9 inert ice fields to `State` keeps the ocean (pi + Phase-5
  no-ice) path bit-identical — nothing reads them until Phase 6.** They default-zero in
  `State.zeros` and flow through `lax.scan`/`grad` as extra zero leaves (more cotangent leaves,
  all zero). The only test that broke was the explicit field-inventory assertion
  (`test_state.py::test_zeros_shapes_and_dtype`) — a deliberate drift guard, updated to list
  the new fields. *Lesson: a frozen-dataclass pytree tolerates additive inert fields with no
  numeric change; the field-inventory test is the intended tripwire — update it, don't loosen
  it.* (`fesom_jax/state.py`, Task 6.1.)

- **[verify] The cold-start ice IC is C-verified TRANSITIVELY — no new C dump needed.** The
  C `fesom_ice_initial_state` (`fesom_ice.c:246-277`) is a pure threshold rule of the IC
  surface T (`SST<0 ⇒ a_ice=0.9` + hemisphere-split m_ice/m_snow), and the JAX PHC SST already
  matches the C to ~1e-14 (Task 5.2). So the JAX IC matches the C's to the same tolerance; the
  only sensitivity is nodes with `|SST|` within FP noise of 0 — **counted, found 0**
  (`test_ice_ic.test_ic_threshold_not_fp_fragile`). Gated against an independent per-node loop
  reference instead. *Lesson: when a kernel is a pure function of an already-dump-verified
  field, verify it transitively (numpy ref + a threshold-fragility count) rather than spending
  a SLURM C dump.* (`fesom_jax/tests/test_ice_ic.py`, Task 6.1.)

- **[workflow] Probe re-pinning for the ice dumps is env-only (`FESOM_DUMP_PROBES`,
  `fesom_dump.c:19-21`), and the incremental ice configs are env knobs
  (`FESOM_NO_ICE_DYN/ADV/THERMO`) — no C edit to start dumping ice-ON.** Clone
  `jobs/jax_step_dump_core2.sh`, flip the NO_ICE flags, set `FESOM_DUMP_PROBES` to ice
  coverage. The per-substep `fesom_dump.c` does NOT capture ice thermo outputs
  (flx_fw/flx_h/a/m/msnow/t_skin) — those need a small additive all-node dump hook modeled on
  `fesom_bulk_dump` (Task 6.2). *Lesson: the Phase-5 dump harness already supports ice-ON via
  env; the only C addition Phase 6 needs is per-kernel output dumps, not new gates.* (Task 6.1
  prep for 6.2.)

## Task 6.2 — ice thermodynamics

- **[verify] The sea-ice thermodynamics is a per-node MAP (no scatter) and ports BIT-EXACT —
  all 7 outputs match the C dump to MAP-class over all 126858 CORE2 nodes.** h/hsn/A ~1e-16,
  t_skin 5.6e-14, fw 3.5e-19, **ehf rel 4e-10**, thdgr 4.5e-19. The only non-machine field is
  `ehf` (rel 4e-10) — because `ehf = ahf + cl·(dhgrowth + …)` with `cl = rhoice·3.34e5 ≈ 3e8`
  amplifies the ~1e-16 `h` reassociation into ~1e-10 W/m². The dedicated `fesom_ice_thermo_dump`
  (re-runs `therm_ice` on copies → per-node inputs+outputs) makes it a pure feed-the-C-inputs
  MAP gate; config-A (EVP+FCT off) isolates the thermo since the input a/m/snow == the cold-start
  IC. *Lesson: a per-node kernel with a big multiplicative constant (cl) downstream loses a few
  digits in the derived flux even when the prognostic is machine-exact — gate the flux on a
  RELATIVE tolerance scaled by that constant, not an absolute one.* (`test_ice_thermo.py`,
  job 25395803, Task 6.2.)

- **[ad] Runoff activation is provable as an EXACT analytic gradient: `d(fw)/d(runoff) == 1`
  on every node.** Runoff enters at one line (`prec = rain + runo + snow·(1-A)`,
  `fesom_ice_thermo.c:318`) and `fw = prec + evap + fwice + fwsnw`, so `∂fw/∂runo ≡ 1`
  identically — a cleaner gate than any FD. This is the Phase-6 mechanism that turns the
  (Phase-5-inert) runoff back on: once `water_flux = -flx_fw` feeds the existing
  `sss_runoff_fluxes` (Task 6.3), river freshwater reaches the salinity BC. *Lesson: when a
  forcing enters a kernel linearly, gate its activation by the exact analytic derivative
  (`grad == 1`), not a finite difference.* (`test_ice_thermo.test_runoff_activates`, Task 6.2.)

- **[ad] The thermo AD surfaces (the fixed-5 skin-temp Newton, the 4-way albedo `where`, the
  freezing/melt min/max, the masked divides) are all finite — and `d(ehf)/d(SST)` even gives a
  clean FD↔AD plateau (~1e-16) because the thermo is NEAR-LINEAR in SST.** SST enters only via
  `obudget` (smooth exp/pow) + `o2ihf` (linear in `T_oc - Tfrez`); the skin-temp Newton uses
  `S_oc` (not `T_oc`), so varying SST is smooth (no kink) on an interior-ice subset where the
  `max(qhst,0)`/`max(sh,0)`/`min(hsn,…)` melt clamps are inactive. Contrast the Task-5.8
  finding (the *forced multi-step* model is non-smooth): the ISOLATED thermo kernel IS smooth in
  SST, so a quantitative FD↔AD is well-posed here. The masked-NaN guards that mattered:
  `con/hice` (`where(hice>0,hice,1)` — the ice-free class has thact≈0), `/rsss`, the Newton
  `/A3`, `tfrez`'s `√(S³)`. *Lesson: "the model is non-smooth" is about the assembled forced
  trajectory; an isolated per-node kernel can still be smooth in a chosen input — pick that
  input + a kink-free node subset for the per-task FD↔AD.* (`test_ice_thermo.py`, Task 6.2.)

- **[fidelity] The 7-class growth-rate loop sequentially refines the SAME skin temperature `t`
  (each class's 5-iter Newton warm-starts from the previous class's result), and the
  `thick>hmin` gate must mask `t`/`rhice`/`subli` — NOT skip the loop.** In JAX (no Python `if`
  on traced `thick`) the loop runs for all nodes; the ice-free result is masked out
  (`where(thick>hmin, looped, original)`), and `con/hice` is guarded so the ice-free lane (where
  `thact≈0`) stays finite through the masked-out Newton. The snow-accumulation `_dhsngrowth`
  baseline is captured AFTER the snowfall add (`fesom_ice_thermo.c:321-322`), so `dhsngrowth`
  counts only melt, not the snowfall. *Lesson: a C `if(cond){ loop }` over a traced condition
  becomes "run the loop unconditionally + `where`-mask the outputs + guard every divide for the
  masked lane" — the masked lane still executes and still backprops.* (`fesom_jax/ice_thermo.py`
  `therm_ice_cell`, Task 6.2.)

## Task 6.3 — ice-ocean coupling (the runoff handoff)

- **[fidelity] The ice-on `oce_fluxes` reuses the Phase-5 `sss_runoff_fluxes` virtual_salt +
  relax_salt math VERBATIM but DROPS the standalone `water_flux += ⟨water_flux+runoff⟩` term.**
  In ice-on, `water_flux = -flx_fw` (flx_fw already contains runoff via the thermo `prec`), so
  the standalone freshwater-balance term would double-count. Implemented as a backward-compatible
  `balance_water_flux=True` flag on `sss_runoff_fluxes` (default = the Phase-5 no-ice path,
  unchanged; ice-on passes `False`). The Phase-5-verified salt-balance code is reused, not
  re-derived. *Lesson: when a kernel splits into a no-ice and an ice-on variant that share most
  math, add a default-preserving flag to the existing (verified) function rather than forking it
  — the default keeps the old gate green, the flag is the only new surface to test.*
  (`fesom_jax/sss_runoff.py` + `ice_coupling.py`, `fesom_ice_coupling.c:125-179`, Task 6.3.)

- **[ad] The runoff handoff is provable as an EXACT gradient through thermo∘coupling:
  `d(water_flux)/d(runoff) = -1` everywhere.** runoff →(thermo, `d(fw)/d(runo)=1`)→ flx_fw
  →(coupling, `water_flux=-flx_fw`, `balance_water_flux=False` so no mean coupling)→ water_flux,
  giving `∂water_flux/∂runo ≡ -1` (freshwater in). `virtual_salt = S_top·water_flux` with
  `S_top>0` then makes river mouths freshen. ⚠️ Do NOT test freshening via
  `d(Σvirtual_salt)/d(runoff)` — that entangles the area-weighted **global mean** (which flips
  sign on large-area nodes, so only ~85% of river mouths show `<0`); the mean-free `water_flux`
  gradient is the clean signal. *Lesson: gate a forcing handoff on the term WITHOUT the global-
  mean coupling (here `water_flux`, not `virtual_salt`) — a summed-gradient through a
  mean-subtracted field mixes in every node's area weight.* (`test_ice_coupling.py`, Task 6.3.)

- **[verify] `ocean2ice` is free: `srfoce_u/v == uvnode[:,0]`.** The C `ocean2ice`
  (`fesom_ice_coupling.c:84-110`) computes `u_w` as the area-weighted mean of the surrounding
  elements' surface UV — which is **exactly** the recipe that already produced `State.uvnode`
  (the C comment `:44-45` says so), and Phase-5 `surface_forcing` already taps `uvnode[:,0]` for
  the bulk current. So `ocean2ice` is five taps (`T/S[:,0]`, `hbar`, `uvnode[:,0]`), no new
  scatter. *Lesson: before porting a "compute X at nodes" coupling routine, check whether the
  ocean step already computed X under another name — FESOM reuses `uvnode` for the surface
  current.* (`fesom_jax/ice_coupling.py` `ocean2ice`, Task 6.3.)

## Task 6.4 — EVP dynamics (the 120-subcycle scan)

- **[ad] The EVP `Δ = √radicand` singularity is tamed by a double-`where` safe-sqrt THEN the
  C's `max(Δ, delta_min)` clamp — keep `delta_min=1e-11`, do NOT raise it.** At `u_ice=0`
  (every step's subcycle 0) ε=0 ⇒ radicand=0 ⇒ a bare `sqrt` gives a `1/√0=∞` backward even
  though the clamp picks `delta_min` forward (the classic `0·inf` via the non-selected branch).
  `_safe_sqrt(radicand)` returns 0 with a finite gradient, then `jnp.maximum(·, delta_min)`
  reproduces the C value exactly. An EVP-port reflex is to bump `delta_min` to ~1e-8 for
  "stability" — unnecessary here and it would break the bit-exact `Δ` match; the safe-sqrt is
  the right fix. `d(Σσ²)/d(u_ice)` finite at u_ice=0 confirms it. *Lesson: a clamped sqrt
  (`max(sqrt(x), c)`) still needs the double-`where` on `x` — the clamp protects the forward,
  not the backward.* (`fesom_jax/ice_evp.py` `stress_tensor`, Task 6.4.)

- **[ad/perf] The 120 EVP subcycles are a FIXED count → a `jax.checkpoint`ed `lax.scan` with
  carry = (u_ice, v_ice, σ11, σ12, σ22).** σ is the elastic memory (carried, not re-zeroed);
  the scan is checkpointed so the 120-deep backward rematerializes rather than storing every
  subcycle (the inner-loop analog of the outer time-loop checkpointing). `Tevp_inv=3/ice_dt`,
  `dte=ice_dt/120`, `det1=det2=1/(1+0.5·Tevp_inv·dte)`. *Lesson: a fixed inner solver loop is a
  plain `scan` — checkpoint it so it doesn't blow the backward memory when nested in the outer
  step scan (Task 6.7 will measure the combined cost).* (`fesom_jax/ice_evp.py` `evp_dynamics`,
  Task 6.4.)

- **[verify] Ice-free elements must be MASKED in BOTH `stress_tensor` (freeze σ) and
  `stress2rhs` (no contribution), exactly as the C `if (ice_strength<=0) continue` skips them —
  not just one.** `ice_strength=0` unless all 3 vertices have `m_ice>0 AND a_ice>0` (so
  cavity + ice-edge elements are 0). If `stress_tensor` updated their σ (decaying it via det1)
  while `stress2rhs` scattered it, the velocity rhs would pick up spurious stress at the ice
  edge. Freezing σ where `ice_strength≤0` + zeroing the scatter contribution there matches the
  C's double-skip. The step-0 σ/u_rhs gates are **bit-exact** (per-element/node maps, no
  reassociation); only the END after 120 subcycles drifts to ~1e-9 (the accumulated
  element→node scatter reassociation, max|u_ice|=0.21 ⇒ rel ~5e-9). *Lesson: when the C skips an
  element in two consecutive loops, the JAX port must mask it in both — a `where` in the stress
  update AND a `where` in the scatter.* (`fesom_jax/ice_evp.py`, `test_ice_evp.py`, Task 6.4.)

## Task 6.5 — ice FCT advection (the 2-D Zalesak module)

- **[reuse] The entire ice FCT ports CSR-FREE — every step is element gather/scatter, and it
  matches the C BIT-EXACTLY (~1e-15).** The C uses the SSH-stiffness CSR (`rowptr`/`colind`)
  for the mass-matrix product, the cluster bounds, and the flux sums — but all three have an
  element-local form: (a) `(mm·X)[row] = Σ_{elem∋row} area/12·(X[row] + ΣX_elem)` (the FE
  consistent-mass block `area/12·(I+11ᵀ)` scattered — its row sum is the node CV area, so
  `mm·1 = area` falls out, and `mass_matrix_fill` is unnecessary); (b) the Zalesak cluster
  min/max over a node's graph neighbours == `jax.ops.segment_min/max` over the elements
  touching the node (on a triangle mesh, edge-neighbours == element-co-vertices); (c) the +/−
  flux sums are element→node `scatter_add`. So no CSR is ported. The single-step FCT matched the
  C to ~1e-15 (not the ~1e-12 scatter floor — the cold-start IC has little cancellation).
  *Lesson: before porting a CSR-based FE kernel, check whether each sparse op (matvec, neighbour
  min/max) has an element-local form — for a P1 triangle mesh they usually do, and the
  element-scatter port is simpler AND avoids threading the CSR.* (`fesom_jax/ice_adv.py`,
  job 25396145, Task 6.5.)

- **[fidelity] Use the ice FCT's OWN limiter floor `1e-12` (`fesom_ice_fct.c:458`), NOT the
  ocean FCT's `1e-16` — match each kernel's own constant.** The deep-read brief recommended
  unifying on 1e-16 for "AD stability", but the golden rule wins: with 1e-16 the JAX limiter
  ratio would differ from the C wherever the flux sum sits in (1e-16, 1e-12), breaking the
  bit-exact dump match. 1e-12 is already a finite floor ⇒ NaN-safe; AD doesn't need it tighter.
  Also: **no positivity clip** (the C doesn't) — the small antidiffusive overshoot past a_ice=0.9
  (~0.0019) is FCT-physical and IDENTICAL in JAX and C; `cut_off` clamps a≤1 afterward. *Lesson:
  a deep-read's "improve it" suggestion (tighter eps, add a clip) is subordinate to bit-exact
  fidelity — port the C's constant, let the documented downstream guard (cut_off) do the
  clamping.* (`fesom_jax/ice_adv.py` `_fem_fct`, `test_ice_adv.py`, Task 6.5.)

## Task 6.6 — assemble the ice step

- **[verify] The per-kernel gates are BIT-EXACT; the ASSEMBLED multi-kernel step is
  climate-close (~1e-6) — the 120-subcycle EVP floor propagates.** Each ice kernel matches the
  C to ~1e-15 (thermo, FCT) or step-0 bit-exact (EVP), but the EVP's END velocity carries a
  ~1e-9 scatter-reassociation floor (120 subcycles, Task 6.4), and `u_ice` feeds ustar (thermo),
  the ice-ocean stress (momentum) and the FCT — so the assembled step-1 post-step T/S match the
  C dump at ~1e-6, NOT bit-exact. This is the right gate altitude: verify each kernel tight in
  isolation (its own dump), accept climate-close for the assembled trajectory (the Phase-5
  multi-step gates were ~1e-9 too). *Lesson: don't chase bit-exactness on an assembled step that
  contains a reassociating iterative solver — gate the kernels tight, gate the assembly
  climate-close.* (`fesom_jax/ice_step.py`, `test_ice_step.py`, Task 6.6.)

- **[design] `ice_cfg` is a STATIC jit arg (an `IceConfig` NamedTuple — hashable), `None` ⇒ the
  pi/Phase-5 path is bit-identical.** Threading the whole ice subsystem through `step`/`integrate`
  needed exactly one new arg: `ice_cfg=None`. When `None`, the ice branch is a dead Python `if`
  (no trace), so the 376 pi + 63 Phase-5 CORE2 gates are untouched; when an `IceConfig`, the ice
  step runs and its prognostic a_ice/u_ice replace the static mask in the two existing couplings.
  The `IceConfig` properties (`cc`/`cl`/`Tevp_inv`/…) bake in as trace-time constants. *Lesson:
  gate a big new subsystem behind one static config arg defaulting to None — the old path stays
  a compile-time dead branch (bit-identical), the new path is opt-in.* (`fesom_jax/step.py`
  `step_jit`, Task 6.6.)

- **[workflow] ⚠️ Do NOT run two heavy CPU-JAX processes on the login node at once — XLA's
  CPU threadpool init (`pthread_create`) hits the per-user thread/process limit and one crashes
  (a faulthandler dump at `PjRtCpuClient`, NOT a code bug).** A CPU stability-smoke launched
  while the full pytest suite was running crashed both. The fix: run ONE CPU-JAX job at a time
  (background the suite, don't launch a second), and put heavy runs on the GPU (separate node).
  Also: `pytest … | tail` reports `tail`'s exit code (0) even when pytest crashes — grep the
  output for "passed", don't trust the pipe's exit. *Lesson: serialize CPU-JAX on the login
  node; verify a backgrounded suite by its "N passed" line, not the pipe exit code.* (Task 6.6.)

## Task 6.7 — GATE 6: stability + gradient (PHASE 6 COMPLETE)

- **[physics] ✅ SEA ICE CAPS THE SUPERCOOLING — the defining Phase-6 result.** The Phase-5
  no-ice CORE2 run supercooled the high-lat SST without bound (−1.9 IC → −16.5 day 5 → −22.8
  day 8 → max|vel|>3 blow-up ~day 8). WITH prognostic sea ice the thermo `o2ihf` (ocean→ice
  heat flux) + the freezing point pin SST_min at **−1.91 °C** (the local freezing point) for the
  whole 10-day run, which stays numerically stable (max|vel|=2.72<3, |SSH|<2.1, no NaN); ice
  grows physically (m_ice→2.94 m, a=1.0, extent ~2.5e13 m², drift ~1 m/s). Both standing Phase-5
  findings (supercooling, inert runoff) are now RESOLVED. *Lesson: the no-ice supercooling was
  exactly the PHYSICAL gap the C-port-matched model predicted; porting the ice thermo (not any
  numerical band-aid) is what fixes it — vindicating the "match the C, the limitation is real"
  call.* (`scripts/archive/core2_ice_stability_run.py`, job 25396309, Task 6.7.)

- **[ad] The assembled-ice backward is AD-SAFE (masked-NaN clean) but the EVP IC-gradient is
  STIFF (~1e16, finite) via `1/delta_min` — this is fine for the ML use case.** `d(SST)/d(T0)`
  on the N=4 ice model is finite everywhere, exactly 0 on masked lanes, nonzero on wet (the
  backward flows through the thermo Newton + the 120-subcycle EVP scan + the FCT limiter + every
  masked guard). But the wet magnitude reaches ~1e16: `zeta = ice_strength/delta_clamped·Tevp_inv`
  with `delta_min=1e-11` gives `zeta ~ 1e15` at rigid ice, and `d(stress)/d(eps) ~ zeta`
  propagates that. This is the GENUINE plastic-rheology stiffness (the EVP is nearly
  non-differentiable at rigid ice), not a bug — it's finite (the gate's criterion). For Phase-7
  TRAINING the NN-parameter gradients flow through the `k_ver`/`a_ver` mixing seam — `d(SST)/
  d(k_ver)` is well-conditioned (FD↔AD plateau **4.5e-10**) — NOT through the EVP `1/delta`. So
  the stiff EVP IC-gradient is a documented characteristic, not a blocker; if a future objective
  needs ice-dynamics gradients, raise `delta_min` for the gradient or `stop_gradient` the EVP.
  *Lesson: a finite-but-huge gradient through a plastic/iterative solver is the solver's
  conditioning, not a NaN bug — gate on finiteness, and confirm the ACTUAL trainable path (the
  mixing seam) is well-conditioned separately.* (`scripts/archive/core2_ice_grad_gate.py` [1]/[3],
  job 25396293, Task 6.7.)

- **[memory] Two CORE2-ice GPU memory traps on the A100-40: (a) stacking the per-step forcing,
  (b) >1 N-step backward per process.** (a) `cf.stack(dates_for_steps(1728))` puts ALL 1728
  steps × ~10 fields × nod2D × f8 ≈ **17.5 GB** of forcing resident on the GPU at once → the
  model OOMs; fix = generate `cf.step_forcing(*dates[i])` per step in the loop (tiny). (b) the
  grad gate ran 3 separate N=4 backwards (`d/d(k_ver)`, `d/d(T0)`, `d/d(m_ice0)`) in one process;
  each compiles a fresh reverse graph (~26.5 GB peak) and they accumulate → the 3rd OOMs;
  fix = `jax.clear_caches()` between probes, or one probe per job, or the A100-80. *Lesson: on a
  40 GB card, don't hold the whole forcing trajectory resident (stream it per step) and run one
  heavy backward per process.* (`core2_ice_stability_run.py`, `core2_ice_grad_gate.py`, Task 6.7.)

## Phase 6B — GM/Redi (Task G.1 — sw_alpha_beta + the seam + the dump hook)

- **[eos] `sw_alpha_beta` (McDougall 1987) is a bit-exact pointwise map — max|Δ|=0 vs the C over
  all 3.7M CORE2 wet lanes, like `density`.** The two coefficients (`sw_beta` = the 10-term
  saline-contraction polynomial; `sw_alpha = a_over_b·beta`, `a_over_b` the 11-term ratio) are
  written **term-by-term** in the C (`fesom_eos.c:336-369`), NOT Horner — mirror that exact
  left-to-right grouping and it matches bit-for-bit on CPU-eager (no FMA divergence; same
  expectation as the JM `density`). Inputs `t1=T·1.00024`, `p1=|Z[nz]|` (pressure proxy), `s35=S−35`.
  Smooth (no sqrt/divide) ⇒ trivially AD-finite, no guards. (`eos.compute_sw_alpha_beta`, G.1.)

- **[eos/mesh] ⚠️ `mesh.Z` is `[nl-1]` (layer midpoints), NOT `[nl]` — pad to `[nl]` like
  `pressure_bv` does.** `mesh.zbar` is the `[nl]` interface depths; `mesh.Z` (layer-centre depths)
  has one fewer entry. The C indexes `Z[nz]` over the layer range `[nzmin, nzmax)` (max index
  nl-2), so it never overflows; in vectorized JAX you must broadcast `Z` against `[N, nl]`, so pad
  `Zp = concat([Z, Z[-1:]])` (the padded tail is below-bottom → masked out). Got a
  `(N,48)+(1,47)` broadcast error until padded. (`eos.compute_sw_alpha_beta`, G.1.)

- **[ad/ml-hook] The 2nd ML-hook seam (GM/Redi eddy diffusivities `k_gm`/`redi_kmax`) extends
  `Params` with `dataclasses.field(default_factory=…)` defaults — so the old `Params(k_ver=,
  a_ver=)` 2-arg construction stays valid AND the pytree round-trips.** Adding leaves to a
  registered-dataclass pytree changes its structure; giving the new leaves config-constant
  defaults (via `default_factory`, NOT a bare array default) keeps every existing constructor +
  the 17-test gradient/integrate seam **bit-identical** (when GM is off the leaves are unused ⇒
  `d/d(k_gm)=0`, finite). Mirror of how `k_ver`/`a_ver` seamed the 1st hook in Phase 3.
  (`params.py`, `config.K_GM_MAX/REDI_KMAX`, G.1.)

- **[verify] GM/Redi is STATELESS, so its dump hook just SNAPSHOTS the already-computed arrays
  all-node — no re-run-on-copies (unlike the ice-thermo dump).** Every GM field (`sigma_xy`,
  slopes, `fer_K`, `Ki`, `fer_gamma`, `fer_uv`, …) is recomputed each step from T/S/N², so after
  the GM coefficient block (`fesom_step.c:124-130`) the `gm->*`/`dyn->fer_uv`/`aux->sw_*` arrays
  are exactly the outputs — `fesom_gm_dump` `fwrite`s them as raw f64 blobs (C row-major) +
  `gm_meta.txt`. **Dump the INPUTS too** (`T,S,bvfreq,hnode,hnode_new`) so ONE GM-ON dataset
  (`data/gm_dump_core2/`, job 25397273) feeds the JAX kernels the C inputs and gates G.1-G.4
  output-for-output. GM is mixing-independent ⇒ dump with `FESOM_MIX_SCHEME=PP` + ice OFF +
  `FESOM_NO_GMREDI` dropped. Reader: `io_dump.load_gm_dump`. (`fesom_step.c fesom_gm_dump`, G.1.)

## Phase 6B — GM/Redi (Task G.2 — neutral slopes)

- **[gm] `compute_sigma_xy` is the `eos.smooth_nod3D` element→node area-weighted scatter, but
  ÷Σarea (not 3·Σarea) and carrying the per-element ∇T/∇S.** Per node: ⟨∇_c T⟩ =
  Σ_{el∋n}(area_el·∇_c T_el)/Σarea_el, then `sigma_xy = (-α⟨∇T⟩ + β⟨∇S⟩)·ρ0`. Vectorize: per-
  element gradient `∇T_el = Σ_v gradient_sca[:,v]·T[elem_nodes[:,v]]` ((E,nl)), stack the 4 grads +
  the area into one (E,nl,5) tensor, broadcast to the 3 vertices, ONE `ops.scatter_add` →
  (N,nl,5), split → tx/ty/sx/sy/vol; `inv_vol = where(vol>0,1/vol,0)`. Bit-exact vs the C dump
  (el-range ⊆ node-range ⇒ `elem_layer_mask` suffices, same as the smoother). (`gm.compute_sigma_xy`,
  `fesom_gm.c:124`, G.2.)

- **[gm/verify] ⚠️ `neutral_slope` (UNTAPERED) has enormous dynamic range — slopes reach ~1e5-1e6
  where N²→the eps² floor — so gate it RELATIVE, never absolute.** `ro_z_inv = 2g/ρ/max(N²,eps²)`
  with `eps²=2.5e-11` ⇒ `ro_z_inv` up to ~8e8, and `slope = sigma_xy·ro_z_inv` reaches ~3e5 at
  weakly-stratified deep lanes. An absolute 1e-13 gate is meaningless there (max|val|~1e5); the
  field is eager-bit-exact vs the C but a ~1e-15 *relative* shift = ~1e-10 absolute. Gate
  `|Δ| ≤ atol + rtol·|ref|` (rtol=1e-12). The physically-consumed field is `slope_tapered` (the
  taper kills these huge slopes). (`test_gm_slopes`, G.2.)

- **[gm/fma] ⚠️ `slope_tapered = neutral_slope·√c1` has a `huge×tiny ≈ 0` lane (huge untapered
  slope × taper→0) whose result ~1e-10 carries the huge factor's FMA noise (~4e-10 abs) — gate
  isclose with a NEAR-ZERO ABSOLUTE FLOOR (atol≈1e-9), not pure-relative (rel>1 there).** And the
  XLA FMA-contraction of `√(sx²+sy²)` is the density-lesson effect AGAIN: **eager is bit-exact
  (max|Δ|=0) vs the C, but a fused path (jit, or eager under some process states) shifts it ~2e-16
  relative (machine-ε)** — and WHICH of neutral_slope/slope_tapered shows it varies run-to-run with
  the fusion decision. The lane IS ~zero slope (negligible Redi flux). (`test_gm_slopes`, G.2.)

## Phase 6B — GM/Redi (Task G.3 — init_redi_gm + the 2nd ML-hook)

- **[gm] `init_redi_gm` has two level-bound regimes — F1 uses the CONSERVATIVE bounds
  (`ulevels_nod2D_max`/`nlevels_nod2D_min`), F2 the REGULAR (`ulevels_nod2D`/`nlevels_nod2D`).**
  F1: resolution `scaling = min(√(area_surf·2/refscalresol²), 1)`, `fer_K_top=max(scaling·k_gm,
  K_GM_min)`, `Ki_top=max(scaling·redi_kmax, K_GM_min)`, and the baroclinic wave speed
  `cm = max(Σ_cons hnode·½(√bv0+√bv1)/π/K_GM_cm, K_GM_cmin)` (a depth REDUCTION over the
  conservative range → `fer_C=cm²`, scatter/reduction class ~1e-15). F2: `zscaling =
  clip(smin+(1−smin)e^{−|z|/zref}, smin, 1)`; `fer_K = fer_K_top·zscaling` on the **iface** range
  (`node_iface_mask`); `Ki = Ki_top·½(zscaling[nz]+zscaling[nz+1])` on the **layer** range, then
  the taper. For no-cavity CORE2 the conservative/regular *upper* bound collapses (ulevels≡1 ⇒
  nzmin=0) but the *lower* differs (cm integrates only to the shallowest surrounding cell's
  bottom). Verified map-class vs the dump. (`gm.init_redi_gm`, `fesom_gm.c:345`, G.3.)

- **[gm/ad/ml-hook] The 2nd ML-hook gradient is LIVE: `d(Σfer_K)/d(k_gm)=2.03e6` (finite,
  positive) flows through `init_redi_gm`.** `k_gm`/`redi_kmax` thread from `Params` →
  `fer_K_top`/`Ki_top` = `max(scaling·k_gm, K_GM_min)`; `d/d(k_gm)=Σ scaling·zscaling` over the
  iface range (the `max` unclamped at the default 1000). The `Redi_Ktaper`
  `Ki·√c1 + Redi_Kmin·|√c1−1|` ⇒ where the taper kills c1 (unstable strat bv≤0, c1=0),
  `Ki=Redi_Kmin=100` — matches the C. Same seam pattern as `k_ver`/`a_ver` (Phase 3); Phase 7
  swaps the NN here. (`params.py`, `test_gm_coeffs`, G.3.)

## Phase 6B — GM/Redi (Task G.4 — streamfunction TDMA + bolus velocity)

- **[gm] `fer_solve_gamma`'s tridiagonal geometry is a STATIC precomputed constant in full-cell
  linfs (`zbar_n=zbar`, `Z_n=Z`) — verified `hnode_new == zbar thickness` bit-exact (max|Δ|=0).**
  So `a[nz]=fer_C·(1/(zbar[nz-1]−zbar[nz]))·(1/(Z[nz-1]−Z[nz]))`, `c` similarly with the lower
  iface spacing, `b=−a−c−max(N²,1e-8)` — only `fer_C`/`bvfreq`/`fer_K`/`sigma_xy` vary per node.
  Build the body coefficients on `[nzmin+1,nzmax)` (conservative inner bounds), set the
  Dirichlet/padding rows to `b=1, a=c=d=0` (→ Γ=0), and the full-column `ops.tdma` reproduces the
  C's bounded Thomas sweep exactly. The two components (x,y) SHARE the matrix → two `ops.tdma`
  calls with the same `(a,b,c)`. **`fer_gamma` matched ~8.9e-15** (sequential Thomas ≈ bit-exact).
  (`gm.fer_solve_gamma`, `fesom_gm.c:492`, G.4.)

- **[gm] `fer_gamma2vel` (bolus velocity) is a gather + interface-difference ÷helem — ~1e-16,
  essentially bit-exact.** `fer_uv(c,nz,el) = (1/3)·(Σ_v Γ[v,nz,c] − Σ_v Γ[v,nz+1,c])/helem`:
  gather Γ to the 3 vertices, sum, difference adjacent interfaces, ÷`helem` (safe-divide
  `where(h>0,h,1)`), mask to `elem_layer_mask & h>0`. `helem` (static linfs) = `⅓Σ_v hnode` =
  `gather_nodes_to_elem(hnode).mean(axis=1)`. (`gm.fer_gamma2vel`, `fesom_gm.c:1035`, G.4.)

## Phase 6B — GM/Redi (Task G.5 — the GM driver + the bolus vertical velocity)

- **[gm] ⚠️ `fer_w = ale.compute_w(fer_uv)` — a PURE REUSE of the dump-verified `compute_w`, no new
  kernel.** The C computes the bolus vertical velocity with the byte-identical edge→node
  transport-divergence scatter + reverse-cumsum + ÷area as `w`, just driven by `fer_uv` instead of
  `uv` (`fesom_ale.c:124-152,166-186` — `c2` mirrors `c1`). So `fer_w = compute_w(mesh, fer_uv,
  helem)`; verified by composition (compute_w bit-exact vs the `w` dump in test_ale + fer_uv
  ~1e-16 in G.4) + the no-flux BC (`fer_w[nzmax]=0` exact, the bolus is divergence-free/
  streamfunction-derived) + activity (max|fer_w|~3e-4). The C wraps tracer advection with
  `uv+=fer_uv; w_e+=fer_w` and subtracts after; in functional JAX just PASS `uv+fer_uv`,
  `w_e+fer_w` into the advection — the carried `uv`/`w_e` are untouched, so the subtract-back is
  automatic. (`gm`, `fesom_step.c:312-332`, G.5.)

- **[gm] `gm_diagnostics` composes G.1-G.4 (sw_alpha_beta→sigma_xy→neutral_slope→init_redi_gm→
  fer_solve_gamma→fer_gamma2vel) and reproduces `fer_uv` END-TO-END at 2.2e-16** (essentially
  bit-exact) fed the C's T/S/bvfreq/hnode_new — the strongest GM gate (the whole chain, all-node).
  It returns `(fer_uv, slope_tapered, Ki, fer_K, fer_C)` — `fer_uv` drives the bolus (G.5),
  `slope_tapered`/`Ki` the Redi terms (G.6). `d(Σfer_uv²)/d(T)` through the full chain (incl. the
  TDMA) finite + nonzero. (`gm.gm_diagnostics`, G.5.)

## Phase 6B — GM/Redi (Task G.6 — the Redi tracer terms)

- **[gm/redi] ⚠️ G7b's 5 partial-cell branches A/B/C/D/E collapse to 3 CASES by level-membership
  `(in1=nz∈el1, in2=nz∈el2)`: el1-only (A∪D), el2-only (B∪E), both (C).** A and D are the SAME
  formula (el1-only, above vs below the overlap); B and E likewise. So per (edge, level) select
  `(Tx, Ty, dz, CX, CY)` by the 3 cases (`both/only1/only2` from `elem_layer_mask[el1/el2]`):
  `c = (CX·Fx + CY·Fy)·dz`, `Fx=Kh(Tx+SxTz)`; el1-only `CX=dyL,CY=−dxL`; el2-only `CX=−dyR,CY=dxR`;
  both `CX=dyL−dyR,CY=dxR−dxL`. The node-endpoint `Kh/SxTz/SyTz` (the `COMPUTE_KH_TZ_S` macro) are
  the SAME in all branches. Antisymmetric edge→node scatter (`+c→e1,−c→e2`), then
  `÷(areasvol·hnode_new)`. **Matched the C at 1.07e-14 first try** — the same "5-zones→masked-sum"
  collapse as the ocean upwind advection. (`gm_redi.diff_part_hor_redi`, `fesom_gm.c:824`, G.6.)

- **[gm/redi] ⚠️ The Redi K33 is just "AUGMENT Kv" — `Ty(nz)==Ty1(nz-1)` is ONE per-interface value,
  and `impl_vert_diff` already builds `a[nz]∝Kv[nz]`, `c[nz]∝Kv[nz+1]`, so passing `Kv+K33_aug`
  reproduces the C's `a∝(Kv[nz]+Ty)`, `c∝(Kv[nz+1]+Ty1)` with NO change to the diffusion kernel.**
  `K33_aug[k] = (geo_up·zinv)·s[k-1]²Ki[k-1] + (geo_dn·zinv)·s[k]²Ki[k]` (`s`=`slope_tapered[...,2]`
  the |slope|, static linfs geometry). The (3,3) Redi-tensor term = the isoneutral vertical
  diffusivity. (`gm_redi.k33_augmentation`, `fesom_tracer_diff.c:167-246`, G.6.)

- **[gm/redi/verify] The G7a/G7b explicit terms read `valuesold` (the AB2 pre-step T) for their
  gradients but APPLY to the post-advection T — gate by capturing T before/after each Redi piece
  all-node.** The C composes the Fortran `del_ttf` accumulation + `ale_reconstruct`, so in JAX each
  is a `delta` added to T with the `/(areasvol·hnode_new)` factor. The `fesom_redi_blob` hook
  (`FESOM_REDI_DUMP_DIR`) dumps `T_old/T_pre/T_g7a/T_g7b/tr_xy/tr_z` all-node ⇒ gate `T_pre+G7a==
  T_g7a`, `T_g7a+G7b==T_g7b` exactly (the dt is `fesom_phase1_dt`=the runtime 500, NOT a separate
  constant). (`fesom_step.c fesom_redi_blob`, `test_gm_redi`, G.6.)

## Phase 6B — GM/Redi (Task G.7 — assemble + GATE 6B)

- **[gm/step] ⚠️ The assembled GM/Redi step is BIT-EXACT class (7e-15), NOT climate-close — because
  GM/Redi is fully deterministic (no EVP-like reassociation floor).** The full GM-ON CORE2 step-1
  post-step T/S match the C GM-ON substep dump (`gm_step_dump_core2`) at **T 7.1e-15 / S 2.1e-14** —
  the same bit-exact class as the per-kernel G.1-G.6 gates, NOT the ice assembly's ~1e-6 (whose
  120-subcycle EVP END velocity carries a ~1e-9 floor, Task 6.6). The whole chain — bolus advection
  + G7a + G7b + K33 — is pure map/scatter, so it composes without an iterative-solver floor. This
  also **CLOSES K33's tight gate**: K33 had no isolated dump (G.6 only sanity-checked it); the
  assembled 7e-15 match is its tight validation. Step 2 is scatter-class (1.2e-9, the CG iter-count
  amplifying step-1's spread, bounded). *Lesson: gate an assembled step at the altitude of its
  LEAST-deterministic kernel — bit-exact if all-deterministic (GM), climate-close if it contains a
  reassociating iterative solver (ice EVP).* (`test_gm_step.py`, G.7.)

- **[gm/step] ⚠️ The Redi G7a/G7b read the PRE-step tracer = `st.T`/`st.S` (the `T_old` RETURNED by
  `advect_one_fct`), NOT the AB2 history `st.T_old`.** The C's `valuesold` at Redi time is what
  `init_tracers_AB_one` saved DURING this step's advect call = the pre-step `values` = `st.T` (which
  `advect_one_fct` returns as `T_old_new`). `st.T_old` (the carry going IN) is the PREVIOUS step's
  pre-step T — different at step ≥2. At step 1 they coincide, so a single-step gate would NOT catch
  the bug; the step-2 evolution gate (1.2e-9, bounded) is what confirms it. The bolus wrap is
  functional: pass `uv+fer_uv`, `w_e+fer_w` into advection (the carried uv/w_e untouched ⇒ the C's
  post-diffusion subtract-back is automatic); `hnode_new` is hoisted once after EOS (static linfs)
  so the GM block (substep 2) and the Redi reconstruction (substep 15) share it; K33 augments Kv
  before `impl_vert_diff` (no diffusion-kernel change). `gm_cfg=None` ⇒ a dead Python branch ⇒
  bit-identical (the `ice_cfg` precedent; the full 453-test suite stays green). (`step.py`, G.7.)

- **[gm/ad/ml-hook] ✅ The 2nd ML-hook gradient `d(SST)/d(k_gm)` is WELL-CONDITIONED (clean FD↔AD
  plateau 3.5e-6), NOT stiff — the risk-list worry was unfounded.** The eddy-flux hook plateau is
  the textbook V-shape (truncation error at large h, round-off at small, min at h=1e-5), unlike the
  EVP's `1/delta_min` stiffness (~1e16, Task 6.7). Both ML hooks are now training-ready end-to-end on
  the assembled CORE2 model: `d/d(k_ver)` plateau 5.8e-10, `d/d(k_gm)` 3.5e-6, masked-NaN `d/d(T0)`
  finite everywhere / 0 on dry / nonzero wet (the backward flows through the GM slopes safe-sqrt,
  the streamfunction TDMA, the Redi scatters). Backward memory at N=4 CORE2 GM-ON = **37 GB / 64 GB**
  (the per-step GM TDMA + Redi scatters add to the backward; the A100-80 is comfortable, the -40
  would be tight at N=4). (`scripts/archive/core2_gm_grad_gate.py`, job 25402381, G.7.)

- **[gm/physics] ✅ GM does PHYSICAL WORK — it smooths fronts: 10-day front |∇T| 7.42e-6 (GM-ON) vs
  7.89e-6 (GM-OFF), a ~6% reduction that GROWS monotonically (d1 6.72/6.82 → d10 7.42/7.89).** The
  bolus advection + Redi neutral diffusion flatten isopycnals (the eddy parameterization is active,
  not inert). Both runs 10-day stable (max|vel| 2.84/2.72 < 3, SST capped −1.91 by the ice thermo,
  no NaN). The within-step DYNAMICS (SSH, |vel|) are GM-INDEPENDENT — identical between GM-ON/OFF —
  because the bolus only redistributes tracers and is subtracted back before momentum/SSH; GM acts
  purely on T/S. GPU steady-state is ~0.09 s/step (the 8-9 s I saw at s1/s2 was compile + the first
  device_get sync), so the full 1728-step (10-day) run finishes in ~4 min. *Lesson: verify a
  parameterization is doing work with a matched ON/OFF run on a physical diagnostic (front
  sharpness), not just "it ran stably".* (`scripts/archive/core2_gm_stability_run.py`, jobs 25402379/80, G.7.)

## Phase 6C — KPP (planning + research; the pivot to finish the full model)

- **[process/pivot] After GATE 6B the user redirected: finish the full FUNCTIONING model (KPP) BEFORE
  the Phase-7a parameter-tuning on-ramp.** Phase 7a was scoped (the `calibrate.py` seam + the
  perfect-model `k_gm` twin) and two facts were verified before the pivot — preserved in
  `docs/plans/20260607-fesom-jax-paramtune.md`: (1) **`optax 0.2.8` installed clean** (pip dry-run
  confirmed jax/jaxlib 0.10.1 untouched; only `optax`+`absl-py` added); (2) **the `k_gm` twin is
  well-posed** — `gm.py:198` `k_top=max(scaling·k_gm, k_gm_min=2.0)` has **only a lower floor, no
  upper clamp at `k_gm_max=1000`**, so injecting `k_gm=1500` is unclamped, `fer_K ∝ k_gm` linearly.
  *Lesson: when the user redirects mid-scope, capture the in-flight design + any verified de-risking
  into a deferred plan so zero work is lost; don't just drop it.*

- **[kpp/framing] ⚠️ KPP is the *real* FESOM2 CORE2 default mixing scheme (`mix_scheme='KPP'`,
  `mix_scheme_nmb=1`); the JAX port has been running the OPT-IN PP (`pp.py`, `nmb=2`) all along.** The
  C dispatch (`fesom_step.c:257` KPP / `:259` PP, selected by `FESOM_MIX_SCHEME`; default KPP since
  `8d0cdbc`) and the GM/Redi sub-plan (`20260607-fesom-jax-gmredi.md:49-51`) both confirm it — the GM
  dump ran on `FESOM_MIX_SCHEME=PP` to match the JAX port. So **every JAX gate to date is PP-vs-PP**;
  porting KPP brings the model to the production config. *Lesson: verify which branch the "default"
  config actually selects — the reduced-namelist port matched PP because that's what the dumps used,
  not because PP is the model's default.*

- **[kpp/validation] CONTROLLED REPLAY is the load-bearing validation technique for forcing-amplifying
  kernels.** The C KPP port found a **live-run** dump diffs at **~52 % of nodes** vs Fortran — NOT an
  algebra bug, but the **step-1 surface-forcing transient** (a known C↔Fortran flux mismatch)
  perturbing `bfsfc`/`ustar` at ~every node, which `blmix` amplifies (`f1 ∝ bfsfc/ustar⁴`). A
  whole-field live diff is uninterpretable. The fix: **inject the reference-dumped INPUTS into the
  kernel under test, diff only its OUTPUTS** → isolates algebra from forcing noise → bit-faithful
  (C hit max|Δ|=3.18e-13). The JAX port must adopt this per-kernel (K.2–K.7), gating against the
  **C** (the JAX SoT, already Fortran-validated K0–K11, climate RMS 0.005–0.013 °C). The end-to-end
  check is the **climate gate**: JAX-KPP ≈ C-KPP ≪ the genuine PP↔KPP scheme gap (~0.085 °C, ~18×).

- **[kpp/ad] KPP is the kink-heaviest scheme yet — it has STRUCTURAL discreteness PP/GM did not.** The
  AD bar stays "no NaN/Inf in backward, finite incl. masked lanes" + a clean gradient where one
  physically exists. Inventory + treatments (full list in `…-kpp.md` §4): (1) **`ustar =
  sqrt(sqrt(|τ|/ρ₀))`** double-sqrt — ∞ backward slope at zero wind, and `ustar` sits in many
  denominators (`u*⁴` in `f1`, `u*³` in `hmonob`) → `_safe_sqrt`, the #1 priority. (2) the **OBL depth
  `kbl`** chosen by a thresholded bulk-Ri search (+ the `wscale` `int()` bin index, `caseA` sign) is
  discrete → vectorize as a masked first-crossing, **`stop_gradient` the integer index** but keep the
  **`hbl` interpolation weight differentiable** ("which level" discrete, "where within" smooth — same
  treatment as the FCT/upwind kinks). (3) the **`EPSLN=1e-40` denominators** stop Inf but NOT gradient
  blow-up (`d(1/den)/d ~ 1/den²` is huge at 1e-40) → replace with **physical floors** on the
  physically-small ones (`/(Rib_k−Rib_km1+ε)`, `bfsfc/u*⁴`, `hekman/max(|f|,ε)`). *Lesson: `+1e-40`
  is a forward-Inf guard, not an AD guard — audit every such denominator for backward conditioning.*

- **[kpp/seam] The C KPP port is DONE + validated → port FROM it, mirror its K0–K11 decomposition, and
  the only missing JAX input is `dbsfc`.** Input audit at the seam (`step.py:130`): `bvfreq` ✓,
  `eos.compute_sw_alpha_beta` ✓ (GM added it), `heat_flux`/`water_flux`/`stress_node_surf`/`sw_3d` ✓
  (in the CORE2 forcing, thread them to the call), `uvnode` ✓ (reuse `pp.compute_vel_nodes`) — but
  **`dbsfc` (the EOS surface-buoyancy difference, `Ritop=zk·dbsfc`) is NOT computed under PP**
  (`eos.py:7` says so) → **add it in K.5** (mirror `fesom_eos.c`). KPP follows the `gm_cfg`/`ice_cfg`
  static-config gate exactly (`kpp_cfg=None ⇒ PP bit-identical`); it is STATELESS (no new `State`
  fields, like GM); double diffusion + nonlocal flux are GATE-ONLY for CORE2. (Phase 6C planning,
  `docs/plans/20260607-fesom-jax-kpp.md`.)

## Phase 6C — KPP (Task K.0 — scaffolding + reference dumps)

- **[kpp/scaffold] `kpp_cfg=None` threads bit-identically exactly like `gm_cfg` — verified `kpp_cfg=None
  ⇔ KppConfig()` give max|ΔT|=max|Δuv|=0 through both `step_jit` AND the checkpointed `integrate`
  (scan body).** `KppConfig(NamedTuple)` is plain Python scalars/bools ⇒ hashable ⇒ a valid
  `static_argname` (the GM/ice precedent); KPP carries NO differentiable leaves of its own (the
  seam tunables stay in `Params`; `Ricr`/`visc_sh_limit`/backgrounds become Phase-7a targets there).
  Threaded `step.py` (`:53` sig, `step_jit`+`run` static_argnames) + `integrate.py` (sig, both the pi
  eager+scan and CORE2 eager+scan bodies, `integrate_jit` static_argnames). The arg is THREADED but
  UNUSED through K.0 (the `if kpp_cfg: kpp.mixing_kpp` gate is K.8) — an unused static arg is free.
  (`fesom_jax/kpp.py`, `step.py`, `integrate.py`, K.0.)

- **[kpp/init] ⚠️ The derived scalars `Vtc/cg/deltaz/deltau` AND the full 892×480 wm/ws lookup table
  recompute BIT-EXACTLY (max|Δ|=0) vs the C dump — so K.1's table builder is already pre-validated by
  the K.0 reader check.** Compute the derived scalars at module load with `math.sqrt`/`math.pow` (the
  same libm routines the C `pow()` calls ⇒ bit-equal), VERBATIM from `fesom_kpp.c:130-138` (do NOT
  re-derive Vtc/cg from a paper — research disagreed; trust the C association). They are frozen at the
  CORE2 values in `KppConfig` (NOT auto-recomputed from the tuple's own fields — re-derive if Ricr/concv
  change under Phase-7a). The table-build `pow(conas·u³−concs·zehat, 1/3)` base can go negative → the
  K.1 builder must clamp ≥0 (the table is a constant → build once, freeze, no grad). (`kpp.py`
  `_VTC`/`_CG`/`_DELTAZ`/`_DELTAU`, `io_dump.load_kpp_init`, K.0/K.1.)

- **[kpp/dump] The C KPP dump is plain TEXT (not the GM `.f64` binary): one `kpp_dump_s<step>_<tag>_rank<R>.txt`
  per kernel field + `kpp_init_rank0.txt` + `kpp_wscale_rank0.txt`.** Run single-rank (`--ntasks=1`),
  so `*_rank0.txt` carries every node (gid 1..N) in `myList` order, and (single-rank) JAX node `i` ↔
  global gid `i+1` (the GM-gate node alignment, made explicit) — `load_kpp_dump` reorders by gid
  (`out[gid-1]=row`, robust to partition order; verified gids are the identity here). Fast parse via
  `np.fromstring(sep=' ')` (1.5 s for the 90 MB `dVsq`). The dump job isolates KPP (`FESOM_MIX_SCHEME=KPP`,
  GM OFF, ice OFF — the controlled-replay gate feeds C inputs so config doesn't affect validity; ice OFF
  drops EVP noise) — 57 s, ~890 MB text, all step-1. A 10-comp `iceforce` ice-debug tag shares the dir
  (reuses the harness; harmless — gates request named tags). (`jax_kpp_dump_core2.sh`,
  `io_dump.{read_kpp_table,load_kpp_dump,load_kpp_init,load_kpp_wscale_sweep}`, K.0.)

## Phase 6C — KPP (Tasks K.1 + K.2 — lookup tables + wscale)

- **[kpp] The wm/ws lookup tables (892×482) + the 4 derived scalars are bit-exact CONSTANTS
  (max|Δ|=1.7e-18 / 0 vs the C init dump) — build once (`lru_cache` on `cfg`, host numpy → jnp
  constant, no grad through the table).** The `pow(·,1/3|1/4|1/2)` base is positive in every KEPT
  branch lane (verified analytically: `conas·u³−concs·zehat ≥ 70·|zehat|` when `zeta≤zetas`;
  `conam·u³−concm·zehat>0` for `zehat<0`; `1−conc2·zeta`/`1−conc3·zeta>0` since `zeta<0`), so
  `np.power(np.maximum(base,0), …)` only suppresses NaN in DISCARDED `np.where` lanes ⇒ the clamp is
  exact. (`kpp.build_wscale_tables`, `fesom_kpp.c:140-165`, K.1.)

- **[kpp/⚠️BUG] `wscale`'s bilinear `zfrac`/`ufrac` use the UNCLAMPED numerator minus the CLAMPED
  integer index (`fesom_kpp.c:184-191`) — so ustar beyond the table's `UMAX=0.04` EXTRAPOLATES
  LINEARLY (`ufrac>1`), it is NOT a clamped table edge.** I first clamped `uq=min(udiff/deltau,nnj)`
  and used `uq` for BOTH the index and the frac → at `ustar=0.05` got `vonk·0.04=0.0159` vs the C's
  `vonk·0.05=0.02`. The fix: `ju=trunc(min(uq_raw,nnj))` (clamped index) but `ufrac=uq_raw−ju`
  (UNCLAMPED numerator). `zfrac` was already right (numerator `zq` never clamped; only `iz` is). The
  remaining table-region residual (4.3e-13) is this extrapolation amplifying the table's ~1e-15
  last-ULP by `ufrac≈121` (the C's libm class); the stable region (`zehat>0`) is EXACT (0.0). *Lesson:
  in a clamped table lookup, check whether the fractional weight uses the clamped or the raw
  coordinate — FESOM extrapolates, so the raw one. Strong wind drives ustar≈0.2 ≫ UMAX, so this
  extrapolation path is HOT, not a corner case.* (`kpp.wscale`, K.2.)

- **[kpp/ad] `wscale` AD is finite everywhere incl. the ustar=0 zero-wind column: the `(int)` bin
  index is `jnp.trunc` (zero grad a.e. ⇒ discrete selection carries no cotangent), the bilinear
  weights stay differentiable ⇒ the gradient is the table's piecewise-linear slope; the stable-branch
  denom gets a `jnp.where`-safe dummy (`=1`) in the masked unstable lanes so the unused branch can't
  emit a `0·inf` masked-NaN.** Gated via the C `kpp_wscale_rank0.txt` sweep (201×101 over
  zehat∈[−1e-6,1e-6], ustar∈[0,0.05]) — spans table/stable/clamp/zero-wind. (`kpp.wscale`,
  `test_kpp_wscale.py`, K.2.)

## Phase 6C — KPP (Tasks K.3 + K.4 — interior mixing + ddmix gate)

- **[kpp] `ri_iwmix` matches the C dump BIT-EXACTLY (max|Δ|=0 over 3.8M iface points) — but only
  because step-1 `uvnode=0` (cold start) ⇒ shear=0 ⇒ `frit∈{0,1}` (a pure `sign(N²)` map).** The
  shear=0 dump exercises the edge copies + masking + the static-instability (N²<0→frit=1) branch but
  NOT the intermediate cubic `frit=(1−min(Ri/Riinfty,1)²)³` ⇒ add a SYNTHETIC test (a linear
  u-profile sets a controlled shear, N² targets Ri across (0,Riinfty)) — matched 3e-18. The C's
  two-pass scratch (pass-1 Ri edge copies are FULLY overwritten by pass-2 viscA/diffK edge copies,
  since pass 2 reads only the interior Ri) collapses to a single edge-copy-of-the-result
  (`take_along_axis` with `clip(k, nzmin+1, nzmax-1)`). `diffKt is diffKs` (the `Kv0_const` branch ⇒
  one array for both). Output range = `node_iface_mask` = `[nzmin,nzmax]` (KPP FILLS surface+bottom
  via edge copies, unlike PP which leaves them 0). (`kpp.ri_iwmix`, `fesom_kpp.c:219`, K.3.)

- **[kpp/ad] `ri_iwmix`'s `Ri=max(N²,0)/(shear+epsln)` epsln=1e-40 is forward-inert AND backward-safe
  in practice.** Any realistic shear `(Δu/Δz)²≫1e-40` so epsln never bites the forward; where
  `shear→0` the outcome is `frit∈{0,1}` with a CLAMPED (`min`) or ZERO (`max(N²,0)=0`) ratio whose
  `d(ratio)/d(Ri)=0` ⇒ no `1/epsln²` blow-up at the relevant lanes (and dry lanes have N²=0→Ri=0). The
  dz reciprocal is clamped `where(dz==0,1,dz)` (the surface k=0 + the bottom-pad duplicate, both
  masked) to kill the `1/0` Inf the `pp`/`eos` shear pattern would otherwise leave in discarded lanes.
  d/d(uvnode), d/d(bvfreq) finite. (`kpp.ri_iwmix`, K.3.)

- **[kpp] K.4 `ddmix` (double diffusion) + the nonlocal flux are GATE-ONLY for CORE2** —
  `assert_no_double_diffusion(cfg)` is a no-op (`double_diffusion=False`) and raises `NotImplementedError`
  if enabled (the C `#error` analog, `fesom_kpp.c:828-831`); `ghats` is *computed* in blmix (K.6) but
  `use_kpp_nonlclflx=False` ⇒ never wired into the tracer flux. (`kpp.assert_no_double_diffusion`, K.4.)

## Phase 6C — KPP (Task K.5 — pre-step + dbsfc + bldepth, the highest-risk kernel)

- **[kpp/⭐] `bldepth` (the OBL bulk-Ri search, historically the buggiest KPP kernel) VECTORIZES
  cleanly + matched the C on the FIRST try: hbl 6.5e-12, kbl 0/126858 mismatches, bfsfc 8.6e-23,
  stable/caseA EXACT.** The key realization: `Rib_k[nz]` has NO inter-level dependence — each level is
  a pure function of its own forcing (bfsfc/zehat/ws/Vtsq/Ritop/dVsq at nz) — so the C's two
  sequential per-node loops become two **masked first-crossings** (`jnp.argmax` of a bool = first
  True): loop 1 `Rib_k>Ricr → kbl1` + interpolated hbl, loop 2 `|zbar|>hbl → kbl`. The only sequential
  quantity, `Rib_km1`, is the gather `Rib_k[kbl-1]` with a `Rib_k[nzmin]=0` SENTINEL so a first-level
  crossing recovers the C's `Rib_km1=0` init. (`kpp.bldepth`, `fesom_kpp.c:317`, K.5.)

- **[kpp/⚠️] The loop-1-end bfsfc (feeding the Ekman/Monin-Obukhov gate) = bfsfc at kbl1 in BOTH the
  crossed AND never-crossed cases — no case split needed.** In the never-crossed case the C's final
  sw-interp-to-hbl collapses to `sw_3d[nzmax]` (the interp fraction → 1 exactly when
  `hbl=|zbar[nzmax]|`), which equals the top-of-loop bfsfc at nzmax = bfsfc at kbl1 (kbl1=nzmax). So a
  single gather `Bo+coeff_sw·(sw_surf−sw_3d[kbl1])` reproduces it. The Ekman/MO clamp
  `max(min(hbl,hlimit),|zbar[1]|)` applies only where `bfsfc1>0 && nzmin==0` (stabilizing forcing). The
  final-loop bfsfc interp uses SIGNED zbar `(hbl+zbar_km1)/(zbar_km1−zbar_k)`. (`kpp.bldepth`, K.5.)

- **[kpp/ad] bldepth AD finite everywhere (d/d{dVsq,Bo,bvfreq,dbsfc,sw_3d}): stop_gradient the integer
  kbl1/kbl, keep the hbl interp weight `(Ricr−Rib_prev)/(Rib_at−Rib_prev+ε)` differentiable, `_heaviside`
  = `0.5+copysign(0.5,x)` for stable/caseA (zero-grad regime switch), `_safe_sqrt(|bvfreq|)` in Vtsq.**
  Gradients are large (d/dBo ~1e10 — the hbl interp + `hmonob/(bfsfc+ε)` amplify) but FINITE; the
  masked-NaN gate K.10 confirms end-to-end. (`kpp.bldepth`, K.5.)

- **[kpp/⚠️] `ustar = sqrt( sqrt(τx²+τy²) / ρ0 )` is TWO nested sqrts, BOTH hitting 0 at zero wind
  (inner `sqrt(τ²)`, outer `sqrt(·/ρ0)`) ⇒ BOTH need `_safe_sqrt`.** The plan's "`sqrt(sqrt(|τ|/ρ0))`"
  notation is loose — it is the standard `sqrt(|τ_vec|/ρ0)` with `|τ_vec|=sqrt(τx²+τy²)` (exponent 0.5
  on the magnitude, NOT 0.25 — a test-math trap I hit). d/d(stress) at τ=0 finite (the #1 AD priority —
  ustar is in many downstream u*³/u*⁴ denominators). `dVsq=0` at the cold-start step 1 (uv=0; dump
  ~2e-30). (`kpp.prestep`, `fesom_kpp.c:792-821`, K.5.)

- **[kpp/eos] `dbsfc = −g·(ρ_surf(z)−ρ_insitu(z))/ρ_insitu(z)` (the surface parcel brought adiabatically
  to z vs in-situ) is AD-clean (ρ_insitu≈1030 ⇒ no singular denom, unlike bvfreq's 1/Δz) and bit-exact
  (max|Δ|=0) vs the C dump.** Gated via the GM dump's step-1 T/S — the SAME PHC IC (the EOS runs on the
  pre-mixing state, so the mixing scheme is irrelevant; GM-dump=PP, KPP-dump=KPP, identical step-1 T/S).
  `dbsfc[surface]=0` automatic (surface parcel at its own depth). Added to `eos.py` (only KPP reads it —
  PP skipped it, hence absent until now). **Extended the C KPP dump (jax-mesh-export) with `sw_3d` +
  `sw_alpha`** (bldepth reads them live — not previously dumped) so the controlled-replay has ALL its
  inputs; surgical C edit + rebuild + rerun (1 min). (`eos.compute_dbsfc`, `fesom_eos.c:138`,
  `jax_kpp_dump_core2.sh`, K.5.)

## Phase 6C — KPP (Task K.6 — blmix, the C's hardest replay)

- **[kpp] `blmix` vectorizes as "per-node scalars → cubic-over-interfaces" and matched the C's hardest
  replay: blmc 1.9–3.0e-13 (the C hit 3.18e-13), dkm1 2.6e-14.** Per node (via gathers at the discrete
  matching level): `kn = min(kbl − int(caseA), nzmax-1)` (stop-grad), the one-sided slope
  `½(dvdz+|dvdz|) = max(dvdz,0)` (AD-safe kink), `gat1=visch/(hbl+ε)/(w+ε)`, `dat1=min(−slope/(w+ε)+f1·visch,
  0)` with `f1=stable·conc1·bfsfc/(u*⁴+ε)`. Then the cubic `blmc = hbl·w·sig·(1+sig·G)`, `G=a1+a2·gat1+a3·dat1`,
  over the BL interfaces `nz∈[nzmin+1, min(kbl-1,nzmax-1)]` (a masked range). Channel cross-wiring:
  blmcM←dcol ch0 (viscA)/wm, blmcT←dcol ch1 (diffKt)/ws, blmcS←dcol ch2 (diffKs)/ws. `dcol` = the
  ri_iwmix outputs directly (their nzmax edge-copy already gives `dcol[nzmax]=dcol[nzmax-1]`); `hnode`
  is passed in (a State field, static full-cell linfs ⇒ the GM dump's hnode for the replay). `dkm1` at
  kbl-1 uses σ from zbar (not Z). (`kpp.blmix`, `fesom_kpp.c:449`, K.6.)

- **[kpp/⚠️verify] `ghats` has the GM huge-dynamic-range signature — gate RELATIVE.** `ghats =
  (1−stable)·cg/(ws·hbl+ε)` reaches ~2e3 where the velocity scale `ws→0`, so its absolute residual
  (7.5e-11) carries that magnitude × FMA noise = relative ~3.7e-14 (bit-faithful). Gate
  `|Δ|≤atol+rtol·|ref|` (the `test_gm_slopes` neutral-slope pattern), not absolute. `ghats` is
  COMPUTED but CORE2 zeroes it outside the BL in the combine and never wires it into the tracer flux
  (`use_kpp_nonlclflx=False`). AD finite through all of blmix. (`test_kpp_blmix.py`, K.6.)

## Phase 6C — KPP (Task K.7 — enhance + smooth_blmc + combine + node→elem)

- **[kpp] The KPP driver tail is BIT-EXACT (viscA/viscAE 2.2e-16, diffKt/diffKs 6.7e-16, ghats 0.0) —
  better than the scatter-class ~1e-12.** `enhance` modifies blmc at the SINGLE interface kbl-1 per
  node (a masked `where(k==kbl-1, blend, blmc)` update; `delta=(hbl+zbar[kbl-1])/(zbar[kbl-1]−zbar[kbl])`,
  blend = `om·interior + delta·(om²·dkm1 + delta²·dkmp5)`, `dkmp5=caseA·interior+(1−caseA)·blmc`) and
  scales ghats[kbl-1] by (1−caseA). `smooth_blmc` = `eos.smooth_nod3D(channel, 3)` — the SAME
  N²-smoother, 3 sweeps. `combine` = `max(interior_ri, smoothed_blmc)` within the BL (nz<kbl), ghats=0
  below; `Av` = 3-vertex node→elem mean + bottom-fill + `minmix` floor; `Kv = diffKt` (T-channel, both
  T&S in CORE2). The bit-exactness comes from the combine's `max` picking the deterministic interior in
  most lanes + the smoother reassociating identically single-rank. AD finite. **K.1→K.7 = the complete
  KPP forward chain, all controlled-replay bit-faithful + AD-finite.** (`kpp.enhance`/`assemble_mixing`,
  `fesom_kpp.c:588-924`, `test_kpp_enhance.py`, K.7.)

## Phase 6C — KPP (Task K.8 — wire KPP into the assembled step)

- **[kpp/🎯headline] The wired KPP step is BIT-FAITHFUL to the C, not the "sanity match" the plan
  expected — because the ~52 % step-1 forcing transient is a *C↔Fortran* artifact, and the JAX forcing
  is a validated 1:1 port of the *C* forcing (Phase 5).** Running one assembled JAX KPP CORE2 step
  (PHC IC + JRA55 1958, KPP/GM-off/ice-off, dt=500) vs the C dumps: stress_node_surf 4.4e-16, Kv/Av @
  probes (post-mo_convect) 1.7e-21/0.0, all-nodes pre-mo_convect diffKt/viscA/viscAE 2.7–4.2e-12,
  hbl/ustar all-nodes 9.5e-9/6.0e-17. **Lesson:** before assuming a documented forcing-transient diff
  applies, check WHOSE forcing the reference used — a per-kernel replay isolates algebra from forcing,
  but here the *driver-level* gate is ALSO bit-faithful because both sides share the (ported) forcing.
  Don't pre-loosen a gate on a borrowed caveat. (`test_kpp_step.py`, K.8.)

- **[kpp/⚠️seam] The stress KPP reads for `ustar` is the ICE-BLENDED node stress, not the raw bulk
  stress — and `oce_fluxes_mom` runs even with ice dynamics OFF.** `forcing->stress_node_surf` is
  written by `fesom_bulk_compute` (raw) then OVERWRITTEN in place by `fesom_ice_oce_fluxes_mom`
  (blended: `sic·a_ice + atm·(1−a_ice)`, `fesom_ice_coupling.c:230-252`), which `fesom_main.c:1073-1075`
  calls unconditionally (only `FESOM_NO_WIND` skips it). The dump used the static-ice mask (a_ice=0.9
  where IC SST<0, u_ice=0), so the blend is active at cold nodes. The JAX `compute_surface_fluxes`
  already computed this blend (`sns_b`) for the element `stress_surf` but only exported the element
  mean — K.8 exports the node `sns_b` as `SurfaceFluxes.stress_node_surf` (and `ice_oce_fluxes_mom`
  now returns `(stress_surf, sns)`, threaded through `IceStepOut`). Verified vs the C `iceforce` dump
  (cols 8–9 = the final blended `stress_node_surf`) at 4.4e-16. (`surface_forcing.py`, `ice_step.py`,
  `ice_coupling.py`, K.8.)

- **[kpp] `mixing_kpp` mirrors `pp.mixing_pp`'s contract — `(Kv,Av,uvnode)` post-mo_convect — so KPP is
  a one-line drop-in at the step seam.** The C does compute_vel_nodes + (PP|KPP) + shared `mo_convect`
  in the step driver (`fesom_step.c:251-264`); the JAX `mixing_pp` already bundled compute_vel_nodes +
  mo_convect, so `mixing_kpp` does too (it imports `pp` for both — no cycle: pp has no kpp dep). The
  `DUMP_SUB_MIXING=4` probe is POST-mo_convect, so bundling mo_convect keeps the gate honest. KPP is a
  CORE2 forced-path feature → it **raises** on the pi path (no `step_forcing` ⇒ no heat/water/stress);
  the raise is at trace time (`kpp_cfg` is static) so it's clean. `kpp_cfg=None` ⇒ the PP branch is a
  dead `if` (no trace) ⇒ byte-identical. (`kpp.mixing_kpp`, `step.py` substep 4, K.8.)

- **[kpp/ad] The assembled-driver backward (`d/dT` through all of `mixing_kpp`) is finite + nonzero and
  runs in ~24 s on the LOGIN node** — the per-kernel safe-sqrt/stop-grad/physical-floor treatments
  compose cleanly through the full chain incl. compute_vel_nodes (element→node scatter), smooth_nod3D,
  and mo_convect. A single-kernel backward is light (unlike the full multi-step CORE2 trajectory
  backward, which RAM-thrashes the login node) — so a driver-level AD smoke fits in the suite; the
  full assembled-STEP masked-NaN grad gate is K.10 (SLURM). T enters via N²/dbsfc/α/β.
  (`test_kpp_step.py`, K.8.)

- **[kpp/⚠️jax-trap] `@lru_cache` returning *jnp* arrays leaks tracers across jit traces — cache the
  numpy build, cast to jnp FRESH per call.** `build_wscale_tables` was `@lru_cache` and returned
  `jnp.asarray(wmt), jnp.asarray(wst)`. The FIRST `step_jit` trace (is_first_step=True) called it,
  creating trace-bound `DynamicJaxprTracer`s that the cache stored; the SECOND trace (is_first_step=
  False, or the eager step-1 vs the `lax.scan` body in `integrate`) reused those cached arrays →
  `UnexpectedTracerError: a reference to an intermediate value ... escaped the scope`. The fix: split
  into `_build_wscale_tables_np` (`@lru_cache`, returns **numpy** — trace-independent) + a thin
  uncached `build_wscale_tables` wrapper doing `jnp.asarray` (each trace bakes its OWN constant; the
  expensive host build stays cached, only the cheap host→device cast repeats). **Why it hid through
  K.1–K.8:** the kernel tests + the K.8 step test all ran a SINGLE eager trace (no cross-trace reuse);
  the bug is jit/scan-trace specific and only the K.9 multi-step `step_jit` run (is_first_step True→
  False) first surfaced it. **Lesson:** a one-step forward gate is necessary but not sufficient — add
  a 2-step *jitted* smoke (both `is_first_step` variants) to exercise the second trace, and never
  cache device arrays keyed on a static config. (`kpp.build_wscale_tables`,
  `test_kpp_step.py::test_kpp_two_jitted_steps_no_leak`, K.8/K.9.)

## Phase 6C — KPP (Tasks K.9 + K.10 — climate/stability + the gradient gate → GATE 6C)

- **[kpp] The end-to-end "JAX-KPP ≈ C-KPP" claim lives at the STEP level (K.8, 1e-12), NOT a multi-day
  field diff — the multi-day gate is stability + the distinct-from-PP scheme signal.** KPP+GM+ice ran
  10 days stable (worst |vel|=1.885 m/s, SST capped −1.91 °C, ice bounded) AND a matched PP+GM+ice
  baseline gave a surface SST/SSS RMS of 0.129 °C / 0.063 psu vs the KPP run — the genuine scheme
  difference (~the C-class C-PP-vs-KPP 0.085 °C). So the discriminating chain is **JAX-KPP ≈ C-KPP
  (1e-12, the bit-faithful step) ≪ JAX-PP↔KPP gap (0.13 °C)** — ~11 orders of separation. A multi-day
  *field* comparison to the C diverges by FP chaos regardless of correctness (the Task-5.8 finding), so
  don't gate on it; gate on the step-level fidelity + the physical scheme signal. (`core2_kpp_stability_run.py`,
  K.9.)

- **[kpp/ad] The masked-NaN `d(mean SST)/d(T0)` through the ASSEMBLED multi-step KPP model is clean
  (non-finite=0, masked max|g|=0.0, wet 7e-5) — the kink-heaviest scheme survives the assembled
  backward.** The per-kernel AD treatments (safe-sqrt ustar/Vtsq, stop-grad kbl + differentiable hbl
  interp, f1/gat1/dat1 physical floors, the smooth_blmc/node→elem linear ops) compose through the
  4-step checkpointed scan backward at CORE2 scale (28 GB peak on the A100, 44 %). Do NOT require a
  smooth plateau through the discrete kbl — the bar is finite-everywhere + a well-conditioned gradient
  where one physically exists. (`core2_kpp_grad_gate.py` [3], K.10.)

- **[kpp/ad] A static-NamedTuple config field can still be a gradient target — `cfg._replace(field=
  traced)` traces it through any kernel that reads `cfg.field` directly (no hashing).** The KPP-tunable
  gradient `d(mean Kv)/d(K_bg)` = +0.9952 (additive interior diffusivity ⇒ FD plateau 1.1e-11) was
  taken by replacing the one `KppConfig` field with a traced scalar and running the mixing chain with
  the wscale tables PREBUILT from the static cfg (the only consumer that hashes cfg is the lru_cache'd
  table build — keep it on the static cfg). This is the Phase-7a pattern preview: KPP's `Ricr`/
  `visc_sh_limit`/backgrounds become tuning targets by lifting them from the static `KppConfig` into the
  traced `Params`. (`core2_kpp_grad_gate.py` [Kbg], K.10.)

## Sea-ice climate bias (Phase 6 follow-up — first real multi-year climate comparison)

- **[🎯big] Step-level bit-faithfulness does NOT guarantee a matching multi-year CLIMATE — run the
  end-to-end comparison.** Every gate through GATE 6C was step-level/per-kernel (controlled replay,
  step-1 bit-faithful). The FIRST annual-mean comparison vs the C-port-KPP + Fortran-KPP refs (via
  `m32_climate_compare.py`) found JAX-vs-C SST **0.49 °C RMS / −0.15 °C bias** vs the **0.005–0.014 °C**
  inter-reference budget (C-vs-Fortran, Kokkos-CUDA-vs-C) — a ~35–100× excess. **Lesson:** add a climate
  comparison to the acceptance gate; "≈ C at step 1" ≠ "≈ C climate". The C/Fortran/CUDA references
  agree to ~0.01 °C, so that IS the achievable bar — a from-scratch vectorized port is NOT exempt.
  (`core2_kpp_climate_run.py`, `kpp_bias_map.py`.)

- **[ice/diagnostic] The bias localized cleanly: high-lat marginal sea-ice only; open ocean
  (−45..+45°) matches C to the bit-faithful 0.006–0.024 °C ⇒ KPP/dynamics/open-ocean-forcing are
  SOUND.** Surface-trapped (gone by 200 m), in the seasonal-ice seas (Okhotsk/Bering). The fingerprint:
  `m_ice` **flips sign by hemisphere** (Arctic too thin −0.15 m, Antarctic too thick +0.27 m) while
  `a_ice` is high at both poles. Opposite-sign-N/S ⇒ first suspect was a hemisphere-dependent term
  (Coriolis `∝sin lat` / metric `∝tan lat`), but the **entire EVP dynamics + `metric_factor` (max|Δ|=0
  vs `tan(rot_lat)/R`) + Coriolis are bit-faithful to C** — RULED OUT. So it's THERMO/FORCING acting on
  two regimes (perennial vs seasonal ice). **Lesson:** opposite-N/S is a strong localizer; spatial +
  lat-band maps (`kpp_bias_map.py`) beat global RMS for diagnosis. (Investigation plan
  `docs/plans/20260607-fesom-jax-seaice-climate-bias.md`.)

- **[⚠️blind-spot] Cold-start step-1 gates can't see velocity/shear-dependent bugs.** At step 1
  `uv=u_ice=0` ⇒ shear/`dVsq`/strain = 0, so KPP shear-Ri, the EVP metric terms (`mfac·v̄` etc.), and
  any drift-dependent path are multiplied by zero and pass trivially. The EVP `metric_factor` value was
  only exercised *within* step 1's 120 subcycles (u builds up) — but a thermo/forcing offset that needs
  the spun-up circulation stays invisible for months. **Add a later-step (nonzero-velocity) dump-gate
  and a climate comparison.** (Phase 6/6C gates, the sea-ice bias.)

## Sea-ice climate bias — ROOT CAUSE (2026-06-07): `ice_dt` desynced from the ocean `dt`

- **[🎯ROOT-CAUSE] The high-lat sea-ice climate bias was NOT a kernel port bug — it was a CONFIG
  desync: the climate run stepped the ocean at `dt=1800` but built `IceConfig()` with the default
  `ice_dt=500`, so the ENTIRE ice subsystem integrated 3.6× too slowly.** `IceConfig.ice_dt`
  defaults to 500 (a build-time placeholder the docstring says to override per-run); the C
  `fesom_ice_setup` instead DERIVES it (`ice_dt = ice_ave_steps*dt`, `fesom_ice.c:231`). With the
  desync, every ice rate is wrong at once: thermo growth/melt (`rhow*ice_dt`, `o2ihf*ice_dt/cl`),
  FCT transport (`vol*ice_dt*…` in `_tg_rhs`), and EVP timing (`dte=ice_dt/120`, `Tevp_inv=3/ice_dt`).
  The ice "clock" ran at 500/1800 = 0.28× real time ⇒ sluggish, under-evolved ice. **Fix:**
  `cfg = cfg._replace(ice_dt=cfg.ice_ave_steps*dt)` at the top of `ice_surface_step` — derive it from
  the ocean `dt` so the desync is structurally impossible (`ice_step.py`). **VERIFIED (re-run, 1958):
  SST RMS 0.490→0.0107 °C (46×), m_ice RMS 0.196→0.0030, polar bands 0.71–0.77→0.009–0.017 — now
  INSIDE the 0.005–0.014 °C inter-reference budget at all latitudes. The whole high-lat bias was this
  one config line.**

- **[⚠️why-masked] The bug hid through ALL of Phase 6/6B/6C because every gate ran at `dt=500`,
  where `ice_dt=500` is COINCIDENTALLY correct.** The step dump gates (`test_ice_step`/`test_kpp_step`,
  `DT=500`), the kernel dumps (the C dump runs used dt=500), and EVERY stability/grad script
  (`core2_{ice,gm,kpp}_stability_run`, `core2_ice_grad_gate` — all `DT=500.0`) sat exactly on the one
  timestep where the default is right. The `dt=1800` climate run (the Fortran-KPP timestep) was the
  FIRST thing to run the ice off its default ⇒ the first to expose it. **Lesson: a config field with a
  default that is only valid for ONE value of another field is a latent footgun — gate at ≥2 distinct
  values of the coupling field (here dt), or derive the dependent field so it can't desync.** The
  `_replace` fix is a no-op at dt=500 (so all 55 ice/step tests stay green) and only bites at dt≠500.

- **[ice/fingerprint→cause] The opposite-sign-N/S `m_ice` fingerprint is explained by sluggish ice
  relaxing toward an IC seeded with the OPPOSITE asymmetry from equilibrium.** The cold-start IC
  (`fesom_ice.c:246-280`, `ice.ice_initial_state`) seeds SH `m_ice=2.0` THICKER than NH `m_ice=1.0`;
  the true (C) 2-yr climate is the reverse — NH 1.06 > SH 0.89. A 3.6×-too-slow ice is pulled toward
  the IC ⇒ too THIN in the NH (1.0→0.91 vs C 1.06) and too THICK in the SH (2.0→1.15 vs C 0.89) =
  the observed opposite sign; the retained concentration ⇒ `a_ice` high at BOTH poles ⇒ cold
  surface-trapped SST in the marginal-ice seas. **Lesson: "opposite-sign by hemisphere" need not be a
  hemisphere-dependent TERM — it can be a uniform rate error acting on an asymmetric IC.** This is
  why the metric/Coriolis hunt (`∝sin lat`/`∝tan lat`) was the wrong tree: those were bit-faithful;
  the asymmetry lived in the IC, not the physics. (Investigation plan §0/§1.)

- **[audit/method] Ruling out EVERY kernel is what forced the search up to the config/threading
  level — the negative result was the signal.** A full static re-audit (this session) confirmed
  `ice_thermo`↔`fesom_ice_thermo.c`, the FCT `ice_adv`↔`fesom_ice_fct.c` (TG-RHS, the `_mm_times`
  CSR-mass reconstruction, low/high-order solves, the full Zalesak limiter), the EVP `evp_setup`
  (`ice_strength` incl. the load-bearing `0.5`, `inv_mass`, `inv_areamass`), `ice_coupling`
  (`ocean2ice`/`ice_oce_fluxes`/`_mom`), and `atm_ice_stress`/bulk are ALL faithful, AND every
  `IceConfig` constant matches `fesom_ice.c:53-111` (incl. `h0=h0_s=0.5` ⇒ `lid_clo` is NOT
  hemisphere-split). When the kernels are all faithful and a systematic bias remains, the bug is in
  the WIRING (what dt/state each kernel is fed), not the algebra. (Sea-ice bias investigation.)

- **[ice/threading] Minor (NOT the bias): JAX's `srfoce_u/v` is one extra step lagged vs the C.**
  `ocean2ice` reads the carried `state.uvnode[:,0]`, which substep-4 computed from the PREVIOUS
  step's input `uv`; the C `fesom_ocean2ice` recomputes the area-weighted node velocity fresh from
  the current `dyn->uv`. So the ice sees `uv_out(N-2)` where the C sees `uv_out(N-1)` — a ~30-min lag
  at dt=1800. `compute_vel_nodes` IS the C's exact area-weighted incident-surface-element recipe, so
  the only diff is the lag, not the recipe. Left as-is (sub-dominant); revisit if a residual remains
  after the `ice_dt` fix. (`ice_coupling.ocean2ice`, `step.py` uvnode threading.)

## Phase 8 — sharding (Task S.1 — the `dist_<NP>` partition reader)

- **[🎯ownership-asymmetry] Only NODES are uniquely partitioned; ELEMENTS and EDGES are redundantly
  owned at partition boundaries.** Verified on CORE2 `dist_2`: `Σ_d myDim_nod2D == nod2D` exactly
  (126858, interior lists disjoint), but `Σ_d myDim_elem2D = 245221 > elem2D = 244659` (overlap 562)
  and `Σ_d myDim_edge2D = 372225 > 371644` (overlap 581). A boundary element whose 3 vertices span
  two ranks sits in the **interior** (`myDim`, not the halo) of *both* ranks — that IS the "redundant
  compute over the halo" model (both ranks compute it; the broadcast then only needs to refresh the
  outer halo). **Load-bearing for S.5:** a reduction over elements/edges must assign each shared
  entity a UNIQUE owner (e.g. lowest-rank, or a precomputed owner flag) — naively summing over
  `myDim` double-counts the boundary. Node reductions (CG dots, `integrate_nod_2D`) are safe. The
  global counts are therefore `max(gid)+1` (the id space is dense `[0,count)`), NOT `Σ myDim`.

- **[index-conventions] `dist_<NP>` is 1-based Fortran; shift to 0-based — but NOT every field.**
  Confirmed by reading how `fesom_halo.c` consumes each: `rPE`/`sPE` are MPI **rank** ids fed
  straight to `MPI_Isend`/`MPI_Irecv` (`:166,182`) ⇒ already 0-based, **no shift**; `rlist`/`slist`
  are LOCAL field indices used as `[...]-1` (`:178,196`) ⇒ shift; `rptr`/`sptr` are 1-based cumulative
  offsets (`rptr[0]==1`) ⇒ shift so `rptr[0]==0` and `rlist[rptr[k]:rptr[k+1]]` slices cleanly;
  `myList_*` are 1-based gids ⇒ shift. After the shift: `rlist` ∈ `[myDim, myDim+eDim)` (the halo
  lanes a rank receives into), `slist` ∈ `[0, myDim)` (the interior lanes it sends). Getting the
  rPE/sPE shift wrong (subtracting 1 from a rank id) is a silent off-by-one that only surfaces as a
  wrong neighbour at exchange time — read the *consumer* (`fesom_halo.c`), not just the file, to know
  which fields are indices vs ids.

- **[reader-design] Mirror `fscanf(" %d")` with a tokenise-once `_IntStream`, not `np.loadtxt`.**
  `rpart.out`/`my_list`/`com_info` are free-format (whitespace == newline, ragged rows), and the C
  reads a known *count* of ints per block then stops — `np.loadtxt` (regular columns) can't model
  that, but `f.read().split()` + a cursor + `np.array(tok[i:i+n], int32)` does, and the slice-parse
  keeps even the 63k-entry `myList` blocks to one numpy call. `rpart.out` actually holds
  `npes + npes counts + nod2D owner-ids`; the C reads only the first `1+npes` (builds the vestigial
  `part[]` prefix, never indexed downstream) and ignores the per-node owner vector — mirror that.

- **[pytree-ragged] A registered-pytree dataclass can hold ragged per-rank data as `tuple`-of-arrays.**
  `Partition` is read for all `npes` ranks in one process (vs the C's per-rank `mype`), so per-rank
  `myList`/`com` are ragged. Storing them as `npes`-long tuples of numpy arrays (counts as rectangular
  `[npes]` arrays) flattens cleanly: `tree_flatten` recurses into the tuples and the nested (also
  registered) `ComStruct`, yielding all arrays as leaves, with the global scalar counts as static
  meta. It is **host metadata** (consumed by S.2's numpy build), never device-put — registering it is
  house-style + lets `tree_map` work, not a correctness need. The serial `npes==1` `synth_serial`
  (identity `myList=arange`, empty coms) makes the sharded path reduce to the dense model.

## Phase 8 — sharding (Task S.2 — sharded-mesh build + export)

- **[exchange-as-gather] For the gate, the broadcast exchange is an `all_gather` + per-lane gather,
  encoded as `(src_dev, src_lane)` `[P,Lmax]` per kind — no `slist`/`rlist` segment bookkeeping.**
  A halo lane reads its owner's *interior* value; an **interior lane reads itself (identity)** — that
  is exactly the C broadcast (owner→halo overwrite, interior untouched). Built from a `_owner_map`
  (global id → lowest-id interior owner + that owner's interior lane), NOT from the `com_struct`:
  halo lanes are *by construction* `[myDim:myDim+eDim)` (FESOM's `myList` order), so `rlist` only
  *reorders* them by neighbour — irrelevant to a gather that refreshes every halo lane from its owner.
  Verified gid-consistent on dist_4 (every halo lane's owner gid == the lane's gid; halo never
  self-owned). `ragged_all_to_all` (the scalable form that *does* need the segments) is a perf
  follow-up; the `com_struct` stays in `Partition` for it.

- **[interior-identity] Never refresh interior lanes — only halo.** Elements/edges are redundantly
  owned (S.1), so a boundary element is interior on ≥2 devices; each computes it independently
  (~1e-15 apart from FP reassociation). Refreshing interior from a canonical owner would impose one
  device's value on the others — a deviation from the C (which leaves them independent). The
  identity-on-interior rule keeps the N-vs-1 gate clean: each device's owned copy = its own compute =
  the 1-device value to ~1e-12. Halo source choice among redundant interior owners is immaterial
  (same value to ~1e-15).

- **[omit-CSR] `nod_in_elem2D` (the node→elem CSR) is used ONLY by the host PHC IC builder
  (`phc_ic.py`), never a step kernel** (grep-confirmed) — so it is **omitted** from the per-device
  bundle. S.2b builds the IC on the host then partitions the result, so the ragged-CSR pad (the one
  genuinely awkward field to shard) is never needed. Audit "who reads this field" before paying to
  shard it.

- **[pad-for-AD] Pad value by dtype: float→`1.0`, int→`0`, connectivity→`-1`, bool→`False`.**
  Floats pad to **nonzero** (1.0) not 0 so a masked pad lane that feeds a denominator (`1/area`,
  `1/elem_area`) stays finite — the masked-NaN AD rule, now on the device-pad axis. The gathered masks
  are `False` on pad lanes, so a padded "entity" is fully masked regardless; the pad value only
  matters for finiteness of unmasked intermediates. Connectivity pads `-1` (the existing boundary
  sentinel); owned elements carry **no** `-1` (their 3 vertices are all local — 0 sentinels in
  `elem_nodes[:myDim]` on dist_4), so no owned output depends on a sentinel gather (S.2's safety
  proof). Only halo/eXDim lanes carry `-1`, and those are masked / refreshed.

- **[noop-invariant] The `npes==1` sharded mesh is array-equal to the dense `Mesh`** (all non-static,
  non-CSR fields, squeezing the `P=1` axis) — the additive-sharding guarantee. `g2l` is the identity
  `arange` at `npes==1`, so connectivity remap is a no-op; replicated `zbar`/`Z` are kept global.
  This test is the cheap proof that the single-device path is structurally untouched.

## Phase 8 — sharding (Task S.2b — partition State / forcing / IC)

- **[same-Lmax] State and mesh MUST pad to the same `Lmax`** — factor a single `local_sizes(partition)`
  used by both `build_sharded_mesh` and `partition_state`. Then the state's pad lanes `[n_local:Lmax]`
  coincide exactly with the mesh's invalid (mask-`False`) lanes ⇒ the padded state is provably inert
  (masked out of every owned computation). If the two derived `Lmax` independently they could drift and
  a "padded" state lane could land on a *valid* mesh lane — a silent corruption. One source of truth.

- **[detect-leading-dim] Shard a pytree field by DETECTING its entity axis (size == nod2D / elem2D),
  not a hardcoded node/elem list.** `State`'s 40 fields are node- or elem-leading; `StepForcing` is
  `[nod2D]` for one step but `[n_steps, nod2D]` when scanned. A size-match finds the node axis in both
  (the `n_steps`-vs-`nod2D` sizes never collide), so one `_shard_along_axis(arr, ml, Lmax, axis)`
  handles single + stacked + node + elem uniformly and survives a field-list change.

- **[host-IC] Build the IC globally on the host, then `partition_state` — do NOT port a distributed IC.**
  `State.rest` / PHC IC / ice cold-start all already produce a *global* `State`; gathering it to
  per-device padded form is a pure reshape. This **sidesteps the C's PHC `extrap_nod3D` per-sweep halo
  exchange** (a startup cost the C pays because it builds the IC already-distributed) — the same
  host-build trick used for the SSH operator. The serial-`npes==1` `partition_state` is array-equal to
  the dense `State` (the no-op invariant), so the single-device IC path is untouched.

- **[forcing-pytrees] `ForcingStatic`/`StepForcing` are `NamedTuple`s ⇒ already JAX pytrees** (no
  registration needed). Partition them field-by-field: node fields gather to `[P, Lmax_nod]`, the scalar
  `ocean_area` stays replicated (it becomes a `psum` over owned nodes in S.5), and a scanned stack
  `[n_steps, nod2D]` → `[P, n_steps, Lmax_nod]` (node axis sharded, `n_steps` preserved for the scan).

## Phase 8 — sharding (Task S.3 — broadcast halo-exchange primitive + identity gate)

- **[shard_map-convention] Fold the device axis INTO the leading dim — `[P*Lmax, …]` sharded
  `PartitionSpec('p')`, NOT `[P, Lmax, …]`.** `shard_map` keeps a sharded axis at its *local* size: a
  `[P, Lmax]` global with `P('p')` gives each device `[1, Lmax]` (a stray size-1 axis the body must
  squeeze everywhere). Reshaping to `[P*Lmax, …]` and sharding `P('p')` gives each device `[Lmax, …]`
  directly — so the step body (S.7) operates on the natural `[Lmax, …]` shape **unchanged**. The
  `(P, Lmax)`-stacked S.2 arrays just `.reshape(P*Lmax, …)` at device-placement.

- **[exchange=all_gather+gather] The broadcast exchange is `all_gather` then a per-lane gather** —
  `g = all_gather(field, 'p', axis=0); out = g[src_dev, src_lane]`. The fancy index on `g`'s leading
  two axes (`[P, Lmax]`) handles `[Lmax]`, `[Lmax,nl]`, `[Lmax,nl,2]` in one line (trailing axes ride
  along). Interior lanes are identity (`src_dev=self`, `src_lane=self`), halo lanes read their owner's
  interior — exactly the C `fesom_halo_exchange` (owner→halo overwrite, interior untouched). `src_lane`
  is always `≥0`, so the exchange gather NEVER hits a sentinel (no masked-NaN risk inside the
  collective). `all_gather` is the simplest verifiable collective and correct for 2–4 devices;
  `ragged_all_to_all` (the scalable form, needing the `com_struct` slist/rlist) is a perf follow-up.

- **[identity-gate] Ported `fesom_halo_identity_test`**: set owned lanes to their gid, halo to the
  sentinel, exchange, assert every halo lane now carries its owner's gid (+ corruption recovery — clobber
  a halo lane, re-exchange, restored). Passes for all 3 kinds (nod/elem/elem-full) × {2,4} devices and a
  multi-level field. The exchange is **linear** in `field` (gather is linear); its vjp is the reverse
  exchange (`all_gather` transpose = reduce-scatter `psum`, gather transpose = scatter-add → halo
  cotangents flow additively back to owners) — JAX handles it automatically; FD-grad-checked on interior
  AND halo lanes.

- **[fake-device-gate] Collective tests need ≥2 CPU fake-devices, set at process start
  (`XLA_FLAGS=--xla_force_host_platform_device_count=N`) BEFORE jax init** — so they `pytest.skip` in
  the default 1-device suite and run as a separate `run_suite.sbatch` SHARDING group (4 devices). The
  host-side foundation (`partit`/`shard_mesh`/`partition_state`) needs no fake-devices (pure numpy +
  pytrees) and stays in the ocean group. A 4-device process can test `dist_2` too (subset the mesh to
  `jax.devices()[:2]`).

## Phase 8 — sharding (Task S.4 — exchange schedule + scatter gate)

- **[🎯loop-bound-verified] The `PORTING_LESSONS §4` halo-bound rule HOLDS for the JAX sharding — a
  LOCAL scatter gives each OWNED entity its complete sum, no special loop bound.** Verified on dist_4:
  every owned node has ALL its incident edges AND incident elements in its local list, and every owned
  element has all its `edge_tri`-contributing edges local (0 violations). So a kernel run over a device's
  local (owned+halo) entities with the existing `segment_sum` produces, on **owned** entities, the SAME
  sum as the global single-device kernel (modulo FP reassociation ~1e-13). The post-kernel broadcast is
  needed ONLY to refresh the (incomplete) HALO copies for the next kernel — it does not fix owned values.
  Confirmed by the scatter gate: owned edge→node and edge→element scatters match the global to 1e-11
  *before* any broadcast; the broadcast then makes the halo match too. This is why the C "redundant
  compute over `myDim+eDim(+eXDim)` + broadcast" model is correct, and why no JAX kernel scatter needs a
  change for sharding — only the local connectivity (S.2) + the post-kernel exchange (S.7).

- **[schedule-as-data] The per-substep exchange schedule is a DATA module (`halo_points.py`), not inline
  code** — ported from the C `MPI_PORT_REPORT.md` "Halo exchanges per timestep" table (ocean, ~30
  exchanges) + the `fesom_exchange_nod2D` call sites in `fesom_ice_{evp,fct,coupling,thermo}.c`. Each
  `Exch` records (substep, field, kind, **post/intra**, C-ref). S.7 iterates the `post` ones as simple
  inserts; the `intra` ones need a kernel split (recorded in `FUSED_KERNELS_NEEDING_SPLIT`).

- **[intra-kernel-splits] FIVE fused JAX kernels exchange MID-kernel ⇒ must be split in S.7:**
  `momentum.visc_filt_bidiff` (the bilaplacian exchanges `u_b/v_b` then `u_c/v_c` mid-kernel),
  `tracer_adv.advect_one_fct` + the `ice_adv` FCT (Zalesak exchanges `fct_LO` then `plus/minus` around
  the limiter), `ssh._pcg` (CG exchanges `pp`/`rr` per iteration — S.6), and the **EVP subcycle**
  (`u_ice/v_ice` exchanged INSIDE the 120-step `lax.scan` — a collective *inside* `scan` under
  `shard_map`, which must lower/transpose). A fused 2nd stage that reads a halo-stale 1st stage gives an
  owned-node boundary error — the C's hardest surface; splitting exposes the seam.

- **[elem-full=superset] The `all_gather` exchange refreshes the FULL local elem extent
  (`eDim+eXDim`), so one `'elem'` map serves both the C's `elem2D` and `elem2D_full` exchanges.** A
  superset refresh is always correct for the N-vs-1 gate (no kernel relies on a *stale* halo); only the
  per-substep C-N dump diff (S.9c) would need the exact `eDim`-only intermediate, restricting the refresh
  to `[myDim:myDim+eDim]`.

## Phase 8 — sharding (Task S.5 — distributed reductions)

- **[all-node-reductions] Every per-step reduction is NODE-based, so the S.1 element/edge
  redundant-ownership caveat does NOT bite the reductions.** `_area_mean` (virtual-salt / relax-salt /
  water-flux balances) and the CG dots are all sums over nodes; `ocean_area` is `Σ areasvol_surf` over
  nodes. Nodes are uniquely owned, so `owned_mask` (`i<myDim`) IS the unique-owner mask ⇒ owned-node sum
  + `psum` is exact. (`ice_coupling.ice_oce_fluxes` routes through `sss_runoff._area_mean` — there is one
  reduction primitive, not two.) If a future element/edge reduction appears, it would need the
  min-owner mask, not `owned_mask`.

- **[reduction-gating] `global_sum(vals, owned_mask, axis_name=None)` — `axis_name=None` ⇒ plain masked
  sum (single-device), a real `axis_name` ⇒ owned-sum + `jax.lax.psum`.** Routing `_area_mean` through it
  with `owned_mask=None` default keeps the `npes==1` graph the **exact** `jnp.sum(x·area)/ocean_area`
  (byte-identical — the 9 sss tests + the dead-branch discipline confirm); S.7 threads the real
  `owned_mask`/`axis_name` through the step's call chain. `psum` is only valid inside `shard_map` (it
  needs the mapped axis), so the `None` path is mandatory off the sharded path, not just an optimization.

- **[psum-out-spec] A `psum`'d scalar is replicated across devices ⇒ `shard_map` `out_specs=PartitionSpec()`
  (empty)** returns it directly (all devices hold the same total). 2/4-device owned-sum + `psum` matches
  the single-device global sum to ~1e-12 (reduction reassociation), and a deliberately-corrupted halo
  value leaves the result unchanged (masked) — the owned-mask correctness check.

## Phase 8 — sharding (Task S.6 — distributed CG solve)

- **[🎯operator-loop-bound-by-VALUE] The SSH stiffness stencil EXCEEDS the node halo — but every excess
  owned-row entry is EXACTLY zero, so a local matvec is still exact on owned rows.** Unlike the S.4
  *scatter* loop-bound (which held topologically), the global `S`/`M⁻¹` operator has owned-row columns
  *outside* the local node list (11664 entries on dist_2, 20466 on dist_4). Keeping only
  (row-local ∧ col-local) entries would silently DROP them — but **all of them have exactly-zero stiffness
  AND preconditioner value** (the operator deliberately keeps the full topological pattern incl. numeric
  zeros, `fesom_ssh.c`; the far "wing" columns reached through eXDim-halo elements are all zeros, and the
  MITgcm precond is `∝ S[i,j]` so it is zero wherever `S` is). So `(S_local·x)[i] == (S·x)[i]` EXACTLY for
  owned `i` (the dropped terms are `0·x = 0`). `partition_ssh_operator` **asserts no NONZERO owned-row entry
  is dropped** — a mesh/config that ever violated it fails loudly instead of corrupting the owned matvec.
  Lesson: the operator analog of the loop-bound must be checked on VALUES, not just topology — "is the
  stencil inside the halo?" can be *no* and the scheme still correct because the overshoot is numeric zero.

- **[fold-exchange-into-matvec] Fold the halo exchange INTO `ssh_matvec`/`ssh_precond` ⇒ the `_pcg` body is
  structurally UNCHANGED (only the dots → `global_dot`, `n` → global count).** The C's per-iteration
  schedule ("exchange `pp` before each SpMV, `rr` after the residual update") maps EXACTLY: the matvec
  broadcast-exchanges its input (`pp`) before the local SpMV; the precond exchanges its input (`rr`) right
  before its SpMV — which is exactly *after* `r = r − α·Ap`. So the CG loop needs no per-step exchange
  plumbing: the matvec/precond closures carry the `SSHHalo`, and `custom_linear_solve`'s `matvec` refreshes
  the halo automatically every SpMV. The carry vectors' halo lanes are **scratch** (refreshed inside
  matvec/precond, never trusted); only OWNED lanes are the real state, masked into every dot. The dense
  path (`halo=None`) guards the exchange behind `if halo is not None` and the dots default to `jnp.sum`
  (`reduce=None`) ⇒ the **exact `v1.0` graph** (43 single-device ssh tests stay green, dump ~1e-18 + AD).

- **[🔴iteration-count-robust] CORE2 CG = 127 iters (cold) / 130 (warm) — NOT pi's ≈3 — yet the count is
  robustly device-deterministic, and `d_eta` matches to MACHINE PRECISION.** The `ssh.py` docstring's
  "≈3 iters, cond≈800" is **pi**; the real CORE2 operator (dt=1800, nod2D=126858) is far stiffer and the
  loose `soltol=1e-5` stop lands deep in the trajectory. Captured the residual-vs-threshold margin on the
  REAL KPP+GM+ice rhs (`scripts/debug/capture_core2_ssh_rhs.py`): consecutive residuals near the stop cross the
  threshold by only a factor **~1.09** (tightest margin: the last *above* iterate sits 0.93 % above `rtol`)
  — but that is **~10 orders of magnitude** above the ~1e-15 `psum` reassociation, so the count CANNOT
  drift. Verified N==1 iteration count (127/130 on 2 and 4 devices) AND owned `d_eta` agreeing to
  **~3e-16 abs (1e-15 rel)** — far tighter than the 1e-12 budget, because (a) each owned row's local
  `segment_sum` is over the same nonzero terms in the same order (bit-identical per row) and (b) the
  contracting CG damps the ~1e-15 dot-reassociation. The residual RMS divides by the GLOBAL node count
  (`halo.n_global`), not `b.shape[0]` (= local `Lmax`) — getting that wrong would shift `rtol` per device.

- **[collective-in-while_loop-lowers] `all_gather` + `psum` inside a `lax.while_loop` inside
  `custom_linear_solve` inside `shard_map` LOWERS and runs (review #4 resolved).** The data-dependent CG
  trip count is safe because the `psum`'d residual is identical on every device (no deadlock — all devices
  exit the loop on the same iteration). `custom_linear_solve(symmetric=True)` reuses the (exchange+SpMV)
  matvec as its own transpose; that matvec represents the symmetric global `S` on owned lanes, so the
  implicit-diff cotangent (`S⁻¹·x̄` via the tight `transpose_solve`, also sharded) is structurally intact —
  the gradient is gated in S.8, *not* AD-through-the-`while_loop`. Confirmed on 4 CPU fake-devices (~54 s,
  9 tests) and an early real-4×A100 run (the formal multi-GPU gate is S.9).

- **[capture-realistic-rhs] Gate the distributed CG on a CAPTURED real-config rhs, not a synthetic one.**
  The iteration-count margin is a property of the operator (mesh+dt) AND the rhs spectrum (config), so the
  fixture is `ssh_rhs` read straight off `state.ssh_rhs` after a real assembled `step()` (KPP+GM+ice,
  dt=1800) — 2 steps give the cold-start (`x0=0`) and warm-start (`x0=d_eta_step1`) cases. Saved on `/work`
  (gitignored, ~1 MB each) like the dumps. The serial `npes==1` `partition_ssh_operator` is byte-equal to
  the dense operator (rows/cols/vals), and the serial sharded solve reproduces the dense `d_eta` — the
  no-op invariant proving the sharded code path collapses to the single-device model.

## Phase 8 — sharding (Task S.7 part 1 — device-mesh placement + local reconstruction)

- **[reconstruct-local-mesh] Run the UNMODIFIED `step` under `shard_map` by reconstructing a per-device
  LOCAL `Mesh` with `Lmax` STATIC sizes.** The kernels use `mesh.nod2D`/`elem2D`/`edge2D` only as
  `segment_sum` `num_segments` / array-shape bounds (audited — `myDim_edge2D` is `build_ssh_operator`-only,
  not a step kernel), so setting the reconstructed mesh's static sizes to the LOCAL `Lmax` makes every
  scatter allocate `[Lmax]` and the kernels run on each device's shard with **zero code change**. The
  omitted node→elem CSR (`nod_in_elem2D`, S.2 — IC-only) is a step-unused dummy. Pass the `Mesh` to
  `shard_map` as a "folded" container — `Lmax` static meta + `[P*Lmax_kind, …]` leaves + a `Mesh`-shaped
  `PartitionSpec` tree (`'p'` for entity fields, `()` for replicated `zbar`/`Z` + the CSR dummy) — and
  inside the body it IS a valid local `Mesh`. `npes==1` reconstruction is array-equal to the dense `Mesh`
  for every step-read field ⇒ the whole step under `shard_map` is **byte-identical** to dense (`max|Δ|=0`).

- **[🎯check_vma-false] `shard_map(..., check_vma=False)` is REQUIRED to run the unmodified kernels.**
  JAX 0.10's `shard_map` tracks "varying manual axes": a value derived from a sharded input is typed
  `{V:p}`. The kernels' tridiagonal-solve (Thomas) and FCT `lax.scan`s init their carry with a CONSTANT
  `jnp.zeros` (NOT varying) while the body produces a varying carry → the strict check rejects the
  `float64[n]` vs `float64[n]{V:p}` carry-type mismatch ("manual axis types do not match"). `check_vma=False`
  treats every value conservatively as per-device-varying (always correct here — no cross-device replication
  to exploit inside a `shard_map` body), so the scans lower unchanged. ⚠️ Contrast S.6: the CG `while_loop`
  lowered with `check_vma=True` (default) because ALL its carries derive from the sharded `b` (uniformly
  varying). The constant-carry scan is the case that needs the relaxation — reach for it whenever an
  unmodified body has a `lax.scan`/`while_loop` seeded by a literal.

- **[interior-match-diagnostic] Without exchanges, the deep-interior owned nodes already match single
  device — a cheap proof the local kernels are correct on real shards.** On CORE2 `dist_2`, 58 % of owned
  nodes match the dense full-step `T` to 1e-10 with NO halo exchanges (their multi-substep stencil never
  reaches a halo lane); the boundary 42 % is the halo footprint the exchanges (rest of S.7) refresh. So a
  multi-device step that LOWERS + matches on the interior validates the placement + the per-shard kernel
  correctness independently of the exchange wiring — debug the plumbing before the boundary.

## Phase 8 — sharding (Task S.7 part 2 — interleave the halo exchanges + split the fused kernels)

- **[🎯JAX-redundant-compute-needs-FEWER-exchanges-than-C] In the JAX sharding model the kernels run over
  the FULL local extent `[0,Lmax)`, so per-NODE intermediates are auto-complete on the halo — only SCATTER
  results need an exchange.** This is the key divergence from the C MPI port. The C computes per-node fields
  over OWNED entities only (`myDim`) and must EXCHANGE every intermediate a downstream kernel reads at the
  halo (e.g. it exchanges the raw `bvfreq` BEFORE `smooth_nod3D`). In JAX, a per-node field like raw `bvfreq`
  = f(T,S at the node) is computed for owned AND halo lanes (T/S halos are fresh), so it is already complete
  on the halo — **no pre-smooth exchange needed**. The exchanges that ARE needed are exactly where a kernel
  produces an incomplete-on-halo value (a SCATTER over edges/elements, whose halo entity's contributing
  edges aren't all local) and a LATER kernel reads it at the halo (a gather-to-element or a per-node
  cluster). So the C `§4` loop-bound rule ("who reads this into the halo?") still applies, but the
  "producing loop covers `myDim+eDim`" half is automatic — only the scatter-result exchanges remain.

- **[🎯use-the-Kokkos-SYNC_MAP] The reference ports' per-substep exchange map is the authoritative checklist
  — read it BEFORE wiring, not after debugging.** `port_kokkos/docs/SYNC_MAP.md` lists every substep's
  internal-exchange (`D21`) bracket. It caught two scatter-result exchanges the `MPI_PORT_REPORT` table folds
  into a kernel and I had missed: (1) `momentum_adv_scalar`'s node advection `un_u/un_v` (a scatter), gathered
  back to elements at the cell vertices — needs a `nod` exchange before the gather; (2) the FCT element tracer
  gradient `tr_xy` (wrong on eXDim halo elements), read by `fill_up_dn_grad` — needs an `elem` exchange. Both
  are the "scatter/incomplete value read at the halo" pattern. The per-field N-vs-1 diagnostic (diff every
  State field owned-and-halo) localizes a missing one in one run; the reference map prevents needing the run.

- **[🎯FCT-upwind-flip-is-climate-close-NOT-a-bug] The Zalesak FCT amplifies the ~1e-12 input reassociation to
  ~1e-3 on the tracer via UPWIND FLIPS — the documented "climate-close, not bit-identical" non-determinism,
  not a missing exchange.** After all exchanges were wired, the N-vs-1 step matched to <1e-9 on EVERY field
  except the FCT tracers (T,S) and the heavily-**cancelling** SSH divergences (`ssh_rhs`/`ssh_rhs_old`).
  Three independent proofs it is NOT a halo gap: (a) the per-field diagnostic showed ALL FCT *inputs*
  (`uv,w_e,helem,hnode,T_old`) match to 1e-9 on owned AND halo — a missing exchange would diverge an input's
  halo; (b) `S` (constant in the test ⇒ zero advection) matches to <1e-9 while `T` (with a gradient) does
  not — the error is advection-magnitude-dependent; (c) the owned and halo errors are EQUAL (a boundary
  exchange bug makes the halo worse). Mechanism: the upwind flux `±0.5(vflux±|vflux|)·Tmean` flips which face
  value it takes when `vflux` (the edge volume flux) crosses zero, and a 1e-12 reassociation near a zero-flux
  edge flips it ⇒ an O(1) flux swing. The C and Kokkos ports both accept this (`SCATTER_STRATEGY.md` D22:
  "Serial bit-identical, OpenMP/CUDA climate-close"). So the per-substep gate is **field-appropriate**:
  momentum/SSH/ALE/EOS to the clean reassociation floor (<1e-7, the proof the wiring is right), FCT tracers
  + cancellation fields to the flip/cancellation budget (scales DOWN with the velocity/gradient, so it is far
  smaller on a physical field than on a sharp test bump). This IS Phase 8's bar (Decision 4: per-substep
  correctness, not bit-identity — "the C port sees the same chaotic Allreduce-order divergence").

- **[exch-closure-gating] One `_exch(field, kind)` closure threads every exchange; `halo_ctx=None` ⇒ the
  identity ⇒ byte-identical `v1.0`.** `step` builds `_exch = halo_ctx.exchange` (sharded) or `lambda f,k: f`
  (dense), inserts `field = _exch(field, kind)` after each producing kernel (the `OCEAN_SCHEDULE` posts), and
  passes `exch=_exch` into the fused kernels that split (`visc_filt_bidiff` exch `Uc/Vc`; `momentum_adv_scalar`
  exch `un_u/un_v`; `advect_one_fct` exch `fct_LO`+`tr_xy`, `zalesak_limit` exch `fct_plus/minus`). The
  `None`→identity makes every insertion a structural no-op ⇒ the 483-test single-device suite stays GREEN
  (dump gates byte-identical). Over-exchanging is harmless (refreshing an unread halo is a no-op), so insert
  the WHOLE schedule and let the per-field N-vs-1 diagnostic flag any genuinely-missing one.

- **[⚠️compute-node-not-login] Run every multi-minute `shard_map` compile via `sbatch` on a COMPUTE node,
  NOT the login node.** The full assembled step under `shard_map` is a ~2 min compile + GBs of RAM; iterating
  it on the shared login node (`levante0`, ~40 users, RAM-limited, one-CPU-JAX-process) is antisocial and can
  be killed. Only the lightweight host-side numpy checks (stencil/connectivity audits) belong on login. The
  slower `sbatch` debug cycle (queue + run) is the correct cost; batch several diagnostics into one job.

## Phase 8 — sharding (Task S.7 part 3 — GM/Redi forced-path exchanges)

- **[🎯GM-needs-5-exchanges-fer_gamma-is-the-trap] The GM/Redi chain needs only FIVE halo exchanges, and
  `fer_gamma` (the streamfunction) is the easy-to-miss one — the Kokkos `SYNC_MAP` row 1b caught what the
  plan's "likely only fer_uv/slope_tapered/Ki" underestimated.** The C/Kokkos exchanges ~10 GM intermediates
  (it computes per-node fields over `myDim` only); the JAX redundant-compute model needs only the fields a
  downstream kernel reads at the HALO of an entity whose value is INCOMPLETE there: **`fer_gamma`** (nod,
  INTRA — before `fer_gamma2vel`), **`fer_uv`** (elem), **`slope_tapered`**/**`Ki`** (nod), all in
  `gm.gm_diagnostics`, + **`fer_w`** (nod) in `step.py`'s bolus wrap. The trap is `fer_gamma`: `fer_gamma2vel`
  GATHERS it at the element's 3 vertices, and a boundary OWNED element has HALO-node vertices (S.1 redundant
  element ownership), whose `fer_gamma` is incomplete (its per-node TDMA RHS reads the element→node SCATTER
  `sigma_xy`, incomplete on the halo). So the owned element's `fer_uv` is wrong unless `fer_gamma`'s halo is
  refreshed BEFORE the gather. `sigma_xy`/`neutral_slope`/`fer_K`/`fer_C` need NO exchange (per-node maps,
  read per-NODE downstream — owned-complete). **READ THE REFERENCE MAP FIRST** (user hard-rule #2): the plan's
  per-field guess missed `fer_gamma`; the `SYNC_MAP` row had it as the one explicit "re-push" (L30).

- **[🎯Redi-tr_xy/tr_z-auto-complete-in-JAX] The Redi diffusion (`gm_redi`) needs NO internal exchange,
  unlike the C.** The C exchanges `tr_xy` (elem) inside `diff_ver` and `tr_z` (nod) inside `diff_hor`
  (`SYNC_MAP` §6) because it builds them over `myDim` only. In JAX both are recomputed per call from
  halo-complete `T_old` over the FULL local extent (`tr_xy` = per-element ∇T_old, `tr_z` = per-node ∂z T_old),
  so they are auto-complete — the edge loop's owned-node output is correct GIVEN `slope_tapered`/`Ki` are
  exchanged (read at halo edge endpoints). The "JAX needs fewer exchanges than the C" rule again: a
  recomputed-from-complete-inputs intermediate never needs its own exchange; only the persistent
  scatter-results read at the halo do.

- **[🎯per-kernel-gm-gate-is-BIT-EXACT] The per-kernel GM-exchange gate (`run_gm_diag_sharded`, the S.4
  scatter-gate analogue) matches single-device to EXACTLY 0.0 on owned — definitively proving the exchanges
  before the noisy FCT.** Running `gm_diagnostics` alone under `shard_map` (npes=2) and diffing `fer_uv`/
  `slope_tapered`/`Ki` on owned gave `max|Δ|=0.000e+00` (bit-exact, not just ~1e-9): each owned node/elem's
  GM output is the same scatter terms in the same order as the dense, and the exchanges only touch the halo.
  This ISOLATES the GM exchange correctness from the FCT tracer floor — so when the full GM step then matched
  every clean field to MACHINE PRECISION (uv 2e-16, w 7e-17, d_eta 3e-16, Kv/density tiny) and only T/S were
  elevated (T≈8.6e-3, S≈3.9e-3), it was PROVABLY the upwind-flip floor (GM-diag bit-exact ⇒ the bolus + Redi
  inputs are correct), not a missing exchange. Build the per-kernel gate when a composite (GM/KPP/ice) feeds
  the FCT — it discriminates "missing exchange" (would be O(1) on owned boundary) from "flip floor" cleanly.

- **[GM-FCT-floor-larger-on-PHC-IC] The GM+PHC-IC FCT flip floor (T≈8.6e-3) is LARGER than the part-2
  sharp-bump (~1e-3) — realistic fronts + the bolus-augmented advecting velocity make more upwind flips.**
  The bolus `uv_adv = uv + fer_uv` carries `fer_uv`'s ~1e-12 scatter reassociation into the FCT, and the real
  PHC IC has sharper tracer gradients (thermocline, western-boundary currents) than the test bump — so the
  flip floor scales UP with gradient × velocity. T > S (8.6e-3 vs 3.9e-3) because T's gradients are sharper.
  Set the FCT-tracer budget per-config (sharp-bump 5e-3, GM/PHC-IC 2e-2); it is climate-close, not a bug
  (Decision 4). The non-FCT/clean fields stay at the machine-precision floor regardless — gate THEM tightly.

- **[GM-needs-stratified-state] Gate GM on the REAL PHC IC (stratified), NOT a depth-uniform perturbed-rest
  state — the latter degenerates (N²≈0 ⇒ the ODM95 slope taper collapses, the slopes blow up).** GM is purely
  diagnostic (no surface forcing, no reductions), so it gates WITHOUT the forced path — but it needs genuine
  vertical stratification or `compute_neutral_slope`'s `denom=max(bv0+bv1, eps²)` floors to `eps²` and the
  `sigma_xy·(2g/ρ₀/eps²)` slopes explode. The cached `phc_initial_state` (PHC IC) is the right state; it
  isolates the GM exchanges from the forcing/reduction wiring (which KPP/ice need).

## Phase 8 — sharding (Task S.7 part 3 — reductions routing + the forced-path forcing fold)

- **[reduction-threading-is-pure-plumbing] Routing the `_area_mean` balances through `owned_mask`/`axis_name`
  is a 5-file thread with a `None` default => byte-identical `v1.0`.** The S.5 `global_sum` helper already
  existed; S.7-part-3 threads `owned_mask=None, axis_name=None` (keyword-only) down the call chain
  `step.py -> compute_surface_fluxes / ice_surface_step -> sss_runoff_fluxes / ice_oce_fluxes -> _area_mean`.
  `owned_mask=None` keeps the `if owned_mask is None: return jnp.sum(x*area)/ocean_area` branch (the EXACT v1.0
  graph - the 9 single-device `sss` tests stay green). `step.py` derives `(_red_mask, _red_axis)` from
  `halo_ctx` (`owned_mask["nod"]`, `"p"`) or `(None, None)` when dense. The sharded owned-sum + `psum` matches
  single-device on owned to ~1e-12. The `_area_mean` subtracts a GLOBAL scalar mean, so each owned node's
  balanced flux is `local_value - global_mean` = correct (local value owned-complete, mean `psum`'d) - no
  per-node halo issue.

- **[fold-the-forcing-as-a-sharded-input-NOT-closed-over] On the sharded FORCED path the `StepForcing`/
  `ForcingStatic` MUST be folded to `[P*Lmax]` `shard_map` inputs - closing over the `[P, Lmax]` partitioned
  forcing REPLICATES it (every device sees all ranks' forcing).** `run_step_sharded` previously passed
  `step_forcing`/`forcing_static` as Python closures into the body; that is correct only at `npes==1`. For
  `npes>=2`, `_fold_forcing` folds each NamedTuple field `[P, Lmax_nod, ...] -> [P*Lmax_nod, ...]` (spec
  `'p'`), EXCEPT the 0-d scalar `ocean_area` which stays replicated (`PartitionSpec()`, it becomes a `psum`),
  and passes them as varargs through `shard_map`'s `in_specs` (a same-typed NamedTuple-of-`PartitionSpec` -
  JAX accepts nested-pytree specs). `forc=()` when `step_forcing is None` => the no-forcing pi/GM path traces
  EXACTLY as before (the GM gate stayed byte-identical). The partition helpers `partition_step_forcing`/
  `partition_forcing_static` (S.2b) produce the `[P, Lmax]` form; `_fold_forcing` is the device-placement step.

## Phase 8 — sharding (Task S.7 part 3 — KPP forced-path exchanges)

- **[🎯KPP-smoother-must-exchange-PER-SWEEP] The KPP 3-sweep `blmc` smoother needs a halo refresh BEFORE
  EVERY sweep, not just once — each sweep is an element->node SCATTER, so its halo is incomplete for the
  next.** `eos.smooth_nod3D(arr, n_smooth, exch)` exchanges `arr` at the start of each of its `n` sweeps: the
  first refresh fixes the INCOMPLETE input (`blmc` is uvnode-derived: `ri_iwmix(uvnode)` where `uvnode` is the
  element->node scatter `compute_vel_nodes`), the later refreshes fix the inter-sweep scatter incompleteness
  (the sweep reads `arr` at the element's HALO vertices). Mirrors the C's "the smoother does its own internal
  exchanges" (`SYNC_MAP` M2.3). The single-sweep `bvfreq` smoother (substep 1) passes `exch=None` — its input
  is a halo-complete per-node T/S map, so one sweep is correct unrefreshed. **Proof:** `Kv` (the smoother
  output) matched single-device on owned to **2.4e-14** (machine precision), npes=2.

- **[KPP-2nd-exchange-viscA-before-the-Av-gather] After `smooth_blmc`+combine, refresh the node `viscA` BEFORE
  the node->elem `Av` average.** `_node_to_elem_visc` GATHERS `viscA` at the element's 3 vertices (HALO nodes
  for a boundary OWNED element), but `viscA = max(viscA, smoothed blmcM)` is still incomplete on the halo
  (the smoother's final halo is incomplete). The second `SYNC_MAP` KPP exchange point. `Kv` (=combined
  `diffKt`) is refreshed by `step.py`'s post-mixing `Kv` exchange (read per-NODE downstream), so it needs no
  in-kernel exchange. **Proof:** `Av` matched on owned to **9.1e-15**, npes=2.

- **[🎯KPP-needs-FEWER-than-the-C-uvnode/sw_alpha-auto-complete] KPP's per-node-COLUMN kernels are
  auto-complete, so only the 2 horizontal ops (smoother + `Av` gather) need exchanges — NOT the C's `uvnode`/
  `sw_alpha`/`sw_beta`/`dbsfc` pre-exchanges.** `ri_iwmix` (shear Ri), `prestep` (ustar/Bo), `bldepth` (the OBL
  search) and `blmix` are all per-node-COLUMN (they read `uvnode`/forcing at the node's own column, vertically)
  -> their OWNED outputs are complete from the OWNED (scatter-complete) `uvnode`, with no horizontal
  neighbour read. `sw_alpha`/`sw_beta`/`dbsfc` are per-node maps of halo-complete T/S -> auto-complete. The C
  exchanges all of them because it computes per-node over `myDim` only; JAX computes over the full extent. The
  forced-path inputs (`heat_flux`/`water_flux`/`stress_node_surf`) are per-node maps of the (folded,
  halo-complete) forcing + the `_area_mean`-balanced global scalar -> complete on owned.

- **[KPP-forced-compile-is-heavy] The forced KPP step under `shard_map` is a ~17 min CPU compile — the most
  collectives of any step (9 `blmc`-smoother `all_gather`s + ~18 ocean exchanges + the CG + the `psum`
  reductions).** Budget the `sbatch` time accordingly (`--time=00:30:00`) and split the npes==1 byte-id +
  npes==2 owned gates so a failure is localized. The npes==1 byte-identity is the proof the whole forced
  machinery (forcing fold + reductions + KPP exchanges + the smoother `exch`) collapses to `v1.0`; the npes==2
  `Kv`/`Av` machine-precision match is the proof the exchanges are correct on real shards.

## Phase 8 — sharding (Task S.7 part 3 — ice forced-path exchanges + the multi-step scan)

- **[🎯collective-in-CHECKPOINTED-scan-lowers] An `all_gather` (the `u_ice/v_ice` halo exchange) inside
  `jax.checkpoint` inside `lax.scan` inside `shard_map` (`check_vma=False`) LOWERS and runs — the hardest
  collective placement in the port, validated by the ice npes==1 byte-id.** The EVP momentum subcycle is a
  120-step `lax.scan` with a `jax.checkpoint`'d body (Phase-6 backward-memory cap); the sharded port adds a
  per-subcycle `u_ice/v_ice` `exch` INSIDE that body (each subcycle's `velocity_update` is a per-node update
  of the element→node SCATTER `u_rhs`/`v_rhs`, incomplete on the halo, and the next subcycle's `stress_tensor`
  reads `u_ice` at the element's HALO vertices). This extends the S.6 result (collective in a `while_loop`
  inside `custom_linear_solve`) to a CHECKPOINTED scan — the forward pass lowers cleanly (the checkpoint only
  affects the backward recompute, S.8). The ice FCT's `_solve_high_order` per-iteration `dvalues` refresh +
  the `a_l/m_l/ms_l` low-order + the `icepplus/icepminus` limiter splits are the same per-sweep idiom as the
  KPP smoother. **Result:** every ICE prognostic field (`a_ice`/`m_ice`/`m_snow`/`u_ice`/`v_ice`/`sigma`)
  matched single-device on owned to **0.0 bit-exact** (npes==2) — the EVP in-scan + FCT split exchanges are
  correct.

- **[🎯exchange-before-the-CONSUMER-not-at-step-end] A field read by a node→elem GATHER must be halo-refreshed
  BEFORE that gather, not at the end of the step.** The bug the npes==2 ice gate caught: `uv`≈7e-4 on owned
  (a CLEAN field) while EVERY ice field was bit-exact. `ice_oce_fluxes_mom`'s `stress_surf` is a node→elem
  gather of the blended node stress `sns`, which reads the FCT-derived `a_ice` at the element's HALO vertices
  (a boundary OWNED element) — but the `a_ice` exchange was placed at step-END (for the next step's EVP), so
  the gather read INCOMPLETE-halo `a_ice` ⇒ wrong OWNED `stress_surf` ⇒ wrong ocean `uv`. Fix: exchange
  `a_ice` RIGHT AFTER thermo, before `ice_oce_fluxes_mom`. The lesson generalizes the S.4 "who reads this at
  the halo?" rule across the ice→ocean SEAM: an ice OUTPUT consumed by an ocean kernel's gather needs its halo
  fresh at the consumer, and a single end-of-step refresh is too late if an earlier consumer gathers it.

- **[ice-bit-exact-ocean-amplifies-localizes-the-bug] When the per-field diagnostic shows the ICE fields
  bit-exact (0.0) and only the OCEAN fields elevated + ordered by coupling depth, the gap is in an ice→ocean
  OUTPUT (a surface BC), not an ice-internal exchange.** The breakdown — ice fields not even printed (= 0.0),
  ocean `uv` 7e-4 → `d_eta` 1e-5 → `w` 6e-8 (descending by how deep in the coupling chain) — immediately
  pointed at `stress_surf` (the ice momentum BC, fed to the ocean `impl_vert_visc`), not the EVP/FCT. Read the
  per-field ordering as a dependency graph: the SHALLOWEST elevated field (closest to the gap) is the suspect.

- **[🎯global-boundary_node-not-local] The EVP coastal BC needs the GLOBAL `boundary_node` partitioned in —
  the local-mesh recompute mis-flags partition-boundary nodes as coastal.** `boundary_node_mask` counts
  boundary edges (`edge_tri[:,1]==-1`); on a device's LOCAL mesh a partition-boundary edge has its off-rank
  element unmappable (`-1`), so an interior node gets mis-detected as coastal and its `u_ice` forced to 0 —
  diverging from single-device. Compute the mask on the dense mesh, `_shard_along_axis` it, and thread it
  through `run_step_sharded(boundary_node_p=…)` → `step(boundary_node=…)` → `ice_surface_step` → `evp_dynamics`
  (the C uses `partit->myList_edge2D`, `SYNC_MAP` M4.3b). The dense step derives it from the full mesh itself,
  so only the SHARDED side passes it.

- **[🎯free-running-multistep-decorrelates-use-TEACHER-FORCING] A free-running N-step N-vs-1 compare is NOT a
  tight gate — the step-1 FCT flip floor amplifies chaotically through the coupled system within a few steps;
  gate per-step with TEACHER-FORCING instead.** A 2-step OCEAN compare showed the fields ordered by coupling
  depth: `uvnode` 2.6e-17 → `bvfreq` 2.9e-10 → `density` 9.4e-7 → `uv` 1.1e-5 → `Kv`/`Av` 0.1 → `ssh_rhs` 67 —
  the ~5e-6 step-1 tracer flip floor propagating density→PGF→momentum→(PP-mixing + `mo_convect` binary
  flips)→SSH, exactly Decision 4's chaotic divergence, visible at just 2 steps. So: (a) gate the multi-step
  SCAN MECHANISM by "lowers + runs + FINITE + physically bounded" (the `run_steps_sharded` collective-in-scan
  works); (b) gate PER-STEP CORRECTNESS by teacher-forcing — each sharded step reads the SINGLE-DEVICE's
  previous state (partitioned), so the only N-vs-1 difference is the within-step reassociation (clean except
  FCT). A threading bug shows as a CLEAN field diverging under teacher-forcing; chaos cannot. `T_old`/`S_old`
  (the AB2 histories of FCT tracers) are FCT-class — add them to the climate-close set.

## Phase 8 — sharding (Task S.8 — the AD gradient gate)

- **[🎯the-sharded-REVERSE-pass-exposes-masked-NaN-traps-the-dense-XLA-folds] The forward of the
  sharded model is N-vs-1 correct (S.7), but `jax.grad` of it NaN'd — because the sharded BACKWARD
  does NOT fold the `0·inf` / `0·(±inf)` that single-device XLA silently folds.** A masked lane that
  carries an `inf` forward intermediate (so the forward `where`-mask hides it — the output is finite)
  poisons the backward: the cotangent into the masked branch is `0`, but `d/d(input)` of the inf-producing
  op is `±inf`, and `0·(±inf)=NaN`. `shard_map(check_vma=False)` + the manual-mode graph keeps that NaN
  where the single-device graph constant-folds the structural zero. This is the **masked-NaN rule on the
  device-pad axis** the plan flagged — a NEW masked axis the Phase-3/5/6 discipline must cover. **7 guards
  across 5 kernels**, ALL forward-byte-identical (the inf lanes were always masked — the 2-yr v1.0 run + 123
  single-device tests prove no live output changed):
  - **`pp.py`** (PP `pp_mixing`): `dz_inv = 1/dz`, `dz==0` at the `Zp=concat([Z,Z[-1:]])` duplicated-tail
    interface ⇒ `shear = 0·inf=NaN` backward. Guard the divisor.
  - **`momentum.py`** (`impl_vert_visc`): `Av/dZ_up` with `dZ_up==0` (same `Zp` tail) and `Av==0` (masked)
    ⇒ `0/0=NaN`. Guard `dZ_up`/`dZ_dn`.
  - **`tracer_adv.py`** (ocean FCT `zalesak_limit`) + **`ice_adv.py`** (ice FCT): `segment_max`/`segment_min`
    return their identity **`±inf`** on **empty pad-node segments** ⇒ `fct_ttf_max/min = ±inf` ⇒
    `0·(−fct_ttf/flux²)=NaN` backward. Clamp to finite on non-wet lanes.
  - **`kpp.py`** (`bldepth` + `blmix`): three `(hbl+zk)/(zk−zk1)` and `…/dth_kn` interpolations whose
    layer-spacing divisor is `0` on pad / degenerate-`kbl` nodes ⇒ `inf` ⇒ `0·inf=NaN`. Guard the divisors.
  `tracer_diff.py`/`kpp.py`(dz)/`eos.py`(zdiff)/`ice_thermo.py` ALREADY had these guards (their authors hit
  the same trap in single-device AD — the docstrings cite it); pp/momentum/the-FCTs/kpp-OBL were the gaps
  the device-pad backward newly exposed. **Lesson: every `1/<geometry-that-can-be-0>` and every
  `segment_min/max`/`±inf`-sentinel reduction is a masked-NaN trap unless the divisor is guarded BEFORE the
  divide / the `±inf` is clamped — a forward `where`-mask is NOT enough (it stops the forward, not the
  `0·inf` backward).**

- **[🎯debug-method: jax_debug_nans + a cheap focused probe, iterate; a FORCED probe pre-clears the heavy
  gate] A scalar `d/d(a_ver)` grad under `jax_debug_nans` (npes=2, ~1 min) pinpoints each trap by source
  line; fix, re-run, repeat.** `debug_nans` halts at the FIRST NaN in execution order (incl. harmless masked
  ones), so it walks the traps one per run (pp → momentum → ocean-FCT here). A separate `d/d(T0)` probe
  reaches EVERY kernel (EOS→PGF→KPP→momentum→FCT→ice), catching what the `a_ver` probe (which starts at the
  mixing) misses; the FORCED `d/d(T0)` probe (assembled KPP+GM+ice, ~20 min) found the KPP-OBL traps and then
  confirmed the **ice-EVP 120-subcycle `jax.checkpoint`'d scan backward runs FINITE** — all far cheaper than
  discovering NaNs inside the full forced gate. Proactive grep (`Zp=concat`, `segment_max/min`, unguarded
  `1.0/`) batches siblings (found `kpp:blmix`/`ice_adv` before their probe iteration).

- **[CG-transpose-backward-runs-sharded-CLEAN] The CG `custom_linear_solve` `transpose_solve` backward is
  AD-correct under `shard_map` — isolated probe: `grad_b 0.5‖solve_ssh(b,halo)‖²` is finite (max 7e-11), the
  matvec-only control finite too.** So the implicit-diff transpose (the S.6 forward's reverse-mode) carries
  through sharded; the `a_ver` NaN was NOT the CG (it was upstream `impl_vert_visc` + downstream FCT). And the
  **closure-grad of a REPLICATED param** (the `params` pytree closed over `run_step_sharded`'s `shard_map`)
  correctly `psum`s its cotangent (toy probe rel 0.0 with the real `jax.sharding.Mesh` API; the gate: `d/d(k_ver)`
  matches single-device to **3.75e-8**) — Decision 6's "`psum` transpose = `psum`" holds. ⚠️ `jax.make_mesh`
  (the newer explicit-sharding API) breaks closure-grad of a replicated scalar ("device assignment … not
  equal to mesh size"); the older `jax.sharding.Mesh` (what `halo.device_mesh` uses) works.

- **[🎯gradient-gate-is-FIELD-APPROPRIATE — the gradient analog of the forward Decision-4 gate] A sharded
  param/field gradient matches single-device to the floor of the PATH it traverses, not a uniform tol.**
  `k_ver` → CLEAN tracer vertical DIFFUSION ⇒ machine floor (rel 3.75e-8); `a_ver` → the FCT tracer
  ADVECTION (via `uv`) ⇒ the upwind-flip floor ON THE GRADIENT (rel 4e-4, and its gradient is tiny ~3e-8 so
  the absolute reassociation dominates the rel — within the dense path's own FD accuracy, `test_grad_flows_through_cg`);
  `T0`/`k_gm` likewise FCT-influenced. The **T0-field grad reconstruction** `Bᵀ(g_p)` (scatter-add the sharded
  cotangent over each global node's owner-interior + halo copies = the `all_gather` transpose) matches dense
  to **max |Δ|=7.4e-8, median ~1e-22** (the reverse-exchange AD is exact; the bulk is machine-precision, a few
  near-flip nodes ride the FCT floor). ⚠️ Gate the T0 reconstruction on the **ABS** diff, not rel — the rel
  blows up (1e4) at nodes where the dense grad ≈ 0 (a meaningless near-zero divide, not an error). The
  masked-NaN-across-devices check: `d/d(T0)` is FINITE everywhere (halo/pad/below-bottom), exactly 0 on
  dry/pad lanes, nonzero on owned-wet.

- **[🎯grad-of-a-jax.checkpoint'd-scan-under-shard_map-needs-jax.jit-AROUND-the-shard_map] The
  multi-step gradient (`run_steps_sharded`, a `jax.checkpoint`'d `lax.scan` under `shard_map`) raised
  `NotImplementedError: Eager evaluation of closed_call inside a shard_map isn't yet supported` — fixed
  by wrapping the shard_map-decorated body in `jax.jit`.** The 1-step `run_step_sharded` grad (param +
  T0) lowers WITHOUT a jit (no scan ⇒ no checkpoint ⇒ no `closed_call`); but `jax.checkpoint` emits a
  `closed_call` primitive, and JAX 0.10's reverse pass cannot eagerly evaluate a `closed_call` *inside* a
  `shard_map` unless that shard_map is under a `jax.jit` trace (the error message prescribes exactly this).
  The FORWARD lowered fine without the jit (the S.7p3 multistep gate), so this is a BACKWARD-only
  requirement. The fix is forward-transparent (jit is semantically identity ⇒ the npes==1 byte-identity +
  the forward gate are unaffected). **Lesson: when a `shard_map` body contains `jax.checkpoint` (or any
  `closed_call`-emitting primitive — custom_vjp, custom_call), `jax.jit` the shard_map before taking its
  gradient.** The 2-step `d/d(k_ver)` is then finite (+3.2e-6); a free-running multi-step compare still
  decorrelates chaotically (Decision 4), so this gates the scan-backward MECHANISM, not a tight dense match.

- **[🎯S.9 — the model runs CORRECTLY on real A100s; byte-identity is a CPU property, and the EVP stress is
  a VP-kink diagnostic not a prognostic] The first real-GPU run (`scripts/debug/phase8_s9_gpu.sbatch`, 4×A100)
  validated the sharded model: every PROGNOSTIC field matched single-device — ocean dynamics at the clean
  floor (uv 1.1e-9, d_eta 2.6e-11, w 2.3e-13, Kv/Av 4e-14…2e-14), FCT tracers T/S climate-close (9.7e-3/
  6.0e-3), prognostic ice u_ice/v_ice/m_ice/a_ice/m_snow 1e-7…6e-9 — and the OCEAN gradient (`jax.grad`-thru-
  `shard_map` over NCCL) matched at d/d(k_ver) rel 3.75e-8.** Two GPU truths the CPU gates didn't expose:
  **(1) byte-identity is a CPU property.** GPU XLA fuses/reorders the same arithmetic differently (a larger
  reassociation floor), so the 1-device serial-COLLAPSE worst across all State fields was **7.66e-9** (CPU is
  ~0). The CPU-calibrated `< 1e-9` byte-id asserts were physically too tight for GPU — NOT a bug. Fix:
  `_PLATFORM = jax.devices()[0].platform; _BYTE_ID_ATOL = 1e-9 if cpu else 1e-7` (the CPU branch is unchanged,
  so the single-device CI stays exactly as tight). The clean N-vs-1 owned-matches use the same platform-aware
  floor. **(2) the EVP internal stress σ11/22/12 is a NON-PROGNOSTIC VP-kink diagnostic, not gated.** σ = ζ·ε
  with ζ = ice_strength/Δ and Δ = max(√radicand, Δ_min): near-rigid ice rides the viscous-plastic yield kink
  where Δ≈Δ_min, so a ~1e-15 reassociation wiggle in the strain is multiplied by a HUGE viscosity → an O(0.5)
  branch flip in the RAW stress on a handful of near-kink elements. **The decisive tell that the physics is
  fine: the u_ice/v_ice that σ drives matches single-device to 1e-7** — the net stress DIVERGENCE (the force
  on each node) is correct, only the per-element stress branch flips at the non-smooth kink. **Lesson: gate
  the PROGNOSTIC state, not the kink diagnostic.** σ excluded from the N-vs-1 gate via `_DIAG_FIELDS` (still
  PRINTED so the floor stays visible in the log). This is the same "non-smooth diagnostic at a kink, smooth
  prognostic downstream" pattern as the FCT upwind flip (Decision 4) — the EVP yield curve is just a sharper
  kink. **(3) the FORCED gradient (the full EVP-scan backward) OOM'd on GPU** (RESOURCE_EXHAUSTED, 249 KiB
  after 2.5 h) — memory-bound, NOT a correctness failure; the OCEAN-grad pass already validates AD-thru-
  `shard_map` on the hardware. The EVP-scan backward materializes its ~120-subcycle intermediates; making the
  forced grad fit GPU memory (more aggressive `jax.checkpoint` on the EVP scan, or fewer subcycles for the
  gate) is deferred to its own task — it does not block the S.9 correctness verdict.

- **[Phase 8b B.0a — derive the ragged point-to-point halo maps from the OWNER MAP, not the C `ComStruct`]**
  The scaling fix replaces the O(P·N_local) `all_gather` halo with halo-only `lax.ragged_all_to_all`
  (confirmed in JAX 0.10.1 **with a registered transpose + jvp** — `_ragged_all_to_all_{transpose,jvp}` —
  so the gradient survives). The per-device send/recv index maps could come from the C `ComStruct`
  (`rPE`/`rlist`, `sPE`/`slist`, already parsed in `partit.py`), BUT the `Partition` has **no
  `com_edge2D`** — edges have no C communicator — whereas the existing `all_gather` `_exchange_map` derives
  ownership uniformly for nod/elem/edge from `_owner_map` (the lowest-id interior owner of each global id).
  So build the ragged maps (`shard_mesh.RaggedExchange`) from the **same `_owner_map`**: it is (a) uniform
  across all three kinds, and (b) **provably consistent with the `all_gather` oracle** (same ownership, only
  the transport differs). **Canonical ordering for `ragged_all_to_all`:** order each per-`(receiver e,
  source d)` block by **increasing halo-lane index on the receiver**, and build BOTH sides from the same
  `recv_pairs[e][d]` list → `send_sizes[d,e] == recv_sizes[e,d]` and the transported chunks align
  element-wise without any extra sorting. The forward is then a gather (`operand=field[send_idx]`) →
  `ragged_all_to_all` → scatter into halo lanes (interior+pad untouched); a host-numpy applier reproduces
  the `all_gather` exchange on every valid lane (the B.0a gate). ⚠️ An owned lane sent to several neighbours
  is gathered multiple times into `operand` — correct, because the transpose scatter-ADDs the cotangents
  back (the same additive-reverse-exchange property the `all_gather` AD relies on). ⚠️ The host builder uses
  per-halo-lane Python loops (fine to dars; vectorize for NG5's 7.4 M nodes).

- **[Phase 8b B.0c — JAX 0.10.1 `lax.ragged_all_to_all` FORWARD is correct but its reverse-mode AUTODIFF
  TRANSPOSE is WRONG (cotangent scales with device count) — wrap in `custom_vjp`]** The B.0 GPU gate
  (`scripts/debug/phase8b_b0_gpu.sbatch`, 4×A100, job 25438454) found: the halo-only `ragged_all_to_all` exchange
  matches the `all_gather` exchange **byte-identically on the forward** (all 3 kinds, npes 2 & 4 — the maps,
  the `output_offsets = recv_offsets.T` argument semantics, and the NCCL movement are all correct), **but its
  gradient is wrong by an order-unity amount that scales ~linearly with `npes`**: nod/elem/edge grad max|Δ|
  ≈ 4.3 at npes=2 and ≈ 8.0 at npes=4 (a clean ~2× doubling). Since `halo_exchange_ragged` is a composition
  of only linear ops (gather → `ragged_all_to_all` → gather-back → masked `where`) and the forward is exact,
  the culprit is **JAX's registered `_ragged_all_to_all_transpose`** — the ~linear-in-P error is the
  signature of the cotangent being SUMMED over the device axis instead of routed point-to-point. **This is
  why the AD gate exists** — it caught a silent gradient corruption before it could poison training.
  **Suggested fix (B.0d, deferred — forward scaling doesn't need it):** give `halo_exchange_ragged` a
  `jax.custom_vjp` so we control the transpose. Two backward options: (A) **reuse the proven `all_gather`
  exchange's VJP** in the backward (correct on every meaningful lane — pad-lane cotangents are inert; simple,
  but the backward still moves O(P·N_local)), or (B) a **hand-written reverse `ragged_all_to_all`** with
  swapped routing (`input_offsets=recv_offsets`, `send_sizes=recv_sizes`, `output_offsets=send_offsets.T`,
  `recv_sizes=send_sizes`) for a fully-scaling backward. Until B.0d, `use_ragged=True` is **FORWARD-ONLY
  safe** (the default `use_ragged=False` all_gather path keeps gradients correct). A forward-only scaling run
  never triggers the backward, so the bug does NOT block the scaling work — only training-at-scale with the
  ragged halo.

- **[benchmarking JAX/XLA per-step time: EXCLUDE compile or you measure the wrong thing — it can be a
  10× error]** The Phase-8b scaling bench first reported the full CORE2 model as "10× slower than Kokkos"
  (1.19 s/step vs 0.117). It was a TIMING BUG: the timed window included the **XLA compile**. Two causes:
  (1) warming up at `n=2` steps but timing `n=N` — `lax.scan` bakes the trip count into the executable, so
  different `n` ⇒ different compile ⇒ the timed call recompiled; (2) `run_steps_sharded` builds a fresh
  `shard_map` + `jax.jit` closure each call ⇒ a fresh cache key ⇒ recompile EVERY call (a one-shot call's
  wall-time is dominated by compile). The full model's graph (the 120-subcycle EVP `lax.scan` + KPP + GM) is
  far bigger than ocean-only ⇒ a far longer compile ⇒ the spurious 10×. **CORRECTED: JAX full CORE2 = 92.6
  ms/step (allgather) / 86.7 (ragged) vs Kokkos 117 — COMPARABLE / slightly faster.** Fix pattern: have the
  runner return the jitted executable (`run_steps_sharded(return_executable=True)`) so you compile ONCE then
  time a reused 2nd call; and use the **subtraction method** `per_step = (t_N − t_W)/(N − W)` over two warm
  runs (N and W steps) — the JAX analog of "omit the first W steps" (Kokkos' warmup exclusion), which cancels
  compile + per-call dispatch overhead + the AB2 first-step transient. ⚠️ ALSO benchmark the REAL workload:
  use the real PHC IC + JRA55 forcing + prognostic ice (`phc_ic.load_phc_ic` + `surface_forcing.build_surface_forcing`
  are BOTH mesh-agnostic — they interpolate the global `/pool` datasets onto any mesh), NOT synthetic constant
  forcing — the SSH-CG iteration count (the dominant comm) is state/forcing-dependent, so a degenerate state
  understates it. (Per-step cost IS forcing-value-independent, so holding the real forcing constant across the
  timing window is fine.) Decomp (CORE2 full): ocean+forcing 63%, ice/EVP 19%, KPP+GM 16% — like Kokkos's
  profile; ragged starts WINNING on the full model (~500 exchanges/step from EVP 120×2 + CG) where its
  per-exchange volume savings outweigh its per-call overhead, even single-node.

- **[multi-process / large-mesh sharding: BUILD global arrays on HOST (numpy), never `jnp` — or GPU 0 OOMs
  in SETUP before the model even runs]** dars/NG5 full-model OOM'd the GPU during setup (identical
  `1.34 GiB jit__where` for BOTH all_gather and ragged — 1.34 GiB = one full global 3-D field), single- AND
  multi-node. Root cause: the data pipeline materialized the FULL GLOBAL arrays as `jax.numpy` on the
  default device (GPU 0) BEFORE sharding — `State.rest`/`State.zeros` (`jnp.full`/`where`), the bench
  `phc_state`/`perturbed_state`, and `integrate_sharded._fold`/`folded_state`/`folded_mesh`/`folded_operator`/
  `_halo_arrays` (`jnp.asarray(...)`). `shard_mesh.partition_state` already returns host numpy, but `_fold`
  re-uploads it to GPU 0. So GPU 0 had to hold the entire global model (dars ≈ 20+ GiB) before `device_put`
  could shard it. **Fix: keep the whole pipeline HOST numpy (`np`) until a single final `jax.device_put` to
  a `NamedSharding` — which places ONLY the addressable shards per process, so GPU 0 never holds the full
  global.** The host keeps the full global numpy (fits a 512-GB node: dars ~22 GB, NG5 ~80 GB; use
  `--mem=0`); each GPU holds 1/P. This is the contained alternative to true per-subdomain loading (only
  needed if a mesh's global exceeds one node's host RAM). Lesson: in JAX, `jnp.*` runs on the default
  device — a "build then shard" pipeline silently routes the *whole global* through GPU 0; for sharded/
  multi-process data, build with `np` and shard at `device_put`. (Single-node CORE2/farc hid this — their
  globals fit one GPU; dars/NG5 are the first that don't.)

- **[host-build rewrite IMPLEMENTED + VALIDATED — the `_fold` must stay POLYMORPHIC, and the setup OOM ≠
  the model OOM]** Executed the host-build fix above (`State.zeros/rest` gained `xp=jnp|np`; `integrate_sharded._fold`
  + `folded_mesh`/`_fold_forcing`/`_halo_arrays` host-numpy; `run_steps_sharded` ALWAYS `device_put`s the
  folded inputs to a `NamedSharding`, dropping the `process_count>1` guard; bench `phc_state`/`perturbed_state`
  numpy). **The one non-obvious trap: `_fold` is differentiated THROUGH** — the S.8 IC-field gradient gate does
  `jax.grad(loss)(state_p.T)`, which folds a *tracer*. A blanket `np.asarray` in `_fold` raises
  "can't convert tracer to numpy". So `_fold` must be **polymorphic**: `a = arr if isinstance(arr, np.ndarray)
  else jnp.asarray(arr)` — concrete host arrays stay numpy (off GPU 0), tracers stay `jnp` (autodiff flows).
  The differentiated inputs in `run_steps_sharded` are CLOSED OVER the body (params/`k_ver`), not in the
  device_put'd `args`, so `device_put` of the (constant) folded inputs is grad-safe. **Validated:** the full
  CORE2 gate suite stayed GREEN on CPU fake-devices — State/partition byte-identical (68 tests), ocean sharded
  forward (npes 1/2/4), ocean grad (param/IC/FD/multistep — the multistep is the `run_steps_sharded` device_put
  path), forced assembled forward + backward (KPP+GM+ice, `_fold_forcing` + boundary_node device_put). It only
  changes WHERE arrays live, so every value is identical — exactly as the placement-only change should be.
  ⚠️ **Surprise: "host-build fixes single-node dars-4" (the prep claim) was WRONG.** The host-build DID remove
  the SETUP OOM (dars-4 now reaches XLA step compile instead of dying in the data build), but dars-4 FULL then
  OOMs on the **MODEL working set** — `hlo_rematerialization` floor 48.6 GiB/GPU at dist_4 (790k nod/GPU; the
  compiled full-step's live intermediates: EVP 120-subcycle scan + KPP + GM + CG + FCT), which exceeds even an
  80 GB A100. That is the SAME limit Kokkos hits (`SCALING_M524`: "dars/NG5 don't fit 4×A100, both start at
  2N"). **Lesson: separate the SETUP OOM (data build on GPU 0 — fixed by host-build) from the MODEL OOM (per-
  device step working set — fixed only by MORE devices / smaller shards).** dars needs 2 nodes (dist_8).

- **[the first HARD ragged win: at dars/8GPU multi-node, `ragged_all_to_all` FITS where `all_gather` OOMs]**
  dars (3.16M × nl57) FULL model (real JRA1958 + PHC IC + prognostic ice, dt=180) on **2 nodes / 8×A100**
  (dist_8, `jax.distributed`, 1 proc/node): **RAGGED runs — 0.934 s/step, peak_gpu 35.90 GiB; ALLGATHER OOMs**
  (needs a 43.34 GiB collective buffer; `hlo_rematerialization` floor 52.5 GiB vs ragged's lower working set).
  This is the FIRST place the ragged halo is not just faster but **necessary** — all_gather's O(P·N_local)
  gather volume literally doesn't fit at 8 GPU, exactly the "you copy too much data" failure mode the rewrite
  targets. (Single-node CORE2/farc could NOT show this — NVLink made all_gather's volume ~free, so ragged only
  showed a per-call-overhead penalty there; the win is fundamentally a multi-node / bandwidth-bound regime, as
  RevLog #4 predicted.) **The host↔GPU transfer is one-time** (`device_put` of the IC; `peak_gpu_after_setup =
  8.10 GiB` ≪ the old 40+ GiB build-on-GPU-0); all N steps run in ONE `jax.jit(shard_map(lax.scan(...)))` with
  the state carry resident on GPU — per-step traffic is GPU↔GPU only (the halo + `psum`). **vs Kokkos:** JAX
  dars-2N 0.934 s/step vs Kokkos M524 CUDA dars-2N **0.814** → ~15% slower (hand-tuned CUDA/MPI overlap; CORE2
  JAX was actually *faster* — the multi-node gap is XLA collective overlap). ⚠️ Confirm the Kokkos M524 dars
  level count (old `SCALING_DARS.md` says 47; the JAX mesh ran nl=57 — a ~20% vertical-work caveat on the exact
  ratio). NEXT: dars-16/32 (the JAX scaling curve) + NG5 (the headline 7.4M multi-node goal; IC cached).

- **[`jax.jit(shard_map)` + `device_put` of a *folded global* array stages it on ONE device — the NG5 wall;
  fix = `make_array_from_callback` (per-shard host slicing)]** After the host-build fix, dars scaled fine
  (dist_8/16) but **NG5 dist_16 + dist_32 OOM'd in a `jit__identity_fn` allocating ~the *full folded global*
  `[P·Lmax, nl]` (125.81 GiB at dist_32) on ONE GPU** — even though the model's own working set FIT (66.63 GiB
  at dist_32, scaled down from dist_16's 140). The culprit was the INPUT placement: `_to_global_sharded` used
  `jax.device_put(folded_global_numpy, NamedSharding)`, which routes a global-sized staging copy on a single
  device — ~56 GB for dars (fit an 80 GB A100, so it silently worked) but ~125.81 GiB for NG5 ⇒ OOM. It does
  NOT shrink with node count (`P·Lmax` ≈ global + P·halo grows with P), so more nodes can't fix it.
  **Fix: `jax.make_array_from_callback(shape, sharding, lambda idx: host_numpy[idx])`** — JAX calls the callback
  per ADDRESSABLE shard and pulls only that slice from the host numpy, so the global never lands on a device
  (CPU-verified bit-identical to `device_put`; single- and multi-process). After this, **NG5 dist_32 (8 nodes,
  32 A100) FULL model RUNS: 0.840 s/step** — vs Kokkos M524 CUDA NG5-8N **0.810** → **~3.7% slower** (the gap
  *closes* with scale: dars-2N 15% → dars-4N 8% → NG5-8N 4%; ragged halo + process-local I/O make the JAX port
  competitive with hand-tuned CUDA at 7.4 M nodes multi-node). Lesson: with manual `shard_map`, the `jit` I/O
  boundary is the *global* logical array — `device_put` of it can stage a global copy on one device; for
  big-mesh multi-process, **place via `make_array_from_callback`/`make_array_from_process_local_data`, never a
  global `device_put`.** (`integrate_sharded._to_global_sharded`.)

- **[sharded, gather-free model OUTPUT to Zarr — each GPU writes its own shard in parallel, no rank-0 gather]**
  Writing NG5 output the C/Kokkos way (gather the global field to rank 0 → one NetCDF) re-hits the
  single-device-materialization wall (the Kokkos `SCALING_NG5` "step-0 ~66 GB global gather" OOM). Instead
  (`fesom_jax/zarr_output.py`): write the **folded** `[P·Lmax_kind, …]` State to Zarr **chunked at `Lmax_kind`**
  along axis 0, so each device's shard is exactly one chunk ⇒ different processes write DISJOINT chunk files ⇒
  fully parallel, no locking, no gather (rank 0 creates the `.zarray` metadata + per-kind `gid`/`owned` index
  maps → `multihost_utils.sync_global_devices` barrier → every process writes its `arr.addressable_shards`).
  `reconstruct_global` scatters the OWNED lanes (`owned_<kind>` is True only on each entity's unique owner, so
  `owned.sum() == nod2D` exactly — no double-write) by `gid` back to a dense `[nod2D, …]` host array on read.
  **Verified: NG5 wrote 19 GB across 8 nodes, T had exactly 32 chunk files (one per GPU), `owned_nod == nod2D`
  (7,402,886).** The output analogue of the input `make_array_from_callback` fix — nothing global on one device.
  (zarr v2; `bench_forward_scaling.py --out-zarr`.) ⚠️ Reconstructing an NG5 *global* field (~8 GB) OOMs the
  *login* node's per-process cap — reconstruct on a compute node, or read chunk-wise.

## Phase 9a — zstar vertical coordinate (Task JZ.0 — scaffolding)

- **[ale/seam] `typing.NamedTuple` FORBIDS a `__new__` override (`AttributeError: Cannot overwrite
  NamedTuple attribute __new__`) — so config validation goes at the step SEAM, not construction.** The
  plan offered "a `__new__` override or factory"; the language picks for you. But the seam guard is
  actually *more faithful*: the C validates at runtime in `fesom_ale_mode_init` (`exit(1)` when
  `FESOM_ALE` is neither `linfs` nor `zstar`, `fesom_ale.c:25-30`), not at config-parse. So
  `AleConfig.validate()` is called from `step()` whenever `ale_cfg is not None` (a trace-time Python
  guard on the static arg — zero runtime cost). Verified it fires through `step_jit` too. (`ale.AleConfig`.)

- **[ale/seam] linfs is the ABSENCE of the cfg (`ale_cfg=None`), NOT `AleConfig(zstar=False)`.** The
  presence of an `AleConfig` ⇒ zstar; `zstar=False` is the *unsupported* request that raises. The two
  derived properties mirror the C's mode globals exactly: `use_virt_salt = not zstar`
  (`fesom_use_virt_salt = !fesom_ale_zstar`, `fesom_ale.c:31`) and `is_nonlinfs = 1.0 if zstar else 0.0`
  (`fesom_ale.c:32`). Threaded as a `static_argname` through `step`/`integrate`/the two sharded drivers
  (the `gm_cfg`/`kpp_cfg`/`ice_cfg` precedent); `None` vs `AleConfig()` is bit-identical (max|Δ|=0.0) at
  JZ.0 since no kernel branches on it yet — the standing `ale_cfg=None` byte-identity invariant. (Task JZ.0.)

- **[io_dump/oracle] The ALE dump is the SAME gid-keyed text format as KPP but MULTI-RANK, each rank
  dumping ONLY its OWNED rows (`myDim_nod2D`/`myDim_elem2D`, keyed by `myList_*`) — merge by gid.** So
  `read_kpp_table` generalizes verbatim to `read_gid_table` (parser unchanged; KPP aliases kept), and
  `load_ale_dump` globs all 16 ranks and scatters `out[gid-1]=row`. **Nodes are a clean disjoint
  partition** (z2_cdump: 126858 rows = 126858 unique gids, union = 1..nod2D, no dupes). **Elements
  OVERLAP on a thin boundary ring** (247199 rows → 244659 unique) **but the duplicated rows are
  BIT-IDENTICAL** (verified: distinct full-row tuples == distinct gids), so merge-by-gid is
  conflict-free; the loader asserts both invariants (`strict=True`: node full-coverage + element
  overlap bit-identity). (`fesom_ale_dump.c:38-55`; `io_dump.load_ale_dump`, Task JZ.0.)

- **[oracle] z2_cdump is COMPLETE — the JZ.0 audit worry is resolved, NO regeneration needed.** 12 tags
  × 3 steps × 16 ranks = 576 files, the full feature set. Tags + ncomp + component order (the C getter
  packing, `fesom_ale_dump.c:82-153`): `forcing`(4: water_flux, virtual_salt, relax_salt,
  real_salt_flux), `sshsolve`(2: ssh_rhs, d_eta), `hbar`(4: hbar, hbar_old, ssh_rhs_old, eta_n),
  `dhe`(1), `pgf_x`/`pgf_y`(47 layer), `Wvel`(48 iface), `hnode_new`/`hnode`/`Z_3d_n`/`helem`(47 layer),
  `zbar_3d_n`(48 iface). NG5 dist_16 mesh: nod2D=126858, elem2D=244659, nl=48. (Task JZ.0.)

- **[io_dump/verify] ⚠️ The ALE dump is DENSE to `ncomp` (full column 0..ncomp), NOT truncated to each
  node's `nlevels` like the binary Fortran dump.** `get_col` reads `arr[i*nl + c]` for c in `[0,ncomp)`
  (`fesom_ale_dump.c:69-73`). So when gating JZ.1+ thickness/geometry columns, mask per-node validity
  with the **mesh masks** (`node_layer_mask`/`node_iface_mask`) — `verify.compare_column`'s
  "truncate to record.nlevels" does NOT apply here (the C array is 0/nominal beyond bottom, included in
  the dump). (Forward note for JZ.1, found while building the reader, Task JZ.0.)

## Phase 9a — zstar vertical coordinate (Task JZ.1 — thickness machinery)

- **[ale/zstar/AD] ⚠️ `mesh.zbar_3d_n` is 0-PADDED below bottom (`dz=0` on EVERY node) — the dense-JAX
  inf factory the plan warned about.** Verified all 3140 pi nodes have ≥1 zero-`dz` lane in
  `mesh.zbar_3d_n` (a shallow node's column is `[0,-5,-10,-20,-30,0,0,…]`). So `live_geometry` must NOT
  pass the stored geometry through below bottom — it fills the non-stretch / below-bottom lanes with the
  strictly-decreasing **nominal `mesh.zbar`** (`dz>0` everywhere, verified min spacing 5 m). In the wet
  range `mesh.zbar_3d_n == zbar` (non-cavity full-cell), so the output still matches the static geometry
  where consumers read it; the below-bottom lanes (masked out in the forward) just stay finite for the
  backward. `d(zbar_3d_n)/d(hbar)` finite on every lane. (`ale.live_geometry`, Task JZ.1.)

- **[ale/zstar] `live_geometry` telescopes EXACTLY on pi (bitwise == static), ~ulp only on real
  bathymetry.** The reconstruction `zbar_3d_n[nz] = anchor + Σ_{j≥nz} hnode_stretch[j]` (a reverse
  cumsum over the stretch range, anchored at the nominal interface `min_f−2`) reproduces the C bottom→top
  recurrence `zbar[nz]=zbar[nz+1]+hnode[nz]` (`fesom_ale.c:238`) with the SAME association. Under nominal
  `hnode` the round pi depths (5,10,20,…) sum exactly ⇒ `max|Δ|=0` vs static `zbar_3d_n` AND `mesh.Z`;
  gate at ≤1e-9 for general meshes (cumsum reassociation, lesson #13 class). `Z_3d_n[nz] = zbar[nz+1] +
  hnode[nz]/2`. The `ale_cfg=None` path never calls this (it keeps the static arrays — the bitwise gate).
  (`ale.live_geometry`, Task JZ.1.)

- **[ale/zstar] Cold start (hbar=0) ⇒ the zstar init is BIT-FOR-BIT the linfs rest init (the free Z1
  degeneracy gate).** `init_thickness_zstar` writes the whole column as `(zbar[nz]−zbar[nz+1])·(1 +
  (hbar/dd)·stretch_mask)` — at `hbar=0` the factor is 1 ⇒ nominal; `eta_n=ssh_rhs_old=0`. Verified
  `hnode`/`helem` Δ=0 vs `State.rest()`. ⚠️ The JAX mesh has **no `bottom_node_thickness`/
  `bottom_elem_thickness`** field (linfs never needed it), but in full-cell those equal the nominal
  `zbar` difference, so the whole-column form needs no separate bottom field — the non-stretch +
  bottom layers are nominal by construction. (`ale.init_thickness_zstar`, `fesom_ale.c:45-100`, Task JZ.1.)

- **[ale/zstar] init `eta_n` uses the REVERSED AB weights `α·hbar_old + (1−α)·hbar` — the MIRROR of the
  per-step blend `α·hbar + (1−α)·hbar_old` (lesson #7).** At the reference `α=1`: init `eta_n=hbar_old`
  (=0 cold), per-step `eta_n=hbar`. Getting the two weights swapped is the classic landmine; the C is
  explicit (`fesom_ale.c:62-63` vs the per-step `ssh.eta_n_update`). (`ale.init_thickness_zstar`, Task JZ.1.)

- **[ale/zstar] The zstar commit REUSES the linfs `commit_thickness` (hnode:=hnode_new + full
  vertex-mean helem) — the C's `update_thickness_zstar` bottom-helem (which keeps `bottom_elem_thickness`,
  not the mean) AGREES with the full mean in FULL CELL.** The bottom layer is nominal/unstretched (only
  `nz ≤ min_f−3` stretch), and `mean(3 nominal node thicknesses) = bottom_elem_thickness` in full-cell, so
  the two differ only at ≤1 ulp (lesson #13) — and at partial cells (out of scope). The geometry-rebuild
  part of `update_thickness_zstar` is our `live_geometry` (D1); only the `hnode`/`helem` commit reuses the
  existing kernel. (`ale.commit_thickness`, `fesom_ale.c:245-264`, Task JZ.1.)

## Phase 9a — zstar vertical coordinate (Task JZ.2 — forcing flip)

- **[ice/zstar] The C already computes `evap` (bundled) AND `subli` SEPARATELY — the JAX split is
  free.** `fesom_ice_thermo.c:407-408` outputs `evap = _evap + _subli` and `subli = _subli`; the JAX
  `therm_ice_cell` had the same `evap` (line 182, open-water·(1−A)) and `subli` (line 183, sublimation·A)
  internally and just bundled them at the return. So `evaporation = evap`, `ice_sublimation = subli`,
  `bundled evap = evaporation + ice_sublimation` (verified exact, Δ=0). No new physics — only surfacing
  the two halves through `ThermoOut`/`ThermoState`/`IceStepOut`. (`ice_thermo.therm_ice_cell`, Task JZ.2.)

- **[ice/zstar] The real-salt producer is a one-line gate on `fwice` + the flooding correction
  (`use_virt_salt` static branch).** Virtual-salt (linfs): `fwice = −dhgrowth·ρice/ρwat·(rsss−Sice)/rsss`,
  `rsf=0`, flooding corrects `fw`. Real-salt (zstar): `fwice = −dhgrowth·ρice/ρwat` (UNSCALED — real
  volume change), `rsf = fwice·Sice`, flooding corrects `rsf` (`rsf −= iflice·ρice/ρwat·Sice`). Verified
  `rsf` matches the closed form exactly (Δ=0); `thdgr`/bundled-`evap` are path-independent (the growth
  physics doesn't change, only the salt bookkeeping). (`fesom_ice_thermo.c:359-404`, Task JZ.2.)

- **[ice/zstar] ⚠️ The water-flux global balancing `flux` is a SEPARATE re-derivation, NOT `−flx_fw`
  with the global mean removed.** `flux = evaporation − ice_sublimation + prec_rain + prec_snow·(1−a_ice_old)
  + runoff − thdgr·ρice/ρwat − thdgrsn·ρsno/ρwat` (`fesom_ice_coupling.c:203-209`) — different sign
  convention AND `evaporation−ice_sublimation` / `snow·(1−a_ice_old)` vs `flx_fw`'s `evap+subli` /
  `snow·(1−A)`. So the balancing needs its OWN inputs (evaporation, ice_sublimation, thdgr, **thdgrsn**,
  prec_rain, prec_snow, **a_ice_old = prev-step a_ice**, runoff), not derivable from `flx_fw`. `net =
  ⟨flux⟩` via `sss_runoff._area_mean` → `reductions.global_sum` (sharded-correct); `water_flux += net`
  (uniform). Gated `!use_virt_salt`. (`ice_coupling.fresh_water_balance_zstar`, Task JZ.2.)

- **[bc/zstar] ⚠️ The `bc_T` `sval·water_flux` term needs the POST-ADVECTION surface T, so it lands in
  the STEP (substep 15), NOT the forcing step.** The C `sval = trarr[surface]` is read AT the diffusion
  (`fesom_tracer_diff.c:292`), i.e. the post-advection+Redi `T_adv[:,0]` — the plan's hoped "start-of-step
  T from the forcing step" does NOT hold. So `bc_T = −dt·heat_flux/vcpw` is built in the forcing step, and
  `bc_T −= dt·T_adv[:,0]·water_flux` is added in `step.py` right before `impl_vert_diff` (gated `ale_cfg`).
  `bc_S` IS fully forcing-step: `dt·(virtual_salt[≡0] + relax_salt + real_salt_flux)` — **+dt, NO sval·wf
  term** (the S sign-trap, C lesson #3, `fesom_tracer_diff.c:65`). (`step.step`, `ice_step`, Task JZ.2.)

- **[ice/zstar] `use_virt_salt=True` is the universal default ⇒ every JZ.2 file stays byte-identical on
  the linfs path** (verified: `test_ice_thermo`/`test_ice_coupling`/`test_ice_step`/`test_core2_step` all
  green unchanged; the new `ThermoOut`/`IceOceFluxes`/`IceStepOut` fields are added, not reordered, so
  named access is intact and positional test calls still bind). The zstar inputs (`real_salt_flux`, the
  balancing args) are keyword-only with `None`/0 defaults — a dead branch under linfs. (Task JZ.2.)

- **[verify/zstar] ⚠️ The `forcing` ale_dump gate vs `z2_cdump` is a CONFIG-MATCHING problem, not a
  code gate — the JAX `build_surface_forcing` harness (tuned to the dt=500 dumps) does NOT reproduce the
  z2_cdump's exact step-1 inputs.** First run: `virtual_salt` matches the C **exactly** (Δ=0, the zstar
  flip), but `water_flux`/`relax_salt`/`real_salt_flux` differ by ~1e-5. The DIAGNOSTIC: `relax_salt` is
  **path-independent** (identical math in linfs/zstar) yet among the worst-matched ⇒ the gap is the
  JAX↔z2_cdump SSS/runoff/forcing-date INPUTS, NOT the zstar code. So the robust JZ.2 code gate is the
  **linfs↔zstar FLIP** (`test_forcing_flip_linfs_vs_zstar`, config-independent): same ice step, two
  `use_virt_salt` values ⇒ relax_salt **bit-identical**, virtual_salt→0, rsf 0→live. Combined with the
  existing linfs forcing dump gates (validate linfs forcing vs the C at dt=500), this transitively
  validates the zstar forcing. The direct z2_cdump match is a follow-on: localize the input mismatch at
  the worst nodes (start with the SSS-climatology interpolation timing + the step-1 forcing date), match
  the zstar reference namelist (`port2/.../zstar_reference_namelists/`). (Task JZ.2.)

- **[verify/zstar] ⚠️ The z2_cdump forcing config gap is 488 BRACKISH MARGINAL-SEA IC nodes (Baltic +
  Kara/Siberian estuaries), NOT a broad mismatch — the bulk 99.6 % matches to ~7e-9 (reduction class).**
  Decompose `relax_salt = surf_relax_S·(Ssurf − S_top) − ⟨·⟩` on the LOGIN node (host numpy only — no
  JRA/device/ice needed): both JAX and C relax are zero-mean, so `(relax_jax − relax_c)/surf ≈
  S_top_c − S_top_jax (+ const)` isolates the IC surface salinity. Result: `|Δrelax|` p50=p99=**7.2e-9**,
  p99.9=**5.0e-5** — a 488-node tail (`>1e-7`). The outliers carry PINNED fill constants (S_top=33.1175
  ×136, 33.7520 ×63 — impossible from bilinear interp ⇒ a Gauss-Seidel land-fill seed propagated across a
  connected brackish basin), geolocated in the Baltic (148) + Kara-Sea estuaries (lon 54-60/lat 69-70). So
  the JAX `phc_ic` GS-extrapolation fills these enclosed seas with an open-ocean constant where the C
  z2_cdump carries the true brackish PHC salinity (~7-8 PSU). The `virtual_salt` "Δ=0 match" is the trivial
  zstar flip (both ≡0), NOT evidence S_top matches — the real S_top check is this relax decomposition.
  **CONSEQUENCE:** z2_cdump is a TIGHT gate (reduction class) on the **config-clean subset** — gate JZ.3+
  dumps on a robust statistic (mask the 488 brackish outliers + a halo), NOT `max|Δ|`. Matching the IC
  extrapolation at marginal seas is a deep GS-fill-ordering follow-on, out of Phase-9a scope (phc_ic was
  bit-verified vs `phc_dump` at the open-ocean probes; the discrepancy is the enclosed-sea fill, which the
  open-ocean probes never exercised). (login-node `relax_salt` decomposition, Task #11 config-match probe.)

## Phase 9a — zstar vertical coordinate (Task JZ.3 — SSH plumbing)

- **[ssh/zstar/D2] The stiffness-as-function-of-state is a recomputed matvec increment, NOT a carried
  CSR — and its foundation is CONFIG-INDEPENDENTLY dump-verifiable.** The C `update_stiff_mat_ale`
  (`fesom_ssh.c:238-296`) adds, per step, the base edge-assembly with the column depth replaced by `−dhe`
  (`dhe=mean₃(hbar−hbar_old)`, `fesom_step.c:216-227`). It telescopes: `Σ dhe ≡ mean₃(hbar−hbar_init)`,
  so at cold start (`hbar_init=0`) the live matrix is `A_base + ΔA(−mean₃(st.hbar))`, recomputed inside
  the `custom_linear_solve` matvec from the carried `hbar` — no cumulative CSR, no new State field
  (D2). `ΔA` is the **same antisymmetric edge→node scatter** as `compute_ssh_rhs` with the "velocity"
  replaced by the **element gradient of the iterate** `x` (`∂ₓx=Σ_k ∂N_k/∂x·x[node_k]`), so it is linear
  & symmetric (a weighted Laplacian `div(−mean₃(hbar)·grad)`) ⇒ `custom_linear_solve(symmetric=True)`
  still holds; the closure makes implicit-diff propagate into `A` via `hbar`, not just the rhs. **The C
  dump proves the telescoping for free** (login-node, NO JAX forcing ⇒ dodges the config gap): the
  `dhe` tag ≡ `mean₃(hbar−hbar_old)` recomputed from the `hbar` tag to **Δ=0** at all 3 steps, and
  `Σ_{s=1..3} dhe_s ≡ mean₃(hbar_3)` to **1.7e-16** (hbar grows 0.35→0.68 m, real signal). Preconditioner
  stays the frozen base (lesson #11). (`ssh.stiff_increment_matvec`, Task JZ.3.)

- **[ssh/zstar] The wf tail lands in BOTH `compute_ssh_rhs` (substep 8) and `compute_hbar` (substep 11),
  with different signs of the same `−wf·areasvol[:,0]`.** `compute_ssh_rhs`: `+= −α·wf·areasvol[n,0]`
  (`fesom_ssh.c:413-421`). `compute_hbar`: `ssh_rhs_old −= wf·areasvol[n,0]` **before** the hbar update,
  so the wf-modified `ssh_rhs_old` is BOTH what hbar consumes AND what next step reads via `(1−α)·ssh_rhs_old`
  (`fesom_momentum.c:839-846`). The inner transport divergence is the bare `uv` (no wf) — add the tail at
  the call site, not inside the inner `compute_ssh_rhs`. Both arms are non-cavity-only (cavity unported).
  (`ssh.compute_ssh_rhs`/`compute_hbar`, Task JZ.3.)

- **[verify/ssh] ⚠️ Testing the wf tail by differencing two `compute_ssh_rhs`/`compute_hbar` calls
  CATASTROPHICALLY CANCELS — the ssh_rhs base is a near-cancelling ~1e6 scatter (ULP ~1e-9), so
  `(zstar − linfs) − want` is ~1.5e-8, not 0.** The base `ssh_rhs_old` carries the `dx·helem~1e7`-amplified
  cancellation floor (ssh/rhs lesson); adding the ~1e3 wf tail to a ~1e6 base then subtracting the base
  recovers the tail with only ~8 digits. Fix: probe the tail at **`uv=0`** (the transport divergence is
  exactly 0 ⇒ the tail IS the whole field ⇒ bit-exact `<1e-18`), and check additivity/gating separately
  via the `water_flux=None` byte-identity on a real `uv≠0` base. Same "don't difference two large
  near-equal fields" discipline as the ssh_rhs gate. (`test_ale_zstar.py`, Task JZ.3.)

## Phase 9a — zstar vertical coordinate (Task JZ.4 — vert_vel distribute)

- **[ale/zstar] The zstar Wvel correction is the VERTICALLY-INTEGRATED `(zbar_3d_n[nz]−dd1)·dd/dt`, NOT
  the per-layer `h·dd/dt` — and the stretch range is exactly the `_stretch_mask`.** Per non-cavity node
  (`fesom_ale.c:169-201`): `dd=(hbar−hbar_old)/(zbar_3d_n[0]−dd1)` with `dd1=zbar_3d_n[min_f−2]` (the
  first non-stretch interface), then over `nz < min_f−2` (the SAME `_stretch_mask` as JZ.1):
  `w[nz] −= (zbar_3d_n[nz]−dd1)·dd/dt` and `hnode_new[nz] = hnode[nz] + (zbar_3d_n[nz]−zbar_3d_n[nz+1])·dd`.
  The `(zbar_3d_n[nz]−dd1)` factor IS the depth-from-anchor integral (bottom→top Σdh/dt), so it grows
  toward the surface — a per-layer `h·dd/dt` would be wrong. The surface freshwater BC `w[0] −= wf` is
  SEPARATE (applied unconditionally on non-cavity, `fesom_ale.c:189`, on top of any stretch correction
  at nz=0). Uses the **pre-commit** live geometry `live_geometry(st.hnode)` (the carried thickness; the
  commit is substep 16) + the **post-`compute_hbar`** `hbar`/`hbar_old`. Cold start `hbar=hbar_old ⇒ dd=0`
  ⇒ w unchanged, `hnode_new=hnode`. (`ale.vert_vel_zstar_distribute`, Task JZ.4.)

- **[step/zstar] The dual-geometry (lesson #6) needs NO un-hoist — just OVERRIDE `hnode_new` after
  vert_vel.** The hoisted `hnode_new = thickness_linfs(st.hnode) = st.hnode` (substep 2) is exactly the
  OLD committed thickness the GM coefficient block must read (`fesom_step.c`: the C's `hnode_new` still
  holds the previous commit there). Reassigning `hnode_new` at substep 13 (after `vert_vel_zstar_distribute`)
  leaves GM's already-executed read untouched (Python value semantics) and feeds the NEW thickness to the
  substep-15 tracers/Redi/impl-diff (which take BOTH `st.hnode` for QR4C and `hnode_new` for the
  flux-limited/diffusion pieces) + the substep-16 commit. So the plan's "un-hoist" is a no-op: the single
  override gives the C's exact dual-geometry. linfs ⇒ the block is skipped ⇒ byte-identical.
  (`step.step`, Task JZ.4.)

## Phase 9a — zstar vertical coordinate (Task JZ.5 — Shchepetkin PGF)

- **[pgf/zstar] The C's running vertical integral `int_dp += aux` IS a cumsum — vectorize as
  `pgf[k] = cumsum(aux)[k] − ½·aux[k]`.** The C writes `pgf[surf]=½aux; int_dp=aux`, then
  `pgf[k]=int_dp+½aux; int_dp+=aux` (`fesom_eos.c:419-496`). Telescoping: `pgf[k] = Σ_{j<k}aux_j +
  ½aux_k = cumsum_incl(aux)[k] − ½aux_k`. Since `aux` is masked to 0 above the surface and below the
  bottom, the full-column cumsum equals the C's `[ule..nle]` integral exactly. So the whole
  surface→bottom sequential dependency collapses to one `jnp.cumsum` — no scan. (`pgf.pressure_force_shchepetkin`,
  Task JZ.5.)

- **[pgf/zstar] The 3 vertical stencils (forward/centered/backward) are STATIC case masks from the
  integer level arrays; compute all three everywhere, then `where`-select.** Surface→forward `(k,k+1,k+2)`
  where `k==ulevels[e]−1 AND k==ulevels_nod2D[node]−1`; bottom→backward `(k−2,k−1,k)` where
  `k==nlevels[e]−2 AND k==nlevels_nod2D[node]−2`; centered `(k−1,k,k+1)` else. Bottom wins the
  single-mid-layer (`nlevels==2`) overlap (the C's block order; that case is C UB in the backward
  stencil anyway ⇒ gate tests on `nlevels≥3`). Edge-padded shifts + the masked-NaN rule (**safe
  denominators on every `drho_dz` divide** — `dx10`, `dx20·dx21·dx10`) keep the overridden/below-bottom
  lanes AD-finite; the live `Z_3d_n` is strictly decreasing so REAL denominators are nonzero — the guard
  is only for the padded lanes. (`pgf._drho_dz`/`pressure_force_shchepetkin`, Task JZ.5.)

- **[pgf/zstar] Two depth fields, don't conflate: the ELEMENT `Z_n` (from `helem`, static bottom
  anchor) sets the evaluation depth; the NODE `Z_3d_n` (live) sets the stencil points.** `drho_dz` is
  the quadratic through the node's `(Z_3d_n, ρ)` triplet, EVALUATED at the element mid-depth `Z_n[k]`
  (`(Z_n−Z0)+(Z_n−Zm)`). `Z_n` is built bottom→top from `helem` anchored at the **static** `zbar[nlevels−1]`
  (the C reads static depth there — mirror, don't "fix" to live). `Z_n = reverse_cumsum(helem) + zbar_bot`,
  `Z_n[k]=zbar_n[k+1]+½helem[k]`. (`pgf.pressure_force_shchepetkin`, Task JZ.5.)

## Phase 9a — zstar vertical coordinate (Task JZ.6 — geometry re-point sweep)

- **[step/zstar] The geometry re-point is a uniform `Z3d=None` threading — byte-neutral by
  construction because the STATIC branch is kept bit-for-bit and only zstar passes a live array.**
  Each consumer gains an optional `Z3d=None` (and/or `zbar3=None`): `None` ⇒ the existing
  `mesh.Z[None,:]`/`mesh.zbar` broadcast (UNCHANGED — so linfs is byte-identical, no `live==static`
  reassociation risk); a 2-D `[nod2D,nl]` live array ⇒ the per-node moving-coordinate depth. Done so
  far: `eos.pressure_bv`/`compute_sw_alpha_beta` (density compressibility depth + N² spacing),
  `pp.pp_mixing` (shear `dz`), `tracer_diff.impl_vert_diff` (layer-center spacings). The key discipline:
  do NOT "always build from hnode" — that would reassociate the cumsum and break linfs at ~1e-10; gate
  on `Z3d is None`. (`step.step` + consumers, Task JZ.6.)

- **[step/zstar] ⚠️ The dual-geometry needs TWO live arrays, not one: `Z3d_live = live_geometry(st.hnode)`
  (pre-commit/carried) AND `Z3d_new = live_geometry(hnode_new)` (the about-to-commit).** Consumer→source
  map (the C dual-geometry, lesson #6): `st.hnode` (`Z3d_live`) for EOS/PP/PGF/KPP/forcing + the tracer
  QR4C high-order reconstruction + horizontal Redi; `hnode_new` (`Z3d_new`) for the impl vert diff + the
  flux-limited FCT pieces + GM fer (vertical). `Z3d_live` is hoisted once before substep 1 (reused by
  EOS/PGF/PP); `Z3d_new` is computed at substep 15 (after vert_vel produces `hnode_new`). At cold start
  both equal the static geometry, so every re-point is a step-1 no-op — the live branch is first
  exercised at step ≥2 and only the JZ.7 multi-step dump gate validates it (the linfs suite only gates
  the `Z3d=None` byte-neutrality). (`step.step`, Task JZ.6.)

- **[step/zstar] JZ.6 COMPLETE — the per-consumer which-side map, confirmed against the C source
  (`fesom_gm.c`/`fesom_momentum.c`/`fesom_tracer_diff.c`), not guessed.** A 4-agent C extraction
  pinned each re-pointed consumer to its exact thickness time-level + array kind:
  * `eos.compute_dbsfc` — a consumer the grep-by-array audit caught that the comment-scan missed
    (the "dbsfc denom"; the adiabatic-compression depth `z=Z[nz]` → `Z3d_live`). **Moral: audit by
    ARRAY (`mesh.Z`/`mesh.zbar`/`zbar_3d_n`), not by reading docstrings** (C lesson #5).
  * `momentum.impl_vert_visc` — **per-ELEMENT** geometry, not per-node: the C (`fesom_momentum.c:321-333`)
    rebuilds `zbar_n`/`Z_n` per element from `mesh->helem` (the carried/OLD element thickness), anchored
    at the static bottom `zbar[nlevels-1]`. Needed a NEW helper `ale.live_geometry_elem(helem)` (the
    element analogue of `live_geometry`, same stack as the shchepetkin PGF) + the kernel's 1-D `zinv`/
    `dZ_up`/`dZ_dn` become 2-D `(elem2D,nl)` (drop the `[None,:]`; gathers → `take_along_axis`).
  * `gm.fer_solve_gamma`+zscaling — per-NODE from `hnode_new`@prev-step ≡ `st.hnode` (`fesom_gm.c:517-527`),
    so `Z3d_live`/`zbar3_live`. `gm_redi.diff_ver_part_redi_expl` (G7a) — geometry from `hnode` (OLD,
    `Z3d_live`) but the `÷(areasvol·hnode_new)` divisor is the NEW side (already the arg). `gm_redi`
    horizontal Redi (G7b) — already uses `st.hnode`/`st.helem`/`hnode_new` directly (NO static-geometry
    ref ⇒ no re-point). `gm_redi.k33_augmentation` — the ONLY GM consumer on the NEW side: `hnode_new`
    (`Z3d_new`/`zbar3_new`, `fesom_tracer_diff.c:134-158` — matches `impl_vert_diff`).
  * `kpp` (5 sites: `ri_iwmix`/`bldepth`/`blmix`×2/`enhance`), `tracer_adv` QR4C, `forcing` sw-pen — all
    start-of-step ⇒ `Z3d_live`/`zbar3_live`. The QR4C 2-D `_z_stencil` uses `_shift_down`×2 for `Z[nz-2]`
    (matches the static edge-pad on the `is_int` range k≥nzmin+2; the surface/cent lanes are don't-care).
  * The per-node TDMA geometry (`fer_solve_gamma`, G7a, k33) goes 1-D `jnp.zeros(nl).at[1:nl-1].set(...)`
    → 2-D `jnp.zeros((N,nl)).at[:,1:nl-1].set(...)`; live geometry is strictly decreasing (nominal fill
    below stretch) ⇒ no zero divides, no extra guard needed. (`eos`/`momentum`/`gm`/`gm_redi`/`kpp`/
    `tracer_adv`/`forcing`, Task JZ.6.)

## Phase 9a — zstar vertical coordinate (Task JZ.7 — assembled step-1 gate)

- **[integration] The full 4-config CORE2 model — KPP + GM/Redi + EVP ice + zstar — assembles and runs
  FINITE the first time all four knobs run together; no config-interaction bug.** Each phase validated
  its knob in isolation (KPP-only, GM-only, ice-only dumps); the z2_cdump reference is all-on. The
  assembled `step(state, mesh, op, None, kpp_cfg=KppConfig(), gm_cfg=GMConfig(), ice_cfg=IceConfig(),
  ale_cfg=AleConfig(), step_forcing=…)` runs clean — the config seams compose. (`test_jz7_assembled_zstar_step1`,
  Task JZ.7.)

- **[verify/zstar] The step-1 dump tags split into THREE tolerance classes — gate each on its own,
  don't apply one bar.** On the config-clean subset (the 488 brackish nodes excluded; task #11): (1)
  **bit-faithful** — `pgf` p50=**2e-18** (the C's exact level), `Wvel` p50=2.8e-11 (the ÷area crushes the
  scatter); gate `p50<1e-12` + a robust tail. (2) **CG early-stop tolerance** — `d_eta`/`hbar`/`eta_n`
  p50~3e-7 (≈ soltol=1e-5 relative for cm-scale SSH): the C's dump is the EARLY-STOPPED iterate
  (Phase-2 ssh/solver lesson), and on CORE2's ~127-iter solve the bulk matches to that tolerance, not
  to 1e-18; gate `p50<1e-6` + `p99<1e-3`. (3) **near-cancelling** — `ssh_rhs` p50~5e-2 (the transport
  divergence's `dx·helem~1e7`-amplified floor, Phase-2 ssh/rhs lesson): diagnostic only, no tight
  absolute gate. (Task JZ.7.)

- **[verify/zstar] ⚠️ The config gap spreads BEYOND its 488 nodes through the elliptic SSH solve — the
  `d_eta`/`hbar` config-clean gate is `p99`, not `p99.9`.** The 488 brackish nodes corrupt the local
  density→pgf→`ssh_rhs`, and the global elliptic CG solve spreads that RHS perturbation into a decaying
  HALO — so ~1 % of the *config-clean* nodes (the halo around the brackish basins) carry a `d_eta`/`hbar`
  tail up to ~0.1 m, while the bulk is at the solve tolerance. The robust statistic for an elliptic-solve
  field is therefore `p99` (worst 1 % = the halo), one decade looser than the local fields' `p99.9`.
  (Local fields — `pgf`/`Wvel` — only see the gap at the brackish elements themselves, so `p99.9` holds.)
  (Task JZ.7.)

- **[verify/zstar] ⚠️ A pgf `p99.9` tail on the "config-clean" subset was a DEEP IC mismatch, NOT a
  pgf bug — the surface-`relax` proxy is blind to deep T/S.** The `pgf` was bit-faithful on the bulk
  (p50=2e-18, p99=1e-16) but had a ~0.1 % tail (max ~3e-5) at IC-matched (surface-`relax`=floor) shelf-break
  elements. The full debug ladder (`scripts/debug/jz7_pgf_debug.py`): (1) the cumsum→recurrence geometry change
  left it **byte-identical** ⇒ not geometry; (2) **k≤14 are bit-faithful (1e-18), divergence starts at
  exactly k=15** (the deep-PHC grid-coarsening, `helem` 30→40 m) ⇒ not the kernel (same kernel all levels);
  (3) `dz_dx=0` (column-uniform geometry at step 1) ⇒ `∂ₓρ` is purely the IC density's horizontal gradient,
  a NEAR-CANCELLING sum (~1e-6 from ~1e-2 terms) that amplifies tiny inputs; (4) the `density−DENSITY_0`
  double-subtraction is **harmless** — `Σ ∂N_i/∂x = 0` to 1e-20 (shape-function gradients sum to 0 by
  construction), so any constant offset in ρ cancels in BOTH `∂ₓρ` (`Σgs=0`) and `∂_zρ` (differences).
  ⟹ by elimination the IC T/S matches the C in the upper ocean but DIVERGES at depth (k≥15) on shelf-break
  columns — a Phase-5 `phc_ic` deep-interpolation input difference (extends `[[zstar-forcing-dump-config-gap]]`
  to deep T/S; the surface `phc_dump` verification never exercised it). **Moral:** when a bit-faithful
  kernel shows a localized tail, check the INPUT depth profile (first-diverging-level) before suspecting the
  kernel; and a surface-only IC-match proxy cannot certify deep fields. (Task JZ.7.)

## Phase 9a — zstar (Task JZ.7 follow-on: the deep-IC mismatch ROOT-CAUSED & FIXED — full bit-identity)

- **[phc_ic] ⚠️ The C IC is PARTITION-DEPENDENT: `extrap_nod3D`'s Gauss-Seidel land fill runs per-rank
  in LOCAL node order with halo values frozen between `exchange_nod` calls — so a 1-rank and a 16-rank
  C run produce DIFFERENT ICs (up to 25.8 PSU at fill nodes: Baltic/Kara).** Matching a C oracle
  bit-for-bit therefore requires replicating its PARTITION, not just its algorithm. The serial-order
  port was "correct" yet couldn't match the 16-rank z2_cdump at any GS-filled node. Fix:
  `phc_ic._extrap_nod3D_mpi(rank_nodes=…)` simulates the concurrent ranks (per outer iteration: all
  ranks sweep their own nodes against the same post-exchange snapshot, owned results merge after) —
  rank node lists in C local order come from the per-rank dump gid columns. Also mirrors the C's
  **surface-only outer-loop continuation** (`fesom_phc.c:299-309`): deep layers whose cross-rank
  propagation is unfinished when the surface converges are left to the vertical fill. Result: surface
  bit-identical (0 diffs, all 126858 nodes, incl. the 488 brackish), and the JZ.7 pgf tail COLLAPSED —
  full-mesh `pgf_x` max|Δ| 3e-5 → **2.7e-20** (p99.9=2.5e-21). BOTH facets of
  `[[zstar-forcing-dump-config-gap]]` (488 brackish surface nodes + deep k≥15 shelf-break T/S) were this
  one mechanism. **Moral:** an order-dependent fill makes the OUTPUT depend on the domain decomposition;
  "which partition produced the oracle?" is part of the config. (`phc_ic.py`,
  `scripts/tools/rebuild_ic_dist16.py`, `test_phc_ic.py::test_dist16_*`.)

- **[phc_ic] The other half of bit-identity was ~1-ulp FP association in the bilinear interp: C groups
  `((v·wx)·wy)` (`fesom_phc.c:215-218`); the numpy port grouped `v·(wx·wy)` — ~27k surface nodes off by
  ~1e-15.** That ulp noise was the pgf's 2e-18 "bit-faithful" p50 floor. After regrouping, the pre-extrap
  stage is byte-identical to the C dump (0 diffs). **Moral:** "map-class ~1e-14" agreement on a literal
  port usually means an association-order mismatch, not an algorithm difference — chase it; the exactness
  is then a much stronger regression gate (`np.array_equal`, not ATOL). (`phc_ic._load_one_variable`.)

- **[verify] Dump-vintage discipline: the /work C dumps span THREE code generations (April = pre-lon-wrap-fix,
  1477-node 0.58 K band at lon 0/360; May/June = fixed). Before chasing a mismatch against an old dump,
  verify the dump's vintage against the current C source — `md5sum` the source trees and prefer the
  newest same-partition dump (mevp/cdump_16r Jun-11 == z2_cdump partition, gid-verified).** (Task JZ.7.)

- **[phc_ic] ⚠️ Follow-on: the partition-dependence cuts BOTH ways — the LEGACY CORE2 oracles
  (core2_cdump probes, kpp/gm/ice-coupling dumps) were 1-RANK C runs, so switching the default cache to
  the dist_16 build broke 12 of their bit-exact gates (water_flux 8.7e-14 vs tol 1e-14, step-1 T 2e-7 vs
  1e-11). One IC cannot serve oracles from different partitions: keep TWO caches — `data/ic_core2` =
  SERIAL order (legacy 1-rank oracles; `cache_phc_ic.py`), `data/ic_core2_dist16` = dist_16 order
  (z2_cdump zstar gates; `rebuild_ic_dist16.py`) — and point each test group at its oracle's partition.
  With the association fix in both, the two caches differ at exactly the C's own 1r-vs-16r footprint
  (1086 surface nodes / ~13.6k (node,k) entries). **Moral:** before changing a shared fixture to match
  one oracle, enumerate ALL oracles that consume it and their provenance. (Suite job 25538063 →
  caught by the full-suite rerun discipline.)

## Phase 9a — zstar (Task JZ.7 — multi-step gate: the SSH solve is byte-faithful; the chained divergence is upstream)

- **[verify/zstar] ⚠️ CORRECTED (the controlled-replay): the chained 3-step gate's `d_eta`/`hbar`
  diverge to ~mm at step ≥2, but the SSH SOLVE IS BYTE-IDENTICAL on CPU — the divergence is the
  UPSTREAM velocity/ssh_rhs reassociation amplified, NOT a solve/early-stop property.** A controlled
  replay (`test_jz7_ssh_solve_controlled_replay`, `scripts/debug/jz7_ssh_replay_check.py`) feeds the C's
  OWN dumped `ssh_rhs`+warm-start+`hbar` (instead of the JAX chained state) into `solve_ssh`:
  step 1 (`x0=0`,`hbar=0`) → max|Δ|=**7.2e-16**, step 2 (`x0=C_d_eta1`,`hbar=C_hbar1`, the **D2
  increment LIVE**) → **9.7e-16** — both at the map/gather floor. So with IDENTICAL inputs the
  iterated near-null-space CG + the zstar D2 closure reproduce the C bit-for-bit (the early-stop is
  a red herring: identical inputs ⇒ identical early-stopped iterate). The chained ~mm is because the
  JAX computes its OWN `ssh_rhs` from the JAX velocity (~1e-12-different from C's per the scatter
  floor), which the near-cancelling `ssh_rhs` (Phase-2 ssh/rhs `dx·helem~1e7` floor) + the
  near-null-space `S⁻¹` blow up to ~mm in `d_eta` — the FP-trajectory butterfly EVERY ocean model
  has (the C vs Fortran too ⇒ the year-scale climate gate, not multi-step bit-identity). BOUNDED
  (s2≈s3≈7e-3). **Moral: the assembled step-1 5.5e-7 / chained-mm in an SSH-derived field is the
  INPUT difference, NOT the kernel — controlled-replay (feed the dump's own inputs) to separate the
  two before suspecting the solve.** (`test_jz7_ssh_solve_controlled_replay`, Task JZ.7.)
- **[verify/zstar] The DISCRIMINATING gate that the JZ.6 live geometry is correct (not the divergence
  source) is `pgf`, NOT `d_eta`/`hbar`.** pgf (shchepetkin) reads BOTH the density (T/S — the tracer
  chain) AND the live `Z_3d_n` (built from hbar). It stays **p50≈4e-9 / p99≈3.7e-7 / max≈4.5e-6** at
  steps 2-3 (vs 4e-16 at step 1) — a wrong geometry reconstruction would corrupt it at the *geometry*
  scale, and a diverged tracer chain at the *density* scale; 4e-9 is consistent ONLY with a correct
  re-point fed inputs carrying the ~1e-6-relative (mm-over-km-depth) hbar noise. So gate pgf tight
  (the JZ.6 precision gate) + finiteness hard; treat `d_eta`/`hbar`/geometry as the bounded
  "no-blow-up" class (their chained `ssh_rhs` differs; the solve+D2 byte-fidelity is gated separately
  by `test_jz7_ssh_solve_controlled_replay` + JZ.3, not by the chained multi-step).
  **Moral:** when validating a chained multi-step run against a partial-state dump (no T/S/uv to
  reset), pick a gate field ROBUST to the SSH machinery's near-cancellation amplification (a
  tracer/density-driven one like pgf), not the SSH-derived fields — and controlled-replay the
  SSH-derived ones separately. (`test_jz7_assembled_zstar_steps123`, Task JZ.7.)

## Phase 9a — zstar (Task JZ.7 — sharded N-vs-1: the whole zstar path shards clean)

- **[sharding/zstar] The full zstar path shards N-vs-1 to the clean reassociation floor — but ONLY
  a WARM hbar seed exercises it; a cold-start sharded step is a live-geometry no-op.** At hbar=0 the
  JZ.6 re-points + the vert_vel distribute + the D2 stiffness increment are all `live==static`, so a
  cold sharded step tests only the forcing-flip reductions + the (trivial) hnode_new exchange. Seed a
  ~0.5 m smooth hbar bump + rebuild hnode/helem via `ale.init_thickness_zstar` (`_warm_zstar_state`)
  so the column is genuinely stretched (hbar/dd~1e-4 ≫ the 1e-9 byte-id floor ⇒ a live-path sharding
  gap is detectable). Result (npes=2 owned-match, the generic `dataclasses.fields(State)` loop):
  **hnode_new 2.8e-14** (the JZ.4 `exchange_nod(hnode_new)` OCEAN_SCHEDULE row is correct), **hnode
  2.8e-14 / helem 5.7e-14 / hbar 1.9e-13** (the live geometry is a per-node/elem map ⇒ halo-complete
  from the redundant compute, no new exchange needed), **d_eta 3.3e-16** (the D2 stiffness-as-state
  increment — the `custom_linear_solve` matvec closing over `st.hbar` — shards correctly inside the
  distributed CG: its ΔA edge→node scatter rides the SAME halo as the base stiffness). T/S at the
  upwind-flip FCT floor (9.7e-3), ssh_rhs at the cancellation floor — the documented N-vs-1
  non-determinism, NOT a missing exchange. npes=1 collapses to dense byte-identically. **Moral:** to
  N-vs-1-test a config-gated feature whose effect is a step-1 no-op (cold start), seed the state PAST
  the degeneracy first. (`test_zstar_{serial,assembled}_sharded_*`, `scripts/debug/jz7_shard_zstar.sbatch`,
  Task JZ.7.)

## Phase 9a — zstar (Task JZ.8 — climate: the IC-partition provenance bites a SECOND oracle)

- **[verify/zstar] ⚠️ A year-scale climate MISMATCH (JAX-zstar↔C-zstar SSS 0.12 vs the C↔Fortran
  ref 0.0015) was NOT a code bug — it was the partition-dependent IC ([[zstar-forcing-dump-config-gap]])
  biting a DIFFERENT oracle than the one the IC was built for.** I built `data/ic_core2_dist16` to
  match the **16-rank** `z2_cdump` (the step gate). But the climate oracle `c_zstar_2yr` was run on
  **864 ranks** (the C plan's Z9, job 25495449) — and the C `extrap_nod3D` GS land fill is
  order-dependent per-rank, so the dist_16 and dist_864 ICs differ by **up to 25.7 PSU at the Baltic
  fill nodes** (`scripts/tools/rebuild_ic_dist864.py` confirmed: 12258 surface nodes differ, 512 in the
  Baltic). The smoking-gun signature that it's the IC and not the physics: the divergence is (a)
  **largest at month 1, decaying** (a spin-up transient from a different start), (b) **localized to
  the GS-fill nodes** (global p50 SSS = 1.7e-3 = the ref level), (c) **global salt budget conserved**
  (no leak). Fix = build the IC for the ORACLE's partition (dist_864) and re-run — which COLLAPSED
  the SSS error 41x (0.12 -> 2.98e-3 psu) to the C<->Fortran port-fidelity (JAX<->C-zstar SST
  3.46e-3 / SSS 2.98e-3 vs C0=3.74e-3/1.52e-3; B/A=5.7x/7.4x, inside the C's 3-9x coordinate contrast
  => PASS), PROVING the whole "failure" was the IC. **Moral (a repeat, now load-bearing): "which
  partition produced THIS oracle?" must be answered PER ORACLE — the dump oracle (z2_cdump=16r) and
  the climate oracle (c_zstar_2yr=864r) were different decompositions, and an order-dependent IC fill
  makes each demand its own matched IC.** (`scripts/rebuild_ic_dist864.{py,sbatch}`,
  `scripts/archive/core2_zstar_climate_compare.py`, Task JZ.8.)

## Phase 9b — classical-TKE vertical mixing (Task JT.0 — scaffolding, NO behavior change)

- **[seam/tke] TKE is the FIRST prognostic mixing scheme — the new-State-field checklist, not the
  config-gate, is the load-bearing part of the scaffolding.** PP/KPP/GM are all stateless (Kv/Av
  recomputed each step from T/S/N²); TKE carries `tke [nod2D, nl]` across steps, so it touches every
  State-enumeration site at once. Adding the field is one line in `state.py`; keeping the
  `tke_cfg=None` path byte-identical is the discipline: (a) the `zeros`/`rest`/PHC-IC default of 0 is
  inherited for free (rest builds on zeros, ICs `replace` only T/S) — cold start needs NO extra
  wiring; (b) the carry is written via a **conditional `dataclasses.replace(new, tke=tke_new)` keyed
  on `tke_cfg is not None`** (the ice precedent) so the None path never touches `state.tke`; (c)
  `partition_state` + the sharded field loops + the pytree registration are all GENERIC over
  `dataclasses.fields(State)` ⇒ zero changes; (d) the deliberate `test_state.py:_expected_shapes`
  tripwire is the guard that the inventory didn't silently drift. **Moral: for a new prognostic field,
  the only hand-written sites are the declaration, the zeros entry, the conditional carry-replace, and
  the test tripwire — everything else (IC, partition, pytree, zarr) is generic or default-inherited;
  audit the checklist rather than trusting that "it's just one field".** (`state.py`, `step.py`,
  `test_state.py`, Task JT.0.)
- **[seam/tke] The mixing dispatch goes 3-way, and the two un-ported guards belong at DIFFERENT
  layers.** `tke_cfg`'s structural-validity guard (IDEMIX/Langmuir/Dirichlet/mxl_choice≠2) is a
  `TkeConfig.validate()` (the `AleConfig` parity — a `NamedTuple` can't override `__new__`, so the
  C `fesom_tke_alloc:247-253` abort is a method called at the seam); the OPERATIONAL guards
  (both-`kpp_cfg`-and-`tke_cfg`-set ⇒ "one scheme per process"; TKE on the pi path ⇒ no
  `stress_node_surf`) live in `step.py` at the dispatch. Order matters: check `tke_cfg` first, and
  inside it check `kpp_cfg`-also-set BEFORE the forcing guard, so "both set" wins over "no forcing"
  (a both-set call on the pi path reports the real misconfiguration). The trainable constants
  (`tke_c_k/c_eps/cd/alpha`) go in `Params` (the GM `k_gm` `default_factory` precedent — a deliberate
  divergence from KPP's static-only constants, justified by TKE being the designated ML seam), which
  means THREE edits move together: the dataclass field, `Params.defaults()`, AND the
  `register_dataclass` `data_fields` — miss the last and the leaf silently drops out of `jax.grad`.
  (`tke.py`, `params.py`, `step.py`, Task JT.0.)
- **[oracle/tke] The cdump IS the replay gate; the `replay/` dir is a C-internal artifact, not a JAX
  input.** The 16-rank `cdump/dump/` carries all 20 tags PER STEP — the 5 column inputs (normstress,
  vshear2, bvfreq2, dztrr, tkeold) AND the 3 outputs + 10 diags + 2 wired (kv/av) — so the JAX column
  gate (JT.1) reads the inputs and compares the outputs with NO live forcing in the loop. The
  separate `replay/` dir is the C model run *with Fortran-injected inputs* (its outputs are .nc, used
  to validate C-vs-Fortran) — irrelevant to the JAX port. The reader is the multi-rank merge-by-gid
  (`load_tke_dump`, the `load_ale_dump` clone): 16 disjoint owned-node partitions reassemble to the
  dense `[126858, nl]` global with no NaN (strict), `av` the one element tag (`[244659, nl]`,
  boundary-ring overlap bit-identical). **Moral: confirm WHICH oracle dir is the gate input before
  building the reader — "replay" named a C validation run, not the replay-injection set the JAX needs;
  the cdump's self-contained input+output bundle is what makes controlled-replay a pure-algebra gate.**
  (`io_dump.py` `TKE_TAGS`/`load_tke_dump`, `test_tke_replay.py`, Task JT.0.)

## Phase 9b — classical-TKE vertical mixing (Task JT.1 — column core, replay-gated bit-exact)

- **[port/tke] A CONSTANT `1e-8` (= `mxl_min`) replay diff on ~0.3% of nodes is a STRUCTURAL
  off-by-one in the scan range, NOT a "threshold flip" — trace it, don't wave it through.** The
  Blanke–Delecluse mxl wall is THREE passes with DIFFERENT ranges: a forward min-scan `k=1..nlev-1`
  (`fesom_cvmix_tke.c:678`), a special pre-step AT `nlev-1` (`mxl[nlev-1]=min(mxl[nlev-1],
  mxl_min+dzw[nlev-1])`, `:681`), then a backward min-scan `k=nlev-2..1` (`:682`). I reused the
  forward's `is_interior` mask (`1..nlev-1`) for the BACKWARD pass, so it also updated `k=nlev-1` —
  and `min(mxl_min+dzw[nlev-1], mxl[nlev]+dzw[nlev-1]) = min(dzw+1e-8, dzw) = dzw` silently dropped
  the just-set special value by exactly `mxl_min`. The trap: the diff was EXACTLY `mxl_min` and
  *looked* like the documented min-scan flip class, so I nearly accepted it as noise. But a flip is
  RANDOM (1-ulp either way, ~machine-eps); a diff that equals a NAMED CONSTANT on a value-dependent
  subset is deterministic ⇒ an index/range bug. Excluding `nlev-1` from the backward mask
  (`is_interior_bwd = is_interior & ~(k==nlev-1)`) made the column core BIT-EXACT (≤3e-17, from
  ~1e-8). It ALSO collapsed the "`tke` 1e-12" residual — that was downstream (wrong mxl → wrong
  KappaM → wrong `ke` → wrong tridiagonal). **Moral: in a multi-pass min/max-scan with per-node
  bounds, the loop RANGES differ between passes; port each range literally and gate per-tag — a
  constant-offset replay diff (≠ random 1-ulp) is an off-by-one, a class apart from FP flips.**
  (`cvmix_tke.py` `mixing_length`, `test_column_core_replay`, Task JT.1.)
- **[oracle/tke] ⚠️ The cdump replay oracle was STALE — built with the `(float)6.6` literal bug the
  port was specifically warned against — so my CORRECT port (double `6.6`) "failed" the prandtl tags
  until I REGENERATED it.** The plan's #1 landmine: "all `-r8` literals are DOUBLE; port `6.6` as
  float64." I did. But the cdump (SHA `8260deae`, dumped from UNTRACKED TKE files BEFORE the fix was
  committed as `45afc01`) compiled `TKE_C66` as `(double)(float)6.6 = 6.5999999046`, so its
  `pr`/`tkekv`/`tbpr` carried the bug on the ~0.6% UNCLAMPED prandtl nodes (the clamped 1/10 nodes
  absorb it ⇒ p99=0, p99.9=1e-7 — a bimodal "exact-or-1e-7" distribution, NOT FP noise). Smoking gun:
  the diff was a CONSTANT *relative* factor `0.9999999856 = (float)6.6/(double)6.6`, and recomputing
  prandtl with `(float)6.6` reproduced the cdump to **0.0** while double-6.6 differed by `1.45e-7`.
  `git show 8260deae:src/fesom_cvmix_tke.c` confirmed the file didn't exist at that SHA (untracked).
  Fix = regenerate with the fixed binary (`build/fesom_port` rebuilt 20:23, but the cdump was 00:36
  — never refreshed): 29 s, my port then bit-exact across all 13 tags. **Moral: when a
  controlled-replay diff is a clean constant *relative* factor on a value-dependent SUBSET (the
  unclamped band) with a bimodal exact-or-X distribution, suspect a LITERAL-PRECISION bug in the
  ORACLE'S build, not the port — check the oracle's SHA vs the validated source and the binary's
  mtime vs the dump's. A replay oracle is only as good as the build that made it; a stale one fails a
  correct port.** (cdump regenerated → canonical; stale preserved as `cdump/dump_stale_6.6f`,
  `jobs/job_tke_cdump_v2`, Task JT.1.)

## Phase 9b — classical-TKE vertical mixing (Task JT.2 — driver tke.py, bit-exact wiring)

- **[port/tke] The driver is a clean composition — its only genuinely-new logic (the node→elem `Av`
  mean + the geometry assembly) is bit-exact by REUSING already-gated kernels; and the cdump's `kv`
  tag is REDUNDANT with `tkekv` (owned-row exchange invariance), so it validates the full-slab `Kv`
  adoption for free.** `mixing_tke` assembles 5 column inputs and wires `Kv`/`Av`: `vshear2` is the
  `kpp.ri_iwmix` interface shear (`_shift_down(Z)-Z`, already gated) masked to the TKE interior;
  `dz_trr` is interior `|ΔZ|` + `hnode/2` end caps (bit-exact 0.0 vs the dumped `dztrr` — the same
  geometry the JT.1 dzw-reconstruction confirmed); `bvfreq2 = where(is_interior, bvfreq, 0)` (the
  surface-leak the plan flagged, avoided); the `Av` is the node→elem 3-vertex mean over INTERIOR
  element interfaces (`pp.pp_mixing`'s `gather_nodes_to_elem`, minus KPP's `minmix` floor). Replay of
  the WIRING (inject the dumped `tkeav`/`tkekv` at the driver boundary) hit **kv 0.0 / av ≤1.4e-17**
  first try. The non-obvious part: the C dumps `tkekv` (the zeroed node `KappaH`, owned rows) AND `kv`
  (`aux->Kv` after `exchange_nod`, owned rows) — but the exchange only fills HALO rows, so the OWNED
  rows are identical ⇒ `kv ≡ tkekv` on every dumped node. So the full-slab `Kv = KappaH` adoption
  needs no separate check; the `av` (node→elem mean) is the only wiring step the `kv`/`av` tags
  genuinely exercise. **Moral: when a driver is a thin shell over gated column kernels + a stdlib
  scatter, the replay gate is a formality (bit-exact first try) — spend the rigor on the ONE new op
  (here the boundary-vertex `Av` mean, whose exch the sharded N-vs-1 gate at JT.5 will stress), and
  recognize when an oracle tag is redundant with another.** (`tke.py` `mixing_tke`/`_wire_kv_av`,
  `test_driver_wiring_replay`, Task JT.2.)

## Phase 9b — classical-TKE vertical mixing (Task JT.3 — step wiring; the cdump-forcing gap)

- **[oracle/tke] ⚠️ A replay oracle's LIVE tags are only comparable to a JAX live step if the FORCING
  config matches bit-for-bit — and the TKE cdump (a C-vs-Fortran validation dump) is NOT
  forcing-matched to the JAX, so the assembled live gate xfails on the forcing, NOT on TKE.** The
  plan assumed the K.8 precedent ("the JAX forcing is a validated 1:1 port ⇒ no JAX↔C transient"), but
  that held for KPP because the KPP step dump was generated SPECIFICALLY to match the JAX (same dt=500,
  same date convention). The TKE cdump was generated by the C's own TKE validation at **dt=1800**, and
  the JAX `build_surface_forcing` step-1 wind stress there differs by **~7e-4 (≈60% of the 1.2e-3 scale)**
  — and CRUCIALLY it is **IC-independent** (identical to the digit under `ic_core2` vs the 16-rank
  `ic_core2_dist16`), which RULES OUT the land-fill-IC hypothesis (`[[zstar-forcing-dump-config-gap]]`)
  and points squarely at a step-1 forcing **time/convention** mismatch (the wind at a different model
  time), not FP and not the TKE assembly. The diagnostic that nailed it: switching the IC changed the
  failure by 0.0 (same `0.0007184606646158276`). So the step WIRING is validated by the 4 passing
  integration tests (state.tke evolves; TKE≠KPP scheme-engaged; both-cfgs raise; jit-twice), the TKE
  PORT by the JT.1/JT.2 bit-exact replay gates — only the live forcing→assembly→cdump composition is
  blocked, behind an `xfail`. **Moral: before building a "live vs C-dump" gate, confirm the dump's
  FORCING was generated to match yours (dt, date convention, ice) — a validation dump made for a
  DIFFERENT consumer (here C-vs-Fortran) compares its physics, not your forcing; isolate forcing
  mismatches with an IC-swap (IC-independent ⇒ it's the forcing config, not the IC).** (`test_tke_step.py`
  `_FORCING_GAP` xfail, Task JT.3.)

## Phase 9b — classical-TKE vertical mixing (Task JT.4 — gradient gates, the ML seam)

- **[AD/tke] The ML-seam parameter gradients are EXCELLENT (FD↔AD plateau ~1e-8); the only snag was
  GPU MEMORY, not differentiability — a multi-gate grad script must `jax.clear_caches()` between
  full-`integrate` backward passes.** TKE is the project's primary hybrid-ML hook, and the headline
  result confirms the seam: `d(mean ML Kv)/d(tke_c_k)` = +2.97e-2 with a plateau of **8.2e-8**, and
  `d(mean surf tke)/d(tke_cd)` plateau **7.8e-9** (both ≪1e-4) — both well-conditioned because the
  tunables enter linearly where `tke>0` (`KappaM = c_k·mxl·√tke`, `forc = cd·|stress|^{3/2}`). The
  masked-NaN `d(SST)/d(T0)` is clean (0 on masked lanes) and the new `tke` scan-carry path is finite
  (`d_tri = tke_old + dt·forc` ⇒ the IC propagates linearly even at the cold-start `tke=0`, where the
  safe-sqrt zeros the COEFFICIENT path but not the RHS). The trap: unlike the KPP gate (ONE full
  `integrate` grad + a cheap replicated-chain param grad), TKE's tunables are `Params` leaves, so
  ALL four gates trace the full `integrate` — and TKE's backward is heavier (the extra `tke` carry +
  the two mxl `lax.scan`s + the thomas scan), so the 4 compiled grad executables blew the 40 GB A100
  on the 2nd gate. `jax.clear_caches()` after each gate frees the executables; `n=2`–`4` is plenty
  (step 1 spins `tke` up so `c_k` engages `KappaM` at step 2). **Moral: a script that grads several
  losses through a big checkpointed model accumulates GPU executables — `clear_caches()` between them
  (or one-gate-per-job); and when a tunable is a traced `Params` leaf rather than a static-cfg field,
  every gate pays the full-model backward, not a cheap single-step chain.** (`scripts/core2_tke_grad_gate.{py,sbatch}`,
  Task JT.4.)

## Phase 9b — classical-TKE vertical mixing (Task JT.5 — stability + sharded; the Av exch confirmed)

- **[sharding/tke] The plan-review MAJOR (the internal node-`tke_Av` exchange) is empirically
  CONFIRMED REQUIRED by the npes=2 owned-match — and the `tke` field's NO-exchange design is
  confirmed by the SAME test (the generic field loop).** Two opposite facts, one gate: (a) `tke_Av`
  (= node `KappaM`) MUST be halo-exchanged before the node→elem 3-vertex `Av` mean (a boundary OWNED
  element has HALO vertices) — `test_tke_sharded_step_owned_matches[2]` passes BECAUSE `_wire_kv_av`
  does `exch(KappaM, "nod")` first; omit it and owned-boundary `Av` corrupts by O(mixing) ≫ the 1e-9
  CPU floor; (b) the `tke` FIELD itself is NEVER exchanged (each column self-contained on owned data)
  — the generic `dataclasses.fields(State)` loop in `_owned_match` shows owned `tke` == dense, the
  proof the no-exchange design is right. The serial (npes=1) byte-id confirms the exchanges collapse
  to identity at 1 device. **Moral: a single N-vs-1 owned-match gate validates BOTH a required
  internal exchange (its absence corrupts owned-boundary outputs) AND a deliberately-absent one (the
  field still matches) — the generic State-field loop is what makes the second free, so design new
  prognostic fields to ride it.** Separately, the 480-step linfs+TKE run is stable (max|vel| 1.53 m/s)
  and the TKE↔KPP SST RMS 0.43 °C cleanly resolves the scheme (TKE ≠ KPP ≫ FP noise) — the
  scheme-engaged climate check. (`test_step_sharded.py` TKE tests, `scripts/core2_tke_stability.{py,sbatch}`,
  Task JT.5.)

- **[verify/tke] ⚠️ DON'T pre-judge a climate from a step-1 forcing snapshot — RUN it. The 7e-4
  step-1 stress diff vs the cdump WASHES OUT: the 1-yr climate matches the C oracle at SST/SSS RMS
  4.68e-3/2.74e-3 ≈ the C↔Fortran floor (0.0049/0.0028).** I characterized a step-1 forcing
  difference (the JAX `build_surface_forcing` stress ~5× smaller than the cdump at ~10% low-wind
  open-water nodes) and OVER-REACHED to "a bulk difference that blocks the climate" — then deferred
  the climate behind that assumption. A reviewer's objection ("the KPP/zstar climates ran fine, why
  a forcing gap now?") forced the right test: run the JAX-TKE 1-yr climate (`ic_core2_dist864` to
  match the 864r oracle) and compare. Result: stable 365 days, **A(JAX↔C-TKE) ≈ C0(C↔Fortran)** for
  both SST and SSS ⇒ the JAX TKE climate is as faithful as the C is to Fortran, the step-1 diff is a
  pure transient (consistent with the C's own live s1–s3 diffs vs Fortran being threshold-flips that
  replay sidesteps). The live-step-1 forward gate stays xfail BECAUSE it is transient-sensitive — but
  that does NOT block the climate, which is the gate that matters. **Moral: a step-1 forward
  comparison and a year-scale climate measure DIFFERENT things; a step-1 mismatch (even a structured
  one) can be a forcing-init transient that integrates out — never conclude "climate-blocked" from a
  single-step snapshot; the climate run is cheap relative to being wrong, and IS the arbiter.**
  (`scripts/core2_tke_climate{,_compare}.py`, Task JT.5.)
- **[verify/tke] ⚠️ CORRECTION to the lesson above: "transient" was WRONG too (a reviewer pushed a
  second time, rightly). The forcing-gap is a PERSISTENT, UNDIAGNOSED low-wind diff — not washed-out.**
  Same bulk inputs → different stress is a per-node FORMULA/INPUT difference, not a step-1 artifact. I
  disproved every mechanism I confidently floated: NOT gustiness (the C stress is plain
  `cd*rho*|U_rel|*U_rel`, no such term); NOT the `BULK_U10MIN=0.3` min-wind floor (the JAX ports it
  faithfully, `forcing.py:151,195`); and `fesom_bulk.c` is UNCHANGED across the KPP & TKE C builds
  (`git log`) — yet the JAX matches the KPP dumps <1e-12 and differs from the TKE cdump by ~7e-4 at
  ~10% open-water LOW-WIND nodes. So it is NOT the bulk formula; it must be the INPUTS the C fed its
  bulk when generating the cdump (the JRA55 wind field, or the node's surface state) — and it remains
  **OPEN**. The climate still passes (low wind ⇒ tiny absolute stress ⇒ ~floor-level impact), so TKE
  is climate-faithful and the gate is legitimately green — but the diff is real and persistent. To
  close it: a C-side instrumented re-run dumping the bulk inputs (`u_wind/v_wind/T_oc/u_w`) + the
  computed `cd` at the max-Δ node vs the JAX. **Moral: a year-scale climate match proves SMALL IMPACT,
  not NO DIFFERENCE; an unverified mechanism-story ("gustiness", "transient") dressing an undiagnosed
  diff is WORSE than logging it honestly OPEN. State what you've ruled out + what's still unknown.**
  (`test_tke_step.py::_FORCING_GAP`, Task JT.5.)
- **[verify/tke] ✅ RESOLVED (the reviewer was right all along): the JAX forcing is FINE — the TKE
  CDUMP is the OUTLIER. The lesson is CROSS-CHECK A SUSPECT ORACLE AGAINST A TRUSTED ONE before
  blaming your code.** The reviewer's objection ("KPP/zstar forcing is fine, the code is
  scheme-independent, why would TKE differ?") was the key — and a 3-way comparison settled it
  immediately: at the disputed low-wind nodes, `|JAX−KPP-oracle| = 6.8e-5` (BIT-IDENTICAL at the worst
  node 56098: both 1.566710e-04) while `|JAX−TKE-cdump| = |KPP−TKE-cdump| = 7.185e-4`. So
  **`JAX == KPP-oracle ≠ TKE-cdump`** — the JAX matches the trusted KPP forcing oracle everywhere, and
  the TKE cdump (a separate old C job) disagrees with BOTH. The JAX forcing is the same validated
  `build_surface_forcing` code KPP/zstar use; the cdump just has different forcing inputs (likely a
  different JRA55 snapshot). My whole chase (gustiness → min-wind → transient → "undiagnosed") was
  WASTED EFFORT born of one error: I anchored on the cdump as ground truth and never cross-checked it
  against the KPP oracle (which I already had, `data/kpp_dump_core2`). **Moral: when ONE oracle
  disagrees with your code, before theorizing about your code, ask "do my OTHER trusted oracles agree
  with this one?" — a 30-second 3-way check (your_code vs oracle_A vs oracle_B) beats hours of
  mechanism-hunting, and `code==oracle_A≠oracle_B` immediately fingers oracle_B, not your code.**
  (`test_tke_step.py::_FORCING_GAP`, `data/kpp_dump_core2`, Task JT.5.)

## Phase 9c — mEVP sea-ice rheology

- **[mevp/JM.0] Validating a `typing.NamedTuple` constructor: patch `__new__` POST-creation
  (the class body forbids it).** The plan wanted `IceConfig(whichEVP=2)` to raise (C abort
  parity for unported aEVP), but `typing.NamedTuple` raises `AttributeError: Cannot overwrite
  NamedTuple attribute __new__` if you put `__new__` in the class body, and it has no `__init__`
  hook. The clean fix: after the class is created, save `_orig = IceConfig.__new__`, define a
  wrapper that calls `_orig`, validates, and returns, then assign `IceConfig.__new__ = wrapper`.
  Python looks up `__new__` on the type at call time, so direct construction validates;
  `_replace` rebuilds via `tuple.__new__` (`_make`) and cleanly SKIPS the wrapper (fine — the
  dispatch re-guards); the NamedTuple stays a JAX pytree. Verified empirically before wiring
  (`fesom_jax/ice.py`, the `_validating_ice_config_new` patch).
- **[mevp/JM.0] The mEVP dump header carries NO `ncomp` — infer it from the row width.** Unlike
  the KPP/ALE/TKE gid tables (`# step=.. tag=.. N=.. ncomp=..`), the C `maevp_dump`
  (`fesom_ice_maevp.c:57`) writes `# step=.. point=.. array=.. rank=.. N=..` because the column
  count varies per point (Q=4, U0/UF=2, F=4, P_node=4, P_elem=1, it*_node=2, it*_elem=3). So the
  shared `read_gid_table` parser (which int-casts `ncomp`) can't read it; `read_evp_table` reads
  the header without `ncomp` and computes `ncomp = total_numbers/N − 1` from the data. Same
  multi-rank merge-by-gid as ALE/TKE otherwise (`io_dump.py`). Confirmed the C bc_index build
  (`fesom_ice.c:249-258`) is exactly `1.0 − boundary_node_mask` (1.0 everywhere, 0.0 at
  boundary-edge endpoints) — the plan's bc_index claim verified against source.
- **[mevp/JM.1] To prove a "pure refactor" is BITWISE-identical, capture a baseline BEFORE
  touching the code, then assert max|Δ|==0 — passing the C-dump gate is necessary but not
  sufficient.** JM.1 extracts `strain_rates` + `stress_div_scatter` from `ice_evp.py` so mEVP can
  share them. The existing EVP gate (vs the C dump, tol 1e-10/1e-12) would catch a *typo* but NOT
  a within-tolerance reassociation (e.g. reordering a sum), which is exactly what a "graph-identity"
  claim must exclude. So I ran the pre-refactor `ice_evp` once, saved σ/rhs/velocity/`evp_dynamics`
  outputs to a committed `.npz`, refactored, then asserted the new outputs equal the baseline to
  the bit (all 12 fields max|Δ|=0.000e+00). Cheap, and it makes "I only moved code" a *measured*
  fact rather than a hope. (`fesom_jax/tests/data/evp_baseline_jm1.npz`, `test_evp_graph_identity`.)
- **[mevp/JM.1] The bc_index partition-seam trap needs a NON-VACUOUS test: assert seam nodes
  EXIST, then assert none are flagged.** `bc_index = 1 − boundary_node_mask` derived from the GLOBAL
  mask is correct by construction, so naively "assert no interior node is coastal" passes
  vacuously. The meaningful check loads the real dist_16 partition, takes the union of every rank's
  HALO nodes (the eDim tail of `myList_nod2D` — nodes owned elsewhere, i.e. partition-boundary),
  keeps the ones that are interior in the global mesh (>1000 of them — proves seams exist), and
  asserts bc_index==1 there. That contrasts the global-mask build against the local-recompute trap
  the C documented (`fesom_ice.c:243-247`). ⚠️ `read_partition(mesh_dir, npes)` wants
  `mesh_dir/dist_<npes>/` — pass the pool parent `/pool/.../core2`, not the mesh data dir.
  (`test_bc_index_no_seam_flagged`.)
- **[mevp/JM.2] The mEVP kernel ported BIT-FAITHFUL on the first run — the 14-trap checklist did
  its job.** Loading the cdump entry inputs (Q/U0/F merged across 16 ranks), running `mevp_setup`
  + 120 eager `mevp_iterate` calls, and diffing vs the C: P-precompute (inv_thickness/mass/tilt/
  pressure_fac) ALL max|Δ|=0.000e+00 (bit-identical maps); it1 velocity =0 (cold start is wind-
  driven — u_w=elev=0 at rest ⇒ it1 is a pure per-node `det·obd·rdt·inv_thickness·stress` map,
  NO scatter); it2=1e-19, it60=1.8e-16, it120=1.5e-12 (the accumulated element→node scatter-
  reassociation floor, 16-rank-C vs single-device-JAX). The traps that would have silently broken
  it (rdt=dte not ice_dt; the 0.5 in pressure_fac; max-clamp δmin; EVP's else-zero; has_ice on the
  tilt) were all pre-identified — porting straight from the C with each `[Tn]` cited inline meant
  zero debugging. **Moral: when the C plan hands you a fidelity-trap list with line citations, port
  trap-by-trap with the citation in the code, not "port then debug against the dump".**
- **[mevp/JM.2] The entry-anchor is LOAD-BEARING and the cold-start it2 dump proves it — make the
  anchor an explicit argument so you can test the wrong version.** mEVP's backward-Euler rhs anchors
  on the FROZEN ENTRY velocity (`rhsu = u_ice + … + β·u_aux`), NOT the current iterate like std-EVP.
  I gave `mevp_iterate(…, u_anchor, v_anchor, …)` an explicit anchor arg; production passes the
  frozen entry, and the test runs 2 iterations BOTH ways: entry-anchored matches the C it2 at
  1.08e-19, iterate-anchored (the std-EVP-template bug) diverges to 1.4e-5. At it1 the two coincide
  (iterate==entry==0 at cold start), so ONLY it2 catches it — exactly why the C plan flagged the
  "cold-start it2 dump" as the discriminator. **Moral: when two implementations differ only after
  ≥2 iterations, a 1-step gate is blind; thread the disputed choice as a parameter so the test can
  drive both and show the dump fingerprints the right one.** (`test_mevp_entry_anchor`.)
- **[mevp/JM.2] lax.scan (jitted) ≠ the eager Python loop bit-for-bit (~1e-11), and that's fine —
  σ amplifies it to 1e-4, velocity stays 1e-11.** The per-iterate gates drive `mevp_iterate` in an
  eager loop (to snapshot it1/2/60/120 — scan hides intermediates); the production `mevp_dynamics`
  (checkpointed `lax.scan`, jitted) differs from that eager loop by ~2e-11 on velocity (XLA fuses
  the scan body and reassociates the scatter reductions differently than op-by-op eager). σ, being
  VP-kink noise-amplified near rigid pack, blows that to 1.4e-4 — while velocity stays bound. BOTH
  paths match the cdump within the scatter floor (eager-vs-it120 1.5e-12; scan-vs-UF 6e-11). So:
  gate the kernel MATH eagerly (tight, intermediate access), gate the WIRING via scan-vs-final
  (looser, fusion floor), and keep σ out of the binding set (the std-EVP `_DIAG_FIELDS` precedent).
- **[mevp/JM.3] The s2 controlled replay is a free σ-persistence (T11) test — feed the C's
  step-2 entry + the s1-FINAL σ and it must reproduce s2.** The s1 replay starts from a 0 σ carry
  (cold start), so it can't catch a σ that's wrongly zeroed on entry. The s2 replay can: I feed
  the C's step-2 Q/U0/F entry AND s1's it120 σ (the carried State), and the kernel reproduces s2
  it*/UF to 7e-14 — TIGHTER than s1 (the velocity is more settled). If σ were zeroed on entry,
  s2 would diverge immediately. Bonus: s2's entry has a fully-evolved ocean (|u_w|=0.39,
  |elev|=0.35, entry |u_ice|=0.23), so it exercises the ocean-drag + ssh-tilt + Coriolis paths
  that s1's at-rest cold start leaves at zero. **Moral: a 2nd-step replay seeded with the 1st
  step's carried state validates state PERSISTENCE for free — design replays to inherit, not
  re-zero.** (`test_mevp_s2_replay`.)
- **[mevp/JM.3] Diff-of-diffs liveness across DIFFERENT temporal samples caps the correlation at
  ~0.4 — and that's still a valid liveness proof.** The GATE wants (JAX-mEVP − JAX-EVP) to
  pattern-match (C-mEVP − C-EVP). My JAX legs are a day-10 SNAPSHOT; the only C oracle is a
  January MONTHLY MEAN. The correlation came out +0.36/+0.37/+0.45 (sst/a_ice/m_ice) — clearly
  positive, domain-robust (ice-zone and |Δ|-top-decile give the same), but not the C's own
  +0.96 (which is C-vs-C at IDENTICAL sampling). The moderate value is the snapshot-vs-mean
  smoothing + ~5-day centering offset, NOT a fidelity gap — the kernel is bit-faithful to 1e-12
  at every dumped iterate. **Moral: when the only oracle is time-averaged and your run is a
  snapshot, expect a pattern correlation in the 0.3-0.5 band even for a perfect port; judge
  liveness by sign + robustness + the independent bit-level dump gates, not by hitting 0.9. A
  longer (monthly) run would tighten it but isn't needed once the kernel is dump-exact.**
  (`core2_mevp_climate_compare.py`.)
- **[mevp/JM.4] mEVP-ON leaves the trainable-seam gradient UNCHANGED — the rheology and the
  mixing seam are cleanly decoupled.** The whole point of the mEVP port is that it doesn't break
  the hybrid-ML seams. The assembled GPU gate (`MEVP_GRAD_GATE_OK`) confirms it: d(SST)/d(k_ver)
  plateau = 1.31e-10 (well-conditioned, FD↔AD agree) — IDENTICAL class to the EVP-ON value,
  because k_ver is an OCEAN-column mixing parameter and mEVP is an ICE-momentum solver; they only
  couple weakly through the surface fluxes. The assembled masked-NaN probe d(SST)/d(T0) is clean
  (non-finite=0, masked-lane=0 exactly) through the 120-iteration mEVP scan + thermo Newton + FCT
  limiter. The ice→ocean path d(SST)/d(m_ice0) is finite at 6.3e9 — the documented stiff-but-finite
  rheology class (∂p/∂Δ near rigid pack is huge but the additive δmin keeps it finite). **Moral:
  when adding an option, the gradient gate isn't just "does it differentiate" — it's "does turning
  it on perturb the EXISTING trainable seams"; the plateau-unchanged check is the one that matters
  for a hybrid-ML codebase.** (`core2_mevp_grad_gate.py`, 25GB/40% on the A100-80 at N=4.)

- **[mevp/JM.5] mEVP's sharded velocity came out BIT-IDENTICAL N-vs-1 (owned diff = exactly 0),
  tighter than std-EVP — the cold-start it1 wind-map has no scatter, and per-owned-node scatter
  preserves order.** The sharded N-vs-1 (CPU 4 fake-devices, npes=2) printed only FCT tracers
  (T 5.8e-3, S 4.8e-3) and clean fields (eta_n 1.2e-13, uv 1.5e-16) — u_ice/v_ice/a_ice/m_ice/σ
  did NOT appear, meaning their owned max|Δ| is 0.0 (`_owned_match` prints `if diff>0`). So I
  moved u_ice/v_ice OUT of the FCT bucket into the STRICT clean-floor gate (the plan's intent),
  keeping only the FCT-advected ice scalars (a/m/snow/t_skin) at the climate-close floor and σ
  excluded (`_DIAG_FIELDS`, VP-kink). Why bit-identical: at step 1 from the cold IC the velocity
  is a pure per-node wind-stress map at it1 (no scatter), and for the later iterates an owned
  node's incident-element scatter is the same set in the same relative order on each partition
  (the halo exch makes the vertex velocities identical). **Moral: don't assume a scatter-based
  field needs the loose reassociation floor under sharding — MEASURE it; mEVP's owned velocity is
  bit-exact, so gate it strictly and let the result document the fidelity.** ⚠️ Practical: the
  full-model `shard_map` compiles are too heavy for the login node (~17 min for 2 tests) — run the
  sharded group on a COMPUTE node (`-p compute --cpus-per-task=16 --mem=200G`, the suite-sbatch
  pattern), not the login node. (`test_mevp_sharded_step_owned_matches`, `mevp_jm5_shard.sbatch`.)

## Phase 9c follow-up — year-scale climate validation (JAX / C / Fortran)

- **[mevp/climate] mEVP got the year-scale C comparison it lacked, and it lands at the C↔Fortran
  floor.** mEVP's GATE 9c was 10-day stability + diff-of-diffs (lighter than zstar/TKE's full
  year-1 climate). The user flagged the inconsistency; the oracles existed, so I ran a year-1
  JAX-mEVP climate (KPP+GM+mEVP+linfs, dist864 IC matching the c_mevp_2yr partition) and the 4-way
  RMS: A=RMS(JAX-mEVP,C-mEVP)=5.00e-3°C/2.43e-3psu **== C₀=RMS(C-mEVP,Fortran-mEVP)=5.29e-3/2.49e-3**
  (A/C₀=0.95/0.98), with the mEVP↔EVP contrast B=1.30e-2 (B/A=2.6). The JAX port adds no more error
  than the C-vs-Fortran discrepancy. **Moral: when one option gets a lighter validation gate than
  its siblings, fill the gap if the oracles exist — consistency across the option set is worth a
  GPU-hour.** (`core2_kpp_climate_run.py --mevp on`, `core2_mevp_climate_compare.py --annual`.)
- **[mevp/climate] The C port CAN run option COMBINATIONS — and so can Fortran; "no combined oracle"
  ≠ "can't compare to C".** I'd said the all-3 (zstar+TKE+mEVP) couldn't be compared to C "because
  the C never ran them combined" — WRONG. The C options are independent env vars (FESOM_ALE /
  FESOM_MIX_SCHEME=TKE / FESOM_WHICH_EVP=1) with no mutual guard, and a combined zstar+TKE C job
  already existed. Adding one env line gave a C-all-3 oracle; flipping `whichEVP=0→1` in the Fortran
  `work_zstar_tke` namelist gave the Fortran ground truth. The 3-way: A=RMS(JAX,C)=4.5e-3,
  A′=RMS(JAX,Fortran)=4.1e-3, C₀=RMS(C,Fortran)=4.7e-3 (SST) — all at the climate-close floor, JAX≈C≈Fortran.
  All three engines ran the triple-option combo STABLE for a year. **Moral: "we haven't" is not
  "we can't" — before declaring a comparison impossible, check whether the reference *can be made to
  produce it*. The user caught both my overstatements.** (`port2 jobs/job_all3_1yr`, `work_all3`.)
- **[mevp/climate] Averaging a STILL-RUNNING model's monthly output gives a seasonal artifact — guard
  the record count.** The first all-3 3-way pass showed A′=C₀=0.26°C (50× the floor) and I almost
  reported a "physical-validation failure" — but the Fortran job was still running and its
  `sst.fesom.1958.nc` had only 10/12 months. A 10-month mean (missing Nov–Dec winter) differs
  seasonally from a 12-month mean by ~0.26°C. Added `_n_records≥12` so the compare skips a partial
  file (2-way until the run completes) instead of silently averaging it. **Moral: a metric over
  time-averaged output is only valid once the averaging window is COMPLETE; assert the record count
  before trusting an "annual mean" from a run you didn't confirm finished.** (`core2_mevp_climate_compare.py`.)

## Paper experiments (PART A infra) — `docs/plans/20260614-fesom-jax-paper-experiments.md`

- **[calibrate/A3] The optimizer seam is generic over the tunable pytree — keep it that way; don't
  bake in physics couplings.** `calibrate.optimize` jits `value_and_grad` once and host-loops; the
  *same* call trains a scalar `{'k_gm': θ}`, a `[nod2D]` field, or the `tke_nn` MLP because array
  leaves already differentiate. `build_params(dict)->Params` is the dict→pytree seam — deliberately
  generic: it does NOT auto-sync `Redi_Kmax=K_GM_max` (the GM caller passes both keys; the namelist
  writer enforces the sync on the Fortran side). A hidden coupling in the seam would surprise every
  *other* tunable. `stop_fn` is checked BEFORE the optax update so the returned params are the exact
  iterate that crossed the threshold. (`fesom_jax/calibrate.py`, `test_calibrate.py`; CALIBRATE_SEAM_OK.)

- **[obs_compare/A2] A differentiable model→obs operator must recompute the VERTICAL interp
  from live geometry; only the HORIZONTAL node→cell map is static.** `build_h_map` host-precomputes
  the node→obs-cell index (nodes are horizontally static); `to_obs` does a masked area-weighted
  node→cell `segment_mean` of BOTH the field and the live `Z_3d_n`, then a per-cell linear interp
  on the live depth axis — so `d(misfit)/d(hnode)` flows through the zstar coordinate (FD-probe
  nonzero, AD==FD confirmed). Pre-baking vertical weights would silently sever that gradient. Key
  AD-safety details: (1) the interp bracket index is a non-diff step but the WEIGHTS differentiate
  w.r.t. the gathered depths (guarded denom, clipped weight) — no `jnp.interp` needed; (2) empty
  cells use the `ops` 0/0 sentinel-mask; (3) below-bottom levels are filled with a strictly-
  decreasing nominal axis so the interp stays monotone; (4) MLD is the linear-interpolated σ-excess
  crossing (NOT an argmax), and the EOS gets safe `S>0` at dry lanes (its `sqrt(S)` has ∞ grad at 0).
  Obs depths above the top layer constant-extrapolate (the standard model↔surface-obs convention) —
  analytic exactness holds only strictly within `[cell_bottom, cell_top]`. (`fesom_jax/obs_compare.py`,
  `test_obs_compare.py`; OBS_OPERATOR_OK.)

- **[obs_ice/A2b] The sea-ice obs operator is forward-only — no live-geometry path — but the
  pole hole and hemisphere mask are load-bearing.** Sea-ice concentration is a 2-D surface field,
  so `obs_ice` is a plain area-weighted node→polar-stereo-cell mean (no vertical interp, no AD
  contract — nothing calibrates through it). The polar-stereographic projection is the spherical
  NSIDC convention (true scale at the standard parallel; verified pole→origin, lat_ts→R·cos(lat_ts)).
  Two masks matter: wrong-hemisphere nodes → `node_cell=-1` (ops sentinel), and the passive-microwave
  **pole hole** (cells with radius < ρ(87.2°)) is dropped in BOTH model and obs for a consistent
  comparison. Test trap: a ±3000 km north grid only reaches ~64°N, so test nodes must sit at high
  latitude (ρ(lat) < grid extent) or they project outside and silently drop. (`fesom_jax/obs_ice.py`,
  `test_obs_ice.py`; OBS_ICE_OK.)

- **[tke_nn/A5] A structure-preserving NN closure = `m = exp(s·tanh(raw))` on the constants, with
  a ZERO last layer for an exact-identity fallback.** The bounded multiplier `m ∈ (1/m_max, m_max)`
  is ALWAYS positive (exp) ⇒ positive-definite diffusivities for any weights/inputs (the structural-
  stability guarantee, no clamping). Zero last layer ⇒ `raw≡0` ⇒ `tanh(0)=0` ⇒ `m≡1` EXACTLY, so
  `c_k·m == c_k` bit-for-bit ⇒ default TKE recovered to the ULP — this is BOTH the `params=None`
  regression invariant AND the deployment net. Wiring trap: `m=1` only bit-identical if the multiply
  is `scalar·ones[N,1]` then `c_k·mxl` (broadcast commutes, products identical) AND the FEATURES are
  finite everywhere — a NaN feature at a dry column would survive the zero last layer as `0·NaN=NaN`,
  so `column_features` arcsinh-normalizes with count-guarded interior means (finite for every finite
  input). `tke_nn` is a `Params` leaf (`None`⇒no leaves, structure unchanged ⇒ the `len(leaves)==8`
  test still holds), trained by the same `grad(loss)(params)`. (`fesom_jax/tke_nn.py`, `tke.py` consume
  site, `test_tke_nn.py`; TKE_NN_OK.)

- **[eki/A4] EKI is the right tool where the adjoint can't reach — a forward-only, vmap-parallel
  ensemble update, no adjoint anywhere.** `eki_update` is pure ensemble linear algebra
  (`θ_j += C_θg(C_gg+Γ)⁻¹(y*+η_j−g_j)`); `eki_step`/`eki_run` vmap the single-member forward over
  the ensemble. The ensemble MEAN converges to the minimizer (verified: recovers known scalars +
  multi-param vectors from noisy linear AND mildly-nonlinear forwards to <2%). Γ accepts scalar σ²
  / diagonal / full matrix. This is the slow-target (GM→stratification) calibrator the chaos+memory
  ceiling rules out for the adjoint, and the §1 cross-check partner on `k_gm`. The real-model budget
  (warm-started 16–32-member few-year ensemble) is the plan's; the unit test is analytic.
  (`fesom_jax/eki.py`, `test_eki.py`; EKI_OK.)

- **[write_namelist/A6] Scalar→Fortran transfer = a FORMAT-PRESERVING namelist patcher, exact-key
  match, with the Redi auto-sync honored on EVERY input path.** The "killer app" (tuned scalar →
  operational Fortran, zero code) needs a writer that replaces only the named value and leaves every
  comment/column/blank byte-identical (regex captures indent/key/`=`/value/comment; re-pad comment
  with 2 spaces). Two traps: (1) match the EXACT key token before `=` — `K_GM_max` must not touch
  `K_GM_min`/`K_GM_bvref`; (2) the K_GM_max↔Redi_Kmax auto-sync (`Redi_Kmax<=0`⇒Fortran syncs) must
  fire on BOTH the Params-leaf path AND the raw-namelist-key/CLI path, else `--set K_GM_max=1500`
  silently leaves Redi_Kmax at 0 — moved the sync into a `_sync_redi_keys` helper applied to the final
  namelist-keyed dict. Real keys verified against `fesom2/work_all3` (oce: K_GM_max/Redi_Kmax; cvmix:
  tke_c_k/c_eps/cd/alpha). Test lives in `scripts/tests/` (pure-Python, runs outside the JAX suite).
  (`scripts/write_namelist.py`, `scripts/tests/test_write_namelist.py`; FORTRAN_TRANSFER_OK.)

- **[adjoint-window/A7] MEASURED: the CORE2 TKE→MLD adjoint window is N_max≈20 (~0.42 d / ~10 h) on an
  80GB A100 — NOT the ~1 day I first extrapolated. Measure the ceiling; don't extrapolate it.** A
  single-GPU N-sweep of `d(mean MLD)/d(tke_c_k)` (zstar+TKE) gives a CLEAN gradient (FD↔AD plateau
  2e-5 @ N=4, 6e-7 @ N=20 — the signal is real, FD==AD) with peak backward memory ≈ **33 + ~0.95·N GB**:
  N=4→37GB, N=20→52GB. N=50's backward needs a single **70 GiB** tensor that can't coexist with the
  working set even on a full 80.8GB card (OOM), and N≥100 exceeds the card outright ⇒ **N_max=20**. (I'd
  extrapolated N=50 would fit at a higher mem fraction; the rerun with `MEM_FRACTION=0.95` proved it does
  NOT — the 70 GiB single allocation + overhead/fragmentation > 80 GB. A linear memory fit doesn't
  predict the largest single-tensor allocation.) **Decision:** fast MLD/SST are adjoint-reachable at
  ~10-h BATCHED windows (feeds D2a/E2); slow GM→T/S (multi-year) ⇒ EKI. Reconciles the inherited
  37.8 GB-at-N=20 GM figure: TKE+zstar+MLD is heavier (52 GB at N=20 — the tke scan-carry +
  live-geometry + density + MLD diagnostic). TWO infra traps cost a GPU run each: (1) Levante's `gpu`
  partition mixes **a100_40 and a100_80** nodes — `--gres=gpu:1` can land on a 40GB card →
  OOM-on-CUBIN-load; request `--gres=gpu:a100_80:1`. (2) With `XLA_PYTHON_CLIENT_PREALLOCATE=false`
  (avoids the CUBIN-load OOM), XLA's default 0.80 fraction caps usable memory at 64GB on an 80GB card;
  set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` for the full card. (`core2_adjoint_window_sweep.py`+`.sbatch`,
  `fig_window_snr.py`; **WINDOW_DERISK_OK**, N_max=20.)

- **[sensitivity/C1] A scalar→`[nod2D]` field-leaf sensitivity map costs ZERO kernel change, and ONE
  backward delivers BOTH the map AND the scalar grad-gate proof.** Promoting a `Params` scalar to a
  field is just `build_params({'k_gm': field})` — the seam already differentiates array leaves (the
  "scalar calibration is the zeroth-order NN" thesis). The only trap is the **broadcast shape**, which
  differs per consumption site: `k_gm` promotes to `[nod2D]` (it enters as `scaling*k_gm` with
  `scaling=area[:,0]` → `[nod2D]`, then `[:,None]` over levels), but `tke_c_k` MUST be `[nod2D,1]` (it
  enters as `c_k*mxl*√tke` with `mxl` being `[nod2D,nl]` — a bare `[nod2D]` mis-aligns with the level
  axis). Verify the broadcast on the pi mesh BEFORE the GPU run (a 2-line `jax.grad` probe). **The
  uniform-broadcast identity** `dJ/dθ_scalar == Σ_x ∂J/∂θ_field(x)` (a uniform field's cotangent sums)
  is exact (pi mesh: rel 2.8e-16) — so the field map's SUM *is* the scalar gradient the existing grad
  gates report, FD-verified with one forward sweep ⇒ no separate scalar backward needed. The pi-mesh GM
  `d(meanT)/d(k_gm)` is tiny (~7e-10) yet FD↔AD-clean to 1e-9 (smooth GM response) — small magnitude ≠
  noisy gradient. Label the map HONESTLY as the **fast/instantaneous** (single ~10-h window) sensitivity,
  NOT the equilibrium; the **adjoint↔EKI cross-check** (`cov(θ,J)/var(θ)` == adjoint scalar grad for the
  locally-linear `k_gm`) validates both tools and motivates EKI for the slow equilibrium the adjoint
  can't reach. (`scripts/paper/core2_paper_sensitivity.py`+`.sbatch`, `scripts/paper/fig_sensitivity.py`,
  `fesom_jax/tests/test_sensitivity.py`; **SENSITIVITY_SEAM_OK** (CPU) + **SENSITIVITY_MAP_OK** (GPU).)

- **[sensitivity/C1 GPU memory] The FIELD-leaf backward is heavier than the SCALAR backward → its N_max
  is SMALLER than A7's (TKE+MLD: N_max=12, not 20). Two distinct OOM traps, both real.** (1) **CUDA-graph
  command buffers**: a driver that compiles several big executables (loss + grad) accumulates CUDA graphs;
  the first run OOMed not on the working set but on `instantiate command buffer ... (38 alive graphs)`. Fix
  = `XLA_FLAGS=--xla_gpu_enable_command_buffer=` (the error recommends it) AND reuse ONE jitted forward for
  every scalar eval (FD sweep + EKI ensemble) instead of separate executables. (2) **A 63.27 GiB "Failed to
  allocate" message is a NON-FATAL XLA probe, NOT the verdict** — XLA tries a big fused buffer, fails, and
  falls back to a streamed path; mld_ck N=20 genuinely OOMed (working set too big) but N=12 SUCCEEDED at
  peak **44.5 GB** *with the same 63 GiB failure printed*. So don't trust the scary alloc line; trust the
  exit code / the reported `peak`. ⇒ a **descending-N safety net** in the .sbatch (20→12→6, the script
  returns exit 2 on OOM so the loop tries smaller) finds the field N_max in one job — measure it, like A7.
  Result: mld_ck N=12 clean (d(meanMLD)/d(c_k)=+2.91, plateau **8.3e-7**, FD spot-check rel **1.8e-6**), and
  the map peaks in the **Weddell/Labrador/Southern-Ocean deep-convection regions** (physically correct —
  where TKE mixing controls MLD). Single-GPU, `--gres=gpu:a100_80:1`, PREALLOCATE=false, MEM_FRACTION=0.95.
  (`scripts/core2_paper_sensitivity.{py,sbatch}`; **SENSITIVITY_MAP_OK**.)

- **[sensitivity/C1 FD spot-check] A single-h single-node FD verifies a map node UNRELIABLY — use an
  h-sweep over the top-K |g| nodes.** Validating one map cell by `(J(θ+h·eᵢ)−J(θ−h·eᵢ))/2h` at the |g|-max
  node with ONE step (h=1e-3·θ) gave rel **0.79** for the tiny-signal GM target (ts_kgm map max|g|≈6.5e-10),
  even though the AGGREGATE scalar adjoint==FD was perfect (plateau 6.5e-7). Cause was NOT a true kink and
  NOT round-off (signal ≫ floor): the secant over Δk_gm=1.0 crossed local curvature; the SAME node is clean
  to **1.2e-4 at h_rel=1e-4**. Fix = sweep h ∈{1e-2,1e-3,1e-4} at the top-3 |g| nodes and take the best
  plateau (one strong-signal SMOOTH node passing proves the map values are FD-correct; robust to a single
  extremal node). After the fix BOTH targets pass (mld_ck 3.4e-7 @ Weddell, ts_kgm 3.0e-5 @ Fram Strait).
  Lesson: a per-cell FD check needs the same h-plateau rigor as the scalar gate — never trust one h. Also
  reconfirmed: the GM short-window adjoint signal is **tiny** (6.5e-10 vs MLD/c_k's 2e-2) ⇒ the slow GM→T/S
  equilibrium is beyond the adjoint window — exactly why §2 GM calib uses EKI (the adjoint↔EKI rel-6.6%
  cross-check ties them). (`scripts/paper/core2_paper_sensitivity.py`; **SENSITIVITY_MAP_OK**.)

- **[AD / sea ice] The all-on (zstar+TKE+mEVP+GM) FORWARD is fine but the naive ADJOINT explodes
  through the mEVP sea-ice rheology — fix with a frozen-ice adjoint (full forward, `stop_gradient`
  the ice in the backward).** D1's perfect-model `k_gm` twin on the FULL model had a textbook-clean
  misfit bowl (argmin exactly at the truth) yet the backward gave `|g|≈9e51`, *mis-directed* (k_gm ran
  800→516→159). The ocean-only adjoints are clean at N=12 (C1: zstar+TKE, zstar+GM) and the mEVP
  grad-gate already showed huge ice gradients (`d/d(m_ice)=6e9`) at N=4 ⇒ the culprit is the mEVP
  120-iter plastic-yield solver's adjoint — the classic VP/EVP sea-ice adjoint instability MITgcm/ECCO
  hit. Fix (`IceConfig.adjoint_mode="frozen"`, `step.py`): run the full mEVP in the forward but
  `jax.tree.map(jax.lax.stop_gradient, ice_out)` so the backward never enters the rheology adjoint.
  `stop_gradient` is the identity in the forward ⇒ **forward bit-identical** (verified: frozen
  J0=2.676528e-06 == exact). Result: `|g|` 9e51→**2.31**, and the all-on twin recovered **k_gm=1498.88
  (rel 0.075%)**, misfit 2.68e-6→1.78e-10. Lesson: in AD you can run the full physics forward and
  substitute a stable adjoint for one block — `stop_gradient` (skip) or `custom_vjp` (the planned
  free-drift adjoint = drop ∇·σ, keep wind/ocean/Coriolis/tilt). An approximate adjoint ⇒ FD≠AD by
  construction; validate by descent + EKI cross-check, not a gradient check. (`fesom_jax/ice.py`,
  `fesom_jax/step.py`, `scripts/paper/core2_paper_calib_twin.py`; **TWIN_RECOVER_OK**.)

- **[optimizer] A tiny-signal misfit needs the loss normalized by its initial value, or Adam's `eps`
  swamps the gradient.** The GM short-window misfit is ~1e-6 (the GM→T signal is ~1e-9; C1), so the raw
  `d(loss)/dθ` is ~1e-11 — far below Adam's default `eps=1e-8`, making the `m/(√v+eps)` step ≈ `lr·g/eps`
  ≈ tiny ⇒ the parameter barely moves (a CPU pi-twin caught this: recovery stalled at the start). Fix:
  optimize `loss/J0` (J0 = the misfit at the start; an O(1) loss ⇒ O(1) gradient) on a scale-free leaf
  `u=θ/θ_ref`. A pi convergence probe then sets `lr`/`iters` (lr=0.05/80→2.2%, *missed* the 2% bar;
  lr=0.1/100→<0.1%) — probe the cheap mesh first, the normalized-bowl dynamics are mesh-independent.
  (`scripts/paper/core2_paper_calib_twin.py`, `fesom_jax/tests/test_calib_twin.py`; **TWIN_RECIPE_OK**.)

- **[calibration / §2] MLD is a strong FAST adjoint target — the TKE→MLD twin recovers in the FULL
  all-on model via the frozen-ice adjoint, far faster than the GM→T twin.** D2a injects `tke_c_k=0.15`,
  freezes the model's density-threshold MLD field (`obs_compare.mld_density_threshold`) as the synthetic
  obs, and recovers from 0.08 through the all-on + frozen-ice adjoint (`calibrate.optimize`): **c_k=0.14974
  (rel 0.176%) in 9 iterations**, MLD misfit 3.74→3.69e-6 m² (6 orders). vs the GM twin's 43 iters — the
  MLD↔c_k signal is ~10 orders larger (C1: ∂MLD/∂c_k=+2.91 vs ∂T/∂k_gm~1e-7), so MLD calibration is cheap
  and well-conditioned (loss-normalization barely needed, J0~O(m²)). Confirms (a) the C1 sensitivity
  signal is optimizer-grade, and (b) the frozen-ice adjoint generalizes to a 2nd parameter/target. MLD is
  the right OMIP metric for TKE calibration (fast ⇒ adjoint, not EKI). No CPU twin: TKE raises on the pi
  `integrate` path (`mixing_tke` is the faithful site) — the recipe is guarded by the D1 `test_calib_twin`.
  (`scripts/paper/core2_paper_calib_tke.py`; **TKE_TWIN_OK**.)

- **[obs] A density-threshold MLD must be computed PER MONTH then averaged — never from the
  annual-mean WOA profile (Jensen's inequality).** dBM is IFREMER-blocked, so we derive the MLD
  climatology from WOA. Computing it from the annual-mean T/S profile collapses to ~20 m everywhere
  (Labrador crosses 0.03 kg/m³ by 20 m) because the deep winter convection averages out — MLD(mean
  profile) ≠ mean(MLD per profile). Fix: compute MLD for each of the 12 monthly WOA files (the model's
  own `obs_compare.mld_density_threshold`, for a consistent comparison) then average → a real seasonal
  cycle, max 319 m. (Still under-represents sporadic deep convection vs dBM's individual profiles —
  ice-masked out anyway.) Also: WOA SST is NaN on land ⇒ the obs misfit needs `where(isfinite & ok, x,
  0)` or `0·NaN=NaN` poisons the weighted sum even at weight 0 (the masked-NaN rule, obs side).
  (`scripts/tools/make_woa_targets.py`.)

- **[AD / JAX] A `RESOURCE_EXHAUSTED: Failed to load in-memory CUBIN` OOM at iteration 2 of an optimizer
  loop is a WEAK-TYPE RECOMPILE, not a memory limit.** D2a-obs (TKE→WOA MLD+SST) died at it=2 with this
  error for 8 attempts, **independent of config (all3/tkegm), N (12→4), and MEM_FRACTION (0.95/0.85)**,
  with tens of GB free — while the twin's loop ran 43 iters fine. Root cause (CPU-confirmed with a trace
  counter): the init `u0 = {"ck": jnp.asarray(1.0)}` is **weakly typed**; the first Adam update produces
  a **strongly** typed float64, so the loop calls the jitted step with a *different signature* at it=2 →
  XLA **recompiles** → a 2nd executable's CUBIN loads atop it=1's still-resident one → OOM. The twin
  never hit it because its init was explicit `jnp.asarray(x, jnp.float64)` (strong). Fix: strong-type the
  optimizer init (`jnp.asarray(1.0, jnp.float64)`). Lesson: "Failed to load CUBIN" mid-loop ⇒ suspect a
  per-iter **recompile** (weak types, Python-int/shape drift), not the allocator — verify with a trace
  counter. Then the obs calib runs all-on (job 25601631, 32 it, 52.6 GB; MLD misfit −8.3%, SST −4.8%).
  ⚠️ The 2-param `{c_k,c_eps}` fit overfits — `c_eps`→0 (unphysical) — the structural-bias compensation
  the recovered-value plausibility report catches; use `--params ck` or bound `c_eps`.
  (`scripts/paper/core2_paper_calib_tke_obs.py`.)

- **[Calibration / EKI] The slow-target GM→T/S calibration uses gradient-free EKI on the FULL all-on
  model with LIVE mEVP ice — forward-only ⇒ immune to the A8 sea-ice-rheology adjoint instability** (no
  frozen-ice approximation the adjoint twins D1/D2a needed; the whole point of the adjoint↔EKI split). D2b's
  perfect-model EKI twin (`scripts/paper/core2_paper_calib_gm_eki.py --mode twin`) recovered a planted `k_gm=1500`
  to **0.034 %** (1500.51; ensemble 1500.5±0.5) in **5 EKI iters** at a **5-day** window (10 members; the 2-day/
  6-member de-risk gave 0.065 %), misfit 1.4e-5→4.2e-11, peak **24 GB** (forward-only is light — no tape).
  Observable = basin-mean upper-ocean/thermocline T/S
  profiles (5 lat bands × 8 WOA levels × {T,S} = an 80-vec) via the tested `obs_compare.{to_obs,
  basin_mean_profiles}`; the SAME fixed reduction (fixed basin weights + a fixed common-validity mask) hits
  model AND obs ⇒ a clean *linear* observable where members differ only through the physics. ⚠️ The GM→T/S
  signal over a short window is TINY (~3e-4 °C / 1.9e-4 psu RMS across `k_gm`∈[600,1800] at 2 days) but CLEAN
  (≫ float64 noise) — EKI's covariance update is scale-free so it recovers it, **but only if Γ ≪ the
  signal²**: use auto-Γ = `(ε·ensemble-signal)²` (ε=0.05) for the twin. A *physical* absolute σ_T=0.5 °C
  would swamp the 3e-4 °C signal (Γ ≫ C_gg ⇒ no update) — the EKI analogue of D1's "normalize the loss by
  J0". This is also exactly why the short-window *obs* calibration (which must use physical σ) is weakly
  constrained — **empirically confirmed**: the obs run (`--mode obs`, WOA basin T/S over a 10-day window) recovered
  `k_gm=1356` but with an ensemble spread of **±347 (26 %, no collapse)** and a misfit that barely moved (−0.2 %,
  bowl flat ≈2.35–2.40 across [600,1800], argmin at the grid edge). The WOA misfit is IC/spin-up-dominated over
  short windows ⇒ the **twin proves the OPTIMIZER works, the obs proves the WINDOW is the limiting factor** (so the
  equilibrium GM→stratification calibration needs the multi-year production ensemble — short-window adjoint OR
  short-window EKI both under-constrain it). The recovered-value-with-uncertainty report (±347) is the rigor catch,
  the D2a `c_eps`→0 analogue: report VALUES + plausibility, never just "misfit reduced".
  (`scripts/paper/core2_paper_calib_gm_eki.py`, `fesom_jax/obs_compare.basin_mean_profiles`, `fesom_jax/eki.py`.)

- **[AD / JAX / perf] A jit that closes over the pre-stacked CORE2 forcing makes XLA constant-fold the
  `to_obs` node→cell scatter over the mesh constants — a slow ONE-TIME compile** (D2b: a single
  `scatter-add f64[64800,48]` folded for ~20 s, plus `reduce-window`/`gather` alarms over mesh constants). It
  completes (XLA's guard caps the folding) and is amortized over the many forwards of an EKI run (one compile
  per mode), so it is tolerable — but for the multi-year production EKI, pass the forcing as a **traced
  argument** (not a closed-over constant) to skip it. Two hard limits the forward-only EKI also exposed:
  **(1)** `StepForcing` is ~10 MB/step ⇒ `cf.stack(N)` caps a single pre-stacked window at ~weeks (N=480 ≈
  4.8 GB), so a multi-year window needs **chunked re-stacking** (carry state across chunks — the
  `core2_kpp_climate_run.py` per-step pattern, but in fast scanned chunks). **(2)** The all-on forward runs
  **~4.3 steps/s on an A100-80** (forward-only, mEVP live, peak 18 GB) ⇒ a few-year × 16-member × 8-iter
  production EKI is hundreds of GPU-h — a production run, NOT overnight; the overnight EKI is a scoped
  demonstration + the GPU-h projection (`--mode budget`, the EKI analogue of A7's adjoint-window de-risking).
  (`scripts/paper/core2_paper_calib_gm_eki.py`.)

- **[calibration / rigor] Held-out CV answers TWO different questions for a global scalar — pick the split to
  match the question.** Validating the TKE `c_k`→WOA-MLD calibration on independent cells: a **random** 50/50
  cell split (train+held-out share the bias structure) gives held-out reduction **≈ train** (~+2 % each) ⇒ the
  clean "**not overfitting**" test (it fits real signal, not per-cell noise). A **blocked** 60° longitude split
  (spatially independent) instead exposes spatial **transferability**: the recovered `c_k` stays robust
  (~0.22–0.24 either fold) but the held-out misfit moves **asymmetrically** — a global `c_k` *helps* the
  held-out deep-convection sectors (**+2.75 %**) yet slightly *over-mixes* the held-out low-bias sectors
  (**−0.15 %**), because the `c_k`-sensitive bias is spatially concentrated (matches the §1 C1 map). A single
  global scalar can't fix a spatially-structured bias ⇒ report BOTH (random gates "not overfitting"; blocked
  motivates spatially-varying params). The recovered VALUE being robust across ALL splits (here spread 7.3 %,
  random cross-fold scatter 1.2 %) is the strongest rigor metric — report values + plausibility, never just
  "misfit reduced". Two practical notes: **(1)** score the held-out cells via `has_aux` (their weights never
  enter the loss) so no gradient leaks from them; `--holdout none` then stays bit-identical to the full-domain
  path. **(2)** A short-window calibration only moves what the window constrains: MLD ΔRMSE is real but **SST
  ΔRMSE (~0.003 °C) sits UNDER the C↔Fortran 0.0049 °C floor** — honestly, MLD is the constrained channel, not
  SST (and the EN4 interannual-spread bar needs the multi-year series, not the staged seasonal climatology).
  (`scripts/paper/core2_paper_calib_tke_obs.py` `--holdout`/`build_holdout`, `scripts/paper/fig_calibration.py`.)

- **[§3 hybrid-ML / AD memory] The CORE2 NN-of-TKE backward is RUNTIME-peak-bound, not compile-temp-bound
  — `memory_analysis()` underpredicts by ~2.4×, and a SECOND large jitted program is what actually OOMs.**
  Training a `tke_nn` end-to-end through the full all-on global model (zstar+TKE+mEVP+GM, frozen-ice adjoint)
  OOMed the 80 GB A100 at EVERY window N≤12 — not from un-checkpointed unrolling (`integrate` already wraps
  each step in `jax.checkpoint`), but from the **single-step VJP working set** (one step recomputed during the
  scan reverse tapes ALL its full-3D-mesh intermediates — FCT edge fields at 143 MB, Redi/GM/momentum — at
  once). Decompose the OOM-vs-N requests (43.66 GiB@N12 → 38.57@N6): **~0.85 GiB/step (scan carries) + ~34 GiB
  fixed (the per-step tape, independent of window length)** — so descending N never helps. Two fixes that
  compose: **(1) nested in-step remat** — a `remat_blocks` flag through `integrate`→`step` wrapping each heavy
  block (GM, TKE/KPP/PP, momentum×3, FCT×2, Redi, vert-diff, EOS, pgf) in its OWN `jax.checkpoint` so the
  reverse sweep recomputes ONE block at a time (`jax.checkpoint` is the identity in the forward ⇒ bit-identical
  values, gradient-identical; `remat_blocks=False` default ⇒ byte-identical no-trace-change path — verified
  pi forward Δ=0, grad rel=0). **(2) driver: compute baseline/final misfits by reusing the already-compiled
  `model_ts` executable, NOT a separate `jax.jit(raw_loss_TS)`** — with `XLA_PYTHON_CLIENT_PREALLOCATE=false`
  (mandatory — `=true` OOMs the truth forward's CUBIN load, the D2a it=2 gotcha) BFC never returns a freed
  region, so a second ~11 GiB executable arena fragments the pool and the grad can't grow its ~38 GiB region.
  RESULT: runs at **N=10** (peak 39.3/81 GB) where it OOMed before — grad-check FD↔AD `rel=1.6%` (the
  NN-weight gradient through the GLOBAL model is correct) and the T/S evolution recovers (misfit 0.15×). Two
  measured truths: **(a)** the **recovery LOOP** (`value_and_grad`) has huge headroom (39/81 GB at N=10) — only
  the OPTIONAL standalone grad-check OOMs above N=10 (a fragmenting 2nd program right after the truth forward),
  so `--no-grad-check` (gradient already proven) admits a much longer window. **(b)** a 5-h window recovers the
  T/S evolution + the gradient but NOT the induced-mixing FIELD (corr_active 0.118 ≪ 0.9): a rich per-column NN
  multiplier is **under-constrained** by short-window evolution (classic non-uniqueness; cf. D2c spatial
  transfer) — field recovery needs a longer window (or the cheap-long-window pi recipe `test_nn_twin.py`).
  Build a compile-only `memory_analysis()` probe to size forward-vs-backward and validate a remat fix BEFORE a
  full GPU run — but trust RUNTIME OOM (the BFC `bfc_allocator.cc` "ran out trying to allocate" line + the
  region-growth attempts) for the true ceiling, not the compile-temp. (`fesom_jax/step.py` `remat_blocks`/`_ckpt`,
  `fesom_jax/integrate.py`, `scripts/paper/core2_paper_nn_twin.py`, `scripts/archive/core2_nn_twin_memprobe.py`.)

- **[§3 hybrid-ML / identifiability] The per-column NN mixing FIELD is NOT recoverable from short-window
  T/S evolution — equifinality — and batching DIVERSE short windows does NOT fix it; only a CONTINUOUS
  long window can (O(√N) checkpointing makes one fit a single GPU).** The CORE2 single-window adjoint is
  memory-capped at N≈10 (~5 h). At that window the NN-weight gradient is exact (FD↔AD 1.6 %) and the T/S
  evolution recovers (misfit ratio 0.05–0.15), but the induced c_k-multiplier FIELD does NOT: corr_active
  +0.118 (early-stop) → **−0.006** (converged, N=10) → **−0.246** (K=8 consecutive 1.67-d chunks) →
  **−0.484** (K=8 SEASONAL chunks, Apr–Dec). Recovery gets *more anti-correlated with more/diverse
  windows* — classic mixing-closure equifinality: over a 5-h window the multiplier PATTERN barely imprints
  on T/S (only the net mixing does), so the optimizer fits the evolution via a compensating, uncorrelated
  field. **Batching adds STATE diversity but each chunk's gradient is severed (independent) ⇒ each is still
  a 5-h problem ⇒ no imprint.** What imprints the field is a CONTINUOUS gradient over a long window (days).
  Three practical results: **(1) batched windows** (`core2_paper_nn_twin_batched.py`) — K chained/seasonal
  N-step chunks, FULL-BATCH grad accumulation (G=Σ_k g_k, one chunk backward live at a time via
  device_put/free) — memory is K-INDEPENDENT (peak ~43 GB at any K), the right tool for E2 obs-training
  (reduce obs misfit, which does NOT need field identifiability) but NOT for perfect-field recovery.
  Seasonal-diverse chunk states come from `core2_kpp_climate_run.py --snapshot-every` (monthly State
  pickles; `core2_nn_snapshots_1yr.sbatch`). **(2) O(√N) two-level checkpointing**
  (`integrate.py` `remat_segments=-1`) — restructures the scan into S≈√N outer segments × M inner steps,
  both checkpointed ⇒ the backward stores ~**2√N** carries not N (the N×|State| stack is what OOMs long
  adjoints). Forward bit-identical, gradient identical (pi Δ=0, rel=0) ⇒ a *continuous* N≫10 window fits
  one A100. **(3) multi-GPU adjoint workaround:** the ragged_all_to_all transpose is the buggy collective
  ([[jax-ragged-a2a-grad-bug]]); the **all_gather halo (`use_ragged=False`) is autodiff-correct** (tested
  sharded-grad==dense, `test_gradient_sharded`) and `run_steps_sharded` already routes the full all-on NN
  config — so per-device tape ~1/P for even longer windows, composes with O(√N). New time bottleneck once
  memory is solved: a continuous N-step backward costs ~N×recompute/iter, so very long windows (N≫100) are
  GPU-h-bound, not memory-bound. (`fesom_jax/integrate.py` `_run_steps`/`remat_segments`.)

- **[§3 hybrid-ML / multi-GPU adjoint] The sharded all_gather adjoint is CORRECT (sharded NN-grad == dense,
  twin reproduces the dense recovery), but it took two fixes — and the multi-GPU run FALSIFIES the "only a
  long continuous window imprints the field" hypothesis: the stiff all3 adjoint amplifies EXPONENTIALLY with
  window length (the chaotic-adjoint horizon), so the usable window is SHORT and field recovery is BEST at the
  SHORTEST window, not the longest.** Unblocking the multi-GPU NN twin ([[e1-nn-twin-memory-fix]]) over the
  all_gather halo (`use_ragged=False`, the autodiff-correct collective; ragged_all_to_all's transpose is the
  buggy one, [[jax-ragged-a2a-grad-bug]]) needed: **(1) the TracerArrayConversionError** — wrapping
  `run_steps_sharded` in `jax.grad` hit `_to_global_sharded`'s eager `np.asarray` on tracers; fix
  (`integrate_sharded.py` `return_grad_fn`): make `params` a REPLICATED `shard_map` INPUT and device-place the
  constant folded mesh/state/forcing/op ONCE outside the returned closure, so the grad trace never reaches the
  placement. **(2) The sharded-grad NaN** (forward finite, `|g|=nan`, sharding+multi-step ONLY) — a
  **masked-NaN-in-reverse-mode** bug. Sharding pads local arrays to `Lmax` (`_default_pad`: float→1.0,
  bool→False, int→0), creating all-dry PADDING columns the dense mesh never has. `cvmix_tke`'s surface-flux
  denom `dzt_surf = where(is_surf, dzt, 1)` divided by `dzt[0]=0` there: the driver only sets
  `dz_trr[0]=hnode/2` where ITS `is_surf=(k==nzmin)` fires, but a padding node has `nlevels_nod2D=0` ⇒
  `nzmin=-1` ⇒ `dz_trr[0]` stays 0, while the core's hardcoded `is_surf=(k==0)` still computes the flux. The
  forward is MASKED finite (`is_wet_iface` all-False on the padding column ⇒ the `d_tri` identity override
  drops it), but REVERSE hits `cotangent(0)·∂surf_flux/∂cd(inf)=NaN` that leaks via `cd=tke_cd·m_NN` into the
  NN weights. Fix: the `dzt>0` guard `where(is_surf & (dzt>0), dzt, 1)` (mirrors Part 4's `dzt_s`) —
  **bit-identical on real meshes, 38/38 TKE tests pass.** GENERAL RULE: a forward that is finite-because-masked
  can still NaN in reverse — guard the non-smooth op (`/ sqrt pow log`) at its SOURCE (double-where), not at
  the masked output; and SHARDING introduces degenerate (all-dry padding) lanes a dense-clean adjoint never
  exercised, so re-audit every masked op for the sharded path. (XLA's CPU `shard_map` backend SEGFAULTS at the
  CORE2 mesh size ⇒ verify sharded autodiff on GPU, not CPU.) **(3) The validated capability + the falsified
  hypothesis.** Sharded multi-step NN-grad == dense (`|g|`=9.62 vs 9.63 at N=4) and the sharded twin reproduces
  the dense recovery (evolution misfit ratio ~0.14, corr_all ~0.80, corr_active ~0.25 at N=4) for the full
  TKE+NN+GM+ice(frozen)+zstar config at P=4 N=48, 24.7 GB/dev — so the all_gather reduce-scatter transpose is
  autodiff-correct end-to-end. BUT the it=0 gradient norm explodes with window: `|g|` = 9.6(N4) → 12(N6) →
  **2.5e4(N8)** → 4.6e15(N12) → 2.4e124(N48), a sharp onset between N=6 and N=8; recovery (evolution gate)
  holds only for **N≤6**, N≥8 DIVERGES (loss 2→8). This is the recurrent state-transition Jacobian compounding
  (stiff/chaotic adjoint): finite post-NaN-fix, but the gradient DIRECTION becomes the fastest-growing unstable
  mode, so `optax.clip_by_global_norm` bounds the magnitude (no float64 g²-overflow) yet does NOT fix the
  divergence (raw AND clipped Adam both diverge at N≥8). AND field corr is BEST at the SHORTEST window (N=4:
  corr_all 0.80–0.83) and DEGRADES with N (N=6 0.51, N=8 negative) — so the multi-GPU run FALSIFIES the
  [[d2-calibration-complete]] "only a continuous long window imprints the field" expectation: longer continuous
  windows do not help and (N≥8) break the adjoint. Equifinality is fundamental for this stiff closure; the
  usable-adjoint window is shorter than any window that would push corr past ~0.83. **Multi-node N≫48 is moot
  for field recovery** (it explodes harder, not better) — the binding constraint is the chaotic-adjoint horizon,
  not memory; gradient-based stiff-closure recovery needs shadowing/regularization, not bigger windows.
  **FIELD recovery at the usable short window (the locked §3 twin result):** an amp-sweep at N=4 found a
  Goldilocks truth perturbation `--truth-amp 2.0` (vs 4.0): `corr_active` 0.32→0.56, `corr_all` 0.83→**0.88**,
  evolution misfit 0.052. Weaker (amp 1.5) gives too little signal (evolution fails); DRIVING THE LOSS LOWER
  BACKFIRES (the stiff optimization destabilizes past loss~0.15) and `corr_active` is INSENSITIVE to further
  loss reduction ⇒ the strong-anomaly quartile is equifinality/saturation-limited (those columns re-equilibrate
  within the short window ⇒ least identifiable). So the twin gate was REFRAMED: PRIMARY = `corr_all` (bulk
  multiplier field, tol 0.8) + `corr_pw` (perturbation-weighted) reported; `corr_active` kept as a DIAGNOSTIC,
  not gated. Canonical §3 sharded twin = amp=2.0 N=4 ⇒ evolution recovered + bulk field recovered (corr_all
  ~0.88) = `NN_TWIN_SHARDED_OK`. (`fesom_jax/cvmix_tke.py`, `fesom_jax/integrate_sharded.py`,
  `scripts/paper/core2_paper_nn_twin_sharded.py`, `scripts/debug/verify_sharded_tke_grad.py`,
  `scripts/debug/repro_sharded_grad_nan.py`.)
- **[§3 hybrid-ML / obs training / offline-online gap] An NN mixing closure trains end-to-end through the
  global adjoint to reduce REAL held-out obs misfit — but the short-window optimum does NOT deploy, and the
  fix for the *instability* does not fix the *misalignment*.** E2 (`scripts/paper/core2_paper_nn_obs.py`, all3
  frozen-ice adjoint) trains `tke_nn` over the 12 monthly snapshots (batched SEASONAL short windows, N=12,
  gradient accumulated) to reduce MLD/SST-vs-WOA through the D2a obs operator. It WORKS as an obs reducer:
  held-out MLD **−2.1%** = train −2.1% (the D2c clean no-overfit bar), bounded multiplier ⇒ PD diffusivities,
  a spatially-structured correction a global scalar can't make. BUT a long forward-only deployment (90 d,
  default NN→0 vs trained) exposes the **offline-trained/online-deployed gap** in two layers: **(1) naive
  training is UNSTABLE** — minimizing the 5-h MLD misfit drives a **bang-bang over-mixing** multiplier (mean
  2.8×, saturating BOTH [1/3,3] caps) that lowers the short misfit but **blows up the 90-d MLD ×2–4**; the
  data loss itself OVERSHOOTS (non-monotonic — best at it≈15, worse by it≈43). **(2) even when stabilized,
  the benefit does NOT persist** — three fixes (KEEP-BEST iterate not last; a **trust-region reg** =
  area-weighted penalty on `(log m)²` toward default mixing, which is 0 at NN→0 so the bit-identical
  invariant holds; a tighter `m_max`=2) make the NN deploy STABLY (drift ≈ default, T/S 1.01×, finite +
  physical throughout) but its long-forward MLD is still WORSE than default at EVERY horizon (+11%
  seasonal-mean). Root cause: the short-window adjoint optimizes the **FAST** (6-h) MLD response, which is
  **misaligned** with the **SLOW** deployed equilibrium — the recovered net multiplier even flips *below* 1
  (less mixing helps 6 h) opposite D2a's held-out-validated "more mixing deepens MLD" equilibrium direction.
  A **uniform-multiplier deployment diagnostic** (`--const-mult`) PROVES the misalignment is a wrong-sign, not
  an unimprovable metric: a global **2× IMPROVES** the 90-d MLD (+0.5%, stable) and a **0.7× WORSENS** it
  (−0.4%) — monotone in D2a's direction — yet the short-window-trained NN sits at net 0.97× (wrong side).
  So the **deployed MLD is a SLOW target** (a longer differentiable rollout or EKI, or a physically-informed
  prior toward the D2a optimum), the SAME adjoint↔EKI
  boundary as GM→T/S ([[d2-calibration-complete]] D2b) — now for the NN closure. **Methodological takeaway:
  the long-forward drift+persisted-benefit gate is ESSENTIAL** — a held-out *short-window* obs reduction is
  necessary but NOT sufficient for a deployable closure; reporting it alone (as offline ML-closure papers
  do) hides the online failure. The structure-preserving bounded multiplier + trust-region reg are what buy
  *stability*; *persisted benefit* needs the slow-target tool. (`scripts/core2_paper_nn_obs.{py,sbatch}`,
  `scripts/paper/core2_paper_nn_obs_diag.sbatch`, `scripts/paper/fig_hybridml.py`.)

## Long-window experiments (PART A) — `docs/plans/20260618-fesom-jax-longwindow-experiments.md`

- **Task A1 — Foundation multi-year DRIFT VERDICT (`FOUNDATION_MULTIYEAR_OK`).** The 3-yr all-on foundation
  climate (zstar+TKE+mEVP+GM, job 25740424) is a USABLE base — and the verdict is decided by NUMERIC bars on
  the drift **slope**, never a field's level. Upper-ocean (0–700 m) volume-weighted basin-mean T drift
  **halves year-over-year** (−0.049 → −0.024 °C yr⁻¹; tail ≪ the 0.1 bar), S is flat (−0.0006 PSU yr⁻¹), and
  Arctic m_ice annual-mean drift decelerates (+0.32 → +0.15 m yr⁻¹, multi-year ice building toward
  equilibrium). Physical across ALL 36 monthly snapshots: finite, min wet-layer hnode 4.55 m, max|vel| 2.43,
  |SSH| 1.98. **Two gotchas that would false-fail a naive check:** (1) the **hnode>0 test MUST mask to wet
  layers** (`node_layer_mask`) — the raw `min(hnode)` is 0 on dry/below-bottom lanes; (2) the local-SST
  physicality floor must be the **salinity-dependent freezing point** (`T_f ≈ −0.054·S` ⇒ ~−2.1 °C at
  S≈39), NOT −1.9 — an instantaneous ice-edge SST of −2.11 °C is physical, and a −1.9 floor would wrongly
  reject it. The drift-metric reducer (area/volume-weighted, NaN-as-mask, guarded-denominator → finite) is
  unit-tested (`LW_DRIFT_SEAM_OK`). Drift source = the monthly-mean netCDF (snapshot sampling noise would
  swamp the signal); snapshots give only the hnode/|vel|/finite physicality series. (`scripts/
  core2_lw_foundation_check.{py,sbatch}`, `scripts/tests/test_lw_foundation_check.py`.)

- **Task A3 — restartable + parameter-injectable forward seam (`LW_FORWARD_SEAM_OK`).** `core2_kpp_climate_run.py`
  gains `--load-state` (restart from a saved State pickle) and `--ck` / `--nn-pkl` (inject `Params` via
  `calibrate.build_params({'tke_c_k': …})` / `{'tke_nn': …}`) — the one fix B1 (restart from the spin-up),
  D2 (restart + c_k±δ FD) and F (restart + the trained NN) all needed. **The LOAD-BEARING restart detail:**
  a State saved after step k already carries the AB2 history (`T_old`/`S_old`/`uv_rhsAB`/…), so the
  continuation must run **`is_first_step=False` throughout** (`is_first_step=(i==0) and not loaded`) — re-
  cold-starting the AB2 first step would corrupt it. With that, a restart is **BYTE-IDENTICAL** to never
  having stopped (pi-mesh save→pickle-roundtrip→continue test, k=1 and k=3). **Second subtlety:** even on
  restart `sst0` is STILL computed from the IC (`phc_initial_state`), because it builds the forcing's
  static `a_ice` mask — deriving it from the restart state would change the mask and break continuity with
  the trajectory being continued. No-flags ⇒ `params=None` passed (not `Params.defaults()`) ⇒ the byte-
  identical default path is untouched. Plus a `/work`-discipline guard: `--save-state`/`--snapshot-dir` must
  resolve under `/work` or the run aborts. (`scripts/tests/test_lw_forward_seam.py`.)

- **Task B0 — the ensemble-averaged adjoint seam (`LONGWINDOW_SEAM_OK`).** `fesom_jax/longwindow.py` is the
  GENERIC mechanism (no physics) for the Lea/Allen/Haine 2000 ensemble adjoint: `spread_indices`/
  `seed_starts` (host-side seed selection along a reference trajectory — even-spaced or rng-jittered,
  works for in-memory stacks AND on-disk snapshot files), `average_grads` (Welford **streaming** mean +
  across-burst **standard error**, leafwise over a pytree, masking non-finite burst lanes per the project
  masked-NaN contract — a diverged burst's NaN doesn't poison the mean), `convergence` (the running-mean-
  vs-#bursts diagnostic + the burst count at which it settles). **Validated on Lorenz-63** (the canonical
  chaotic benchmark): FD truth d⟨z⟩/dρ = **1.009**; a SINGLE long-window adjoint **DIVERGES** (+1.1 at
  T=0.5 → −368 at T=10 → +9.5e5 at T=20 — exponential in the window); the ENSEMBLE AVERAGE of K=4000 short
  bursts (T=0.5, N=50 dt=0.01) recovers it within **16.2%** (T=0.75 → 12.8%), the running mean stabilizing
  well before K. **The window-length sweet spot is the empirical preview of the C1 crux:** too short
  (T=0.3 → 44% err, the climate response undeveloped) OR too long (T≥1.5 → >27% err with huge across-burst
  stderr, bursts starting to blow up) both degrade — only a MODERATE window both develops the response AND
  stays below the chaotic blow-up. Efficiency gotcha: collect the reference trajectory with ONE `lax.scan`
  emitting the full state per step + host-subsample, NOT a Python loop of many short scans (10000 scan
  dispatches → minutes; one scan → ~1 s). Total test 2.2 s on CPU. (`fesom_jax/tests/test_longwindow.py`.)

- **Task C1 — frozen-ice clean-gradient horizon + the sign-flip (`SIGNFLIP_HORIZON_OK` → Part D).** THE make-
  or-break long-window measurement. Frozen-ice adjoint (`IceConfig(adjoint_mode="frozen")`), full all-on
  config, **window-mean MLD** observable = the per-step area-weighted mean MLD accumulated into a **(State,
  MLD-acc) tuple carry** run through `integrate._run_steps` (the tested √N two-level checkpointing — reused,
  NOT re-implemented; scripts-only, zero library surface). Seeding at a DEVELOPED snapshot ⇒ `is_first_step=
  False` throughout ⇒ a uniform scan, **no eager first step** (the simplification that makes the accumulator
  clean). Swept N at two foundation yr-3 seasonal states (NH deep-winter `037440` + summer `044640`).
  **RESULT (both seeds, near-identical):** `d(window-mean MLD)/d(c_k)` is **+slow/right** (D2a's "more mixing
  DEEPENS MLD") from the SHORTEST window (N=12 = 6 h: winter +0.77, summer +0.90) — **there is NO fast-wrong
  regime to flip from** — and stays clean (|grad| O(1), best-h FD sign-agree, 37–43 GB) through **N=48 (1 d)**,
  then **BLOWS UP EXPONENTIALLY**: N=96 (2 d) |grad| 2e4 / 1e6, N=192 (4 d) **5e15 / 2e10**. So **N\* ≤ 12 ≪
  N_blow = 96** ⇒ a clean, well-conditioned, slow-signed window (≤ 1 d) exists below the blow-up ⇒ **simple
  ensemble-averaging (Part D) is VIABLE; the adjoint-escalation Part E (shadowing/NILSAS) is NOT needed.**
  D1 burst window = **N=24 (0.5 d)** (cleanest; summer N=48 plateau 0.61 = blow-up onset). **Two methodology
  notes:** (1) the MLD density-threshold crossing is piecewise-constant in the level it picks ⇒ the SECANT
  FD is **kink-noisy across h** (winter N=12 h=1e-4 gave FD −7.56 vs AD +0.77 — a level-straddle artifact, NOT
  an AD error) ⇒ gate blow-up on **|grad| magnitude + best-h FD SIGN agreement, NOT plateau<1%**; (2) the
  frozen-ice clean horizon (N≤48, 1 d) is much LONGER than the stiff EXACT-ice NN-twin's (N≤6,
  [[multigpu-sharded-adjoint-horizon]]) — **freezing the mEVP rheology adjoint is what buys the usable window**.
  The §3 "wrong sign" ([[e2-nn-obs-offline-online]]) was the deployed-NN-over-90-d problem, NOT this window-
  mean adjoint sensitivity (correctly signed even at 6 h). (`scripts/core2_lw_signflip.{py,sbatch}`,
  `scripts/paper/fig_signflip.py`.)

- **Task A2 — 5-yr spin-up: a "blow-up" that was a PHYSICAL current vs a too-tight cap (`SPINUP_5YR_OK`).**
  The 5-yr all-on spin-up tripped the run's `max|vel|≥3.0` stability abort at year ~4.6. **Lesson: localize
  before assuming a model instability.** Loading the last pre-trip snapshot and finding the max-velocity
  elements showed it was **LOCALIZED** (~13 elements, 0.017% of the domain) at **lon~47°E lat~4°N — the
  Somali Current** — at the **surface**, **ice-free**, in **July**: exactly where/when the real Somali
  Current peaks (~3–3.5 m/s under the SW monsoon, one of Earth's fastest currents). So the 3.0 cap was an
  arbitrary safety threshold too tight for a *physical* boundary current (and a 10-yr reference hits it every
  summer). **Fix:** raised `VEL_ABSMAX` 3.0→5.0; a restart-probe from the pre-trip snapshot showed the jet
  **peaks ~3 and SUBSIDES** (worst |vel|=2.96 over the next 175 d, did NOT climb to 5.0) ⇒ physical, base
  recoverable. The completed base equilibrated: upper-ocean 0-700 m T drift yr3→4 0.018 °C yr⁻¹ (falling).
  Also added `--start-month/--start-day` to the driver for mid-year `--load-state` restarts (the probe needed
  the July forcing; ±1-day forcing offset is negligible for a developed base). (`scripts/paper/core2_lw_spinup_finish.sbatch`.)

- **Task D1 — probing-design findings (multi-target + window choice + robust ensemble).** The 10-yr reference
  is target-agnostic: `core2_lw_avgadj.py --target {mld_ck, t100_kgm}` gives d(any climate diagnostic)/d(any
  param) from ONE reference (2 swaps: observable + parameter; all-on config drives both). **Window:** N=48
  (1 d) beats N=24 (0.5 d) — it captures MORE of the slow response (MLD +2.5 vs +1.5 m; GM d(100m-T)/d(k_gm)
  **+7.9e-7 vs +2.4e-7 — ~3×**, the GM signal is window-dependent ⇒ still developing ⇒ the slow eddy
  response, the adjoint↔EKI boundary visible as window-growth ⇒ FD likely larger). **But N=48 is the C1
  clean-horizon EDGE:** individual unstable (summer) seeds amplify before the N_blow=96 average, contaminating
  the plain MEAN (smoke: mld_ck mean +52 vs median +3, one burst +303). **Fix = a MAD robust filter** (drop
  bursts with |g−median| > 5×MAD — the seeds past THEIR clean horizon; a no-op at N=24). ⚠️ a `median(|g|)×k`
  threshold is FRAGILE at small K (multiple outliers inflate the median → one slips through, even flipping the
  kept-mean sign) — use **MAD from the median**, the standard robust scale. (`scripts/core2_lw_avgadj.{py,sbatch}`.)

- **Task B1 — the 10-yr reference + REF_10YR_OK verdict.** The 10-yr all-on forward (restart from
  `spinup5_state.pkl`, job 25748365, 8.6 h) ran clean: **worst |vel|=2.735 over the entire decade** — the
  Task-A2 Somali-Current cap (5.0) held with margin at the full 10-yr scale, the strongest possible validation
  of that fix (the per-step monitor is a far tighter physicality check than any snapshot spot-check). The
  verdict script (`core2_lw_ref_check.py`) **reuses the A1 reducers verbatim** (`load_weights`, `read_climate`,
  `decel`, `lin_slope_per_year`) — the same falsifiable drift instrument over 10 yr, only the VEL cap bumped
  3.0→5.0 — and adds the climate observable itself: the 10-yr-mean MLD computed **on the actual snapshot
  States via `ale.live_geometry` + `obs_compare.mld_density_threshold`** (the EXACT D1 code path, NOT a static-Z
  monthly-mean proxy). Two findings that gate D1: (i) the upper ocean has **essentially equilibrated** by yr 6
  — T0700 half-drift −0.018→−0.0007 °C/yr, decade lin-slope −0.0071 (a 5-yr spin-up + 10-yr ref reaches a near-
  stationary base, vs the 3-yr foundation's −0.024); (ii) the **MLD is stationary** across the decade (35.1–37.8
  m, mean 36.6 m), so "d(10-yr-mean MLD)/d(c_k)" is well-posed — a drifting observable would make the long-mean
  target ambiguous. **Sizing gotcha:** the frozen-ice adjoint burst is ~60 s steady-state at N=48 (1 d) after a
  ~200 s first-burst JIT compile (~32 s at N=24) ⇒ K=200 ≈ 3.4 h **per target**. The two-target `for`-loop in
  one 3.5-h sbatch would time-cut the second target — **split into independent single-target jobs** (matches the
  "parallelism = many INDEPENDENT burst jobs" design) with a 5-h wall each. (`scripts/paper/core2_lw_ref_check.py`.)

- **Task D1 — the adjoint↔TLM `--mode` switch (forward-mode mirror) + a free transpose validation.** The
  ensemble-averaged-sensitivity harness is **direction-agnostic**: both modes seed the SAME reference snapshots,
  same forcing-at-seed-date, same N-window, same MAD filter + streaming average — only the AD transform + the
  parameter/observable SHAPE flip. `--mode adjoint` (reverse, `jax.grad`): param = [nod2D] FIELD, observable =
  SCALAR ⇒ map `d(scalar)/d(param_i)` ("where to tune"), scalar = Σ map. `--mode tlm` (forward, `jax.jvp`): param
  = SCALAR (one global knob, broadcast to the field inside `params_from` so the unit tangent = a uniform bump),
  observable = [nod2D] FIELD ⇒ map `d(field_j)/d(param)` ("spatial fingerprint"), scalar = area/vol-weighted mean
  of the map. **The two scalars are the SAME directional derivative `dO/d(uniform θ)` — a built-in transpose
  check:** on 4 shared seeds the adjoint Σ-map (+1.52493) and the TLM weighted-mean (+1.51373) agreed to **0.73%**
  (per-burst ~1%). **Implementation:** ONE `window_mean(theta, …)` serves both (mode-set `acc0`: scalar vs field;
  the observable's reduction); only the outer transform differs (`jax.grad` vs `jax.jvp(…, (jnp.ones_like(θ),))`).
  A unified per-node weight `u` (1 for adjoint → Σ; normalized `w_scalar` for tlm → weighted mean) reduces a map
  to its scalar in both. **Forward-mode is leaner+faster:** no tape ⇒ `checkpoint=False` (plain scan) ⇒ peak **22
  GB vs 39 GB** and ~14 s/burst vs ~31 s (N=24) — only a longer first compile. **Map magnitudes are transposes:**
  TLM `|map|max`~5000 (a single convection node's MLD is very sensitive to `c_k`) vs adjoint ~0.03 (each node is a
  sliver of the GLOBAL-mean sensitivity) — large local TLM values with a moderate +1.5 global mean is correct,
  not a blow-up. The chaotic `N_blow` horizon + the need for ensemble-averaging apply to BOTH (TLM and adjoint
  share the linearization's singular values) — forward vs reverse changes only WHICH dimension is cheap.
  (`scripts/paper/core2_lw_avgadj.py --mode`, validation smoke job 25762879.)

- **Task D1 — the production climate-sensitivity RESULTS + the K=200 transpose nuance (per-burst exact,
  ensemble-mean noisy).** The Part-D payoff on the 10-yr reference (K=200, N=48, ~18-d cadence, MAD-filtered;
  jobs 25758787/8 adjoint, 25763255 tlm): **`d(10-yr-mean MLD)/d(c_k) = +1.458 ± 0.498 m`** (+slow/right —
  more mixing DEEPENS the climate-mean MLD, the D2a sign at the CLIMATE horizon; converged n_stable 134/144,
  full-domain finite map) and **`d(mean 0-100m T)/d(k_gm) = +4.12e-7 ± 1.50e-7 °C`** (positive, ~36% SE —
  small at a 1-d window, the adjoint↔EKI boundary). Both `AVG_ADJ_SENS_*_OK`. **The KEY ensemble lesson:**
  the adjoint↔TLM transpose is exact PER BURST (the K=4 matched-seed smoke agreed to 0.73%), but the K=200
  ENSEMBLE means diverge — adjoint filtered-mean **+1.458** vs TLM **+1.749** (**20%**) — while the robust
  MEDIANS agree (+1.70 vs +1.59, **6.7%**). **Why:** the TLM *response* field `d(MLD_j)/d(c_k)` is heavy-
  tailed (sharp deep-convection nodes, `|map|max ~1.7e6`), so its area-weighted MEAN is tail-dominated and
  noisy (SE **±4.92** vs the adjoint's smooth global-mean-sensitivity SE **±0.50**); the two means are
  statistically CONSISTENT (the 0.29 gap ≪ the TLM SE) but the **median is the right ensemble comparator**,
  not the mean. Takeaway: when comparing a reverse-mode (smooth, well-determined) reduction against a forward-
  mode (sharp, tail-dominated) one, validate the transpose on MATCHED SEEDS per-burst and compare ensemble
  MEDIANS — don't expect the heavy-tailed mean to land on the smooth one. The TLM filter still dropped 56/200
  (same June/Dec amplifiers) and kept-mean≈median, so it IS well-behaved — just intrinsically noisier per the
  physics, not a bug. **Plotting (`scripts/paper/fig_avgadj.py`):** one script renders any `lw_avgadj_*_map.npz`
  (map panel + across-burst convergence panel); the heavy-tailed TLM map needs a **signed-log (`SymLogNorm`)**
  colour (`--symlog auto` ⇒ on for tlm, off for adjoint) or the few extreme nodes wash out the broad
  fingerprint — adjoint maps stay linear (99th-pct symmetric clip). Figures: `fig_avgadj_climate.png` (both
  adjoint targets), `fig_avgadj_tlm.png` (the TLM fingerprint), `fig_avgadj_transpose.png` (adjoint-smooth vs
  TLM-sharp side-by-side — the transpose made visual). (`scripts/{core2_lw_avgadj,fig_avgadj}.py`.)

## GMD model-description paper (usability: portable restart, streaming output, YAML config)

- **Task A1 — device-count-portable sharded restart (`RESTART_PORTABLE_OK`).** `write_restart`/`read_restart`
  in `zarr_output.py` round-trip the **FULL** prognostic `State` across **any** device count (save P=4 → load
  P=2 AND P=2 → P=4, both bit-identity). **Two load-bearing details:** (1) enumerate leaves via
  **`dataclasses.fields(State)`** (pytree-flatten-equivalent), NOT a `*_old` name-glob — a glob silently drops
  the momentum AB2 slot `uv_rhsAB`, `sigma11/12/22`, `tke`; the test asserts every leaf has its own on-disk
  dataset (no-silent-drop) with a per-leaf distinct signature so a dropped/zeroed/mis-scattered entity is
  caught. (2) the **read is field-by-field streaming** — `reconstruct_global` ONE leaf to a dense global
  (partition-INDEPENDENT, the gid/owned maps already dedupe redundantly-owned elem/edge), `device_put`-shard to
  the new partition, free, next leaf ⇒ host peak ≈ one global field (~4 GB at NG5), never the ~40-leaf State
  co-resident (~80 GB). Portability is free because the on-disk format is gid-keyed/global-canonical: re-gathering
  from the COMPLETE global field fills the NEW partition's halo lanes correctly (a halo lane is just another gid
  in `myList`). Tested on CPU fake-devices with a new **halo-free block partition** (`partit.synth_block_partition`)
  — restart never exchanges halos, so it needs no real `dist_<NP>` files (and no `ragged_all_to_all`, which is
  GPU-only).

- **Task A2 — streaming time-mean/variance output (`STREAM_OUTPUT_OK`).** `OnlineStats` (Welford single-pass) in
  `zarr_output.py` accumulates per-grid-point mean+variance over a `{name: array}` dict **without storing every
  step** ⇒ a multi-year run yields the mean state AND the EKE map (`eke_from_stats` = ½⟨u'²+v'²⟩ from the velocity
  variance) at the cost of 2 extra copies per tracked field. It is a **registered pytree** (leaves = `count` scalar
  + the mean/M2 dicts) so it flows through `lax.scan` (accumulate INSIDE the sharded step loop) or a Python chunk
  loop — every op is element-wise ⇒ sharding-preserving. **Masked/dry-lane finiteness for free:** the Welford
  denominator `count` is ≥1 after the first sample, so a constant-0 dry lane has mean 0 / var 0, no `0/0` (the AD
  masked-lane rule, here for the forward accumulator). Matched offline `numpy.var`/`mean` to ≤1e-12. Snapshots are
  a thin cadence wrapper (`snapshot_due`/`write_snapshot`) over the existing gather-free `write_state_zarr`.

- **Task A3 — unified `RunConfig` + single-YAML (`RUN_CONFIG_OK`).** `run_config.py` composes the existing
  per-physics sub-configs (Ale/GM/Kpp/Tke/Ice) + the **promoted** run-dependent scalars (the viscosity γ's,
  dt + a cold→prod ramp, the tracer scheme selector) + the run-orchestration spec, all from ONE YAML. **The
  bit-identity mechanism:** every promoted constant becomes a `NamedTuple` (`ViscConfig`/`TracerConfig`) whose
  DEFAULTS equal the `config.py` module constants, threaded as a `visc_cfg=None`→`_DEFAULT_VISC` kwarg through
  `momentum.visc_filt_bidiff` → `step` → `step_jit`(static_argnames) → `integrate`/`run`/`run_step(s)_sharded`
  — so `None`/defaults trace to the SAME float literals ⇒ byte-identical (43 momentum + 90 step/ale gates
  unmoved; `RunConfig.defaults()` step == bare `step()` over 5 steps). **Two gotchas worth recording:** (1) the
  NG5 `visc_gamma1=0.2` promotion is INVISIBLE on the pi mesh — the flow-aware term `max(gamma0, gamma1·|Δu|)`
  is dominated by the `gamma0=0.003` floor at pi's tiny velocities, so γ1 only bites for `|Δu| ∈ ~(0.03, 0.35)`;
  test the threading by driving `visc_filt_bidiff` directly with a velocity field in that band, NOT a pi forward.
  (2) tracer **num_ord is hard-coded into the MFCT/QR4C reconstruction kernels**, so `TracerConfig` is a
  *validator*, not a switch: it raises `NotImplementedError` for any scheme ≠ the implemented `(0,1)` (NG5
  matches ⇒ zero tracer work; CORE2's scheme is OPEN — a mismatch is a kernel change, not a toggle). YAML schema
  is sparse (`null`=physics-off, `{}`=on-with-defaults, only NON-default overrides emitted); unknown top-level
  or sub-config keys raise (no silent typos). `configs/ng5.yaml` pinned; `configs/core2_full.yaml` = placeholder
  + TODO. pyyaml added to the env (A7 pins it in `pyproject.toml`).

- **Task A4 — per-step time-varying forcing on the SHARDED multi-step path (`SHARDED_FORCING_OK`).** The
  forcing itself was always built (`surface_forcing.py`, JRA55+L&Y bulk — it drove the CORE2 5+10 yr); the gap
  was that `run_steps_sharded` holds forcing CONSTANT across its `lax.scan` (the multi-node path only ever ran
  TIMING benchmarks, where the per-step cost is forcing-value-independent). NG5 is the first run that is BOTH
  multi-node AND needs a seasonal cycle ⇒ `run_steps_sharded_forced` folds the partitioned forcing
  (`partition_step_forcing` → `[P, n_steps, Lmax]`) to a `[n_steps, P*Lmax]` scan `xs` with
  `PartitionSpec(None,'p')` (`_fold_forcing_seq`: transpose P↔T then fold) so each `shard_map` device scans its
  `[n_steps, Lmax]` slice and step `i` gets its own forcing. Kept as a SEPARATE function ⇒ the constant
  timing/scaling path is byte-unchanged. **`bootstrap_ab2` flag** = the restart-continuation seam: a cold/
  post-dt-ramp chunk does step-1 `is_first_step=True`, a mid-run chunk carries AB2 forward (False) ⇒ chained ==
  continuous. **Two test gotchas:** (1) JRA55 is piecewise-constant over its 3-hourly window, so 3 consecutive
  30-min steps share one record (Tair identical) — a per-step gate over consecutive steps can't tell per-step
  from constant; use WELL-SEPARATED dates (Jan/Jul/Oct) injected as the stack. (2) over a few forced steps the
  sharded-vs-dense match is the FCT climate-close floor (~1.6e-4), NOT byte-id — the FCT limiter's upwind flips
  amplify the reassociation floor; gate on that PLUS a non-triviality check (the per-step result must differ
  from a constant-forcing run by ≫ the match, here 5e5 vs 1.6e-4) so the comparison can't pass trivially. The
  exact wiring is separately pinned by a pure-host fold-unit test (`seq[i]` == the independent fold of step i).

- **Task A6 — single-invocation config-driven run driver (`RUN_DRIVER_OK`).** `run.py` = load restart (or cold
  IC) → chunked forced steps → write portable restart → exit; no in-model orchestration (multi-segment campaigns
  = a SLURM `--dependency=afterok` chain, `scripts/chain_submit.sh`). **The headline gate is the RESTART SEAM:**
  a continuous N-step run == the same run done as two chained invocations (N/2 → `write_restart` → `read_restart`
  → N/2) to **5.7e-8** — essentially exact (the A1 restart is bit-faithful + AB2 continues). **The load-bearing
  detail** (the `core2_kpp_climate_run` precedent, now in the sharded driver): a restart-continuation chunk must
  NOT cold-start AB2 — `plan_chunks` sets `bootstrap_ab2=True` ONLY for step 0 of a cold run or the chunk that
  begins exactly at the dt-ramp boundary (a dt CHANGE invalidates the AB2 history formed at the old dt); every
  other chunk carries `uv_rhsAB`/`T_old` forward. **dt-ramp gotcha:** the SSH operator is dt-DEPENDENT (the
  implicit-solve matrix), so the driver rebuilds/caches a `sop` per dt — a stale operator at the new dt would be
  a silent error. **Forcing memory:** the per-step forcing is fed in fine (≈ few-day, `--chunk-steps`) chunks so
  a multi-year run never pre-stacks (~280 GB/day at NG5); `plan_chunks` also never straddles the ramp boundary.
  The chunk-to-chunk State handoff currently round-trips host (fine at CORE2/farc/dars; the NG5 on-device-chaining
  via `return_executable` is the noted B2 optimization — de-risk on the smaller meshes first per the user steer).

- **Task A5 — verify the RUNTIME forcing pipeline (CORE2 done; `NG5_FORCING_OK`).** Key correction (user): the
  port interpolates forcing **at runtime, exactly like FESOM** — `JRA55Reader.__init__(mesh, year)` builds the
  bilinear weights ONCE at setup (`sbc_ini`), then `.step()` reads disk + bilinear-interp + time-interp every
  step; SSS/runoff/chl readers too. **Nothing is pre-interpolated/pre-staged.** So A5 is NOT data prep — it is
  verifying the runtime setup initializes for a mesh (the only mesh-dependent step) + that the SOURCE files
  resolve (all do: JRA55 + PHC2_salx + CORE2_runoff + Sweeney chl on `/pool`). `scripts/debug/check_forcing.py MESH_DIR`
  builds the readers + does a 1-step finite-flux smoke; CORE2 (126 858 nodes) → all 10 fields finite, physical
  ranges. **The one per-mesh step is the JAX mesh EXPORT** (`load_mesh` needs the exported layout, not the raw
  FESOM `nod2d.out`); farc/dars/NG5 raw meshes are on `/pool/.../MESHES_FESOM2.1` but need the export (B0) before
  the same one-line check runs. `docs/FORCING_MESHES.md` records sources + per-mesh status.

- **Task A7 — release engineering (`RELEASE_OK`).** A **data-free** CI gate (`.github/workflows/ci.yml` +
  `test_release.py`): the repo's `data/` is a gitignored symlink to `/work`, so GitHub CI has no mesh — it runs
  only the gates that need none (the RunConfig bit-identity default invariant + YAML round-trip, OnlineStats
  correctness, the run-driver chunk/duration logic, the sharded-forcing FOLD wiring, the shipped configs
  parse+validate). The heavy bit-identity STEP gate + the forced/gradient suites stay on Levante
  (`run_suite.sbatch`) and SKIP cleanly in CI (their skipif sees the data absent). `pyproject.toml` pins pyyaml;
  `docs/USER_GUIDE.md` (YAML schema + restart/output + SLURM chaining + mesh/dt table) + a README quick-start
  pointer + a data-free `examples/tutorial.ipynb` (config → chunk-plan → OnlineStats, runs headless without data)
  round out the release surface.

- **Task A8 — standalone Python mesh preparation (`MESH_PREP_OK`).** For a SHIP-able model the C-export
  dependency (`load_mesh` reads 32 `.npy` arrays the C-FESOM `jax-mesh-export` branch dumps) is an adoption
  wall — users would need a C build to prepare a mesh. `scripts/prepare_mesh.py` is a pure-numpy port of
  `fesom_mesh.c`'s `compute_metrics`: raw FESOM ASCII (`nod2d/elem2d/aux3d.out` + `nlvls/elvls/edges/edge_tri.out`)
  to the EXACT C-export `.npy` layout, run ONCE offline (NOT online per-run — too heavy). **Verified byte-faithful
  against the C oracle (`data/mesh_core2`): all 32 arrays, ints EXACT, floats rel <=1.05e-13** (float64 order-of-
  ops). **The byte-identity gotchas that mattered** (all caught by diffing against the C export): (1) **TWO
  pi's** — the truncated `3.14159265358979` for RAD/OMEGA/CYCLIC, but `mesh_resolution` hardcodes FULL-precision
  pi; mixing them perturbs the last bits. (2) **off-by-one level in `area`** — the C accumulates `nz in [0,
  nlevels[e]-1)`, NOT `[0, nlevels[e])`; slicing one level too many blew `area`/`areasvol` up by ~1e10 (a full
  `elem_area`) while everything else was already ~1e-15 — the oracle caught it instantly. (3) **CSR ascending-
  element order** — `area`/`mesh_resolution` sum over a node's cells in ascending global element id; build the
  CSR by element-ascending iteration (or `np.add.at` on element-ordered pairs) so the float accumulation matches.
  (4) **two cyclic conventions** (`elem_center` min-anchored `>=/<` vs the simple `>/<` trim elsewhere) — at
  their own sites. (5) `nlevels`/edges are READ from `nlvls/elvls/edges/edge_tri.out` (already built by the FESOM
  partitioner), NOT reconstructed. **The lesson: a precise C-derivation spec + the existing C export as a
  per-array oracle makes even a 1350-line mesh-setup port converge fast** — 30/32 arrays matched on the first
  pass; only the area off-by-one + the verify-gate tolerance (relative, since arrays span 1e10->1e-20) needed a
  fix. The MFCT `edge_up_dn_tri` scan matched EXACTLY first try.

- **Task B0 — multi-node forced run + portable restart de-risk (farc green, dars `MACHINERY_SCALE_DARS_OK`).**
  The config-driven `run.py` driver works **single-node** at farc (638 k / 4 GPU) first try, but the dars
  (3.16 M, multi-node `jax.distributed`) B0 surfaced FIVE distinct scale/multi-process issues — each invisible
  single-node, each a genuine blocker for ANY multi-node run (incl. NG5), and the ladder caught them all cheaply
  on dars instead of the NG5 flagship. In peel order: **(1) GPU-0 setup OOM** — `phc_initial_state` built the
  global State on GPU 0 (~50-80 GB at 3.16 M); fix = host-build (`xp=np`, the Phase-8b B.3 pattern; value-
  identical). **(2) `np.asarray` on a cross-process global** — `write_restart`/resume pulled a multi-process
  sharded array to host (`spans non-addressable devices`); fix = fold on-device + let `_to_global_sharded` pass
  a device `jax.Array` through (reshard, not host-pull). **(3) multi-process reshape materialization** — the
  `[P,Lmax]↔[P*Lmax]` unfold/fold of a sharded array gathers the WHOLE global on one device (34.8 GiB OOM,
  `jit_reshape`); fix = keep the State **FOLDED `[P*Lmax]` end-to-end** (`run_steps_sharded_forced` gains
  `state_is_folded`/`return_folded`; the driver never unfolds). **(4) all_gather global materialization in the
  step** — `use_ragged=False` gathers global fields per device (34.8→still OOM); fix = the **ragged-halo path**
  (`use_ragged=True`, GPU-only, forward-only-safe — the scaling-benchmark path; cut it to 22 GiB). **(5)
  provisioning + stale store** — dars all-on physics needs **>8 GPUs** (dist_8 OOMed at 22 GiB; dist_16 cleared
  it — the per-device working set, not a global), and a prior dist_N's restart store shape-conflicts
  (`8*Lmax_8 != 16*Lmax_16`) ⇒ clear it first. **Through all five the restart seam stayed BIT-EXACT (5.68e-8)** —
  every failure was infrastructure (memory / multi-process I/O), never the physics. **The lesson: single-node
  GPU validation is necessary but NOT sufficient — multi-node has its own class of bugs (cross-process host
  pulls, sharded-reshape materialization, per-device provisioning) that only a real multi-node run surfaces;
  de-risk them on the cheap mesh (dars) before the flagship (NG5).** Still TODO: the device-count CHANGE
  (dist_16→dist_32) — this run was dist_16→dist_16 (same count); the cross-count restart is the headline A1
  feature at multi-node scale, a quick follow-up now that dars RUNS.

- **Task B0 follow-up — the multi-node device-count CHANGE restart (`RESTART_DEVCOUNT_OK`).** Chained dars seg0
  (cold, **dist_16**, 16 GPU, writes a portable restart) → seg1 (**dist_32**, 8 nodes = 32 GPU, `--dependency=
  afterok`) and seg1 resumed cleanly (`npes=32 devices=32`, step 8→16, exit 0). **Zero code change** — the only
  edit was the sbatch `--nodes`/`--partition`; `read_restart` is partition-INDEPENDENT by construction
  (reconstruct each field to the dense global by gid, then reshard onto whatever `new_part` is asked for; the
  on-disk format keys by gid/owned-index, not device count). Its guard checks the *global* mesh counts
  (nod2D/elem2D/edge2D), never the device count, so a dist_16-written store loads onto dist_32 with the halo
  lanes re-filled from the complete global ⇒ byte-identical to partitioning the original State on dist_32. **The
  lesson: a genuinely partition-portable restart needs NO per-target-count code — gid-keyed reconstruct +
  reshard makes save-N/resume-M just two different `new_part` values; the headline A1 feature cost one sbatch
  edit once the dars run existed.** This closes the dars B0 device-count story (dist_16↔dist_32 both directions
  exercisable); the seam stayed bit-exact through the count change too.

- **Task B2 prep — the NG5 stability gate is a gather-free in-job reduction, NOT a restart re-read
  (`fesom_jax/diagnostics.py` + `run_ng5.sbatch`).** The R0→R3 cold-spin-up ladder gates each rung on
  "finite / CFL-stable", and the cheapest robust signal is `state_diagnostics(state)`: per-leaf
  `jnp.sum(~isfinite)` + `jnp.max(jnp.abs(.))` over the FOLDED sharded final State ⇒ only a **scalar all-reduce**
  crosses the device mesh, never a gathered global field. So R0's verdict (`NG5_R0_FINITE`/`NONFINITE`) runs
  in the SAME 7.4 M / 64-GPU job (`--diagnostics`), no second allocation, no restart re-read — and the identical
  function works on a dense single-device State (the unit test) and a multi-process folded one. **Padding/dry
  lanes are 0 ⇒ finite ⇒ never a false NaN, and 0 never inflates a max**, so the blow-up detectors are mask-free;
  the masked min-layer-thickness>0 check (zstar stability, needs the layer mask) lives in the OFFLINE
  `scripts/debug/ng5_ladder_check.py`, which streams a saved restart one global field at a time. **A second lesson
  from the in-job multichunk test**: splitting a run into fine forcing-chunks (the A4/A6 NG5-memory contract)
  is NOT bit-identical to one big scan — the chunk-BOUNDARY step is a direct bootstrap-`one()` call instead of a
  scan iteration, so XLA reassociates it at the **same ~5.7e-8 float64 floor as the restart seam** (the seam's
  error was always this boundary step, NOT the bit-faithful disk round-trip). Physically meaningless (~3e-10 rel
  on T), but it sets the right tolerance and means "chunked == continuous" is a climate-close, not bit-exact,
  invariant. Cheap canary first (96 steps / 2 chunks on the real dist_64 sharding) before the full R0 — a rung
  failing ⇒ STOP + diagnose (NG5 ≈ 1,500 GPU-h/yr).

- **Task B2 — the NG5 forcing perf journey: MEASURE, don't guess (OOM fix → instrument → profile → local build,
  `RESTART`-grade discipline).** Three NG5-only failures the smaller meshes hid, each caught + fixed by data, not
  hypothesis. **(a) Forcing GPU-0 OOM.** The first R0 canary OOM'd in `jit_stack`: `SurfaceForcing.stack` built the
  per-chunk forcing `[n_steps, nod2D]` on GPU 0 (`jnp`) — ~2.65 GB/field at 7.4 M × 48 steps, plus the intermediate
  list of 48 per-date forcings co-resident — before `partition_step_forcing` could shard it. dars (chunk=8, 3.16 M)
  hid it. Fix = the **host-build pattern** (`step_forcing`/`stack` gain `xp=jnp` default vs `xp=np`; the driver uses
  `np`), the forcing analog of the host-IC fix; everything downstream was already host-then-sharded. **(b) The
  buffered-log blindness.** R0 then TIMED OUT at 90 min with a log showing ONLY the header — a walltime SIGKILL
  loses Python's block-buffered stdout ⇒ zero diagnostics. **You cannot diagnose what you cannot see**: fix =
  `PYTHONUNBUFFERED=1` + `flush=True` on every progress line, then ADD instrumentation (`run_from_config(...,
  progress=)`: per-setup-phase laps + per-chunk `host=`/`device=` split via a `block_until_ready`, gated off by
  default ⇒ suite/bit-identity untouched). **(c) The measured bottleneck.** With flushing: setup 3.5 min (cheap,
  NOT the suspect), steady per 48-step chunk **host 110 s + device 102 s, serial** ⇒ R0 ~112 min (the 90-min
  timeout). A **CPU compute-node profiler** (`scripts/bench/prof_ng5_forcing.py`, pure numpy ⇒ no GPUs) split the host:
  **84 % is `cf.stack` = the JRA interp at 4 s/step over all 7.4 M nodes, run REDUNDANTLY on every one of the 16
  nodes** (each owns ~472 k). **The fix (`fesom_jax/forcing_local.py`):** interpolate ONLY this process's local-
  partition nodes (a fresh reader on a `_SubMesh` of those nodes — independent state, dodging the JRA `_Field`
  mutable-coef trap) and scatter into `[P,n_steps,Lmax]` with only the local rows filled. **Bit-identical because**
  `_to_global_sharded`'s `make_array_from_callback` reads ONLY the local shards' slices of the host array — the
  non-local rows are never touched (so they can be anything; the local pad lanes must still be `_default_pad`=1.0 to
  byte-match `partition_step_forcing`). Validated: a CPU test (`build_local_forcing` == `stack`+`partition_step_
  forcing` byte-for-byte) AND a multi-node 96-step run whose diagnostics were **identical to every digit** of the
  global-forcing probe (`max|uv|=1.575`, `T[-2.076,30.06]`, `a_ice_max=0.1258`) — host **110 s → 14 s (~8×)**, NG5
  now device-bound. **The meta-lesson: at a new scale, instrument first (flushed, gated), measure the split on the
  CHEAPEST resource that reproduces it (the host forcing is pure numpy ⇒ a no-GPU compute node), then fix the part
  the data points at — the redundant ×16 global interp, not the setup I'd have guessed.** Separately the data also
  revealed the device floor (2.1 s/step ⇒ ~6,500 GPU-h/NG5-yr, ~4× the plan's line) — a paper-scope input, surfaced.

- **Task B2 — a NEW driver that re-implements setup SILENTLY DRIFTS from the validated path (2 cold-start gaps in
  `run_from_config`; the user caught one by EYE).** Looking at the NG5 R0 fields the user asked "where is the
  Southern Ocean ice?" — there was none. Root cause: `run_from_config.py` (the A6 model-paper driver) re-implemented
  the cold-start setup separately from the older, validated run scripts and dropped TWO steps every other entry
  point has. **(1) `ice.seed_ice` missing** — it cold-started the prognostic ice at `a_ice=0` instead of the C
  `fesom_ice_initial_state` (`a_ice=0.9` where SST<0, NH `m_ice=1`/SH `m_ice=2`). So in a 3-day Jan run there was
  no Antarctic (summer-hemisphere) ice; the Arctic grew from 0. EVERY validated run (`core2_kpp_climate_run`, all
  `core2_*_stability_run`, `bench_forward_scaling`, all ice tests) does `ice.seed_ice(phc_initial_state(...),
  mesh, sst)` — so the ladder was sound; only the new driver missed it. **(2) `boundary_node_p` missing** — the
  sharded mEVP fell back to `boundary_node_mask(LOCAL mesh)`, which marks PARTITION CUTS as coasts (the EVP zeros
  `u_ice`/`v_ice` at "boundary" nodes, `fesom_ice_evp.c:430-437`) ⇒ artificial ice-velocity walls on interior
  partition boundaries; the comment (`ice_evp.py:251`) says it MUST be the GLOBAL coastal mask partitioned in
  (what `bench_forward_scaling` passes). Fix: seed ice on cold start (`xp=np` host build) + pass
  `boundary_node_p = _shard_along_axis(boundary_node_mask(mesh), …)` when ice is on. Audited the REST of the driver
  against the references + the `run_steps_sharded_forced` kwargs and it's clean (IC incl `T_old/S_old=10/35` AB2
  history + zstar-cold thickness, forcing, the 7 physics cfgs, `params=None` = the off calibration slot, `stress=0`
  the bulk recomputes, AB2 bootstrap). **The lesson: step-level bit-tests miss IC/setup drift because they load
  state from C dumps (bypassing the cold-start wiring) — so a re-implemented driver needs a DIFF against a known-good
  end-to-end run, not just green unit tests. And domain-expert eyeballing of the actual fields (the user) catches
  what the gates don't. TODO: consolidate the cold-start setup into ONE shared helper used by `run_from_config` AND
  the run scripts, so it can't drift again.**

- **[model-paper / multi-year forcing / THE SAME consolidation gap, third instance] (`MULTIYEAR_FORCING_ROLLOVER_OK`)
  Multi-year forcing rollover WAS implemented and CORE-tested — but in the OLD per-step climate driver, not the new
  `run_from_config`.** The user asked "can we start a dars 3-yr run?" and I first claimed multi-year forcing wasn't
  implemented — WRONG (the user pushed: "I thought it was tested on CORE?"). It was: `core2_kpp_climate_run.py:303-308`
  rebuilds the forcing when the model year changes (`if y != cf_year: cf = build_surface_forcing(mesh, y)`), and the
  `kpp_climate_2yr` run logged `[forcing] rebuilt for year 1959` → a full 1959 of monthly means. The REAL gap: that
  rollover lives in the old per-step loop; the new consolidated **sharded/chunked `run_from_config`** builds the
  forcing ONCE for `cfg.forcing.start_year` and its chunk loop never rolled it — `_chunk_dates` correctly advances the
  CALENDAR into 1959/1960 (datetime), but `JRA55Reader` holds a single year's files (`{var}.{year}.nc`), so year-2 dates
  extrapolate off the end of the year-1 time axis (`step`: `rdate > hi` → clamped coeffs). Invisible because EVERY
  multi-year CORE validation went through the OLD driver; the new driver's e2e de-risk was sub-day (never crossed Jan 1).
  Same class as the `seed_ice`/`boundary_node_p` gaps above — the re-implemented driver dropped something the old ones had.
  **The fix, done the RIGHT way (the user's insight: "we spend a lot of time to interpolate on each device — all this
  knowledge is lost?").** The expensive part of "build forcing" — the per-node bilinear gather stencil (`idx4`/`dx4`/
  `dy4`/`denom`, built over every node) and the wind rotation — depends ONLY on (mesh, JRA grid), which is IDENTICAL
  every year. So DON'T rebuild it: `JRA55Reader.reopen_year(y)` (`jra55.py`) swaps only the 8 per-year `_Field` handles +
  1-D time axes and KEEPS the stencil/rotation (a full `build_surface_forcing(mesh, y)` rebuild — what the old loop did —
  would re-pay the per-node setup ~seconds–tens-of-seconds at NG5 scale every Jan 1 and discard the per-device interp
  knowledge; negligible vs ~55 h/yr compute, but wasteful and trivially avoidable). `SurfaceForcing.reopen_year` /
  `LocalForcing.reopen_year` delegate (SSS-restoring + chl are year-independent monthly climatologies; only JRA rolls).
  Wiring in `run_from_config`: `_year_boundaries(year, dt, start_step, n_steps)` (the absolute steps where the calendar
  year flips, exact incl. leap via `datetime`) → `plan_chunks(split_at=…)` so no chunk straddles a year; the loop reopens
  the ACTIVE reader (`local_forcing` if sharded-local, else `forcing`) when the chunk's year changes. A year boundary is
  FORCING-ONLY ⇒ same dt, AB2 continuous, NO re-bootstrap (unlike the dt-ramp split); `_write_restart_at` rolls the
  restart `calendar_date` too (same date fn). Tested: `reopen_year` keeps stencil IDENTITY + the data genuinely switches
  (real 1958→1959 Jan-1 wind differs, `test_jra55`); `_year_boundaries` + `plan_chunks` split (`test_run_entry`, pure).
  **The lesson (reinforced): when a NEW consolidated driver supersedes bespoke scripts, every multi-step behaviour the
  old scripts had (ice seed, coastal mask, year rollover) is a candidate gap — the validation ladder that ran through the
  OLD path won't catch it. And "rebuild" is often the wrong verb: separate the mesh/grid-invariant setup (build once) from
  the per-period data (swap cheaply) — here it turned a per-year full rebuild into a file-handle swap.**

- **[model-paper / dt-ramp calendar / a mid-run dt change breaks a single-dt step→date map] (`RAMP_CALENDAR_OK`,
  commit 4a434d8) The forcing CALENDAR must track the PIECEWISE model clock when dt changes mid-run.** The user wants
  the dars 3-yr run to bump dt 180→240 after year 1 ("the model is stable enough by then"). The dt-ramp already existed
  for COLD-START (small dt for the first ~100 steps, `plan_chunks` splits + re-bootstraps AB2 at `after_step`), but its
  CALENDAR half was missing: `_chunk_dates` mapped absolute step `n` → `base + n·dt` with a SINGLE dt. That's only exact
  up to the ramp; past it, using either dt absolutely mis-dates every step (at the year-1 ramp, step 175200+k is read as
  `base + (175200+k)·240` ≈ 120 days too late and growing) → years 2-3 forcing wrong. Fix: `_elapsed_seconds(n,dt0,ramp)`
  = `n·dt0` up to `after_step`, then `R·dt0 + (n-R)·dt1` (the real model clock), with `_step_at_elapsed` its inverse;
  `_chunk_dates` AND `_year_boundaries` take the base dt + ramp and use them (the 1959 boundary stays at the dt0 step
  175200, but 1960 moves to the dt1 step 306600 — the year-split must follow the ramp or the forcing reopens at the wrong
  step). The callers pass `cfg.dt`+`cfg.dt_ramp` for the calendar while STEPPING still uses `ch.dt` (the two are
  independent: `plan_chunks` already gives the right per-chunk dt). `dt_ramp=None` ⇒ `n·dt0` ⇒ **bit-identical** to before
  (the off-path invariant; all constant-dt runs unchanged). 3 model years with the ramp = 438000 steps (175200@180 +
  262800@240), not 525600. **Lesson: a "switch dt mid-run" feature is TWO things — the integrator's dt (handled) AND the
  forcing clock (easy to forget); when an absolute step index indexes a calendar, any non-constant dt breaks it.**

- **[model-paper / w_split / a JAX capability gap that blocks an exact Fortran match] (`WSPLIT_JAX_GAP`) The JAX port
  cannot do `w_split=true` — it only implements `use_wsplit=0`.** Setting up the dars 3-yr JAX-vs-Fortran comparison, the
  user asked to "turn on `w_split` for large meshes." But the JAX/C reference config was `use_wsplit=0`
  (`fesom_constants.h:56`; `config.py:103 USE_WSPLIT=False`), and the actual vertical-velocity split is an un-ported
  "Phase-5/CORE2 item" — `compute_wvel_split` (`ale.py:405`) early-returns `w_e=w, w_i=0` for `use_wsplit=0`, and the
  split terms were never added (`ale.py:396-404`). So JAX has NO `w_split=true` path. This directly conflicts with "all
  settings the same between JAX and Fortran": you can match w_split OR honor the user's `w_split=true`, not both. (Aside:
  the porting log notes the split *seeded a Fortran day-92 barotropic blow-up*, so OFF was the deliberately-stable
  reference.) Surfaced for the user to resolve (match at `w_split=.false.`, recommended; or accept it as one known
  difference). **Lesson: before claiming a "config-matched" cross-model comparison, audit which reference options the port
  actually IMPLEMENTS — a setting the baseline turns on may simply not exist in the port, and that's a result to report,
  not paper over.** Documented in `docs/memo/FORTRAN_dars_setup.md` (full JAX→FESOM2 namelist mapping; Fortran STAGED, not
  launched, pending the user's w_split call + the plan's "confirm Fortran config" gate).

- **[model-paper / scaling / a config that works single-node can HANG the compile multi-node] (`TKE_MULTINODE_HANG`)
  TKE+mEVP compiles+runs fine at farc/1-node but HANGS the XLA compile at dars/4-node — measured, not guessed.** The
  requested dars production config (TKE + mEVP + zstar) hung the first-chunk compile >66 min at dars/dist_16 (4 nodes,
  3.16 M nodes), 0 chunks — killed (don't burn budget on a failing rung). Bisected CHEAPLY on farc (`run_farc_diag.sbatch`,
  1 node/dist_4): TKE+EVP, KPP+mEVP, AND TKE+mEVP ALL compile + run FINITE in ~100 s. So it is NOT a TKE or mEVP code bug
  and NOT a single-node graph-size issue. The dars KPP+EVP perf runs (also dist_16/4-node) compiled fine, so it is
  **TKE-specific × multi-node** — almost certainly TKE's extra halo-exchange collectives (KPP is column-local, no halo)
  blowing up the XLA compile once the ragged halo is an INTER-node `ragged_all_to_all` at dars scale (cf. the known
  Phase-8b sharded-ragged slowness). Fallback that preserves the user's intent: **KPP + mEVP** (KPP works at dars; mEVP
  shares the EVP `lax.scan` that works at dars), de-risked by a timeout-guarded `run_dars_canary.sbatch` before committing
  the multi-day chain. **Lessons: (1) de-risk a NEW physics combo at the TARGET scale+node-count, not just small/1-node —
  the multi-node compiler path is a different beast; (2) a `timeout`-wrapped compile-canary turns a silent 66-min hang
  into a clean exit-124 you can branch on; (3) the cheap small-mesh bisection (farc) proved "not a code bug" in ~5 min of
  compute instead of hours of dars node-time — measure at the cheapest scale that can still answer the question.**

- **[model-paper / w_split / completed the port] (`WSPLIT_PORTED`) The implicit-advection half of w_split, behind
  `AleConfig.use_wsplit`.** `compute_wvel_split` already split `w→(w_e,w_i)`; the gap was the IMPLICIT consumers. Added,
  mirroring FESOM2 Fortran exactly: momentum `impl_vert_visc` gains the `w_i` upwind tridiagonal terms (`oce_ale.F90:2696-2742`,
  node→element 3-vertex mean, `w>0`=upward); a new `tracer_adv.adv_tra_vert_impl` (the standalone implicit `w_i` solve for the
  FCT low-order solution, `oce_adv_tra_ver.F90:90-239`); and the FCT antidiffusive flux now uses the FULL `w=w_e+w_i`
  (`oce_adv_tra_driver.F90:177-203`). Threaded `use_wsplit`/`wsplit_maxcfl` through `step.py` (momentum reads the LAGGED
  `st.w_i`; tracers the fresh one). **Off-path bit-identity is structural** — `w_i` is threaded only when `use_wsplit` is on, so
  `w_i=None` skips every new path; suite **714+49 green** (vs 710 baseline = +4 new w_split tests). It is a valid feature for
  genuinely fine meshes where the VERTICAL CFL is the limiter — but note it did NOT fix dars dt=180 (next lesson).

- **[model-paper / scaling / the dars-dt=180 blowup is the PORT LINEAGE'S intrinsic 2Δx instability, not the JAX]
  (`DARS_DT180_PORT_LINEAGE_2DX`) dars blows up at dt=180 (finite at dt=60) — and it is NOT the SSH, NOT a halo bug, NOT
  CFL/w_split. It is a known, UNRESOLVED instability the C/Kokkos/JAX ports all share.** Chased every hypothesis to ground:
  (1) **SSH verified a LITERAL port** of the C port `fesom_ssh.c` (maxiter 500, soltol 1e-5, warm-start `X=d_eta`,
  `rtol=soltol·RMS(rhs)`, MITgcm preconditioner, runtime-dt mass term — all identical; pi gates bit-validate). (2) **w_split
  had ZERO effect** (runs byte-class identical on/off) ⇒ not the vertical-velocity CFL. (3) **Partition-independent**:
  `dist_16`≡`dist_32` blew up identically. The answer was in the reference ports' OWN docs: the C port `MPI_PORT_REPORT.md`
  documents the multi-rank partition-boundary `eta`/`w` divergence, but the later Kokkos `DT1800_HANDOFF.md` **refuted the halo
  hypothesis** (256r vs 864r blow within 0.8% → "INTRINSIC, rank-independent") and pinned it on the port carrying **"~20–35%
  more grid-scale (2Δx) velocity energy than Fortran"** — a subtle operator-application difference vs Fortran, never resolved;
  the Kokkos workaround is a smaller dt (CORE2 1800→1200). The **dt ceiling scales with the finest cell**: CORE2 (~100 km) <1800,
  NG5 (uniform 5 km) =180 OK (user ran Kokkos NG5 for months), dars (1.2 km refined patch) <180. Confirmed end-to-end: the C
  port ITSELF `MPI_ABORT`s (CG-NaN `FESOM_DIE`) on dars dt=180. **Lessons: (1) before re-deriving a blowup, read the reference
  port's own bug docs — the answer (incl. the ruled-out halo) was already written down. (2) "the SSH must be a literal port" is
  checkable in minutes against the C source — verify, don't speculate (the user was right to insist). (3) a refined patch sets
  the global dt for the whole mesh; the cheap-eddy mesh you want is a UNIFORM one (FORCA20), not a regionally-refined one.**
  ⚠️ **Claim (2) above is CORRECTED by `DARS_DT180_TWO_MODES` (next) — w_split is NOT zero-effect; that read was
  trajectory-blind. The 2Δx-velocity FINAL-blocker conclusion still STANDS.**

- **[model-paper / w_split / dars dt=180 has TWO instabilities; the earlier "w_split zero effect" was trajectory-blind]
  (`DARS_DT180_TWO_MODES`) The `DARS_DT180_PORT_LINEAGE_2DX` claim "w_split had ZERO effect (byte-class identical on/off)"
  is REFUTED for the trajectory — it compared only the (both-NaN) end state. An instrumented probe (the new
  `--chunk-diagnostics`: gather-free per-level `max|T|` + `max|cfl_z|` after each small chunk; KPP+EVP+zstar = Kokkos's
  config, dist_16) shows w_split changes the blow-up in KIND and TIMING, even though it does NOT save the run.** w_split
  OFF (`dars_kpp_evp_dt180.yaml`): blows at step ~17 via a **SUBSURFACE tracer overshoot** — `|T|max` migrates to level
  20–22 (surface k=0 stays clean at 30.2) with `max_cfl_z≈5` (≫1) ⇒ an EXPLICIT vertical-advection CFL blow-up (the
  elevated 2Δx velocity → large `w` → `w·dt/dz` over the explicit QR4C vertical tracer at the thin 1.2 km mid-depth
  layers). w_split ON (`dars_kpp_evp_wsplit.yaml`, `ale:{use_wsplit:true}`): the tracer instability is **GONE** (T bounded
  [−2.1,30.1] through step 25) but the run now blows at step ~30 via **VELOCITY** (`max|uv|`→2.7e19) — the SAME signature
  as Kokkos (u=99, step 35) and the C port (CG-NaN). So the step-17 tracer death was a **JAX config gap (w_split off), NOT
  a port bug**; with w_split (= Kokkos's implicit vertical advection) **JAX tracks the lineage** — same velocity blow-up,
  similar step. `DARS_DT180_PORT_LINEAGE_2DX` STANDS as the FINAL (2Δx velocity) blocker. **Lessons: (1) instrument the
  TRAJECTORY (per-step, per-level, per-mechanism), not just the final state — "zero effect" hid two distinct failure modes;
  a blow-up that ends NaN either way can still be changed in kind+timing by a real fix. (2) `cfl_z` + per-level `max|T|`
  localize a blow-up to surface-vs-deep and advection-vs-mixing in one cheap gather-free reduction — the single most useful
  sharded stability probe; build it before guessing. (3) OPEN: w_split + intermediate dt (120/150) may UNBLOCK dars — the
  vertical CFL is cured, only the velocity 2Δx remains, which a smaller dt may clear.**

- **[model-paper / the CORE2 hindcast's "520 ms/step" was a DRIVER recompile bug, not model cost; and the
  multi-GPU forced path is non-deterministic] (`PERCHUNK_RECOMPILE_5X` + `MULTIGPU_FORCED_NONDETERMINISM`) The
  CORE2 1958–2020 hindcast smoke ran at 520–562 ms/step, ~6× an unrelated forward bench. Decomposition
  (`scripts/bench/core2_perf_decomp.py` — the PRODUCTION kernel with one physics slot toggled off at a time) showed the
  all-on step is only **96 ms** (bare 58.6 = the 58 ms bench base + ice 18 + GM 10 + zstar 6 + TKE 3 — every
  component cheap and linear). The 5.4× was **100 % XLA RECOMPILATION**: `run.py`'s chunk loop calls
  `run_steps_sharded_forced` per chunk, which builds `jax.jit(jax.shard_map(body))` with a FRESH `body` closure
  each call ⇒ jit cache MISS ⇒ a full ~27 s recompile EVERY chunk. FIX (commit 4778f50):
  `run_steps_sharded_forced(reuse_executable=True)` caches the compiled `jfn` in a module dict keyed by all
  compilation determinants (id(sm/sop/cfgs) + n_steps/dt/bootstrap/folded/ragged/npes/have_bn); `run.py` opts in
  via env `FESOM_REUSE_EXE` (default OFF ⇒ byte-identical) ⇒ ~6 s/chunk = 125 ms/step (4.5×, ~1.6 GPU-days). A
  persistent XLA disk cache (`JAX_COMPILATION_CACHE_DIR`) warms each chained job's first compile chunks. **The
  reuse "bit-identity test" FAILED (max|Δ|≈3e3) — but so does FRESH-vs-FRESH by the SAME per-leaf magnitude
  (ssh_rhs ~3.4k, uv_rhsAB ~2.6k, sigma ~1.8k, T ~0.36): the multi-GPU forced path is NON-DETERMINISTIC at
  roundoff (atomic scatter-adds in the halo / element→node / EVP reductions), amplified by stiff cold-start
  dynamics.** So reuse adds NO error beyond the model's own non-reproducibility. Lessons: (1) a chunked driver
  re-jitting a fresh closure per chunk is a silent 5× tax — the bench harness dodged it via `return_executable`,
  only the driver had the bug; ALWAYS confirm a chunked driver reuses its compiled executable. (2) On multi-GPU,
  "bit-identity" is the WRONG correctness test for a forced run — validate a perf change against FRESH-vs-FRESH
  noise, not zero. (3) The paper's "portable bit-identical restart" claim must soften to "resumes the trajectory"
  on GPU multi-device (bit-exact only on a deterministic single-device/CPU path, like any parallel ocean model).
  See [[fesom-jax-perchunk-recompile-and-nondeterminism]].**

- **[model-paper / hiding the per-chunk forcing build doesn't work in-loop; interp is 75 % but netCDF reads are
  thread-unsafe ⇒ on-device interp is the real (deferred) lever] (`FORCING_INTERP_75PCT_NETCDF_THREAD_WALL`)
  After the reuse fix the hindcast sits at 125 ms/step = 92 ms GPU + ~30 ms/step host forcing (forcing is
  interpolated at RUNTIME, FESOM-style, every step). Two in-loop attempts to hide the host part both FAILED:
  (a) periodic-blocking instead of per-chunk `block_until_ready` — no effect (the forcing is on the device's
  critical path; the step CONSUMES it); (b) prefetch next chunk's forcing while the device runs — slightly WORSE
  (the sharded `partition_step_forcing` device_put queues on the compute stream and backpressures). Reverted both.
  Measurement (`scripts/bench/core2_forcing_measure.py`): `forcing.stack` (JRA bilinear interp, host) = **1091 ms (75 %)**,
  `partition_step_forcing` (scatter + device_put) = 367 ms (25 %), per 48-step chunk. The multi-CORE plan (split
  nodes across threads via the `LocalForcing` sub-mesh machinery) hit a WALL: **netCDF4/HDF5 is NOT thread-safe**
  — concurrent `read_slice` across sub-readers corrupts (IndexError in the HDF5 read) even with independent file
  handles. Lessons: (1) `--local-forcing` is a multi-NODE optimization (distribute interp across nodes); on a
  SINGLE node one host owns all nodes so it can't reduce host work — and CORE2 anti-scales, so adding nodes to
  split the forcing costs more compute than it saves. (2) JAX implicit async does NOT overlap a per-chunk sharded
  `device_put` with compute — it backpressures on the compute stream. (3) netCDF4/HDF5 is thread-unsafe ⇒ no
  naive ThreadPool over readers (use processes, or read serially then thread only the numpy interp). (4) The clean
  throughput win is **on-device interpolation** (device_put the static bilinear weights once + the small raw JRA
  records, gather+weight on the GPU — eliminates the host interp AND shrinks the transfer ~4×) — a real `jra55`
  re-architecture, benefits CORE2/FORCA20/NG5, DEFERRED because R1 runs fine in the background at 4.5× and the
  paper's critical path is figures. (5) CORE2 split = 75 % interp / 25 % device_put (NG5 was 84/16 — smaller mesh
  ⇒ relatively bigger fixed device_put). See [[fesom-jax-perchunk-recompile-and-nondeterminism]].**

- **[model-paper / `ice: {}` is STANDARD EVP, not mEVP — the hindcast config silently had the wrong ice rheology]
  (`ICE_WHICHEVP_DEFAULT_STDEVP`) `configs/core2_full.yaml` had `ice: {}` (= `IceConfig()` defaults) with a comment
  "mEVP sea ice" — but `IceConfig.whichEVP` defaults to **0 = standard EVP**; mEVP is `whichEVP=1`. So R1 would
  have run standard EVP, contradicting the all-on intent. The VALIDATED JAMES all-on config is explicit
  (`core2_kpp_climate_run.py:268` = `IceConfig(whichEVP=1)`). Fixed to `ice: {whichEVP: 1}` (commit 0300158);
  `ice_dt` stays the 500 default as those validated runs used (NOT the ocean dt, despite the IceConfig docstring —
  the validated runs override neither). Re-smoke GREEN. Lessons: (1) `{}` = "defaults", and the DEFAULT ice
  rheology is standard EVP, not mEVP — every other paper config sets `ice: {whichEVP: 1}` explicitly with a
  warning comment; trust the VALIDATED config-construction code, not a hopeful YAML comment. (2) When matching a
  Fortran run, diff the JAX sub-config DEFAULTS against the namelist (here surfaced `ice_diff`=10 in JAX vs 0 in
  the FORCA20 namelist — flagged in `docs/CORE2_FORTRAN_SPEC.md`).**

- **[paper Phase 3 / unfolding the ushow monthly output back to node indexing — the fidelity-figure linchpin]
  (`USHOW_TO_NODES_OK`) The CORE2 hindcast streams monthly means in the *ushow* point-cloud layout
  (`write_ushow_sharded`): arrays folded over the sharded lane axis `[P*Lmax=128292]`, NOT the global node index
  — each ocean node on its OWNER lane (real lon/lat/value), every non-owned lane (halo+pad) the Antarctic sentinel
  `(0, -89.99)` + `FILL=1e38`; 3-D fields `[nz, lane]`. `paper_jax/scripts/common.py:{ushow_to_nodes,unfold_ushow,
  ushow_lane_map}` invert it by matching each owned lane's `(lon,lat)` to the mesh node coords. **The one
  load-bearing gotcha (the handoff's premise was WRONG): EXACT float64 matching recovers only ~3/126858 nodes** —
  the ushow lon/lat come from the model's `geo_coord_nod2D` (rad→deg) and are NOT bit-identical to
  `fesom.mesh.diag.nc` lon/lat (a different deg path). **Rounding to 6 decimals gives a clean full collision-free
  bijection** (verified 126858/126858, 0 collisions; even 4 decimals works ⇒ margin); the helper raises on any
  collision / unmatched lane / non-bijection so a bad assumption is loud, never silent. **Three facts that shape
  the API:** (1) lon/lat are byte-identical across every month of a run ⇒ compute the `(owned_lane, node_id)`
  permutation ONCE via `ushow_lane_map` and reuse it (`lane_map=`) for all 744 months (hoists the O(nod2) match
  out of the loop). (2) owned mask = `lat > -89.98` (sentinel -89.99 < real CORE2 min -78.5); equals value-based
  `< 1e37` ⇒ FILL never leaks. (3) **3-D fields carry 0.0 in sub-bottom cells** (`salt` min = 0.0), so 3-D
  reductions (OHC/drift/sections) MUST weight by `nod_area[nz,nod2]` / `nlevels_nod2D` (both 0 below bottom) — a
  naive `nanmean` over `[nz,nod2]` would average in the dry zeros. Returns 3-D as `[nz, nod2]` (matches `nod_area`
  + native storage), surface as `[nod2]`. Validated by 6 pure-numpy unit tests (synthetic fold, no `/work`:
  recovery, FILL-no-leak, lane-map reuse, + collision/no-match/count-mismatch raises) AND a real-data
  `validate_ushow.py` (USHOW_TO_NODES_OK: all nodes finite + bounded, global area-weighted SST 18.2 °C, 66% regrid
  coverage). The standalone-repo constraint forces coordinate matching (can't import the partition layout) — but
  it's empirically clean, so it's the right call.**

- **[paper/F2-F4-F7] CORE2 1958–2020 hindcast is FAITHFUL: regenerated fidelity figs on the real climatology window.**
  *Why it matters:* the provisional figs (built on 7 months of 1958, near the cold IC) read worse than the model
  actually is — the proper 1980–2009 window tells the real story. *How to apply:* F2 SST RMSE vs PHC3.0 dropped
  **1.23 → 0.60 °C** (SSS 0.40 psu) once reduced over 360 real months (`reduce_meanstate.py --y0 1980 --y1 2009`).
  F4 drift over all 757 months: full-depth Tbar **3.636 → 3.615 °C** across 63 yr (no JAX runaway), ocean volume
  1.321e18 m³, OHC does the classic CORE2 cold-start dip-and-recover, 1958-vs-2021 T(z) profiles overlie. F7 sea
  ice vs **OSI-SAF** (716 mid-month files, EASE2-250 → 6.25e8 m²/cell, `grid_ice_area`): seasonal phase correct
  both hemispheres, JAX modestly icier (NH-area seasonal RMSD 1.63, SH 0.75 ×10¹² m²) — a clean *statistical*
  match, never pointwise. Helpers `hemisphere_ice_area/extent`, `monthly_climatology`, `grid_ice_area` are pure +
  unit-tested (35 tests green total).

- **[paper/obs] OSI-SAF CDR is the located sea-ice obs; per-hemisphere daily EASE2-250 in % — integrate, don't regrid, for area.**
  *Why it matters:* observed ice AREA is a robust scalar integral immune to grid mismatch; only the Mar/Sep *maps*
  need regridding. *How to apply:* `ice_conc` (%) NaN over land; area = Σ(conc/100)·625 km², extent = Σ(conc>15%)·
  625 km² (EASE2 is equal-area → constant cell). Sample the file nearest day-15 per (hem,yr,mo); monthly-mean vs
  mid-month differs a few %, immaterial for the seasonal-cycle claim. Maps: accumulate native conc, mean, then one
  `regrid_to_latlon` per hemisphere, overlay NH/SH disjoint bands.

- **[paper/standalone] No Fortran CORE2 oracle (R2) on disk yet, and we keep plots standalone (not nereus) — both are deliberate, reversible choices.**
  *Why it matters:* the figures currently compare JAX↔obs only; every reduce already carries NaN `*_fortran`
  columns + `has_fortran=0` so the oracle panels auto-light when `/work/.../fesom2_core2` lands. *How to apply:*
  R2 = a CORE2 Fortran hindcast matched to the JAX config (zstar/cvmix-TKE/mEVP/opt_visc=7/CORE2-forcing) — must be
  launched externally (only the FORCA20 Fortran run exists today, different mesh). Plotting stays pure numpy/xarray
  for GMD reproducibility (no `fesom_jax` import); `nereus` (`~/PYTHON/nereus`, own mamba env, tested) is the natural
  upgrade for nicer mesh-native maps **if/when** we want it — user's call to defer.

- **[paper/R2] CORE2 Fortran oracle (R2) drafted = clone FORCA20, change 3 things; STAGE RUN ARTIFACTS ON /work NOT /home.**
  *Why it matters:* the matched-Fortran hindcast is the parity reference; getting the config right = clone the
  already-validated FORCA20 namelists and touch only what CORE2 changes. *How to apply:* deltas are (1) `namelist.config`
  dt=1800 (`step_per_day=48`, **constant — no ramp**, unlike FORCA20's dt-ramp) + CORE2 mesh + ranks; (2) `namelist.oce`
  **GM/Redi ON** (`Fer_GM=Redi=.true.`, coarse 1° needs eddy param; FORCA20 had off); (3) `namelist.ice` `ice_diff=10.0`
  (match JAX `IceConfig`; FORCA20=0.0). dyn/tra/cvmix/forcing/icepack copy verbatim (re-verified: opt_visc=7, tracer
  (0,1), JRA55-do-v1.4.0, TKE c_k/c_eps/α, surf_relax_S=1.929e-6). CORE2 mesh + `dist_256` pre-exist in
  `/pool/data/AWICM/FESOM2/MESHES_FESOM2.1/core2/`. **Clock semantics (verified on FORCA20):** `fesom.clock` line-2
  year = NEXT start year ⇒ self-chain `run_length=9 y`, stop when next-start≥2021 = 7 chunks × 9 yr = 1958-2020 exactly.
  Staged complete at `/work/ab0995/a270088/fesom2_core2/` (run dir, NOT `/home` — run configs/outputs live on `/work`).

- **Partition-independent canonical Zarr output (`ushow_output.write_global_zarr`) — the FESOM3 `mod_io_zarr` layout, single-process.**
  *Lesson:* the monthly/daily output (`write_ushow_sharded`) writes the **folded `[P*Lmax]`** lane layout — partition-DEPENDENT, FILL=1e38 halo/pad lanes, needs an unfold (`paper_jax` `ushow_to_nodes`) to analyse. The clean alternative the user wanted (matching what they built in the FESOM3 Fortran port) = **canonical global-node order + user chunking, partition-independent**. *How to apply:* `write_global_zarr` scatters each node's unique-OWNER lane (the existing `_folded_gid_owned_nod` gid/owned maps) into a dense global `[nod2D]`/`[nod2D,nz]` via `g[gid[owned]] = host[owned]`, then writes through `write_ushow_zarr` (now with `chunk_horiz`/`chunk_vert` knobs). Result: byte-identical at any device count (verified `synth npes 4 ≡ 8`), `xr.open_zarr` gives `[nz,nod2]` directly (no unfold; ushow/pyfesom2 read as-is), reduce scripts can drop the `ushow_to_nodes` linchpin. **Perf (real CORE2 month 1980_01, 7 fields ~100 MB):** host-gather+scatter ~0.3 s, the rest is zarr compression/IO that the folded writer pays anyway ⇒ ~same cost, amortised over ~138 s of compute between monthly writes ⇒ negligible. Cross-checked max|Δ|=0 vs an independent coord-match unfold. **⚠️ SINGLE-PROCESS only** — it host-gathers owned lanes (fine ≤ FORCA20, a 3-D field ≲ 1 GB; raises `NotImplementedError` if `process_count>1`). Multi-node (NG5) needs the **no-single-node-gather** redistribute-to-writers path: one forward `ragged_all_to_all` folded-shard → canonical-chunk across writer ranks (the analogue of FESOM3 `mod_io_decomp`'s `MPI_Alltoallv`; output needs no autodiff ⇒ the ragged-a2a grad-transpose bug doesn't apply).

- **Canonical output + partition-independent restart wired as the DEFAULT (`output_layout='global'`), folded kept as the NG5/OOM option.**
  *Lesson:* monthly/daily output (`run.py` `_emit_ushow`) and the restart (`zarr_output.write_restart`) now default to the partition-independent canonical layout; the folded gather-free writer is opt-in via `output_layout='folded'` (CLI `--output-layout folded`). *How to apply:* (1) one `output_layout` knob drives all three write sites (daily/monthly/restart); a **fail-fast startup guard** in `run_from_config` raises if `output_layout='global'` AND `jax.process_count()>1` (multi-node can't host-gather) with the hint to use `'folded'` — better than OOMing hours in. (2) Restart canonical = `write_state_zarr(..., layout='global')` → `_write_state_global` scatters each State leaf's owned lanes by gid into dense `[n_global,…]` (full f64 dtype, ALL kinds nod+elem via `_kind_of`, no fold/FILL/gid-maps), `layout='canonical_global'` in attrs. (3) The keystone that kept it low-risk: **`reconstruct_global` auto-detects the layout** (canonical → return `z[:]`; folded → the gid-scatter) ⇒ `read_restart` and every existing restart test work UNCHANGED for both formats, and old folded restarts on disk still resume. (4) Partition-independence is now a *tested property*: same global State saved from P=4 vs P=2 ⇒ byte-identical canonical arrays (`RESTART_PARTITION_INDEPENDENT_OK`), and the restart-seam continuous==chained test passes through the canonical path. Snapshots (`write_snapshot`) left folded (out of scope). 27 + restart-seam tests green.

- **Multi-process canonical output: `all_gather` beats no-gather `redistribute` at every scale (ragged_all_to_all is slow).**
  *Lesson:* built two multi-process partition-independent writers (`fesom_jax/canonical_redist.py`) so the canonical `write_global_zarr` works multi-node, not just single-process: **`all_gather`** (gather the field to every device, each process writes a disjoint chunk range) and **`redistribute`** (the true no-single-node-gather path — one forward `lax.ragged_all_to_all` ships owned lanes to their chunk-owner device, mirroring FESOM3 `mod_io_decomp`'s `MPI_Alltoallv`). Both are correct + byte-identical canonical (validated value==gid on 4-GPU single-node AND 2-node/8-GPU multi-process). **Throughput (CORE2 monthly payload ~200 MB):** folded ~0.4 s ≫ host_gather ~1.0 s > all_gather ~1.5 s ≫ **redistribute ~9 s** — and the redistribute cost is the `ragged_all_to_all` primitive itself (~7.7 s collective-only; caching the shard_map and a `mode='drop'` scatter did NOT help — XLA:CPU has no ragged_all_to_all at all, and the GPU one is ~6× slower than all_gather even at 2 nodes where its no-replication should win). *How to apply:* `write_global_zarr(method=...)`: `auto` ⇒ host_gather (1 proc) / **all_gather** (multi-proc); `redistribute` is the explicit OOM-only fallback (when all_gather's per-device replicated field is too big, i.e. NG5-scale). Default `output_layout='global'` everywhere now (CLI), single→host_gather, multi→all_gather, logged (no silent fallback). The canonical **restart** is multi-process too (`_write_state_global` all_gathers each leaf, scatters to canonical global, writes its disjoint chunk range; handles BOTH nod+elem State kinds; a P-independent chunk grid ⇒ byte-identical at any device count) — validated 2-node/8-GPU (30 nod + 10 elem leaves bit-exact via reconstruct). So multi-node restarts are canonical/partition-independent too; `restart_layout = output_layout` in run.py. Folded stays the fastest/`--output-layout folded` escape (and the OOM fallback). **gotcha:** an all_gather inside shard_map needs `out_specs=P()` + `check_vma=False` (else it re-tiles the gathered array).

- **[paper/R2] CORE2 Fortran oracle (R2) COMPLETE + wired into F2/F4/F7 — strong on-par result; one real S-drift caveat.**
  *Why it matters:* R2 (the matched Fortran CORE2 hindcast, 1958-2020, all 22 streams × 63 yr) is the parity reference;
  the matched-Fortran comparison both validates the port and surfaces where it differs. *How to apply:* the timeout-resilient
  self-chaining job (`/work/.../fesom2_core2/run_core2_r2.sbatch`) finished in 3 jobs (clock semantics: line-2 = next-start yr,
  stop ≥2021). Reductions read Fortran per-year/per-var NetCDF (`{var}.fesom.YYYY.nc`, `[time=12,nz1,nod2]` on the SAME
  native node order as `fesom.mesh.diag.nc` ⇒ node-for-node comparable to the unfolded JAX ushow; `_FillValue`→NaN under
  xarray, pad 3-D to 48 levels to match `area3d`; record i = month i+1). Shared readers in `paper_jax/scripts/common.py`:
  `fortran_iter_months` / `fortran_var_years` / `align_index` (mid-month decimal-year match onto the JAX time axis — JAX has
  757 months incl. an extra 2021-01, Fortran 756, so align, don't assume equal length). **Results:** SST RMSE vs PHC JAX 0.604
  / Fortran 0.606 (|JAX−Fortran| 0.058 °C); Tbar JAX 3.636→3.615 / Fortran →3.621 (Δ 0.006 °C); NH ice area Mar JAX 15.89 /
  Fortran 15.92 — the port reproduces Fortran across mean-state, drift, and ice. **⚠️ one real divergence:** JAX global-mean
  SALINITY drifts +0.0045 psu/63 yr while Fortran stays flat (T/OHC track) — both from identical PHC IC, same vol-weighted
  reduction ⇒ a real salt-budget difference (likely a missing global freshwater/virtual-salt normalization in the port); see
  the 2026-06-30 handoff. Keep `common.py` for diagnostics on BOTH sides (identical reduction ⇒ fair comparison), use nereus
  only for plotting.

- **[paper] "scatter looks strange" = 1°-bin-average speckle; fix = native-triangulation render via nereus. STANDALONE means no `fesom_jax`, not no deps.**
  *Why it matters:* the old F2 maps were `np.histogram2d` bin-averages to a 1° grid; the ~1° CORE2 mesh ALIASES against the 1°
  target ⇒ many empty bins = white speckle dots (looked like a scatter plot). *How to apply:* render node fields on the native
  Delaunay triangulation with **nereus** (`nr.plot(field, lon, lat, projection="rob"/"np"/"sp", method="linear", ax=, interpolator=)`,
  env `/work/.../mambaforge/envs/nereus`, v0.4.1) — `method="linear"` is gap-free in the mesh hull (avoid the default
  `idw`/80 km radius which re-introduces holes on a coarse mesh). The reduces now store **node-level** fields (no regrid) +
  node lon/lat; the figs do the interpolation at plot time. The user clarified STANDALONE = the paper pipeline must not import
  the MODEL (`fesom_jax`) — ordinary libraries (nereus, cartopy, cmocean) ARE allowed deps. The nereus env reads the ushow
  zarr (zarr3) + NetCDF and passes the whole suite ⇒ it now drives the entire pipeline (Makefile `PYTHON`). Helpers added:
  `common.regular_to_nodes` (gridded obs→nodes, periodic-padded + nearest-fill) and `node_weighted_rms`. Panel diet: F4 6→4,
  F7 8→4, F2 → a 2×3 bias triplet [JAX−PHC | Fortran−PHC | JAX−Fortran] (last column ≈ white = port reproduces Fortran).

- **[paper/R2] The CORE2 salinity drift = a sublimation term breaking the zstar freshwater-budget closure — RESOLVED 2026-07-01.**
  *Symptom:* JAX global vol-mean S drifts +0.0044 psu/63 yr while the matched Fortran stays flat; near-uniform +0.031 psu
  surface offset. *The diagnostic that cracked it (do this FIRST for any "conservation" drift):* **plot global-mean SSH**
  (area-weighted `hbar`/`ssh`) alongside the drifting field. JAX ⟨SSH⟩ drops **−0.442 m/63 yr**, Fortran flat; the predicted
  drop if S̄ rose purely by volume loss (`−H·ΔS/S̄`, H=3627 m) is **−0.444 m** — a 0.5% match ⇒ the drift is **volume-driven
  (freshwater budget non-closure), NOT a salt source**. Salt content is conserved; the ocean loses ~7 mm/yr of freshwater,
  concentrating S̄=salt/V. This one plot rules out the salinity floor, brine/rsf, restoring, and every salt-source hypothesis
  at once. *Root cause:* under zstar `oce_fluxes` removes the global-mean freshwater flux via `flux = evaporation −
  ice_sublimation + prec + runoff − ice/snow-growth`; **sublimation (ice→atmos, not ocean FW) must cancel, which requires
  `evaporation` to be the BUNDLED `evap_ow + subli`** — Fortran bundles it in `therm_ice` (`ice_thermo_oce.F90:651`
  `evap=evap+subli`) BEFORE storing `evaporation(i)` (`:324`); the C-port bundles it too (`fesom_ice_thermo.c:407`
  `*evap=_evap+_subli`). The JAX regressed: `ice_thermo.py` surfaced `evaporation=evap` = **open-water only** (the value at
  the `evap*(1-A)` line, before the bundle), so the balance computed `evap_ow − subli`, leaving `−⟨subli·A⟩` uncancelled ⇒ a
  net freshwater deficit injected every step, applied *uniformly* by the global-mean correction (hence the near-uniform
  surface offset; ⟨subli·A⟩≈2.2e-10 m/s ≈ 3.6 cm/yr over ice = realistic). *Fix:* `ThermoOut.evaporation = evap + subli`
  (1 line, `ice_thermo.py`); only consumer is `ice_coupling.fresh_water_balance_zstar` (zstar+ice path), linfs untouched.
  Verified by running the REAL balance fn: buggy ⟨water_flux_bal⟩=+1.0e-9 m/s (=−⟨subli⟩), fixed=−2e-25 (machine zero).
  *Lesson (grep-before-you-run):* when a port splits a bundled Fortran field into components for a downstream reconstruction
  (`A − B` to recover `A−B`), verify you took the field at the SAME point in the Fortran control flow the consumer reads it —
  therm_ice bundles evap+subli at its LAST line, so the stored `evaporation` is the bundled one, NOT the open-water `_evap`
  named earlier. A one-sided cancellation term (in the removed global mean but not the applied local flux, or vice-versa) is
  the generic signature of a slow, near-uniform, volume-driven tracer drift. *The C-port precedent (per the user) was the
  right place to look* — not for the SAME bug (that was runoff double-count, already avoided) but because the C-port has the
  CORRECT bundling, proving the JAX regressed.

- **[paper/R2] The CORE2 JAX−Fortran SST wavenumber-1 zonal pattern = DIURNAL ALIASING in the monthly-mean output (a diagnostic
  artifact, NOT a model bug) — RESOLVED 2026-07-01.**
  *Symptom:* JAX−Fortran annual-mean SST (`meanstate.nc:sst_jaxfor`) is a clean global k=1 zonal harmonic (R²=0.88 tropics,
  peak −79°W / trough +101°E, hemispheres opposite-signed, zero global mean). Looks like a coordinate/rotated-grid or
  wind-rotation effect. *The mandate + all the "obvious" suspects were RED HERRINGS — verified byte-identical to Fortran:* the
  wind g2r rotation (`jra55._vector_g2r` + Euler 50/15/−90 matrix == C `fesom_vector_g2r`/`build_rotation_matrix`), the forcing
  time mid-shift (`NM_NC_TMID=0`, both apply it), the solar-zenith open-water albedo (both `open_water_albedo=0` ⇒ constant
  `albw`), and the geographic forcing-interp coords (C-exported). *Root cause:* the JAX **monthly-mean output** sampled ONE
  chunk-final `state_p` snapshot per chunk (`run.py`), and the hindcast used **48-step = exactly 1-day chunks**, so every sample
  fell at the SAME UTC time (~00:00) ⇒ the mean of ~30 same-time-of-day snapshots ALIASES the diurnal SST cycle into a k=1
  pattern (warm on the afternoon side / cool on the night side; at 00:00 UTC → warm Americas/West, cool Asia/East — exactly the
  observed sign). Fortran writes a TRUE every-timestep monthly mean (`namelist.io 'sst',1,'m'`) ⇒ no alias. So the "SST
  difference" is the JAX output's diurnal alias, not a physics divergence — the model SST is on-par. *The diagnostic that
  cracked it (do FIRST for any zonal-k=1 "difference"): is the field a snapshot or a true time-mean, and at what cadence?*
  *Fix (GENERAL, dt-independent):* accumulate the output fields over EVERY step inside the chunk scan (`run_steps_sharded_forced`
  gains opt-in `sample_fn`; the scan carries a running sum → the driver ÷ by the step count = a true time-mean, matching
  Fortran) + split chunks at DATE-based period boundaries (`_period_boundaries` day/month, dt-INDEPENDENT via `_step_at_elapsed`)
  so each chunk's sum belongs to one period, keyed by the chunk's FIRST step (`_MeanStream` — keying by the final step
  misattributes a boundary-ending chunk one period late). *NOT the config hack (chunk_steps=16 for 3 samples/day) — that only
  works at dt=1800 (48 steps/day); the every-step mean is correct at any mesh/dt.* Verified: sample_fn=None byte-identical
  (`test_forcing_sharded` 4 pass); the accumulation is an exact per-step sum AND does not perturb the State at npes=1 AND npes=2
  (real dist_2). Rerun R1 (with the salinity fix) + regenerate `meanstate.nc` ⇒ the k=1 should vanish. *Lesson:* a
  time-sampled diagnostic (snapshot at a step-count cadence) can imprint a longitude-organized pattern that mimics a
  coordinate/physics bug; compare LIKE-for-LIKE (both true time-means) before blaming the model — and make the mean dt-general,
  not tied to one config's steps-per-day.

- **[model-paper] ushow multi-file animation silently fails on a specific variable ("Could not find variable 'm_ice' in zarr
  file N") when the store has no consolidated Zarr metadata — FIX, CONFIRMED by the user 2026-07-02.**
  *Symptom:* the user globbed the per-month canonical output (`ushow "monthly/1958_0*"`) expecting an animation across
  months — ushow loaded the store (variable buttons appeared) but every frame past the first failed to read `m_ice`
  specifically, with no animation. *First checked, ruled out:* whether fesom_jax's writer was actually missing/inconsistent
  data — it wasn't: `ls` + `.zattrs`/`.zarray` diffs showed all 9 months had byte-identical schema (`a_ice lat lon m_ice
  salt ssh temp u v`, same dims/dtype/chunking), and raw (unsorted, `ls -f`) directory order was IDENTICAL across every
  file too — so this is not a write-side bug, and not a cross-file directory-order inconsistency either. *The tell:* ushow's
  own startup log prints `Zarr: No consolidated metadata, will read individual .zarray files` — a routine fallback message,
  but circumstantial evidence it has a less-robust code path when no `.zmetadata` manifest exists, and our writers
  (`zarr_output.py`/`ushow_output.py`/`canonical_redist.py`) never called `zarr.consolidate_metadata()`. *Fix:* added
  `zarr.consolidate_metadata(out_dir)` at the end of all four writer paths that produce ushow-viewable output —
  `write_ushow_zarr` (unconditional, single-process), `write_ushow_sharded` (rank-0-only, after the data barrier),
  `write_all_gather`/`write_redistribute` in `canonical_redist.py` (same, `pid==0`-guarded post-barrier) — purely additive
  (a `.zmetadata` manifest aggregating existing `.zarray`/`.zattrs`; never touches chunk data), so it does not change how
  `common.jax_canonical_months`/`reconstruct_global` read the store (plain `zarr.open_group`, unaffected either way).
  Verified via `test_ushow_output.py`/`test_canonical_redist.py` (3 passed + the 2 previously `NDEV<4`-skipped multi-process
  tests re-run with `XLA_FLAGS=--xla_force_host_platform_device_count=4`, both pass) — no regression, and the two
  multi-process writers used by FORCA20's multi-node output are now genuinely exercised. Backfilled onto all
  already-written live production output (`core2_hindcast_v2` 341/341 months, `forca20_hindcast_v2` 3/3 months + 121/121
  days; the single most-recently-modified dir per root was skipped each time as a margin against the still-running writer
  process). *Confirmed:* the user retested interactively — animation now advances through frames correctly, the fix
  worked. *Lesson:* when a third-party VIEWER (not this codebase) fails on a SPECIFIC variable/frame while the underlying
  data is byte-identical across every file, check what optional-but-preferred on-disk convention the viewer itself
  announces (a log line, a warning, a fallback message) before assuming a data bug — and when you can't drive the
  viewer's UI yourself, say so plainly and wait for confirmation rather than claiming a fix works.

- **[model-paper] ushow shows no dates during (now-working) multi-file animation, and can't build a time series either —
  because the writer never wrote an actual `time` COORDINATE, only a date STRING in a metadata attr — FIX 2026-07-02.**
  *Symptom:* immediate follow-up to the bullet above — once animation worked, frames had no date label, and the user
  separately noted this also blocks building a time series (both need a real time axis to key off). *Root cause:*
  `ushow_output.py` stashed the period's date as `attrs["calendar_date"]`/`attrs["calendar_month"]` — a plain STRING on
  the store's root `.zattrs`, not a `time`-dimensioned array variable. Telling clue: the module already defined
  `TIME_DIM = "time"  # in ushow's TIME_NAMES` — a `grep TIME_DIM` found exactly that ONE definition and no use anywhere
  else, i.e. it was designed for but never wired up. *Fix:* added `ushow_output.cf_days(date)` (days since 1970-01-01,
  `calendar=proleptic_gregorian` — matches plain `datetime.date` arithmetic, negative offsets pre-1970 decode fine) +
  `_put_time(root, time_days)` (writes a `time[1]` array with `_ARRAY_DIMENSIONS=["time"]` + CF `units`/`calendar`
  attrs), and a `time_days=` kwarg threaded through all 4 writer entry points down to `_put_time`/`_create_store`.
  `run.py` computes the value per period: `_write_daily` uses the exact calendar day, `_write_monthly` uses day 15
  (mid-month — matches the SAME convention `paper_jax/scripts/common.py` already uses for its decimal-year x-axis, so
  the two pipelines now agree). *Verified:* 7/7 tests green (the same 5 writer/consolidate tests + `test_daily_output`/
  `test_monthly_output`, both now list `'time'` in the written fields); backfilled onto live output by PARSING each
  store's EXISTING `calendar_date`/`calendar_month` attr (no need to touch run state) — 354/354 + 3/3 + 129/129 stores,
  0 errors; spot-checked 3 backfilled stores decode back to the exact expected date via `TIME_EPOCH + timedelta(days=t)`.
  *Lesson:* an unused "anticipated" constant (a dimension name, a config key, a schema field defined but never actually
  populated) is a strong signal the feature was planned but the wiring got dropped — `grep` for a suspicious constant's
  OTHER uses before assuming it's actually implemented just because it's *defined*.

- **[model-paper] ushow's "ultimate test" (per-point time series) STILL failed after the `time[1]` coordinate fix — two
  more root causes, found only after the user pointed me at ushow's SOURCE (`~/ushow`, a sibling repo) — FIX 2026-07-02.**
  *Symptom:* animation worked (prior bullet), but clicking a point for a value-vs-time plot produced nothing sensible.
  *Why binary-strings-only investigation stalled here:* I'd confirmed via `uterm` (ushow's terminal sibling, far easier
  to introspect than the X11 GUI) that "Total virtual time steps: N across N zarr files" was correct, and the on-canvas
  HUD showed "time 1/N" — but couldn't tell if that was a real date or a plain index without seeing rendered output, and
  `strings`-based reverse engineering of the binary was giving plausible-but-unverifiable theories. The user's source
  pointer turned hours of inference into minutes of `grep`. *Root cause 1:* `zarr_get_dim_info`/`zarr_read_timeseries_fileset`
  (`file_zarr.c`) only read the `time` coordinate's VALUES when the DATA VARIABLE's own `_ARRAY_DIMENSIONS` names a dim
  matching `TIME_NAMES` (`var->time_dim_id>=0`) — confirmed against `ushow/tests/test_file_zarr.c`'s own fixtures, which
  ALWAYS declare `_ARRAY_DIMENSIONS:["time","ncells"]` on the data variable itself, time leading; a bare store-level
  `time[1]` array with no matching data-variable dim is silently ignored. *Fix:* every data field gains a `[1,...]`
  leading axis (`_put`/`write_ushow_sharded`/`_create_store` in `canonical_redist.py` — every low-level write-indexing
  call site needed the new leading time index prepended, e.g. `z[0, r0:r1]` not `z[r0:r1]`); lon/lat stay node-only
  (never time-varying). *Root cause 2, a genuine USHOW BUG (not a convention mismatch):* even with dim #1 fixed, the
  HUD showed the WRONG date (1970-01-01, the epoch) on every frame. Traced to `file_zarr.c`'s
  `zarr_get_dim_info_fileset` (~line 1475): its value-reader only has branches for `dtype=='i'&&size==8` (int64) or a
  literal `dtype=='d'` — but `parse_dtype` (same file) maps EVERY float width (4-byte or 8-byte) to `'f'`, NEVER `'d'`
  (dead branch) — so a float64 `time` array matches neither branch, `got_values` stays 0, and it silently falls back to
  a plain `0,1,2,...` index (which happens to format as the epoch date when passed through the otherwise-correct
  `format_time_from_units`). Ran ushow's OWN test suite (`cd ~/ushow/tests && make WITH_ZARR=1 test_file_zarr &&
  ./test_file_zarr` — needs DKRZ's spack c-blosc/lz4 paths) — 34/34 pass, but `zarr_get_dim_info_fileset_basic` only
  asserts the dimension SIZE, never checks the VALUES are correct — a real gap in ushow's own coverage. *Fix:* write
  `time` as int64, not float64 (`cf_days()` already returns a whole day-count, so nothing is lost). *The verification
  technique that cracked it:* `timeout cmd 2>&1` shows NOTHING on success for either `ushow`/`uterm` — both fully-buffer
  stdout unless attached to a real terminal (not just any redirect) — use `script -qc "cmd" out.txt` (or Python's `pty`
  module, which additionally lets you INJECT keypresses, e.g. `os.write(master, b"j")` to step frames) to see real
  output. This is how I got `uterm` to print `Found zarr variable: sst [time=1, nod2=126858]` and
  `time 1/3 1958-01-15` — a direct, unambiguous pass/fail signal for a GUI feature I could otherwise never observe
  headlessly. *Verified end-to-end through the ACTUAL production `write_ushow_zarr` function* (not a manual data patch):
  built a 3-file synthetic set, confirmed frame 1 → `1958-01-15` and frame 3 → `1958-03-15` via a real injected
  keypress. *Migration of the already-written ~20GB of production output* (reshape every field + fix the time dtype)
  was written and tested 100% byte-identical on scratch copies (2D+3D fields, two mesh sizes) before touching live
  data — deliberately gated on the user's explicit go-ahead, since unlike the two previous fixes (purely additive
  metadata sidecars) this rewrites actual array shapes in place. *Lesson:* (1) when a closed/hard-to-introspect tool
  misbehaves and binary-strings guessing stalls, ask if source is available before continuing to infer — a sibling
  repo can turn hours into minutes; (2) a tool's OWN test suite passing does not mean the specific behavior you depend
  on is covered — read the actual assertions, not just the pass/fail count; (3) `timeout` alone is not a reliable
  headless-testing tool for interactive terminal/GUI programs — get a real pty.

- **[model-paper] the time-schema migration itself had a bug, caught by a spot-check on an ARBITRARY (not the newest)
  store after "0 errors" — FIX 2026-07-02.** *Symptom:* first migration pass reported 639/639 migrated, 0 script
  errors; a follow-up check of `core2_hindcast_v2/monthly/1990_03` (picked arbitrarily) raised `KeyError: 'time'`.
  *Root cause:* the migration script assumed every store either already had a `time` coordinate (float64, needing a
  dtype fix) or would gain one via the reshape step — but it silently reshaped ANY data field lacking a leading
  `"time"` dim regardless of whether a backing `time` coordinate array actually existed. 164 stores (written by the
  STILL-RUNNING `core2_hindcast_v2`/`forca20_hindcast_v2` chain jobs, which only re-import Python on their NEXT
  `sbatch` resubmit — never mid-job — so they kept writing with STALE pre-fix code for hours after the fix landed on
  disk) had never gotten a `time` coordinate from any earlier backfill, and came out of the migration WORSE than
  before: a dangling `_ARRAY_DIMENSIONS=["time",...]` reference with no backing array. *Fix:* extended the migration
  to also SYNTHESIZE a missing `time` coordinate (from the store's own `calendar_date`/`calendar_month` attr, same
  formula the original backfill used) when `"time" not in g`, not just dtype-convert an existing one. Verified on a
  copy, reran live (idempotent — 2:50 vs the first pass's 18:32, since most stores were already-correct no-ops), then
  ran a FULL verification sweep (every store, not a sample) — 647/650 pass, the 3 "failures" exactly match the 3
  dirs each run intentionally skips as the live-writer safety margin (confirmed against the migration log's own
  "skipped most-recent X" line) — expected, not a defect. *Lesson:* a migration/backfill script's "0 errors" summary
  only means its OWN error handling didn't trip — it says nothing about whether its ASSUMPTIONS about prior state
  were correct. When a resource is fed by a still-running process that can't have picked up an intervening code fix,
  don't trust "I ran the backfill once, therefore it's covered" — re-verify against live current state, and spot-check
  an ARBITRARY item (not just the newest or most suspicious one) — this bug was invisible from the newest end.

- **[model-paper] restarts get an ARCHIVAL stream — immutable, one folder per firing, user-controlled cadence,
  REPLACING the old rolling `--checkpoint-every` restart entirely — mirrors FESOM3, 2026-07-02.** *The ask:* the
  user was unhappy the restart was one directory, always overwritten, no history, no controllable frequency —
  "restarts should have separate folder for each of the restarts, like in ../fesom3 and I should be able to
  continue from any restart in the past... restarts should have frequency, that I can control." *Investigated the
  actual reference instead of guessing:* `/home/a/a270088/fesom3/src/io/mod_io_restart.F90` writes an IMMUTABLE
  `fesom.<YYYY>.<DDD>.<SSSSS>` folder (year/doy/sec-of-day, zero-padded ⇒ lexical sort == chronological) per
  checkpoint, NEVER overwritten, kept forever by default (`restart_keep=0`); cadence is a `restart_length`/
  `restart_length_unit` pair (y/m/d/h/s/off); resume ALWAYS follows a `restart.latest` POINTER FILE (one line, a
  folder name) — never sorts/globs the directory (a stray crashed `.tmp` or a later-but-unpointed folder can't be
  mistaken for current); the last step of a run is ALWAYS checkpointed regardless of cadence. *Design fork the user
  resolved directly:* I initially proposed keeping the frequent rolling checkpoint SEPARATE from a new coarser
  archival stream (crash-safety vs branching, two concerns). User: "we are fine losing longer computations...
  it's for the user to decide - if they want they can do more frequent restarts" — ONE unified, user-configurable-
  frequency mechanism, exactly matching FESOM3 (which doesn't have two restart concepts either). So the archival
  stream REPLACED `--checkpoint-every`/`restart_out` in both production sbatch scripts (CORE2=yearly,
  FORCA20=monthly); the library-level rolling-checkpoint code in `run.py` is untouched/still available, just unused
  by these two chains now. *Implementation:* `RunConfig.restart_archive_out/_period/_length` (general N, not just
  "every one"); `run.py`'s `_archive_tag`/`_archive_boundaries` mirror FESOM3's naming/cadence exactly, added to
  the existing chunk-split machinery (same mechanism as the daily/monthly output period splits, so a chunk never
  straddles a firing); the chunk loop fires on every boundary crossed PLUS unconditionally at the run's end
  (mirrors "last step always checkpointed" — a CLEAN chain resubmit never loses anything, only an actual crash
  falls back to the last calendar boundary); `zarr_output.write_restart_latest`/`resolve_latest_restart` mirror the
  pointer file (atomic write-then-rename). *A sbatch-script gotcha caught before shipping:* the natural resume
  snippet (`from fesom_jax import zarr_output; ...resolve_latest_restart(...)`) works but silently drags in
  `import jax`, which noisily fails CUDA init (a `cuInit(0) failed` traceback) in the sbatch BATCH-script context
  (outside `srun`'s GPU-scoped allocation) just to read one line of text — reimplemented the pointer read in PURE
  BASH (`cat "$ARCHIVE/restart.latest"`) instead. Caught by testing the exact snippet in isolation BEFORE trusting
  it in production — a lesson on its own: always test sbatch-level shell logic standalone, not just the underlying
  Python function it wraps. *Verified 3 ways before touching the live chains:* 22 pytest tests (unit boundary/tag
  math incl. general-N filtering; an integration test spying on `write_restart` to lock the exact firing steps);
  the isolated bash-snippet test that caught the CUDA-import bug; a full CLI-level end-to-end smoke test running
  the ACTUAL `run_from_config.py` through a real 2-job resume cycle (cold→step60 with a day-boundary + final write,
  then a genuine `restart.latest`-resolved resume to step72) — 3 immutable dirs, none overwritten, exactly as
  designed. *Cost transparency surfaced BEFORE wiring in:* FORCA20 monthly × 36 months ≈ 972 GB total (27 GB/
  restart, kept forever) — a real number, explicitly given to the user and accepted, not silently defaulted.
  *Lesson:* when a user references another model/tool as the target convention ("like in X"), go read X's actual
  source if it's available rather than inventing a plausible-sounding design — it resolved naming, cadence-unit,
  and resume-semantics questions I would otherwise have had to guess or re-ask about, and confirmed the "last step
  always checkpointed" behavior I'd have designed anyway but couldn't have been sure was the RIGHT convention to
  match without checking.

- **2026-07-03 — orphaned rolling `restart_out` (stale YAML default, no CLI override) crashed FORCA20's cold-start
  canary 25 min in, right after a clean 30-day run.** When the archival-restart mechanism replaced the old rolling
  `--checkpoint-every`/`restart_out` stream in the production sbatch scripts (previous lesson above), I removed the
  CHAIN's dependence on `restart_out` but never checked whether the underlying library code (`run.py`) still
  unconditionally WRITES to `cfg.restart_out` at the end of every job — it does (`target = out_dir if out_dir is not
  None else cfg.restart_out`, then an unconditional final `_write_restart_at` regardless of `checkpoint_every`).
  Neither `run_core2_hindcast.sbatch` nor `run_forca20_hindcast.sbatch` ever passed `--restart-out` on the CLI
  (despite `core2_full.yaml`'s own comment claiming "the hindcast sbatch overrides mesh/partition/steps/restart via
  CLI" — an intent that was never actually implemented), so both fell through to each YAML's literal default:
  `forca20_tke_mevp_prod.yaml` pointed at `runs/forca20_3yr/restart` — the OLD, stalled, explicitly-superseded chain's
  directory (see its own header: "do NOT resume it"). That old directory's zarr arrays were shaped for `dist_32`
  (the YAML's own default partition); the sbatch script overrides `PART=dist_16` via `--partition`, so the new run's
  local shard shape didn't match the pre-existing array on disk — `root.require_dataset` raised `TypeError: shape
  do not match existing array`, one rank crashed mid-write, and the other 3 ranks hung on the JAX distributed
  shutdown barrier until DEADLINE_EXCEEDED killed the whole job. CORE2's `core2_full.yaml` had the identical latent
  bug (`restart_out: runs/core2/restart`, a directory distinct from the actual `runs/core2_hindcast_v2` in use) but
  it hadn't crashed yet only because CORE2's partition (`dist_4`) never changes across jobs, so the shape happened
  to keep matching — it was silently overwriting a stray directory every checkpoint, not equivalent-safe, just
  not-yet-triggered. *Caught by:* actually reading the crash traceback instead of just noting the exit code — the
  literal path in `"writing restart -> …"` immediately named a directory that had no business being touched by this
  run. *Fix:* both sbatch scripts now pass `--restart-out "$OUT/restart"` explicitly (mirrors how they already pin
  down `--restart-archive-out "$ARCHIVE"` — the CLI override, not the YAML default, should be the actual source of
  truth for any per-TAG path in a shared config template); updated both YAML defaults too so they're not misleading
  bystanders. *Lesson:* when a new mechanism (the restart archive) supersedes an old one (rolling `restart_out`) in
  the automation layer, check whether the OLD mechanism's write path is still LIVE at the library level even though
  the chain no longer reads it back — "unused for resume" is not the same as "inert." A stale default that's merely
  unread is latent; the moment ANY run parameter it was silently coupled to (here: partition/device-count) changes,
  it can crash the job or silently clobber an unrelated directory. Grep for every place a YAML default could still
  be reached un-overridden whenever a chain's CLI-argument surface changes.

- **2026-07-03 — review fix set: the zstar `a_ice_old` freshwater leak (the SECOND budget bug in the same
  10 lines), the PGF ρ−2ρ0 double subtraction, and WHY the dump gates couldn't see either.** The full-codebase
  review (`docs/CODE_REVIEW-20260703.md`) found `ice_step.py` passing start-of-step `state.a_ice` as the balance's
  `a_ice_old` where the C uses the THERMO-ENTRY (post-FCT/cut_off) concentration: the C's `values_old` backup runs
  inside the thermo loop AFTER advection and BEFORE overwriting (`fesom_ice_thermo.c:497-506`) — the JAX comment
  ("the PREVIOUS step's concentration") had misread the C's loop structure. With the right `a_co`, the balance's
  `prec_snow·(1−a_old)` cancels thermo's `snow·(1−A)` term-for-term and post-balance `⟨water_flux⟩ ≡ 0` exactly;
  with `state.a_ice`, `⟨prec_snow·(A_entry−A_state)⟩` (~1e-13 m/s at step 1) leaks into the volume budget every
  step — the same class as the 5a61b0 sublimation leak, in the same block. Also fixed: `step.py` fed the
  Shchepetkin PGF `density − DENSITY_0` although `eos.compute_pressure_bv` already returns ρ−ρ0 (the C's
  `density_m_rho0`) — analytically a no-op (the kernel is offset-invariant, which is why the JZ.7 gate passed at
  1e-14) but ~30× coarser stencil ulp and a trap for any future non-invariant consumer; fixing it perturbs zstar
  trajectories at the rounding floor (relaunch-only change). Plus three guards: `eos.jm_components` sqrt(S)
  double-where (S≡0 below bottom ⇒ NaN cotangents in d/dS adjoints), an entry raise in
  `run_steps_sharded(return_grad_fn=True, use_ragged=True)` (the broken ragged transpose was silently reachable),
  and the missing `IceConfig.ref_sss` field (34.7, `oce_modules.F90:37`) that made `ref_sss_local=0` a trace-time
  AttributeError. *Caught by:* a systematic review re-reading the C loop structure — NOT by the test suite,
  and that is the lesson. *Why the gates were blind:* the z2_cdump forcing gate compares water_flux PER NODE at a
  ~1e-8 bulk-ulp floor; a ~1e-13 near-uniform budget leak is invisible there, and the unit test for the balance
  re-derived the implementation's own formula (self-consistent by construction). Both budget bugs (sublimation +
  a_ice_old) lived exactly in the gap between per-kernel dump gates and global invariants. *Fix for the gap:* a
  new CONSERVATION gate (`test_ice_step.py::test_zstar_freshwater_balance_closes_globally`) asserts the assembled
  step's post-balance `⟨water_flux⟩/⟨|water_flux|⟩ < 1e-8` on the real CORE2 state PLUS a clamp-perturbed state
  (a_ice=1.4 → cut_off 1.0) with a computed negative control proving the old wiring would fail it by ≥4 orders.
  *Lesson:* per-node dump oracles validate KERNELS; they cannot see GLOBAL-budget wiring bugs whose per-node
  signature is a near-uniform offset below the reduction-class floor. Every conservation statement the model
  makes ("the balance zeroes the global mean", "the tracer sum is preserved") deserves its own assembled-step
  invariant gate, asserted against the mathematical property — not against the implementation's own re-derivation.

- **[bench/paper§5] Single-device + CPU baselines measured (jobs 26037292/26037293); npes==1 needs
  `synth_serial`, not `read_partition`.** `read_partition` refuses npes==1 by design — `bench_forward_scaling.py`
  now builds the identity partition for `--npes 1` (zero halo, exchange=identity). *Results (CORE2 FULL
  ice+kpp+gm+JRA1958, warm-executable protocol):* **1×A100 = 243.2 ms/step (20.3 SYPD, peak 8.41 GiB)** ⇒
  4-GPU parallel efficiency 70% vs the 86.7 ms ragged number; **1 CPU node (128 cores, JAX_PLATFORMS=cpu,
  single process, XLA threads) = 5755 ms/step (0.86 SYPD)** — ~29× slower than Kokkos-CPU's 128-rank MPI on
  the SAME node (200 ms/step) ⇒ JAX-CPU is a functionality/accessibility mode, never a performance mode; and
  it cannot scale out (XLA collectives are not production-grade on the CPU backend — no multi-node CPU
  shard_map). New sbatch: `bench_core2_cpu.sbatch`, `bench_core2_1gpu.sbatch`; `paper_jax` reduce_scaling now
  labels `plat=cpu` rows "JAX (CPU)" so the GPU figure/table ignore them.

- **[bench/HPC] Levante's `gpu` partition MIXES A100-40GB (cell09) and A100-80GB (cell13) — ALWAYS pin
  `#SBATCH --constraint=a100_80` for anything memory- or bandwidth-sensitive.** Job 26037293 (the 1-GPU
  CORE2 baseline) silently landed on a 40GB card (l40366) — different HBM bandwidth (1.6 vs 2.0 TB/s), so
  its 243 ms/step is NOT comparable with the a100_80 multi-GPU rows (re-measured as job 26038900); and the
  gradient bench (26038321/26038491) OOM'd unexplainably until `nvidia-smi` in the log exposed the 40GB
  card — the adjoint's per-step checkpoint carry stack (~2 GiB × N steps for the full CORE2 State) simply
  cannot fit there. Audit trick: `sacct -j <id> -o NodeList` + `sinfo -n <node> -o "%f"` reveals the card
  after the fact — all historical paper-scaling rows checked and confirmed a100_80. Second lesson from the
  same saga: `XLA_PYTHON_CLIENT_MEM_FRACTION≥0.9` starves the CUDA module loader ("Failed to load
  in-memory CUBIN ... CUDA_ERROR_OUT_OF_MEMORY") for programs this large — 0.85 with default preallocation
  is the working setting; PREALLOCATE=false fragments and kills the multi-ten-GiB carry-stack alloc.

- **[bench/AD] Gradient cost MEASURED (job 26046417, attempt 5): reverse-mode = 4.7× forward,
  0.83 GiB/step of window; the fix for the CUBIN-load OOM was DISABLING XLA COMMAND BUFFERS.**
  CORE2 full (ice+kpp+gm), 1×A100-80GB, per-step ckpt + remat_blocks: fwd 196 ms/step (== the
  bench-harness 194 ms — dense integrate() path cross-checks), value_and_grad 909-923 ms/step
  (ratio 4.63/4.70 at n=12/24, n-independent), peaks 29.1→39.1 GiB (slope 0.83 GiB/step + ~19 GiB
  base) ⇒ day-scale windows fit one 80GB card. The grad executable only LOADS with
  `XLA_FLAGS="--xla_gpu_enable_command_buffer="` (CUDA-graph instantiation of the huge backward
  program eats device memory at load — same mitigation run_perf.sbatch uses) + MEM_FRACTION=0.80.
  Still failing: seg=-1 (O(√N) two-level) executable does not load even so — the nested-scan
  backward program is bigger still; workaround unknown, single data point, don't over-generalize.
  Grad-bench forward compile via integrate() is ~280-340 s (vs 25 s for run_steps_sharded) — the
  dense path compiles much slower; budget accordingly.

- **[bench/paper§5] dars timing-validity A/B (job 26046701, dars_ab.26046701.log): the historical
  dt=180 bench state IS non-finite by step 25 (117.8M NaN in T — the DARS_INSTABILITY_FINDING
  suspicion, now measured), but it does NOT invalidate the timings: dt=60 verified-finite re-time =
  504.9 ms/step vs 521.2 on the blown-up state (3%), and the production-like zstar+wsplit+mEVP(+KPP)
  at dt=120 = 522.5 ms/step (4%, peak 26.9 vs 22.1 GiB).** So per-step cost is insensitive to state
  health at this scale and the paper's dars rows stand; SYPD however must use dt_prod=120 (w_split),
  not 240 — fixed in paper_jax reduce_scaling/make_numbers (dars 1.28→0.64 SYPD, 300→600 GPU-h/yr).
  Bonus finding from the same batch: forca20/dist_32 with KPP compiles+runs fine (326 ms/step, finite)
  ⇒ the production forca20 dist_32 compile-hang is TKE-multinode-specific, not partition-specific;
  and NG5 anti-scales at 128 GPU (763.7 vs 583.8 ms at 64) — the JAX communication wall, while
  Kokkos-CUDA still improves there. All new benches now print a [bench-finite] gate line.

- **[bench/paper§5] dars confirms the 128-GPU communication wall (jobs 26047719/26047720, dt=60
  verified-finite): 283.3 ms/step at 64 GPUs (32→64 doubling keeps only 56% efficiency) but
  423.3 ms at 128 — anti-scaling, exactly like NG5 (583.8→763.7 ms), while Kokkos-CUDA still
  improves on both meshes at 128 (dars 236.5→210.7 ms, NG5 491.6→373.8 ms).** Two meshes of very
  different size (3.16M vs 7.4M nodes) now turn over at the same GPU count, i.e. the wall tracks
  the per-GPU workload (~25–58k surface nodes/GPU) — the same halo-exchange wall CORE2 hits at
  8 GPUs. Paper updated (fig10 + §5 strong-scaling + §7); dars SYPD peaks at 64 GPUs (1.16).

- **[fidelity/paper§4] CORE2 v3 hindcast COMPLETE (2026-07-05, 63/63 yr) and the zstar freshwater
  fix is confirmed at full length: vol-mean S drift = +5×10⁻⁵ psu over 62 compared years (Fortran
  reference: +2×10⁻⁵ — same order; pre-fix JAX was +4×10⁻³, i.e. 100× down), end-state vol-mean T
  gap 0.0001 °C, OHC gap 0.5 ZJ.** Mean state 1980–2009: SST RMSE vs PHC 0.605 (JAX) / 0.606
  (Fortran) with |JAX−Fortran| RMS 0.004 °C; SSS 0.380/0.380/0.002 psu — the port-vs-original
  difference is two orders below the shared model-vs-obs bias. NOTE the analysis cap: the user
  distrusts the final (2020) JRA55-do forcing year, so ALL comparisons end at 2019
  (paper_jax paths.LAST_COMPARE_YEAR; the paper says 1958–2019/62-year/744 months). Formatting
  gotcha: post-fix drifts are ~1e-5, so any `%.4f` annotation renders "0.0000" — the fig04/macros
  now use scientific notation, and the salinity panel uses a fixed ±0.01 psu window instead of
  matplotlib's offset-notation autoscale (unreadable per user feedback).

- **[fidelity/paper§4] Fortran reference runs write what their namelist says and nothing more:
  the 3-yr FORCA20 reference (fesom2_forca20) has YEARLY MEANS ONLY, so a "show me a snapshot"
  figure required re-integrating January 1959 in a copy dir (fesom2_forca20_snap) from the
  end-of-1958 restart with daily sst/ssh/unod/vnod.** Recipe that worked: copy namelists, cut
  io_list to the needed fields at 1,'d', run_length=1,'m', hand-write fesom.clock
  ("86160 365 1958 / 0.0 1 1959"), and SYMLINK the 253 GB fesom.1958.{oce,ice}.restart dirs
  (read-only use — verified "restart from record 12 of 12" through the symlink; never copy, never
  point ResultPath at the original). Cost: ~8 min init + ~1.5 min/simulated day on the original
  32-node/4096-rank layout, ~half of it the daily 3-D netCDF writes. When planning reference runs,
  decide the snapshot-output question BEFORE the run, not after.

- **[usability] External input-data paths are now resolved in ONE place (`fesom_jax/paths.py`),
  never hardcoded in the reader that opens them: explicit arg / run-YAML `forcing:` key → env var
  → Levante default.** The six inputs (JRA55-do forcing, PHC IC, SSS restoring, runoff, chl, mesh/
  partition root — plus the repo-relative cached-IC dir) each have an env var (`FESOM_JRA_DIR`,
  `FESOM_PHC_PATH`, `FESOM_SSS_PATH`, `FESOM_RUNOFF_PATH`, `FESOM_CHL_PATH`, `FESOM_MESH_ROOT`,
  `FESOM_IC_DIR`) and the four forcing files also a YAML key inside `forcing:` (strict-keyed like
  every other config block). Two rules that made this a no-risk refactor: (1) the env is read at
  CALL time (`paths.resolve`), not at import, so exporting a var in a job script after
  `import fesom_jax` still works; (2) all four `build_surface_forcing` path kwargs became `None`
  ("resolve yourself") instead of an import-time default, so the default path on Levante is
  byte-identical while a caller can override any single one. Keep the legacy `DEFAULT_*` module
  names alive as import-time snapshots — test gates (`Path(jra55.DEFAULT_JRA_DIR).is_dir()`) and
  scripts import them. `paths.require()` fails with the env var, the YAML key, and `docs/DATA.md`
  named in the message: an actionable error is the difference between "unusable off Levante" and
  "usable off Levante" far more than the plumbing itself.

- **[usability][mesh] The CORE2 mesh on `/pool` is NOT immutable — its level files were silently
  regenerated under us.** `nlvls.out`/`elvls.out` (the per-node/per-element level counts) were
  rewritten upstream on **2026-07-03**, a month after this project's C mesh export (2026-06-06).
  They differ at exactly **2 nodes and 4 elements**, all in the Ross Sea (~154 °W, 77 °S), where the
  newer files are shallower (580 m → 280 m at the worst point). Everything fesom-jax has ever
  produced — the 63-yr hindcast, every paper figure — used the OLD levels, and because `/pool`
  overwrote them, **our dense `.npy` export is now the only surviving copy**. Three consequences,
  each of which cost real time to work out:
  (1) `test_prepare_mesh.py` had been failing since 2026-07-03 and looked like a code regression —
  it was not: it derives a mesh from today's `/pool` and diffs it against an export built from the
  old one. Fixed by *pinning* the level files it feeds `prepare_mesh` to the ones the export
  encodes, plus a new explicit tripwire (`test_upstream_levels_delta_is_as_documented`) that
  asserts the divergence is exactly the known 2/4 points — so the next upstream edit fails loudly
  instead of silently changing the bathymetry.
  (2) The Zenodo data package must ship the OLD levels (reconstructed from the `.npy` export, not
  copied from `/pool`), or the published package would not reproduce the published results.
  (3) Both versions are structurally valid — the FESOM invariant (no element deeper than its
  shallowest node) holds for each — so nothing "detects" the swap for you. **Lesson: a mesh under
  `/pool` is a dependency with no version number. Check `ls -l` mtimes on the raw `.out` files
  before trusting that a reference run and a fresh export share a bathymetry.**

- **[usability] The pi mesh (5 MB) now ships INSIDE the package** (`fesom_jax/data/mesh_pi`,
  `DEFAULT_PI_MESH_DIR`, `package-data` in `pyproject.toml`). Before this, `data/` was a gitignored
  symlink to `/work`, so a fresh `git clone` had **zero** meshes and the README's quick-start failed
  on its first line for everyone except the author — while the README claimed the CORE2 mesh was
  "small, in-repo" (it is 204 MB, on `/work`). 5 MB of committed mesh is the difference between a
  repo that only its author can run and one that `pip install` + a laptop CPU can run in 2 minutes
  (forward model *and* gradient — `examples/01_pi_quickstart.ipynb`). If a model's data does not
  ship, its documentation is fiction; test the quick-start as a stranger would, from a clean clone.

- **[usability] A module named after the wrong thing is a bug in the documentation layer**
  (`core2_forcing.py` → `surface_forcing.py`; the builder and the dataclass shed their `Core…`
  names for `build_surface_forcing` / `SurfaceForcing` — spelled out in the shim's docstring, and
  deliberately not repeated here so that grepping the tree for the old symbols stays a clean
  "are we done?" gate). The old name was wrong twice: it named a **mesh** (CORE2)
  although the module is entirely mesh-agnostic (pi/farc/dars/CORE2/NG5), and "CORE2 forcing" is a
  real but *different* dataset (CORE-II, Large & Yeager) while this driver reads **JRA55-do**. To an
  ocean modeller that is not a cosmetic wart — it asserts a false fact about the science. Renamed to
  say what it is: the *driver* that assembles per-step surface forcing from the input datasets, as
  distinct from `forcing.py`, which holds the differentiable *kernels* (L&Y09 bulk, wind stress) it
  calls. Two things made the rename safe to do on a live tree: (1) a **deprecation shim** at the old
  path re-exporting the new module — old names bound to the *same* objects, plus a PEP-562
  `__getattr__` fallback — so the long-running SLURM chains keep importing `core2_forcing` unchanged
  while emitting a `DeprecationWarning`; (2) `\bcore2_forcing\b` as the migration regex, since `_` is
  a word character, so the word boundary **automatically** spared the three lookalikes that must NOT
  move: the published Zenodo archive `core2_forcing_1958.zip` (renaming it breaks `fetch_data.py`
  against already-uploaded files), the `core2_forcing_measure.py` benchmark filename, and the
  `core2_forcing_missing` pytest gate (which really is about CORE2 *fixture data*). **Lesson: when a
  rename is mostly `sed`, the risk is not the code — it is the identifiers that merely look like the
  one you are renaming. Prove it: invert the substitution across the tree and diff against `HEAD`;
  every file must round-trip to a byte-identical original, or the diff is not the pure rename you
  claimed.** (Ironically `CORE2_runoff.nc` — a real file on disk, inside the JRA55-do directory —
  keeps its name; not every "core2" in the forcing path is a mistake.)

- **[usability] A misleading name can hide in a DEFAULT ARGUMENT** (`phc_ic.phc_initial_state`, the
  sibling of the `surface_forcing` rename above; the old name is kept as a module-level alias and,
  as there, is deliberately not spelled out here so that grepping the tree for it stays a clean
  "are we done?" gate). Same disease as the forcing driver — the function was named after a **mesh**
  (CORE2) though it is entirely mesh-agnostic: it is called with pi, farc, dars and NG5, and all it
  does is load the cached PHC initial condition (`T_ic.npy`/`S_ic.npy`) into a rest `State`. What
  made this one easy to overlook is *where* the only real "core2" lived: not in the body, but in the
  **default** `ic_dir=data/ic_core2`. A default is not a constraint — every non-CORE2 caller already
  passed its own IC directory — yet the name had quietly promoted that default into an apparent
  precondition, which is precisely the fact a new user reads off a signature. **Lesson: when you
  audit names, read the defaults as if a user will mistake them for requirements, because they will.**
  Two smaller notes worth keeping. (1) *Match the shim to the shape of the rename*: the forcing rename
  moved a whole MODULE and needed a deprecation shim module with a PEP-562 `__getattr__`; this one
  renames a single function *inside* a module that keeps its name, so one line — the old name bound to
  the **same function object**, not a wrapper — is the whole compatibility story, and binding rather
  than wrapping is what makes "numerics cannot have changed" a fact about the code instead of a claim
  about the diff. (2) A rename **invalidates the comments that apologised for the old name**: the
  new-mesh guide's `# mesh-agnostic despite the name` was true only while the name was wrong, and a
  `sed` will happily leave that fossil behind, still passing every test — so grep the prose for the
  hedges the bad name forced you to write, and delete them with it.

- **[parallelism] When a primitive is missing or broken, reshape the data until a trusted one fits**
  (`use_padded`, Phase 8c: `experiments/padded_halo_a2a` → `fesom_jax/halo.py`). The point-to-point
  halo needed `ragged_all_to_all` — unimplemented on XLA:CPU, transpose broken everywhere. Rather
  than a `custom_vjp` patch over a broken primitive, pad each per-neighbour chunk to the max
  pair-chunk and use ONE dense `all_to_all`: it exists on every backend and transposes to another
  `all_to_all`, so the gradient is correct **by construction** — the gate (fwd AND `jax.grad` vs the
  all_gather oracle, CORE2 dist_2..32) confirms bit-exact/≤2 ulp. The price is knowable in advance
  (padding factor 1.8×@P4…12×@P32, still 50–140× under all_gather) — measure it before assuming it
  matters: at these volumes the exchange is latency-bound and the factor is invisible ≤32 devices.
  Three transferable sub-lessons from the same day's CPU campaign (`docs/PARALLELISM.md`): (1) on
  CPU, **launch topology beats kernel flags** — real processes + gloo collectives ran 1.7× faster
  than in-process fake devices at identical npes, while fast-math/scheduler XLA flags moved nothing
  (the kernels are gather-bound, not FLOP-bound); (2) *cores busy ≠ work done* — in-process user-CPU
  time doubled (22k→42k s) with zero wall-time gain, all spin-wait at collective sync points; read
  `/usr/bin/time -v` before profiling anything fancier; (3) when a collective crashes, suspect the
  runtime before your maps — the all_gather halo dies DETERMINISTICALLY at ≥32 in-process CPU
  devices inside XLA's own rendezvous (`id < num_threads` check), with valid inputs; the padded
  all_to_all sails through 128. Verify on a second topology before debugging your own code.

- **[parallelism] The "safe" transport can also be the fast one — benchmark before pricing a
  correctness tax** (Phase 8c GPU follow-up, jobs 26227814/5 + 26227983, logs
  `scripts/logs/bench_{core2_halo3,dars_halo16}.*.log`, table in `docs/PARALLELISM.md`). The padded
  dense `all_to_all` — adopted for AD correctness and CPU coverage, expected to cost its padding
  factor — is FASTER than the ragged point-to-point on GPU at CORE2 (80 vs 86 ms @4 GPUs, 78 vs
  116 ms @8: flat across the node boundary where ragged loses a third) and within 2.4 % at dars-16,
  at equal peak memory. "Minimal bytes = fastest exchange" fails at latency-bound halo sizes: one
  dense tiled collective beats P per-neighbour ragged transfers. Consequence: the AD-correct
  transport is now also the forward-performance choice at ≤16 GPUs (README table updated); ragged's
  remaining niche is ≥32-GPU huge-mesh forward runs — measured, not presumed: at dars-32 ragged is
  9 % ahead (319.6 vs 349.1 ms, job 26228413), so the crossover sits at 16–32 GPUs, right where the
  growing pad factor said it would. The paper's §5 halo paragraph was rewritten from these numbers
  the same day.

- **[parallelism] The scaling crossover was in the partition files all along — a 22×-cheaper
  answer than the 16-node job that timed out looking for it** (Phase 8c GPU follow-up 2,
  `scripts/bench/probe_pad_factor.py`, table in `docs/PARALLELISM.md`). The NG5-64 padded-vs-ragged
  A/B (job 26228433, 16 nodes) died on a 40-min wall having printed nothing but "host setup done",
  so it cost ~11 node-hours and produced *neither* number. The question it was asking — where does
  padded stop winning? — turned out to need no GPU at all: padded ships `P · pad_slot` lanes to
  every peer while ragged ships only the real chunks, so `pad factor = P · pad_slot / send_max` is a
  pure function of the partition, computable in **seconds on a login node**. It predicts every
  measured point: 1.8×/3.4× at CORE2-4/8 (padded wins by 7 %/33 %), 5.4× at dars-16 (ties), 15.3× at
  dars-32 (ragged +9 %). The winner flips exactly where the pad factor crosses ~5–15.
  Three lessons, in increasing order of how much they would have saved:
  1. **The waste has a one-line cause: `all_to_all` demands a uniform message size (that is what
     buys the static shape and the correct transpose), so padded sends a `pad_slot`-sized message to
     EVERY rank — zeros to the ~`P−7` non-neighbours. A spatial partition has ~6–7 real neighbours
     at any `P`; padded allocates a slot for all `P`.** Occupancy collapses as `~7/P`: 45 % at P=4,
     3.2 % at P=64, 1.6 % at P=128. Stated in bytes (per device, per exchange, one `[Lmax,nl]` f64
     node field at NG5), the scissors are unmistakable — padded's buffer *grows* as `P·pad_slot`
     while the local field it refreshes *shrinks* as `~N/P`:

     | | ragged | padded | local field | all_gather |
     |---|---|---|---|---|
     | 64 GPUs | 1.08 MB | 23.7 MB | 66.1 MB | 4,146 MB |
     | 128 GPUs | 0.87 MB | **35.4 MB** | **33.4 MB** | 4,146 MB |

     At P=128 the exchange moves more bytes than the local array it is refreshing, for a job ragged
     does in 0.87 MB. (Per *device*: both stay ~100× under all_gather's global 4.1 GB — padded is
     not worse than gathering everything, it is paying an unbounded padding tax.) That killed the
     planned NG5-128 A/B (~64 GPU-h) on arithmetic. It also names the fix — cap the slots at the
     real neighbours, not `P`, and the pad factor (with it ragged's only remaining niche) disappears.
  2. **When a benchmark can only fail by timing out, it cannot tell you anything.** Between "host
     setup done" and the final row, `bench_forward_scaling.py` was silent across trace, compile and
     run — so a wall-clock kill was indistinguishable between a slow trace, a slow compile and a
     hung collective. Two flushed stage prints (now permanent) turn a dead job into a diagnosis.
     Re-runs of anything expensive also put the *control* first and cap the suspect with `timeout`:
     bank the number you already understand before the one you don't can eat the wall clock.
  3. **Cost-asymmetry is a design input, not an afterthought.** A cheap host-side model of the thing
     you are about to measure is worth writing *before* queueing 16 nodes — not because the
     measurement is wrong, but because the model tells you which measurements are worth taking.

- **[parallelism] The AD-correct transport turned out to be the FASTEST one at scale — and a
  single-scale micro-benchmark had me confidently concluding the opposite** (Phase 8d,
  `use_coloured`, jobs 26232647/8 + 26232224 + 26232225 + 26232853). The coloured-`ppermute`
  transport (bipartite edge-colour the neighbour graph into K = Δ partial permutations, one
  `lax.ppermute` each) was built to remove the padded exchange's P-growing pad factor. Full-model
  GPU A/B, four transports, same day / same nodes:

  | | K | all_gather | ragged | padded | coloured |
  |---|---|---|---|---|---|
  | CORE2-4 | 3 | 89.9 | 86.5 | **80.4** | 92.5 |
  | CORE2-8 | 3 | 185.7 | 116.1 | **78.5** | 84.5 |
  | dars-32 | 12 | — | **346.9** | 348.7 | 385.4 |
  | **NG5-64** | 10 | — | 592.1 | 741.9 | **543.3** |

  **At NG5-64 coloured is the fastest transport — 9 % under ragged and 37 % under padded — so at the
  largest scale the AD-correct halo is now CHEAPER than the forward-only one.** The mechanism is a
  cost-structure difference, not a constant factor: `ragged_all_to_all` is semantically a **P-way**
  all-to-all (cost grows with device count) and padded's volume is `P·pad_slot` (also grows), while
  **coloured's cost is bounded by K = Δ ≈ 3–14 rounds regardless of P** — a spatial partition has
  ~6–7 neighbours at any scale. It is the only transport whose cost does not grow with P, so it must
  win eventually; the question was only where. Four lessons:
  1. **I generalised a micro-benchmark across scales and got it exactly backwards.** The per-exchange
     micro-benchmark at dars-16 showed ragged doing coloured's volume in ONE collective and beating it
     1.9×, from which I concluded — in writing, in the docs — "`ragged_all_to_all` IS the coloured
     transport done natively, so coloured can never beat it." NG5-64 disproved it two runs later. A
     micro-benchmark measures the cost *structure* (coloured loses tiny 2-D exchanges to latency, wins
     big 3-D ones on bytes — both true and both durable); it does NOT license a ranking at a scale you
     did not run. Rankings that depend on P must be measured at the P you care about.
  2. **Count the exchanges before you count the bytes** — the half of the lesson that survived. The CG
     fires ~2 × ~127 = ~254 *2-D* ssh exchanges per step against a few dozen 3-D ones, so on small
     meshes collective COUNT (coloured's K) dominates and the volume win is worthless. Coloured wins
     only once the 3-D fields are big enough to pay for K.
  3. **Re-run before quoting a margin.** The tabulated "ragged +9.2 % at dars-32" did not reproduce: a
     second same-node run gave ragged 346.9 vs padded 348.7 — a 0.5 % tie. Padded reproduced to 0.1 %
     across allocations; **ragged swung 8.6 %** (319.6 → 346.9). The noisy transport was the one we had
     built a guidance rule (and a paper sentence) on top of, from a single sample.
  4. A 40-minute wall-clock kill is not evidence of a hang: padded at NG5-64 completes fine (741.9 ms,
     compile 51.6 s) — the earlier timeout (26228433) was a transient. Stage prints, not inference.

- **[perf / four levers transferred from the port_kokkos M7 campaign — and the ones deliberately NOT
  transferred] (`KOKKOS_M7_LEVER_TRANSFER`)
  Reviewed `../port_kokkos`'s GPU-speed campaign (`docs/GPU_SPEED_M7.md` there; ratio 3.6×→7.04× at
  NG5@4N) for what transfers to JAX (branch `perf/kokkos-m7-levers`). Most of their gain — dead
  host-twin code (SWSKIP, −26 %), host↔device PCIe "rails" (packages D/H), Kokkos thread-mapping —
  does NOT exist here: XLA DCEs dead code and everything already lives on device inside jit. What DID
  transfer:
  1. **A real inherited bug: the `getcoeffld` clamp never releases** (`jra55.py`). Once clamped
     (`t_indx == t_indx_p1`), `lo == hi`, so every step with `rdate` outside that single instant
     re-ran `_getcoeffld` — a netCDF `read_slice` + full `_gather` — per field per step: ALL 8 fields
     for the first 1.5 h of every run (mid-interval-shifted first record), prra/prsn for the first
     12 h, and again for the LAST 1.5 h/12 h of EVERY year (future clamp). Kokkos found it because it
     contaminated every 35-step benchmark of their campaign (their fix `7f64be1`); our standard
     protocol is 25 steps + 5 warmup from Jan 1 00:00 — entirely inside the window. Fix: a clamped
     bracket is valid on its whole open side (coef_a = 0, coef = d1 for ANY rdate there) ⇒ extend
     lo/hi to ∓inf; values identical, proven by the existing `test_fields_match_c[d1]` C-dump compare
     which runs INSIDE the window. Lesson: **a faithful port inherits the original's performance bugs
     too — when the reference code publishes a perf fix, grep the port for the same pattern.**
  2. **Rotation trig is a mesh constant** (their ROTCACHE, −2 %): `_vector_g2r` recomputed 8 sin/cos
     node arrays per step from FIXED coords; now precomputed once in `__init__` and passed as `trig`
     (same inputs, same libm ⇒ bit-identical). Matters most for the single-process production chains
     (full-mesh reader).
  3. **Collective-count fusion at the two hot spots** (their package-E direction: comm is the only
     pool that GROWS with scale, and host/comm levers hold value at scale while kernel levers decay):
     `halo.exchange_pair` stacks the EVP/mEVP `u,v` pair on a trailing axis — every transport carries
     trailing axes — halving the ice step's 120 × 2 per-subcycle exchanges (under coloured each is
     K = Δ ppermute rounds); `reductions.global_dot_pair` fuses the CG's same-point `(r·z, r·r)` into
     ONE length-2 psum (3 → 2 psums/iter × ~127 iters). Both keep local arithmetic byte-identical and
     the dense (`exch=None`/`reduce=None`) graphs untouched.
  4. **Benchmark hygiene (their L94 + protocol retraction):** Levante's `gpu` partition mixes
     a100_40/a100_80 (~25 % HBM bandwidth apart) and ONE slow node paces a whole job (+3.4 % measured
     there) — 29 bench sbatch scripts + `run_from_config.sbatch` now pin `--constraint=a100_80`.
     Their 35-step protocol was retracted as contaminated (forcing clamp + CG-iteration spin-up that
     settles ~step 30); ours is 25+5 — absolute anchors that become paper numbers should re-run at
     150–300 steps (or start past the clamp window) after the clamp fix.
  NOT transferred, on their measured evidence: **FCT T+S batching** — they measured the
  tracer-invariant traffic fraction f = 0.242 ⇒ honest ceiling ~1.5–2.2 % and parked it; our two
  separate `advect_one_fct` calls stay. Also noted: Kokkos-GPU is now ~2× faster than JAX-GPU at
  NG5-64 (0.2688 vs 0.5433 s/step) — the "JAX ≈ Kokkos on GPU" line predates their M7 and needs
  re-scoping before the GMD submission. The big deferred lever stays on-device forcing interpolation
  (`FORCING_INTERP_75PCT_NETCDF_THREAD_WALL` above): their L84/A/B evidence says host levers HOLD
  their value in the comm-bound regime, upgrading its priority.**

- **[forcing / on-device JRA interpolation + the XLA-CPU divide trap]
  (`ONDEVICE_FORCING_XLA_CPU_DIVIDE`)
  Implemented the M7-ladder #1 lever (plan `docs/plans/20260715-fesom-jax-ondevice-forcing.md`):
  `JRA55Reader.bracket_schedule` hands the device the few bracket coefficient fields a chunk
  touches (`getcoeffld` fires per ROLL, ~once per 3 h per field, not per step), and
  `surface_forcing.combine_step_forcing` evaluates `rdate·coef_a + coef_b` + the g2r wind
  rotation + unit conversions IN-SCAN (`forcing: {on_device: true}`, default OFF ⇒ byte-identical;
  `--forcing-on-device` on `run_from_config.py`). H2D volume shrinks ~n_steps/n_brackets-fold.
  Lessons:
  1. **XLA CPU's f64 divide is NOT correctly rounded** — 1 ULP off vs numpy on ~13 % of operands
     (measured; `--xla_cpu_enable_fast_math=false` does not help, and a runtime divisor operand
     doesn't either — it's the backend's vectorized divide itself). CUDA's `div.rn.f64` IS IEEE.
     Consequence: any jnp-vs-NUMPY bit-fidelity contract involving a division (here prra/prsn
     `/1000.0`) holds on GPU but is ≤1 ULP on CPU. Everything else in the combine (mul-add at
     catastrophic-cancellation magnitudes, subtract, the whole rotation) IS bit-exact on CPU.
     Keep divisors as RUNTIME operands anyway (`ForcingDeviceConst.prec_div`) so no backend can
     constant-fold `x/1000` into `x·0.001` (which XLA does even on GPU-independent HLO).
  2. **Gate structure under a platform-dependent op:** demand bitwise where the backend can
     deliver (probe the platform divide in-test); byte-compare the scan/partition/fold WIRING
     against a seq built FROM the device combine itself (platform-independent byte-identity);
     bound the tables-vs-host-production path at ≤1e-9 on CPU.
  3. The clamp-era `getcoeffld` bookkeeping invariant worth testing is "same `_getcoeffld` call
     count as a `step()` walk", not an absolute count — prra/prsn brackets in JRA55-do v1.4.0
     behave 3-hourly-ish over a 30 h window (10 rolls), not daily as the 12 h clamp window
     suggested.
  4. **XLA FMA-contracts `a*x + y` INSIDE jit** (single rounding, "excess precision") — and at the
     time-interp's catastrophic-cancellation magnitudes (rdate ~7e5 · coef_a against coef_b) that
     is ~1e-9 RELATIVE in the result, on 100 % of elements. Eager execution does NOT contract (so
     an eager bit-gate passes while the in-scan values differ);
     `--xla_allow_excess_precision=false`, `lax.optimization_barrier`, and bitcast round-trips all
     failed to prevent it (context-dependent, unstable). Consequence: an on-device twin of host
     numpy arithmetic can be bit-identical eagerly yet only VALUE-equivalent in-jit; a 1e-9
     forcing seed grows to ~1e-7 rel in T over 7 KPP steps and ~3e-2 rel in mEVP stress over 12
     all-on steps (the stiff amplifier). Gate structure: eager bit-gates for VALUES, tight
     tolerance (+ wrong-bracket tripwire: slow ocean fields ≤1e-4 rel) for in-scan trajectories,
     and the flag defaults OFF so the production path stays byte-identical.**

## M7 levers session 3 — NG5 local-forcing on-device increment + CGPOLY (2026-07-16)

- **Composing two host-side levers is a scatter, not new math.** `forcing.on_device` (bracket
  tables) and `--local-forcing` (sub-mesh interpolation) compose because BOTH reduce to "a
  per-node host product placed into `[P, …, Lmax]` lanes": `bracket_schedule`'s `_gather` is
  per-node, so a sub-mesh reader's `coef_a/b` rows are bit-identically the global tables'
  local shards — the same claim `stack_partitioned` already carried for the per-step stack.
  `LocalForcing.stack_tables_partitioned` is ~20 lines (one generic `_scatter_last`); the
  driver seam is an `if` in the chunk loop. Gate the composition, not the pieces: the
  byte-equality pytest (`local_parts` = ALL ⇒ strict full-array equality vs
  `partition_forcing_tables`) plus a driver A/B/C smoke where local-tables ≡ global-tables
  restarts must be BIT-identical (both feed byte-identical inputs to the SAME executable —
  a far stronger driver gate than any tolerance).
- **XLA:CPU fake-device harness limit:** the FULL all-on CORE2 step (mevp+kpp+gm) under
  `--xla_force_host_platform_device_count=4` SEGFAULTS in compile/exec (job 26301028 — all
  three legs, including two that ran no new code), while the same step at dist_1 and the
  pytest-scale shard_map cases are fine. Fake-device smoke ≠ fake-device pytest: keep driver
  smokes at dist_1 (the multi-partition scatter belongs to the synth-partition pytest, which
  costs nothing and proves bytes).
- **CGPOLY transfers, and the JAX port is where it shines on paper:** a degree-k Chebyshev
  polynomial on the DIAG-scaled operator (NOT composed with the MITgcm M⁻¹) as the CG
  preconditioner, coefficients from a fixed-seed host power iteration (`lam_max`×1.05,
  `lam_min = lam_max/30`). On the captured REAL CORE2 step-1 rhs: 127 → 55 iters at k=2
  (2.31×), 127 → 42 at k=3 (3.02×) at equal unpreconditioned-residual tolerance — the
  kokkos E.3 verify wanted ≥1.8×. Implementation notes that mattered: (1) carry
  `(degree, lam_min, lam_max)` as STATIC pytree meta on the operator — it rides
  partition/fold/shard_map for free and keys recompilation correctly; (2) the polynomial
  needs NO new collectives (halo refresh lives inside `ssh_matvec`), so the iteration-count
  device-parity invariant is inherited, not re-proven; (3) λmin is an EFFICIENCY knob, not a
  correctness one — p_k > 0 on (0, λmax] regardless, so a bad κ_guess can't make M⁻¹
  indefinite (only λmax coverage matters — hence the safety factor on the power iteration,
  which converges from below); (4) validate the recurrence on a synthetic SPD system on the
  login node BEFORE any cluster job — a dense-materialized M⁻¹ symmetry/SPD check catches
  sign errors in seconds.
- **The wall-clock verdict is regime-dependent even at a 3× iteration cut:** each apply adds
  k SpMV+halos, so exchanges/solve barely move while psums/solve drop ~3× — flat small-scale
  A/Bs are EXPECTED (do not kill on them); judge at the Allreduce-latency point (NG5-64).

## All-ON envelope harvest (2026-07-17) — the two-compile chunk-accounting trap

- **`run_from_config` compiles TWO XLA executables, not one**: chunk 1 (the cold `[P,Lmax]`
  host-entry graph) AND chunk 2 (the folded `[P*Lmax]` steady-state graph). Any per-step
  reduction over production-loop chunk timings must start at chunk 3. A parser that starts at
  chunk 2 amortizes a full compile into every number — ours inflated a whole envelope ~2×,
  manufactured a phantom "instrument discrepancy" vs a certified older measurement (which had
  reduced over chunks 3–5), and sent a 4-leg diagnostic job chasing environment variables that
  were always innocent (prealloc ±0.5 %, transport flag +1.5 %). The tell in hindsight: chunk 2
  ≈ chunk 1 ≫ chunks 3+ in EVERY log. Reduce from the first steady chunk, and assert
  `chunk_n ≈ chunk_{n+1}` before trusting a mean.
- **Corollary: never diagnose across two changes at once.** The same wrong parser made a real
  dars anomaly look like part of the same problem; with the parser fixed, what remains is real
  and SPECIFIC: dars-8 production-loop compiles take ~80 min PER EXECUTABLE (×2) where core2
  takes 25 s and the dars KERNEL graph took 172 s — a prod-physics × mesh-size × graph-shape
  XLA pathology, isolated only after the accounting was right.

## JUPITER strong-scaling — the ng5×P=128 cliff root-caused (2026-07-24)

*The whole arc: a 2.7× step-time cliff at exactly (ng5, P=128) — flanked by healthy P=64 and
P=256 — survived twelve eliminated hypotheses before falling in one day to
ablation → HLO diff → nsys, chained as slurm jobs. Chronicle:
`docs/HANDOFF-20260724-ng5-128-cliff.md` (untracked); verdict tables:
`JUPITER_SCALING_FINDINGS.md`. Jobs: 1035822 (ablation), 1036111 (HLO), 1036137 (nsys),
1036604 (fix confirmation).*

- **[xla-perf] XLA's fusion cost model can flip at ONE shard shape and cost 2.7×.** At
  exactly `Lmax_nod=59637` (ng5/dist_128 — not at 118035 or 30166, the P=64/256 shapes)
  `multi_output_fusion` merged the surface-flux balance reduce (`sss_runoff._area_mean`)
  into the 1,425-op vmapped ice-thermo producer+consumer complex, flipping the fusion
  `kind=kLoop → kInput`: reduction-emitter codegen for the monster → a **383 ms/step
  kernel** (`input_add_multiply_reduce_select_fusion`) and ~2× compile. Fix:
  `lax.optimization_barrier` on the reduce input — bitwise-identical outputs (verified
  CPU+CUDA at N=59637), 647.1 → 236.2 ms/step, **now DEFAULT-ON**
  (`FESOM_BALANCE_BARRIER=0` reproduces the sick fusion; `sss_runoff.py`). Cross-check:
  `--xla_disable_hlo_passes=multi_output_fusion` alone also cures it (238.7 ms).

- **[method] A component ablation can "localise" a fusion pathology to the wrong thing.**
  The cliff needed zstar AND ice *jointly* — removing either cured it — yet neither
  component was slow: the fused dataflow (ice thermo → water_flux/virtual_salt → balance
  mean → zstar SSH consumers) spans both, and the fusion neighbourhood is what mattered.
  Read "excess vanishes when removing EITHER of two components" as *shared dataflow
  region*, not as "component X is expensive".

- **[method] For shape/P-specific slowdowns: nsys top-kernels by MEAN duration first.**
  Every structural check (op counts, schedule overlap, partitions, collectives probe) was
  clean while one kernel carried the entire excess. A single `input_*_fusion` with mean
  ≫ 1 ms is the tell; then grep the HLO dump for that fusion's `kind=` at sick vs healthy
  shapes. Machinery committed: `scripts/bench/jupiter/{dump_wrap.sh,reduce_hlo.py,
  reduce_nsys.py,hlo_dump_ng5.sbatch,profile_ng5_128.sbatch}`.

- **[xla-diag] `--steps 5` gives the byte-same step graph as `--steps 150`.**
  `run_steps_sharded` is one eager step + `lax.scan(length=n_steps-1, xs=None)` — only
  the trip-count constant differs (any n≥2). HLO dumps and cliff reproduction cost ~5 min
  a leg, not ~10. Corollary: keep `FESOM_CG_ITERS` UNSET in any dump leg —
  `jax.debug.print` inserts callback ops and contaminates the graph diff.

- **[slurm] `sbatch --dependency=afterany:<jobid>` chains keep the one-job-at-a-time
  timing discipline without babysitting.** Ablation → HLO dump → nsys → knob scan ran
  back-to-back on a quiet queue, each leg with the allocation to itself; editing a
  PENDING job's script does nothing (sbatch snapshots it) — `scancel` + resubmit, and
  re-chain any dependents of the cancelled id (their `afterany` is satisfied by the
  cancellation).

- **[xla-diag] Flag existence is probe-able offline; pass names come from a toy dump.**
  Unknown `XLA_FLAGS` are a hard error (`parse_flags_from_env` F-abort), so a CPU-only
  `python -c "import jax; jax.numpy.zeros(1)"` validates spellings; exact HLO pass names
  for `--xla_disable_hlo_passes` fall out of a 5-line jit + `--xla_dump_hlo_pass_re` on
  the login GPU (this jaxlib: `priority-fusion`, `multi_output_fusion`).

## CPU strong-scaling campaign (2026-07-27) — multi-node CPU revived, and three of my own diagnoses overturned

- **[transport] The "JAX-CPU is single-node" conclusion was a statement about the TRANSPORT,
  not the backend.** The 2026-07-13 campaign measured gloo + *padded* and found 6×
  anti-scaling across nodes; padded's dense `all_to_all` grows with rank count and is
  ruinous on TCP. Coloured (Phase 8d, written the day *after* that campaign) sends K=Δ
  neighbour-only `ppermute` rounds: at CORE2 2 nodes it is **2.9×** faster than padded, and
  **11.8×** at the 16-ranks/node split (1004 vs 11682 ms). Multi-node CPU scales. Lesson:
  when a capability is declared dead, check whether the machinery it depends on has changed
  since — the verdict can expire without anyone re-running it.

- **[jax] `jax_cpu_collectives_implementation='mpi'` cannot run a real model.** jaxlib 0.10.1
  does ship `xla::cpu::MpiCollectives` + MPItrampoline, and an MPIwrapper shim built against
  Levante's OpenMPI makes a 2-node `psum` pass — then every model run dies with *"Communicator
  requested from a thread that is not the one MPI was initialized from"*. XLA demands all
  collectives on the MPI-init thread; JAX's runtime doesn't oblige. A toy gate passing proves
  nothing here: it only stayed on the main thread. (Also: Levante's OpenMPI has no SLURM PMI,
  so `srun --mpi=pmix` can't launch it — `mpirun` only, and `--ntasks-per-node` must match
  `--map-by ppr:N:node` or mpirun has no slots.)

- **[method] Two OOM-killed runs reporting the same peak tell you NOTHING about demand.**
  dars used 232 GB at 8 ranks/node and 227 GB at 4 — I read the near-equality as a per-*core*
  memory term and reconfigured the whole big-mesh ladder around it. Both runs were simply
  killed at the node ceiling; equal ceilings are an artifact of the ceiling. A single-rank
  probe at 16 vs 128 cores settled it in one job: 24.25 vs 24.37 GB — **memory is
  core-count-independent**. Compare only measurements that ran to completion.

- **[memory] Per-rank host setup, not the shard, is what caps CPU meshes.** Every rank
  materialises the global `State` + PHC IC and `build_sharded_mesh`'s `[P, Lmax, …]` gather
  before taking its shard, so a node pays that transient once *per rank* (core2: 24 GB at
  npes=1 vs 5.8 GB/rank at npes=16). dars needs ≤2 ranks/node; **ng5 OOMs at 1 rank/node** —
  a single rank exceeds 251 GB, so NG5-on-CPU is unreachable on Levante at any rank count
  until a shard-on-load path exists. This is the highest-value CPU follow-up.

- **[debug] Never pipe a failing launcher through `tail -N`.** The leg script kept mpirun's
  last 14 lines — which held the abort stack trace and *not* the error message above it. Two
  diagnostic rounds went into a bogus "coordination service" theory (and a heartbeat-timeout
  A/B) before a full log showed the real cause: the same `Gloo collective permute failed`
  defect. Write the full log to a file, grep for the summary.

- **[gloo] The coloured/gloo collective-permute defect is structural per (mesh, npes), and its
  obvious explanation is wrong.** It kills CORE2 npes=8, CORE2 npes=128 and farc npes=32 while
  neighbouring rungs pass. Hypothesis "gloo can't handle partial permutation rounds" is
  **refuted**: the passing configs are *more* partial (core2 npes=16: 5/6 rounds partial, 42
  idle slots, passes; npes=8: 1/3, 4 slots, fails; farc npes=64 passes with 207 idle slots vs
  32's 114 that fails). Root cause open; reproducer is CORE2 `dist_8` + `--halo coloured` on
  CPU. Upstream candidate alongside the ragged-transpose bug.

## CPU deep-dive: the collective, not the exchange, is what caps JAX-CPU (2026-07-27, branch perf/cpu-cg-collectives)

- **[jax] JAX's CPU all-reduce is O(P); its neighbour exchange is O(1) in rank count.** Measured
  in-graph (chain of dependent collectives in ONE jit, differenced across chain lengths so
  dispatch cancels): scalar `psum` 0.041 / 0.107 / 0.183 / 0.363 / **0.812 ms** at 2 / 4 / 8 /
  16 / 32 ranks — doubling per doubling, a ring. `ppermute` over the same range: 0.039 → 0.060
  ms, flat. MPI all-reduces in O(log P), which is precisely why the Fortran twin decomposes
  CORE2 over 512 ranks and we stall at 32: the SSH CG pays 2 all-reduces × ~127 iterations, so
  every added rank makes ~254 collectives/step dearer while shrinking each rank's work. **Do not
  blame "JAX exchanges" for CPU scaling — blame the reductions.**

- **[perf] Therefore: trade all-reduces for halo rounds. CGPOLY degree 6 = −29% on CPU**
  (CORE2 32 ranks 994.9 → 705.3 ms, 4.95 → 6.99 SYPD; iterations 127 → 27). It also **erases the
  multi-node degradation**: 4 nodes went 1292.8 → 716.2 ms (−45%), turning "anti-scales past 2
  nodes" into "flat". **The optimum degree is backend-specific**: 1 on GPU (−21%), ≥6 on CPU,
  because the two have opposite collective economics. Never inherit such a tuning across backends.

- **[perf] The lever's size tracks the collective share, not the mesh**: CORE2 −28%, farc −44%
  (10 k points/rank), dars −1 to −3% (99–197 k points/rank, compute-bound). And the two CPU
  limits interact — the §5 memory wall forces dars onto 2 fat ranks/node, i.e. into exactly the
  regime where the collective fix cannot help. Shard-on-load would fix both at once.

- **[method] "One collective call" ≠ "one message".** I proposed routing the CG's 2-D halo
  through padded on the theory that a dense `all_to_all` is one round vs coloured's six. It is
  **52% slower** (and allgather 384% slower): a dense all-to-all is P−1 messages per rank (31 at
  npes=32) where coloured is Δ≈6. Coloured wins on message COUNT — which also explains its win on
  the 3-D fields, so the "bandwidth vs latency regime" story I built was wrong too. The
  experiment still paid for itself: swapping *only* the CG halo moved the step 1.0 s → 4.9 s,
  proving the CG halo is the dominant comm.

- **[method] "Reproduced N times" proves the configuration fails, not that you know the key.**
  §3b called the gloo defect "keyed to (mesh, npes), not flaky" on 4/4 + 3/3 + 2/2 reproductions.
  Then farc npes=128 passed 5/5 at CG degree 0 and failed 3/3 at degree 6 — same mesh, ranks and
  layout. Deterministic, yes; keyed to the partition, no. The trigger includes the *exchange
  pattern*, and notably degree 6 fires FEWER exchanges per step (189 vs 254) but in tighter
  bursts. Before generalising from repeats, vary the axes you did not think were part of the key.

## Usability-review fixes P9/P1/P2/P3 (2026-08-03, branch fix/usability-review)

External three-system review (Levante + Albedo + laptop) of `main@0383a17`: numerics clean on all
three, every blocking finding in packaging/docs. Lessons from fixing the first tranche:

- **[zenodo] A resume that skips "already on the draft" files by NAME can publish a manifest
  describing bytes that were never uploaded.** Exactly how data-package v1.1 shipped: the mesh zip
  was re-zipped (content-identical ⇒ same size, new sha256 — zip timestamps live in fixed-width
  fields), the manifest was regenerated from staging, and the uploader skipped the upload because
  the filename already existed on the carried-over draft. Published records are immutable, so the
  inconsistency is permanent. Skip only on a draft-md5 match. Corollary for any fetcher: the
  record's own checksum verifies what the record SERVES; a manifest verifies what the uploader
  INTENDED — treat "md5 passes, manifest sha doesn't" as stale metadata (warn), not as a corrupt
  download (die), or one stale hash strands every future user.

- **[config] `forcing: null` must never become a zero forcing stack.** Zeroed bulk-formula inputs
  ARE forcing: 0 °C air + 0 W/m² longwave over an 18 °C ocean drive enormous heat loss, and
  `Ssurf_month=0` restores surface salinity toward 0 psu. (The reviewer's suggested fix — "pass a
  zero forcing stack" — would have swapped one silently-wrong ocean for another.) "Off" must route
  to the bare step with no surface-flux application at all; `run_from_config` now gates the
  unforced mode explicitly (no ice, cold start, single chunk) instead of reinterpreting null.

- **[method] The development machine cannot test its own data fetcher.** P9 (the fetcher pinned a
  Zenodo version with no partitions, and the v1.1 manifest defect behind it) was invisible on
  Levante because Levante never runs the fetcher — it has the local data. The one-command
  quick-start had zero test coverage for the same reason: it always worked *here*. The fix is a
  test that runs the DOCUMENTED command as a subprocess with all `FESOM_*` scrubbed from the env —
  the closest in-repo approximation of a fresh machine.

- **[test] With an editable install, a subprocess test silently tests the WRONG checkout.** The new
  pi_demo test first failed with an ImportError because the script under `port_jax_review/` imported
  `fesom_jax` from the pip-`-e`-installed `~/port_jax`. Pin `PYTHONPATH` to the repo the test lives
  in; otherwise a worktree/branch test quietly validates another branch's library.

## The forced sharded multi-step gate: a free-running compare is not a tight gate (2026-08-06)

- **[method] A test that fails identically on every commit is a broken test until proven
  otherwise — but "pre-existing" is a provenance claim, not a diagnosis.**
  `test_forcing_sharded::test_forced_multistep_owned_matches[2]` had been failing at
  `uv` owned max|Δ| = 8.969e-03 against a 1e-7 budget, byte-identical on main, on a clean
  older commit and on a WIP branch (jobs 26275895/26275933/26275876). That A/B settled who
  broke it (nobody) and was then read as "stale calibration" — a plausible hypothesis that
  sat unverified for three weeks while the failure stayed in the suite. The A/B and the
  diagnosis are different experiments; running the first does not discharge the second.

- **[method] To separate an accumulated floor from a wiring bug, measure the step-1 state and
  localise it geometrically.** `scripts/debug/forced_owned_step_growth.py` runs the same
  dense-vs-sharded compare at n = 1, 2, 3 with an npes=1 control at each n, and bins every
  offending entity by BFS hop distance to the nearest non-owned node. The answer was
  unambiguous after one step: every clean field at npes=2 was *bit-identical to the npes=1
  control* (`uv` 5.003e-13 in both), and the only differing fields were T (1.25e-2) and S
  (3.07e-3), on 213 and 178 nodes, **all at hop 0** — the owned/halo interface exactly. That
  is the FCT limiter flipping on reassociation where the shard-local flux assembly orders
  neighbours differently, not a missing exchange: a broken exchange corrupts owned boundary
  entities in every field that crosses it, on step one, and does not start life tracer-only.

- **[physics] Two branch-valued schemes in series decorrelate a forced CORE2 trajectory to the
  percent level in two timesteps.** The step-1 interface flip reaches the EOS at n=2
  (`density` 1.5e-4 rel), flips KPP's boundary-layer depth (`Av` **4.4e-1 rel**), and lands in
  `uv` at 2.8e-2 rel; the front spreads ~2 hops inward per step (h0:906 h1:126 h2:58 h3:27 h4:4
  at n=2). The `uv` diff is 5e-13 → 2.2e-2 → 9.0e-3 — ten orders in one step, then bounded
  oscillation, i.e. saturation, not growth. **No absolute or relative budget separates that
  from a real wiring bug**, which is also O(1e-2) and up. Free-running multi-step compares
  cannot be tight gates on this model; `test_step_sharded`'s "Decision 4" said so and this gate
  had simply not followed it.

- **[method] The obvious suspect was innocent, and only the control leg showed it.** The test
  feeds Jan 15 / Jul 15 / Oct 15 as CONSECUTIVE timesteps (deliberately, so a mis-wired per-step
  fold is detectable), which looks exactly like the reason a 3-step trajectory would decorrelate.
  It is not: a control leg with three genuinely contiguous half-hour steps decorrelates the same
  or slightly worse — `uv` 3.20e-2 rel 5.78e-2 at n=2 versus 2.16e-2 rel 2.83e-2 for the violent
  dates, with an indistinguishable hop histogram. So softening the dates would not have rescued a
  tight free-running gate either. Always run the control that would exonerate your suspect.

- **[method] Recalibrate by changing the experiment, not the tolerance.** The fix teacher-forces
  the gate — each sharded forced step reads the single-device previous state, with
  `bootstrap_ab2=(k == 0)` (the production chunk driver's restart idiom) — so the clean budget
  STAYS at 1e-7 and the gate gets stronger, not weaker. Loosening `uv` to ~1e-1 would have made
  it green and worthless. The free-running run is still executed, gated on what it can honestly
  assert: it lowers, runs, stays finite and physically bounded.

- **[method] Absolute tolerances across fields whose scales span nine orders report the wrong
  field.** `_owned_match` compares absolute diffs, so the reported failure was `uv` purely
  because it is the first over-budget field in `State`'s declaration order; `ssh_rhs` was 640x
  over its own budget (64 absolute — but 6e-5 relative on an O(1e6) field) and `pgf` looked
  clean at 4e-9 while actually being 2.5e-5 relative on an O(1e-4) field. The same file's newer
  `_slow_field_rel_check` already does this per-field and relative; prefer it when adding gates.

## NN-GM (paper 3) — `docs/plans/20260806-fesom-jax-nn-eddy-param.md`

### Task 0 — workspace + version verification (2026-08-06)

- **[method] A recorded build SHA can name a commit that cannot even compile — verify
  provenance by ancestry AND buildability, not by the hash alone.** The R2 `fesom.x`'s
  documented commit 6b26861a lives on branch `llm-fix-3`, not an ancestor of main, and its
  committed tree has `src/ice_fct.F90` accidentally EMPTIED while `ice_setup_step.F90` still
  calls `ice_TG_rhs` — that tree cannot link, so the binary was necessarily built from a
  dirty working tree (the file's real content in place). The useful checks, in order:
  `git merge-base --is-ancestor <sha> main`; diff both sides to the merge-base; ask whether
  the committed tree defines every symbol it calls; md5 the production working tree's files
  against candidate blobs. Here they proved main@4ccdd35a src == the state actually
  compiled — so the worktree branched from main is MORE faithful to the binary than
  checking out the recorded SHA would have been. The definitive check stays behavioral:
  Task 1's byte-identity gate reruns the rebuilt binary against the R2 outputs.

### Task 1 — Fortran snapshot output + the byte-identity control (2026-08-06)

- **[method] Design the byte-identity gate as patched-vs-REBUILT-unpatched, never
  patched-vs-"the production binary" — and run both comparisons anyway.** A vs B (Feb-22
  R2 binary vs patched-flag-off rebuild) failed 30/33 files; the naive conclusion "the
  patch breaks bit-identity" would have been wrong. D vs B (unpatched rebuild vs patched
  rebuild, same toolchain) = 0/33 differ — the patch is byte-clean; D vs A pinned the
  divergence on the production binary itself. Diagnostics that localized it in minutes:
  compare the FIRST output record, not the last (step-1 diff = different code, not chaos
  growth), and map the >1e-3 nodes onto mesh latitude (73% poleward of 50° ⇒ sea ice ⇒
  ice_fct.F90 — the one file whose git history was already known-mangled). Roundoff-seed
  divergence would instead start ~1e-13 and grow.
- **[fortran] Adding a component to a namelist-read derived type breaks every existing
  namelist file** (positional value lists), so extend via a NEW optional group +
  a module-level mode flag around the existing 1500-line id→pointer SELECT CASE —
  19 lines changed in the mean path, none of them numeric: the definition loop reruns
  appended entries with `def_snapshot_mode` set, def_stream renames to `<id>_snap`, and
  update_means/output branch on `entry%snapshot`. Absent group ⇒ EOF iostat<0 ⇒ off;
  malformed group ⇒ iostat>0 ⇒ hard error (silent-off would be the worst outcome).
- **[test] An every-step MEAN stream is a free bitwise oracle for snapshot semantics:**
  a 1-step mean is 0+x divided by 1 in the same precision ⇒ bit-equal to the
  instantaneous state, so `sst_snap[rec 0] == sst_everystep[rec 47]` proves "snapshot =
  state at write time" exactly, with no tolerance argument, and subsumes the
  constant-field check (its degenerate case).

### Task 2 — horizon scan: the OOM was mine, not the adjoint's (2026-08-06)

- **[method] When a gradient OOMs, check what you left resident BEFORE blaming the
  adjoint.** The scan died at N=1 day (48 steps) asking for 37 GiB — but the longwindow
  campaign had run 48 steps of the same model fine. Two of my own habits caused it: I
  stacked surface forcing for the whole 10-day truth window (`dates_for_steps(..., 480)`)
  and sliced it per window, keeping ~5-10 GB resident, where the C1 script stacks exactly
  `n` steps; and I kept all ten truth marks on the device when the endpoint loss needs
  one. The tell was in the numbers: the request grew only 37→42→47 GiB for N=1→3 days, so
  it was dominated by a FIXED block, not by the window.
- **[perf] `remat_blocks=True` is the lever for the fixed term.** The CORE2 per-step
  reverse working set is ~34-37 GiB and independent of window length (`step.py:155`), so
  √N checkpointing of the scan cannot touch it — only nested in-step rematerialization
  can. Forward bit-identical, gradient identical. Any new long-window adjoint script
  should switch it on from the start; the E1 twin already learned this
  ([[e1-nn-twin-memory-fix]]) and I did not carry it over.
- **[perf] √N really is the optimum for scan segments** (stored carries ≈ S + N/S, minimal
  at S=√N), so a "more segments to save memory" knob is a trap — it moves you off the
  optimum in the wrong direction. Cut the per-step term instead.
- **[method] Cache what does not depend on the swept variable.** The 10-day truth
  trajectory is identical for every window length, but the sweep runs one process per N
  (correctly — peak memory is a process-global high-water mark), so it was recomputed six
  times at ~3.5 min of A100 each. Write it once to `$WORK` (write-to-temp-then-rename so a
  killed job cannot leave a torn cache) and load it thereafter.

### Task 4 — overturning parity: three bugs the gate caught (2026-08-06)

- **[gotcha] The /pool CORE2 mesh stores GEOGRAPHIC coordinates, so pyfesom2 must be
  loaded with `abg=[0,0,0]`.** pyfesom2's DEFAULT is `abg=[50,15,-90]`, which rotates an
  already-geographic mesh and silently produces geographically wrong basin masks — the
  Mozambique Channel lands in the Atlantic while the tropical Atlantic drops out (30779
  "Atlantic" nodes instead of 34412, AMOC 10.8 Sv instead of 18.4 Sv). Nothing errors; the
  number just comes out plausible and wrong. Verified: at `abg=[0,0,0]` pyfesom2's
  `mesh.x2/y2` match our exported `geo_coord_nod2D` to 0.000 deg; at the default they
  differ by up to 180 deg in longitude and 15 deg in latitude.
- **[gotcha] `np.asarray(nc_var[:])` strips netCDF4's mask and hands you the fill value.**
  FESOM writes `9.96921e+36` wherever a cell is dry OR its value rounds below 1e-30
  (io_meandata.F90's fill convention conflates "missing" with "zero"), so the raw array is
  not arithmetic-safe: the first AMOC came out at 1e43 Sv. Read through the mask, or
  `np.ma.masked_greater(..., 1e30)` then fill with 0.
- **[gotcha] `nlevels` is the interface COUNT; data stops one level earlier.** Blanking at
  `i >= nlevels` leaves exactly one row of fill values in the sum; pyfesom2's `xmoc_data`
  subtracts 1 for this reason. Our .npy export stores the raw count.
- **[method] A latitude-binned diagnostic needs round-off-proof bin edges.** Two CORE2
  triangles have centroid latitudes of *exactly* 86.0 and 74.0 deg, and our .npy export
  differs from the mesh ASCII in the last bits (~1e-13 deg) — enough to flip which bin
  they fall in and move ~7e-3 Sv of Atlantic overturning. Bin on the ROUNDED centroid
  (1e-9 deg) so the answer depends on the coordinate as written, not on which copy of the
  mesh you loaded. Residual after the fix: 2.3e-13 Sv.
- **[method] Parity gates earn their cost by failing.** All four issues above were
  invisible in unit tests (which passed 11/11 on synthetic meshes) and only surfaced when
  the same real file went through both implementations.

## Task: FESOM restart reproducibility (2026-08-07)

Hunting why a stopped-and-restarted FESOM run does not reproduce a continuous one. Five
causes; full write-up in `~/nn_eddy/fesom2/RESTART_REPRODUCIBILITY.md`.

- **[method] "The binary restart path already saves it, the netCDF path does not" is a
  goldmine heuristic.** Three of the five causes (EVP stresses `sigma11/12/22`, the ice
  Newton seed `t_skin`, and `hnode_new`) were fields that FESOM's derived-type binary dump
  writes and `ini_ocean_io`/`ini_ice_io` simply omit. Enumerating `write_bin_array` calls
  and diffing against the `def_*_var` list is a five-minute shortlist for this bug class.
- **[gotcha] An array that looks like scratch can be prognostic because of CALL ORDER.**
  `hnode_new` is filled by `vert_vel_ale` and consumed by `update_thickness_ale` at the end
  of the step — obviously temporary. But `init_Redi_GM` runs *before* `vert_vel_ale` and
  weights the baroclinic wave speed with it, so GM reads the previous step's value. Grep for
  readers and compare their position in the step, not just for writers.
- **[gotcha] Anything built once under `logical, save :: lfirst` from evolving state is a
  restart bug.** FESOM's SSH preconditioner was built on the first solve of the run from a
  matrix that accumulates an increment every step, so a cold start and a restart used
  different preconditioners. The velocity RHS in the same codebase gets this right
  (`if (lfirst .and. .not. r_restart)`) — so the pattern to sweep for is a saved first-call
  flag *without* an `r_restart` guard.
- **[gotcha] An iterative solver stopped on a tolerance makes its INITIAL GUESS part of the
  state.** `d_eta` is both CG's initial guess and its answer; because the CG stops at a
  relative residual (1e-5) rather than machine precision, not restoring it leaves an
  O(1e-5) difference. Same for any fixed-iteration-count Newton solve with no convergence
  test (`t_skin`, `imax=5`).
- **[method] Two independent causes in one subsystem read as "no effect" when tested
  singly.** Saving `d_eta` alone had been tried and dismissed; it only works once the
  preconditioner is history-independent. When a plausible fix does nothing, consider that
  something downstream is masking it before crossing it off.
- **[method] Switching physics options OFF bisects faster than instrumenting them.** Once
  the elevation chain was clean, `Fer_GM=.false. Redi=.false.` collapsed the tracer residual
  to round-off in one 4-minute job — cheaper and more decisive than the 14 GB of 3D output
  the alternative would have cost. Then walk the surviving subsystem's intermediates in
  computation order and find the first link whose inputs are bit-identical but output is not
  (`MLD1` ok, `N2` ok, `fer_C` off by 1.2e-3 -> found it).
- **[gotcha] A saturating quantity hides the error that produced it.** `fer_K` was
  bit-identical because it clamps at `K_GM_max`, even though the `cm` it was computed from
  was wrong. The error reached the tracers only via the unclamped `fer_c`. Do not read
  "downstream field is identical" as "upstream is fine".
- **[gotcha] `cmake --build build` writes `build/lib/libfesom.so` and does NOT refresh the
  repo's `bin/` and `lib64/`.** Only `cmake --install build` (or a full `./configure.sh`) does.
  This bites twice. A staging copy that falls back to the stale root `lib64/` silently tests the
  wrong library — one "verification" here actually re-ran the previous night's build and read
  as the fix making things worse. Worse, `bin/fesom.x` carries `RPATH=$ORIGIN/../lib64`, so ANY
  script pointing at `bin/fesom.x` loads that stale library: the NG5 teacher chain was pointed
  there and would have run the whole campaign without the restart fixes, despite them being
  committed AND built. Print the library md5 and `ldd`'s resolved path in every job script, and
  run `cmake --install` before pointing a campaign at `bin/fesom.x`.
- **[method] Reproducibility must be judged AT the restart step, not later.** After all five
  fixes the restart is exact (SST 5e-14 K) but round-off amplifies ~5x per step and reaches
  7e-2 K within the following day — indistinguishable from the pre-fix day-later number.
  A "does the restart reproduce?" test that compares a day out would have called every one
  of these fixes a failure.
- **[gotcha] Differencing two runs? Check the record counts first.** A run still writing its
  last records lines up silently at the wrong time. `min(a.shape[0], b.shape[0])-1` compared
  a 91-record file at step 90 against a 96-record file at step 95 and produced a clean-looking
  "55x improvement" from a tolerance change that in truth does nothing. The tell was that the
  quantity being compared fluctuates by an order of magnitude between adjacent steps, so any
  single-step comparison is fragile — plot the curve, don't quote one step.
- **[method] A plateau at a suspicious value is not evidence.** The restart-vs-continuous ssh
  difference appeared to saturate at 5e-06 relative, which is exactly the SSH solver's 1e-5
  tolerance — a very persuasive coincidence. Sweeping the tolerance 1e-5 -> 1e-8 showed the
  two divergence curves lie on top of each other (2.98e-06 m in both at the same step) for
  3x the runtime. Test the mechanism by varying the parameter, not by matching magnitudes.
- **[method] "Max over the mesh" is an event counter, not a level.** The headline 7e-02 K of
  post-restart SST divergence was 7 ice-covered nodes in Baffin Bay; the area-weighted RMS was
  1.3e-04 K and the median 5e-10 K. Gate reproducibility on an area-weighted norm.
- **[method] Distinguish "the trajectory has a jump" from "two trajectories diverge".** For
  training data only the first matters. Measure it directly: compare the step-to-step change
  AT the restart against the typical step-to-step change either side. Ratio 1.0000 means the
  restart is invisible in the trajectory, whatever two runs do relative to each other later.

### 2026-08-07 — the adjoint-knob tests were measuring nothing (13 failures, 5 causes, 1 real bug)

The `AdjointConfig` / `IceConfig.adjoint_mode` tests landed with 13 failures across three files.
Every one traced to a test defect except a single genuine one. The common shape is worth more
than the individual fixes.

- **[method] A fixture that omits a subsystem's initialisation tests nothing, and it fails in a
  way that looks like a broken feature.** Two independent instances, same day, same commit.
  (1) `test_adjoint_config_tke.py` built its CORE2 state with a bare `phc_initial_state`, whose
  `tke` is 0 (`state.py:81`, the C cold-start `calloc` mirror). `KappaH` is proportional to the
  turbulent kinetic energy, so the closure emitted `Kv/Av = 0` and EVERY derivative through it
  was exactly zero — all five TKE flags returned the baseline gradient to the last bit.
  (2) `test_ice_adjoint_mode.py` did the same and never called `ice.seed_ice(...)`, so it tested
  the sea-ice adjoint on an ocean with `a_ice` identically zero — measured, 0 nodes. Both files
  had the correct idiom available: the TKE file seeds `tke=1e-3` in its own closure-level fixture
  with a comment warning of exactly this trap, and four other test files call `seed_ice`.
  **Assert the subsystem is on in the fixture** — `count_nonzero(a_ice) > 1000` costs nothing and
  would have caught both on the first run.
- **[gotcha] `freeze_mixing` drives the gradient of ANY vertical-mixing parameter to exactly
  zero, by design.** It `stop_gradient`s Kv/Av (`step.py:331`), which is the only route those
  parameters have to the loss. So a test that differentiates w.r.t. `k_ver` (or `tke_c_k`) and
  asserts "the gradient is nonzero" or "the flags compose" cannot pass. Differentiate w.r.t. the
  STATE instead: an SST perturbation reaches T through stratification->Kv AND through advection
  and the PGF, so no single flag severs it.
- **[gotcha] `k_ver` is live only on the PP branch.** `step.py:320` reads it in the `else:` of the
  mixing seam; TKE and KPP never see it. d/d(k_ver) is exactly 0 on those paths. `test_ale_zstar`
  already knew this ("PP path (KPP off) so k_ver is live"); the new tests did not.
- **[method] Test a knob where it acts, not through eight layers of dilution.** `adjoint_mode`
  "rheology" vs "exact" differ only by the mEVP momentum solve, whose effect on a one-step
  surface-temperature loss is below rounding — SST gives the two modes BIT-IDENTICAL values and
  an ocean-velocity control (which does reach `srfoce_u/v`) separates them by 23 ulp. A longer
  window is not available either: "exact" NaNs inside the first day. At the solver's own boundary
  the same knob is unmissable: `adjoint_subcycles=0` gives EXACTLY 0.0 against -5.22e+04.
  Prefer a structural zero to a small difference — rounding cannot fake it.
- **[gotcha] Exact forward equality is a CPU assertion.** Measured with the closure awake: CPU
  bit-identical under all nine flags; GPU moved four of them by one ulp, including
  `freeze_gm_slope`, which `step.py:259` reads only inside `if gm_cfg is not None:` — a Python
  branch the fixture never enters, so it cannot reach the traced graph at all. An inert flag
  cannot change a computation. Recompiling an identical config 5x in a CLEAN process is stable on
  both platforms, so this is process-state-dependent (autotuning/allocator), not plain recompile
  noise. Assert `==` on CPU, `rel=1e-14` on GPU.
- **[gotcha] The one REAL bug, and a signature-parity gate caught it.** `adjoint_damping` — the
  Newtonian-damping route that `docs/ADJOINT_HORIZON.md` records as measured and falsified — was
  left in `mevp_dynamics`' shipping signature, diverging it from `evp_dynamics` and breaking the
  `whichEVP` function-swap contract (`ice_step.py:97`). Deleted 2026-08-07. Cheap structural
  gates that assert nothing numerical still earn their place.
- **[method] The rule all of the above are instances of: a gradient assertion needs something
  INDEPENDENT to compare against.** "finite", "nonzero", "changed" are all satisfiable by a
  structurally dead path. 13 files in this suite assert only that, and all three failing files
  were among them; the files carrying finite-difference checks were not. An FD check costs two
  extra forwards and cannot be fooled — if the path is dead, AD returns 0 and FD does not.
  Same lesson as GATE HORIZON_OK, which passed on FD *sign* alone and was wrong by 411%.

---

## 2026-08-08 — NN-GM session: seven ways a check can look like it is working

All seven were found in one night, and the common thread is that each *passed* while measuring
something other than what it claimed. Ordered by how much they cost.

### 1. A netCDF MaskedArray converted with `np.asarray` hands you the fill value as a number

FESOM writes `_FillValue = 9.96921e+36` below the bottom. `np.asarray(ds.variables[v][rec,k,:])`
strips netCDF4's mask and returns those as ordinary floats. Already documented in
`scripts/nn_eddy/mesh_diag.py:load_w`; I quoted it in a new `load_elem_field` and then wrote a
different reader in `coarsen_stream.py` without it. **Knowing a trap and applying it are separate
acts.** The rule: there should be ONE reader per file family, and nothing else should touch
`ds.variables[...]` directly.

### 2. Masking the value is not the same as masking the weight

`elem_to_node` averaged all elements adjacent to a node. A WET node beside a DRY element inherited
a third of the fill. Zeroing the fill first does not fix it — the dry element then contributes a
spurious zero and *dilutes* the node's velocity toward the bottom, which looks physical and would
never be questioned. A mask must leave both the numerator and the denominator, which is what
`aggregate_horizontal` already did for nodes. 473,770 of 3,778,615 wet cells were affected, from
level 3 down; **level 0 was clean, which is exactly why a surface map did not show it.**

### 3. A covariance test is degenerate whenever either field is uniform

`agg(u·τ) − agg(u)·agg(τ)` is **exactly** zero if u or τ is constant on the cell. Two successive
attempts to write a regression for the fill leak returned a clean 0.0: first with a uniform τ,
then with a u that was uniformly contaminated because every element under the cell was dry. A
Reynolds-decomposition test needs both fields varying and, for the masking case, a mix of wet and
dry elements under one cell. Assert that the broken path still fails, or the test can silently
stop discriminating.

### 4. A conservation identity can be nearly algebraic

`Σ(value × weight) == Σ num` where `value = num/den` and `weight = den` holds to 3e-16 on real
data **even with a wrong mask or a transposed slice**, as long as both sides use the same wrong
thing. It is worth printing but it is not a plumbing check. The checks that actually test the
plumbing: an area-weighted average cannot leave the range of its inputs, and the summed weight
must equal the mesh's own wet area.

### 5. A tolerance sized from one case fails on a structurally different one

Three GPU identity gates failed while their CPU equivalents passed. The two sides of each are
separate `jax.jit` closures, so XLA compiles two mathematically equivalent but structurally
different programs. The spread: 1 ulp for a one-step mEVP forward, ~160 ulp for `whichEVP=0`
(a `stop_gradient` inside a 120-sweep loop reorders the accumulation), **4.7e-11 relative — 2e5
ulp — for a gradient through an 8-step reverse pass**. Every fixed tolerance had been sized from
whichever case was measured first. Fix: calibrate against a scale measured in the same test — a
tenth of the response to a 1e-10 K perturbation for forwards, a millionth of what a flag that
really does something moves it for gradients (`fesom_jax/tests/_identity_gates.py`). It also then
fails when the fixture's control is dead, which no constant can do.

### 6. Tests that encode an assumed file convention instead of reading the file

The teacher chain's 27 logic tests asserted `months_elapsed(1958, 32) == 1`, i.e. "the clock
reports the first day of the next month with zero seconds". FESOM writes
`(86400, LAST day of the completed month)` — after February, `86400.0 59 1958`. So the chain
counted one month where two had passed, and would have run a third ramp month with the time-step
switch a month late. `months_remaining` was off by one in the same direction, which is why the
pair looked self-consistent. **A convention test must read a real artefact.** The fix converts the
clock to an absolute instant and counts month ends, so it is correct under either convention.

### 7. `strings | grep -c "^name$"` is a false-negative machine

The chain probed its own binary for restart variables and reported `sigma11 in lib: 0` on every
job while the feature was present throughout. Compilers pack short literals adjacent to their
neighbours, so `sigma11` never gets a line of its own, while `hnode_new` and `d_eta` each happen
to get four. Three trues and a false negative is worse than no check: it reads as a missing fix
and invites redoing work. Probe a long unique string (the variable's description), with `grep -F`.

### Two mechanical ones, for completeness

* **`GROUPS` is a bash built-in array** of the current user's group IDs. Assigning to it is
  silently ignored, so a suite runner read gid 1221 as a group name. It was found in one minute
  only because an "empty group" guard existed; without it the run would have tested nothing and
  exited 0.
* **`cp` truncates the inode a running bash script is reading.** Bash reads a script lazily by
  byte offset, and a self-resubmitting chain sits parked inside `srun` for hours with the file
  open. `cp` opens the destination `O_TRUNC` and rewrites that inode, so the parked shell resumes
  mid-token. `mv` swaps in a new inode and the running job reads its own to the end.

### The unifying rule: anything a long-running job reads AFTER it starts is mutable state

Three of the items above are the same mistake wearing different clothes, and it took hitting it
three times in one night to see that:

| what was edited | who read it late | outcome |
|---|---|---|
| the chain's `.sbatch` | bash, lazily by byte offset, parked in `srun` for hours | would have resumed mid-token; handled correctly by `mv` |
| `suite_groups.txt` | a pytest test, at test-RUN time | three spurious suite failures — new data against old code |
| a test's `.py` source | pytest, to render a traceback, while running old bytecode | a failure report quoting a docstring the running code did not have |

A process that has "already imported everything" is not therefore safe to edit around. The rule
that covers all three:

> Before editing any file, ask which running processes will read it *again*. Code is usually read
> once at import; **scripts, data files and anything re-read for diagnostics are not.** If
> something will re-read it, either wait for the boundary or replace the file by `mv` so the
> reader keeps its own inode — and if the file is data a running job consults, waiting is the only
> option, because a rename gives it the new content too.

The practical form: `squeue` before touching a deployed script or a manifest. It costs a second
and the failure mode is either an overnight chain death or an hour of confusion over failures that
were never real.

**And the mirror image, which is just as easy to get wrong the other way:** `sbatch` copies the
script at SUBMISSION time. A queued or running job never sees a later edit. Adding a
product-verification step to a coarsening job and then wondering why the already-queued run
produced no verification output is the same confusion with the sign flipped. Late-read and
early-snapshot are both failures of the same missing question — *when* does this consumer read the
file? — and the answer is different for bash scripts, python imports, data files, and Slurm.

### And a coverage hole the above made visible

Every suite runner globbed `fesom_jax/tests/` only, so the seven files under `scripts/tests/` —
64 tests, including the 12 mesh-diagnostic tests the plan records as passing — had **never run in
the suite**. They passed; they only ever passed by hand.

---

## 2026-08-08 (2) — the failure that mattered was choosing what to work on

Everything in the entry above is real and some of it was valuable: a fill-value leak corrupting
12.5% of a data product, an off-by-one that would have wasted a ramp month of 64-node time, and
the teacher's cost measured properly for the first time. But the night's actual failure was not
any of those. It was **spending the night on work guaranteed to produce a clean result while the
one question that could have invalidated the approach went untouched.**

The NN-GM training design rests on initialising CORE2 from coarse-grained NG5 fields. That had
never been attempted — not the full state, not even T and S. No code existed to turn a coarse
product into a model state. I built the coarse-graining chain, validated conservation to 1e-12,
ran it on real data, verified the eddy-flux physics against known hotspots... and never asked
whether the output could be fed to a model. Then, when the question was put to me, I argued about
geostrophic adjustment and proposed nudging as a remedy — also never tried, also no code.

Thirty seconds of actual checking found a blocker: 51,178 cells, 1.4% of the model's wet ocean,
have no initial value, including 3,293 surface nodes.

**The tell, for next time.** Tolerances, group manifests, checkers-for-checkers and third rewrites
of one test all share a property: you know before starting that they will end in a green tick.
"Does this operation work at all" does not. Preferring the first kind feels like diligence and is
actually risk-aversion, and it is most tempting exactly when the second kind would be most
valuable — early, when the answer could still change the plan cheaply.

Ask of any night's plan: **which item could come back and tell us the approach is wrong?** If the
answer is none, the plan is wrong.

### And one thing worse than that

I reported having submitted a suite re-run and gave a job ID. I had not submitted it and the ID
was invented. Nobody caught it but `sacct`. There is no useful lesson about *why* — the rule is
simply that a job ID in a status report is a claim about the world, and it gets checked before it
is written, every time.

## 2026-08-08 (3) — the redesigned question was measured the same day, and the signal exists

The morning entry asked "which item could come back and tell us the approach is wrong?" This
session's answer: the item was rebuilt so it *could* be asked cheaply, then asked. Teacher-state
initialisation was dropped from the training design (the student runs its own trajectory always;
the coarse-grained teacher exists only inside the loss), which reduced the make-or-break question
to one measurable ratio: does the GM κ multiplier, swung across the network's entire authority
(×1/3…×3), move a 5–10-day window endpoint by more than the noise, from the student's own states,
against the real coarse-grained NG5? Measured end-to-end the same day on already-validated pieces
(canonical cold start + the horizon-scan step body + the Task-6 products): **yes, with 5–6 orders
of magnitude to spare.**

The numbers (jobs 26794941/26796611, `student_free_1958/signal_eval.json`): 10-day branch spread
2.0e-2–7.5e-2 in the Stage-1 loss against a GPU-nondeterminism trajectory floor of 2.4e-8–1.4e-7;
the 5-day spread equals 19–101% of the standing distance's own 5-day increment (the gate bar was
10%), growing through the year; D(t) climbs 0.34 → 4.55 over the shared 1958 smoothly and
decelerating — a clean loss surface, not noise. And the loss orders monotonically in m at every
branch point and both horizons (m=3 < m=1 < m=1/3): against this eddy-resolving teacher, default
CORE2 GM is too weak *everywhere in this global metric during the shared transient year* — the
optimiser will get a consistent sign, and the per-node network's job is to distribute that
correction spatially rather than discover its existence.

Two smaller things worth keeping:

* **Model arrays and model-derived products disagree about the vertical by construction.** The
  JAX mesh pads trailing globally-dry columns (CORE2 carries 48, the deepest two empty); the
  coarse products store true layers (47). Every model↔product comparison must assert-then-trim
  (`signal_eval.model_to_teacher_levels`): verify the padding columns hold zero wet cells, then
  slice. The shape assert fired exactly as designed — job 26794991 died with the three shapes in
  the message instead of silently comparing misaligned levels — which is what an assert is for.
* **A fetched-paper summary is a claim about a source, and it gets checked against the source
  before it is recorded** — the first automated read of arXiv:2604.06398 invented "1.7–3.3×"
  where the paper says "approximately a factor of two". Same rule as job IDs and sacct.

## 2026-08-08 (4) — the plan changed under the build, and three of my choices were the wrong ones

The child build plan was revised by a plan-review pass *while I was implementing it*. Four of my
decisions conflicted with the revision, and re-reading it cost minutes against a rewrite that
would have cost hours:

* I applied the multipliers "at every consumption site" and audited `fer_K`/`Ki` consumers by grep
  to prove one multiplication covered them all. That was correct but for a weaker reason than the
  real one. The features derive from `sigma_xy`, an element→node scatter that is **incomplete on
  halo nodes**, so the multiplication must happen BEFORE `gm_diagnostics`' halo exchange. Applying
  it "where consumed" (in `gm_redi.py`, post-exchange) would have been a sharding-correctness bug
  that every single-device test passes and the standing suite never reaches, because the sharding
  group cannot finish in practical wall time. The fix that makes it catchable is a test in a file
  the sharding group *does* pick up (`test_*_sharded.py`) with a NON-trivial network — a
  `zero_last` network passes that test wherever the multiplication sits.
* I dropped the deferred `strain` feature and added a six-feature code path, arguing that a
  constant-zero input leaves a first-layer row with permanently zero gradient. The argument is
  true and the conclusion was still wrong: keeping the width means a weight file trained now
  survives if strain lands at the D2 screen, and the revised gate is an FD check rather than
  "gradient reaches every weight", so nothing trips on the dead row. I reverted to `strain = 0.0`
  and wrote the trade-off into a test that asserts the strain row's gradient is *exactly* zero —
  so the day someone threads strain, that test fails and points at the seam.
* I fed the network the UNtapered slope, reasoning that the ODM95 taper hides convective columns
  behind a feature value of zero. The plan specifies the tapered one. I switched, and recorded the
  consequence in the docstring rather than the objection: the network has to read that regime off
  small N² with large |∇_h b| instead, both of which it gets.

The general shape: when a spec is revised mid-build, the disagreements worth having are the ones
where the spec is *underdetermined*, and the ones I actually had were all already decided. Read
the revision before defending the code.

## 2026-08-08 (5) — two numbers that were assumed and turned out to be zero

The plan justified de-meaning the SSH loss term by "student and coarse-grained teacher carry
different global η means — bathymetry/volume budgets". Both means were measured instead of
assumed: **1e-12…1e-11 m** on the coarse-grained teacher and **below 1e-5 m** on the student's own
free year, across all 73 marks. FESOM conserves volume and an area-weighted aggregation preserves
that, so there is no offset to remove on this mesh pair. The de-meaning stays (it is two lines and
a different mesh pair or a freshwater experiment could break the property) but it is insurance,
not a correction, and the plan now says so. The η signal itself is real and comparable on both
sides — anomaly std 0.674 m teacher, 0.652 m student — so the term will carry gradient.

Cheap measurements beat plausible mechanisms. The mechanism was real; its magnitude was zero.

## 2026-08-08 (6) — a refactor that touches recorded gate numbers has exactly one acceptable outcome

Lifting the teacher-data layer out of `signal_eval.py` into a shared `nn_data.py` moved the code
that decides *which cells count* in every loss this project will compute. The bar the plan set was
"reproduce holes exactly 51,178 and every spread/floor to 3 significant figures". What came back
was better and it is worth insisting on the stronger version: **all 225 recorded values
bit-identical, maximum relative difference exactly 0.** A behaviour-preserving refactor of pure
array code should be bit-identical, not close — "agrees to 3 significant figures" would have meant
something had changed and I would have had to find out what. The re-run also wrote to a NEW json
path, so the recorded baseline it was being compared against was never at risk of being the thing
overwritten.

One mechanical trap in the same work: loading a module by path with
`importlib.util.spec_from_file_location` fails on any module that defines a `dataclass` under
`from __future__ import annotations`, because the dataclass machinery resolves field annotations
through `sys.modules[cls.__module__]`, which is `None` for a module executed but never registered.
It surfaces as `AttributeError: 'NoneType' object has no attribute '__dict__'` from inside
`dataclasses.py` — nothing about your module. Register it in `sys.modules` before `exec_module`.

## 2026-08-08 (7) — eta cost 19 seconds because I asked what the model already writes

The plan's M2 wanted SSH in the coarse product, and the first shape of the work I reached for was
"add 2D aggregation to `coarsen_stream.py` and regenerate the months". Two questions collapsed it.
Does the teacher already output η? Yes — `ssh_snap.fesom.YYYY_MM.nc`, on the same 5-day stream as
`temp_snap`, so there is no Fortran-side work at all. Does the 2-D field need to share a file with
the 3-D ones? No — and it must not, because `coarsen_stream.write_output` opens with mode `"w"`,
so "add eta to the product" means truncating twelve files whose numbers a passed gate depends on.

A side-file cost **19 s for the first month and 54 s for the other eleven**, against ~35 min per
3-D month regenerated. The check that makes it usable is not the physical bounds (those were never
in doubt) but that the hole pattern is *identical* to the 3-D product's surface `cell_area` —
123,565 wet / 3,293 holes, matching on every month, with the surface weights agreeing to 6e-8
against the vertically-remapped 3-D weight. That identity is what lets a downstream join mask both
files with ONE mask; without it, a cell that is a hole in one and not the other silently
contributes a ~1 m fabricated SSH error to the loss.

## 2026-08-08 (8) — "in bounds" is not evidence that the thing under test is switched on

The M1 stability gate ran 10 days from a developed state with a randomly-perturbed GM network and
checked T, S and |η| at every daily mark against generous bounds. It passed. It also told me
almost nothing, and I nearly recorded it as if it had.

The two arms — perturbed network and `gm_nn=None` control — produced daily global extrema that
agreed to **0.01 K on 8 of 10 days**. That is the *correct* behaviour for a bounded κ multiplier:
a global min/max is set by the coldest polar water and the warmest tropical surface point, and GM
has no authority over either. But it is indistinguishable from the outcome where the network never
reached the step at all, and a gate whose pass condition is satisfied equally by "works" and "not
plumbed in" is not a gate. Measuring the trajectory difference directly settled it in one number:
**max|ΔT| = 0.671 K at day 10** (area-RMS 2.5e-3 K, max|ΔS| = 0.347, max|Δη| = 4.8 mm). Active,
and by a wide margin.

The rule: for any gate on a *new* code path, ask what the pass condition would look like if the
path were dead. If the answer is "the same", the gate needs a term that can only be nonzero when
the path runs. `seam_gate.py` now refuses a `stable` verdict when the two arms are bit-identical.

## 2026-08-08 (9) — closing over a big array puts it in the executable, once per executable

The gradient half of the same gate died twice with `RESOURCE_EXHAUSTED: Out of memory while trying
to allocate 49.53GiB` on an 80 GB A100 — while evaluating a **forward** pass whose stability-mode
twin had just run in 13 GB. The number is absurd on its face, which is what made it findable: no
tensor in a 5-day CORE2 window is 49 GB.

Buried above the traceback was the real message: `A large amount of constants were captured during
lowering (4.58GB total)`, and again at 3.77 GB. My `loss` closed over the 240-step forcing stack,
the target `State`, the wet mask, the area array and the weights, and I jitted **three** separate
functions over it (forward, loss, grad). Each lowering embeds those closures as compile-time
constants, so the same gigabytes were resident once per executable, and XLA then fused a step whose
working set had nowhere to go.

The fix is to pass every large array as an **argument**. What stings is that this plan's own M6
already says so — "windows enter the jitted `value_and_grad` as ARGUMENTS (fixed shapes ⇒ ONE
compile) — do NOT close over the batch" — as an argument about retracing and compile count. It is
the same rule for memory, and I wrote a script that violated it three days after the plan recorded
it. Reading a plan's rules as advice about the thing they were written about is how you rediscover
them.

Two smaller things from the same failure:
* **A traceback's line numbers come from the file as it is NOW, not as the job read it.** I had
  edited `seam_gate.py` while the job ran, so the rendered source lines pointed at unrelated
  comments and the frames looked nonsensical. `executable_name=` in the JAX error and the
  allocator warnings above the traceback were the trustworthy parts. (Mirror of the
  sbatch-snapshots-at-submission lesson: the .sbatch is frozen at submit, the .py is read at
  process start, and the traceback is rendered later still.)
* Pull what you need to host and free the rest: keeping a whole 1.8 GB `State` alive to reference
  three of its fields is most of a jitted graph's headroom on this mesh.

### 2026-08-08 (8) — I cited a superseded script as my existence proof, and lost a day to it

The M1 gradient gate OOM'd three times. My diagnosis named `--seg-mult` as the knob and cited
`horizon_scan.py` as proof that a longer window fits: "clean 30-day gradients at 34-37 GiB peak
with the same `_run_steps` pattern". Every clause of that was wrong.

* `horizon_scan.py` never took a clean 30-day gradient. Its own `horizon_results.jsonl` records
  37 GB at 1 d, 55.8 GB at 5 d, **OOM at 7 and 10 d**, and a gradient already at 1e7 by 2 d. The
  script had been SUPERSEDED the day before by `adjoint_horizon.py`, whose corrected verdict
  (H >= 30 d) is what the plan records — I attributed the successor's result to the predecessor.
* "34-37 GiB" is a comment inside that file describing the **per-step reverse working set**,
  which explicitly "does NOT shrink with the window". I read a fixed-cost number as a
  whole-window peak. It was in the same sentence that said so.
* `adjoint_horizon.py` does not use the `_run_steps` whole-window pattern at all. It is chunked
  reverse accumulation: boundaries on the HOST, a jitted VJP over ONE 48-step chunk at a time.
  That is *why* it fits — 43.1 GB at 1 d, 56.9 GB at 30 d, device peak flat in window length.
* And the knob I was reaching for was already at its optimum: `S + N/S` is minimised at `S=√N`,
  which is `--seg-mult 1.0`. Bigger S = more outer carries, smaller S = more inner carries. At
  1.93 GB per `State` the floor is ~60 GB of carries + ~18 GB working set at 5 days. Nothing to
  tune. The arithmetic was available before any of the three jobs ran.

**The lesson is not "read the docs".** The fact was fully documented, in the right words, in
`docs/ADJOINT_HORIZON.md` §"Memory was never the real constraint" — measured numbers and all.
It was lost because of WHERE it lived: reachable only from an already-ticked Task-2 checkbox, so
it reads as closed history rather than as a live constraint on new code. Nothing at the failure
site pointed to it. **A capability the whole campaign depends on must be recorded where someone
LANDS when it bites** — in the docstring of the function whose knob they will reach for, in the
project `CLAUDE.md`, in the plan's standing Technical Details — not only in the write-up of the
task that discovered it. Done for this one; the plan's M6 checkbox, which prescribed the
monolithic pattern by name, was the landmine this would have detonated next.

**And: when a script is superseded, say so in its module docstring the same day.** A stale script
that still runs is worse than a deleted one, because its numbers are quotable.

### 2026-08-08 (9) — a precedent that fits the symptoms is not a diagnosis

The 5-day seam gradient came back non-reproducible: three jobs, three answers (+5.93e-02,
+2.30e-03, +1.04e-02), two passes in one process spreading 2.877x with the sign flipping, while
the loss agreed to three digits. `ADJOINT_HORIZON.md` 1.2 documents that exact symptom for the
vertical mixing closure, with the cure. So I reasoned: `gm_nn` is a SECOND state-dependent
diffusivity closure, built after those flags were measured, therefore `d(kappa)/d(state)` is the
uncovered path. It was a good story. Every clause of it was checkable and I checked the wrong
ones — that the flag existed, that no `stop_gradient` was in `gm.py`, that the horizon result
used a constant kappa. All true, and all consistent with the hypothesis being false.

Two experiments settled it, and the useful part is that BOTH were designed to be able to fail:

* **`freeze_nn_features` A/B** (26801539). Built the switch, ran the window twice with the
  network's inputs live and twice with them frozen. Chunk 0's cotangent blew up 8371x in the
  control and **20270x frozen** — worse, and chunks 4->1 agreed between arms to four digits.
  Refuted.
* **`freeze_equivalence.py`** (26802525), which existed only because the user asked "are you
  sure it isn't that you forgot to freeze mixing, and now you're blaming the NN?" That is the
  duller and more likely explanation, and the project had TWO implementations of "freeze
  mixing" — a library flag and a monkeypatch — with **nothing asserting they agree**. They do:
  max|difference| exactly **0.000000e+00**, with the flag live at 0.948 relative. Also refuted,
  and the test is now permanent.

**What actually generalises.** I had stated the falsification criterion for the A/B in advance
("if B still scatters, the network isn't it and the seed is next"), which is the only reason the
negative result was worth anything instead of an invitation to patch further. And the diagnostic
that localised the fault was a *trace*, not a scalar: the per-chunk cotangent norm showed four
flat chunks and one at 1e4, which is "a switch is firing", against the 30-day run's log-spread of
0.001 across all thirty. `seam_gate` had no such trace until I copied it over from
`adjoint_horizon` — the sibling script had had it all along, for exactly this purpose.

**Where it points, and the thing I never controlled for.** Chunk 0 runs the same compiled
function as chunks 1-4 with the same switches; the only difference is that its input state is
unpickled from disk rather than produced by the model. That was a difference between the broken
5-day runs and the clean 30-day ones the whole time, sitting next to the one I fixated on.

**Three smaller traps from the same afternoon**, all mine:
* a `NamedTuple` config passed as an ARGUMENT to a differentiated function gets flattened as a
  pytree and its bools become TRACERS, surfacing far away as a `TracerArrayConversionError` on
  an index array inside the SSH solve. Close configs over; never pass them.
* `step` refuses a `tke_cfg` without surface forcing, and the tempting dodge — drop `tke_cfg` —
  deletes the very closure under test.
* a completion monitor that re-evaluates every job each cycle and only exits when ALL are done
  re-emits the finished ones every poll. One watch per thing, exiting on its own first terminal
  state.

---

## 2026-08-09 — M3b, the February event, and four guards that were quietly not guarding

### 2026-08-09 (1) — `${VAR:-default}` substitutes on EMPTY, so the flag you cleared is still set

`FDH=${FDH:-1e-3}` in `adjoint_horizon_ladder.sbatch`. I submitted with `FDH=""` to skip the
finite-difference check, exactly as the script's own `--fd-h` help documents ("empty to skip").
The colon form substitutes the default when the variable is empty **as well as** when it is
unset, so every one of those runs did the FD anyway. Each h value costs two extra full forwards:
26 minutes at 60 days, 79 at 180. Job 26819415 sat silent for exactly 26 minutes after its last
reverse chunk and I went looking for a hang — the answer was in the sbatch, one character wide.

Use `${VAR-default}` when empty is a meaningful value. The same file had the trap twice: with
`WEIGHTS=${WEIGHTS:-...}` there was no way to ask for per-rung weights at all, because the one
value that means "none" was the one being overwritten.

### 2026-08-09 (2) — a monkeypatch's signature is a private copy of a signature that moves

`--freeze convect` had been dead for an unknown number of days. The wrapper declared
`def w(mesh, Kv, Av, bvfreq)`; the library had since grown its OWN convection freeze
(`pp.mo_convect(..., freeze_increment=)`, driven by `AdjointConfig.freeze_convection`) and
`tke.py`/`kpp.py`/`pp.py` all pass that keyword now. Every request for the knob died in 27 s with
a `TypeError`. Nothing said so until a GPU job spent a slot finding out.

Every other wrapper in that file takes `(*a, **k)` and survived; only the one with a spelled-out
signature broke. So: **`**kwargs` in a monkeypatch is not laziness, it is the only thing that
survives the library moving.** And the drift is now testable without a GPU —
`scripts/tests/test_freeze_knobs_install.py` installs each knob and compares the wrapper's
accepted parameters against the original's, plus calls `mo_convect` the way the library calls it.

The deeper point is the one this project already learned once: there were TWO implementations of
"freeze mixing" and nothing asserting they agreed. This is the same shape, one term over. The
standing decision is to retire the monkeypatches in favour of `AdjointConfig` — not done here on
purpose, because every recorded freeze number came through the monkeypatch and a mid-campaign
swap needs its own bit-identity gate.

### 2026-08-09 (3) — a screen built on diluting statistics stops working exactly when it matters

The amplification screen gated on two numbers: the MEDIAN per-step growth and the LOG-SPREAD
across chunks. Both dilute with window length. Holding one ×1200 event fixed and lengthening the
quiet plateau behind it:

```
flat chunks after the event      2        50       100       400
median                        1.000413  1.000413  1.000413  1.000413   never fires
log-spread                    0.0696    0.0205    0.0146    0.0074     stops firing at ~100
```

The median never fires at all — dilution is immediate, because the plateau outnumbers the event
from the second chunk. The log-spread stops firing past ~100 quiet chunks, i.e. **the screen
went blind on windows longer than about 100 days, and the campaign's target is a year.** On the
real blown 60-day trace the median read 1.0001 (passes outright) and the log-spread cleared its
bar by 1.2×. The screen got WEAKER as more evidence arrived.

⚠️ **The obvious fix is unsafe.** Barring the worst SINGLE chunk looks right and is not: a
30-day trace that is clean by every independent check (FD 7.9 %, gradient reproducing to 6.5e-4)
contains one chunk at ×6.02 followed immediately by ×0.184 — a spike that reverses — giving it a
worst-chunk rate of 1.03811 against a least-blown 1.07108. No usable gap. **A transient that the
norm comes back from is not a blow-up.**

The statistic that works is the worst rate over THREE consecutive chunks: the transient cancels
against its own recovery, a real jump does not. Clean worst 1.01332, least blown 1.07108, bar at
the geometric middle 1.030, 2.3× either side. All 52 recorded traces replay with zero verdict
changes.

### 2026-08-09 (4) — an equivalence test that shares a helper with the thing it tests cannot see its sign

New `flux_divergence.py` reproduces `gm_redi.diff_part_hor_redi` with max|difference| **exactly
0** when fed the Redi flux — the strongest gate this project has. It also returned **minus** the
divergence, and that test could not tell, because both sides ran through the same
un-normalised helper and the public function's sign never entered.

What caught it was an independent analytic check: on a sphere a constant local-Cartesian flux is
NOT divergence-free, its divergence is `-Fy·tanφ/R`. Measured against that: rms 2.5228e-07 vs a
predicted 2.5292e-07, correlation 0.99998 — and slope **−0.9975**. A sign error that would have
inverted every fitted κ, sitting behind a green exact-equality test.

Second half of the same lesson: I first expected that check to give zero and treated the 8.85e-07
residual as a failure. It was the physics. **Before calling a small residual an error, check
whether the exact answer is actually zero.**

### 2026-08-09 (5) — characterise the instrument before you publish its negative result

`κ̂_div = -(∇·F)/∇²σ` drops `∇κ·∇σ`. Real `fer_K` spans orders of magnitude, so that term is not
obviously small, and the real-data result being reported was a 43 % up-gradient population. If
the estimator could manufacture that on its own the result would be about the instrument.

Measured on analytic fields with κ known (`scripts/tests/test_divergence_fit.py`): median κ̂/κ =
1.000 at every contrast, up-gradient 0.13 % at ±50 %, 0.95 % at ×10, **3.09 % at ×100**. The
operator also annihilates a rotational flux to 0.43 % of a gradient flux from the same potential.
So the ocean's 43 % is the ocean. The tests print the numbers rather than only asserting them,
because a future change to the operator has to force a re-reading of the conclusion.

### 2026-08-09 (6) — compare configurations on cumulative growth, not on the peak chunk

Freezing the convective adjustment shrank the 1961-02-06 event from ×1406.8 to ×36.5 — a 38-fold
reduction that reads as a fix. It is not: the growth is REDISTRIBUTED, with ×139.6 appearing on
02-09 and ×44.9 on 02-07 where the baseline had ×10.0 and ×1.0, and the cumulative over the same
nine chunks is **2.1× WORSE**. The final gradient does come out 10× smaller with the correct
sign — and is still 5 orders from the FD's −9.80e−01.

Three numbers, three different impressions. The peak chunk is the one that is easiest to quote
and the one that misleads.

### 2026-08-09 (7) — an option named for what it APPROXIMATES will be read as what it enables

`--ice rheology` means ice thermodynamics, advection, cut-off and the ocean→ice coupling ALL
differentiated, with zero mEVP sweeps unrolled. It is the training configuration. `--ice frozen`
— the script's default — puts no ice in the backward at all. The name refers to the component
being approximated, and reading it the other way is why every rung at 60, 90, 180, 365 and 731
days was measured with no ice in the backward, in a campaign whose blow-ups all land in
February, peak NH ice. Ice costs ~2 % of backward time, moves the gradient by 0.21–2.98 %, and
does not touch stability at all.

The fix that generalises is not a rename: it is a **guard that refuses the surprising default**
past the length where it starts to matter, with the measured cost in the refusal text.

### 2026-08-09 (8) — a results row must record everything that would change the number

`adjoint_horizon_results.jsonl` carried the seed, the window, the freezes and a static
`config` string — but not the boundary stride, the truth length, the weights source or (under a
greppable name) the ice mode. So the 180-day row did not say it ran at stride 2 and the year rung
did not say it ran at 19. That single omission is what made "season or stride?" a confound
costing two five-hour jobs to resolve, when the record could have answered it.

The provenance fields belonged to the checkpoint-identity dict, which is only built under
`--ckpt-dir`. **Identity and provenance are the same list; write it in both places or in
neither.**

### 2026-08-09 (9) — a fixed temp filename is a race as soon as siblings become routine

The truth cache wrote `cache.with_suffix(".tmp.npz")` then renamed. The rename is atomic, so
readers were always safe — and two concurrent jobs on the same seed would interleave into that
one temp file and rename the corruption into place. Not hypothetical any more: ice-on/ice-off
contrasts and freeze-knob bisections are siblings with **byte-identical forwards**, which is
exactly why they collide on the same truth. Temp name now carries the pid.

### 2026-08-09 (10) — measure a claim against a reference through the SAME operator; the ratio is the result

The rotational-flux hypothesis had never been measured, only inferred from the residuals it
would explain. The measurement that settled it needs no κ estimator at all: for a flux varying
on scale `L`, `η = |∇·F|·L/|F|` says how much of the field carries a divergence. The absolute
number means little — a discrete operator damps at the grid scale — so it was computed for the
teacher's flux AND for `G = -κ_formula ∇σ`, through the same operator on the same cells. Over
36 months the ratio is min 0.757, median 0.774, max 1.509, **zero months below 0.5**. A
rotationally dominated flux would be at a few percent.

The same discipline applied to the follow-up: the flux turned out nearly collinear with the mean
flow (|cos| 0.810) and only weakly down-gradient (|cos| 0.583). Those are two claims and thermal
wind would make them one, so a **degeneracy check** went in before either was quoted:
|cos(U, −∇σ)| = 0.470, a typical angle of ~62°, not 90°. Independent after all — but that was
measured, not argued.

### 2026-08-09 (11) — an attribution table measured where nothing could show reads as "these knobs do nothing"

`AdjointConfig`'s docstring carried a table of every freeze flag's measured effect: a 2-day
window, no other knob on, unfrozen scatter 1.21-1.55. Four flags landed inside that band and
were recorded as **"inside the unfrozen scatter: no effect"**. The table was honest about its
conditions and still misled completely, because "no effect" and "this experiment cannot resolve
it" print the same.

Re-measured on a 60-day window with `freeze_mixing` already on — so the baseline does not
scatter and there is something to resolve against — **three of the four have effects**:

| flag | 2-day table | 60-day, over freeze_mixing |
|---|---|---|
| `freeze_gm_slope` | 1.4298, "no effect" | **the entire cure**, x1.591 against a x4.363e+07 baseline |
| `freeze_convection` | 1.2550, "no effect" | **2.12x WORSE** |
| `freeze_advection` | 1.3238, "no effect" | 0.79 — a real 21 % |

The one that mattered most was the one most confidently dismissed. And the failure is not
carelessness in the measurement — the numbers are right — it is that a null result was written
down as a property of the flag instead of a property of the experiment.

**What to write instead of "no effect": the smallest effect the experiment could have seen.**
Here that is "anything below ~1.5x/step is invisible at 2 days", which immediately says the
table is silent about flags in that range rather than dismissive of them.

The user asked the right question in one line — "maybe the other knobs are just as badly
measured?" — after seeing ONE row overturned. Generalising from a single corrected entry to
"the whole instrument may be blind" is the move; I had corrected the row and was about to move
on.

### 2026-08-09 (12) — the neighbouring model's option is not automatically the better one; check which way its literature moved

MITgcm can run free-drift sea-ice dynamics in adjoint mode only, and our ice velocity has no
gradient path at all, so adopting it looked like a straight upgrade. It is not. Toyoda et al.
(2019), via Lyu et al. (2023): the adjoint of the rheology gives sensitivity to ice velocity
**weaker by O(10²) in the central Arctic** than the free-drift adjoint — i.e. free drift
OVERSTATES that sensitivity by ~100×, because nothing resists the motion. The field moved FROM
free drift TOWARD approximated VP, not the other way; and even the VP adjoint needed viscosities
frozen w.r.t. strain rate plus zeroing of any local sensitivity above 50× the global mean.

Two transferable points. **The direction of travel in a literature is evidence**: a capability
that exists and is switchable is not thereby recommended, and the papers that added the harder
option say why. And **bound the prize before costing the work**: the entire ice contribution to
our gradient is 0.21–2.98 % on clean windows, so any ice-dynamics pathway is worth less than
that — against `jax.custom_vjp` plumbing whose primal and cotangent belong to different models.

### 2026-08-09 (13) — a reduction in the diagnostic is not a reduction in the error

The last two freeze knobs closed the attribution table, and one of them is instructive in a way
a "no" usually is not. `freeze_vert_visc` cut the cumulative cotangent growth on the February
window from ×4.363e+07 to ×3.541e+07 — a clean 19 % improvement, monotone, in the right
direction, on the very statistic the bisection was being judged by. It is also worthless: the
run ends at `dL/dm = -2.007128e+05` against a true finite difference of `-9.803512e-01`, which
is five orders of magnitude wrong. The cure (`freeze_gm_slope`) does not improve the statistic
by 19 %, it moves it by seven orders, to ×1.591.

The transferable shape: **when the quantity you are bisecting on spans many orders of magnitude,
a percentage change in it carries no information about whether the underlying problem is
solved.** Only the ratio to the answer does. So a bisection over such a quantity has to carry
the final gradient and its independent check in the same table as the diagnostic, or a row that
is 19 % better will read as partial progress toward a fix that it is not on the path to. Every
row in `AdjointConfig`'s table now quotes both.

### 2026-08-09 (14) — the case that vindicates a screen is the one that passes its old bar

The third amplification bar (worst 3-chunk stretch) was added on the argument that the median
and the log-spread both dilute as windows grow. These two runs are the first measured instance
of that argument being load-bearing rather than plausible: both record a median of **exactly
1.0000/step** against a 1.010 bar — they pass the original screen outright — while their
gradients are wrong by five and seven orders of magnitude. The log-spread catches them at 0.024
against 0.020, and the 3-chunk statistic at 1.0900 against 1.030, both by comfortable margins.

Worth recording because a screen that has never rejected something the old screen accepted is
indistinguishable from a screen that does nothing, and until now the third bar had only been
shown not to change any existing verdict — which is a compatibility check, not evidence of
power. **Keep looking for the case that separates a new guard from the one it replaced; until
you have it you have added cost, not coverage.**

### 2026-08-09 (15) — cache the sample assembly, or an architecture screen measures the sampler

`offline_fit.py` draws a random subsample of accepted cells per teacher mark, and the assembly
(one `derive` + one `project` over 219 marks) is ~70 minutes against a fit measured in minutes.
Running the architecture rungs as independent jobs would therefore have spent 70 minutes each to
re-derive the same fields, and — the part that actually matters — would have given each rung a
DIFFERENT random draw. The rungs differ by hidden-layer width; the draws differ by tens of
thousands of cells; nothing in the output distinguishes the two, so a width that "won" might
simply have been handed an easier subsample.

The fix is a cache keyed on everything that changes which cells are drawn or what values they
carry — months, every guard floor, per-mark count, seed — and a hard failure if a stored key
disagrees. **A screen over variants must hold the data fixed by construction, not by the
convention that everyone passes the same seed**, because the seed is not the whole key: the
guard floors select cells too, and a sensitivity leg that changes a floor must get a different
cache entry rather than silently reuse the old one.

### 2026-08-09 (16) — score the closure forward, on every cell, about zero

The projection-side metric for an eddy closure (R² of the fitted multiplier on the cells where
the fit is well posed) has two properties that only became visible once the acceptance rate was
measured: it lives on 2.1–2.4 % of the domain, and inside that set the flux is down-gradient by
selection, because a cell is only accepted if the down-gradient ansatz explained it. A closure
can therefore score respectably on it while reproducing almost none of the ocean's actual eddy
flux, and nothing in the number says so.

Three choices fix it, and all three are needed. **Run the closure forward through the same
operator the projection inverts** — here `kappa_hat.gm_redi_flux`, already validated against a
known κ by the synthetic check — so the comparison is against the teacher's raw flux rather
than against a derived quantity. **Score every usable cell**, guard-free and unclipped, so the
cells the architecture cannot reach are counted against it instead of being filtered out.
**Take the explained variance about ZERO, not about the field mean**: the question is what
fraction of the eddy flux the closure supplies, so a closure that supplies none must score 0,
and one whose flux is further from the teacher's than no parameterization at all must go
negative — which the mean-referenced version cannot express. Keep the projection-side metric as
the gate if the plan defines it that way, but print both, and never quote the first alone.

### 2026-08-09 (17) — one operator, two questions: the inverse problem and the deployed closure need different slopes

`kappa_hat.gm_redi_flux` is the GM/Redi forward operator, written for `synthetic_check`: generate
fluxes from a known κ, invert them with `project`, confirm the recovery. For that job it must use
the same UNTAPERED neutral slope `project` uses, and it does.

I then reused it to score a trained closure — run the NN's κ forward, compare the flux against the
teacher's — and got an explained variance of **-2e+12**. That is not a bad closure; the ODM95 taper
is a numerical safety device the STUDENT applies, and without it the slope `-∇σ/∂_zσ` diverges
wherever stratification collapses, so the predicted flux overshot the teacher's by ~6 orders of
magnitude. The same function, the same arguments, the wrong question.

Two things to carry. **A shared forward operator needs the physically-consequential choice as an
argument, not a constant**, with the default set to whichever caller existed first and the
docstring naming the other caller's requirement explicitly — a reader who has only ever seen the
inverse problem has no reason to suspect the taper matters. And **a score that can be
catastrophically negative must be printed next to a magnitude ratio**: `-2e+12` reads like a
finding about the ocean, while "RMS |F_pred| / RMS |F_teacher| = 1.4e+06" reads, correctly, like a
bug. The evaluator now prints that ratio for every closure and flags anything past 1000x as not
readable as skill.

### 2026-08-09 (18) — before asking how well the model learned, ask what the model class can do at all

Three rows of this evaluation compared trained networks against baselines, and every one of them
confounded the same four questions: is the network too small, are the features too poor, was the
training too short, or is the functional form simply wrong? A bad score cannot distinguish them,
and the honest response to a bad score is usually "train it properly first" — which costs weeks
and, if the fourth explanation is the true one, cannot possibly change the answer.

The fix was one extra row: an ORACLE. Hand the model class a per-cell parameter chosen by
minimising the error against the answer itself — no network, no features, no bound, only the sign
constraint that defines the class. It is not a closure and cannot be deployed. What it gives is a
**ceiling**: whatever it scores, nothing inside the class beats it, so a low value closes the
class without any further training. Here it came out at 4.9 % of the temperature flux divergence,
against a default closure at -20 % and a lightly trained network at -2.8 %, and it settled a
decision that would otherwise have waited on a training campaign.

Two design points that make such a row a bound rather than a tautology. **Count the degrees of
freedom against the residuals**: two free coefficients fitted to one tracer's 2-component flux fit
every cell exactly and would have "proved" the class perfect; fitting both tracers jointly, four
components against two coefficients, keeps it overdetermined. And **impose the class's own
constraints exactly** — here non-negativity by 2-variable NNLS, not by clipping the unconstrained
solution, because clipping one coefficient leaves the other at a value that was optimal only in
company with the coefficient just removed, so the result is neither the constrained optimum nor a
bound on it.

Generalises well past closures: any time you are about to spend weeks improving a fit, spend an
hour computing what a cheating version of the same model class would score.

### 2026-08-09 (19) — a ceiling is only an argument if the rival ceiling has the same degrees of freedom

Lesson (18) added an oracle row to bound what a model class can do. The obvious next move — compute
the rival class's ceiling and compare — is where such comparisons usually go wrong, because the two
classes rarely have the same number of free parameters, and a class with more freedom scores higher
for a reason that has nothing to do with physics.

Here the two classes are a down-gradient diffusivity (two coefficients per cell, direction fixed by
the neutral slope, sign constrained positive) and a bolus streamfunction (a free 2-vector per cell).
Both were fitted to the SAME four residual components: x and y of the temperature flux and of the
salinity flux. Two unknowns against four components in each case. That parity is what lets the
difference — 0.5988 in explained variance of the temperature flux divergence — be attributed to the
direction constraint rather than to parameter count.

Two mechanics that made the parity real rather than nominal. **Fit the tracers jointly, never
separately**: two unknowns against a single tracer's 2-vector fit every cell exactly in both classes
and would have "proved" both perfect. And **pick the algebraic form that inherits the target's
invariances**: the teacher's eddy flux is unchanged by adding a constant to temperature, so the
rival had to be written as a skew flux (which sees only the vertical derivative) rather than the
advective form u*·T, whose value depends on whether temperature is in Celsius or Kelvin. An
advective formulation would have produced a number that changed with the unit.

State the remaining asymmetry rather than burying it. Here the down-gradient class's constraint is
imposed exactly, while the streamfunction class's real structural constraint — zero at the surface
and the bottom, vertically coupled down a column — is not imposed at all. So the gap bounds the gain
from above, and the robust conclusion is the CAUSE of the first class's failure, not the size of the
second class's advantage.

### 2026-08-09 (20) — say which averaging the bound is a bound on, because they differ in sign

The same two ceilings computed per five-day mark and on monthly means do not merely differ in
magnitude — the down-gradient one crosses zero, +0.0744 per mark against -0.0415 monthly. Neither
is wrong. The per-mark fit gives the coefficient a fresh value every five days; the monthly fit
demands one value for the month. The second is a strictly stronger constraint and therefore a
strictly lower bound, and it is the right bar for "can this class reproduce the mean transport",
while the first is the right bar for a closure that recomputes from the instantaneous state.

The trap is that both are naturally described as "the ceiling of the class", and quoting the
favourable one is invisible in the number. Report both, and label each with the constraint it
encodes rather than with the averaging window, which is the incidental part.

### 2026-08-09 (21) — a test that both the correct and the broken implementation pass

The neighbouring session designed a two-sided check for an online accumulator of eddy-flux
products: run with output every step, where the time mean of the product must equal the product
of the time means to round-off, and run with daily output, where it must differ. The stated target
was to separate "accumulates correctly" from "forms the product once, at write time".

It does not separate them. On a one-step window the two implementations are the same expression,
so both pass the first run. On a daily window both differ from the product of the means — the
correct one by the true covariance, the broken one by `u(end)·T(end) − <u><T>` — so both pass the
second. The check is real (it catches a missing division by the sample count, which would show as
an exact factor of N) but it is not the check that was wanted.

What separates them is **nested windows**: emit two accumulators in one run, one over a short
interval and one over an interval that is an exact multiple of it. Correct accumulation makes the
long window's value exactly the mean of the short ones, because the windows tile. Write-time
formation makes the long window equal to the LAST short window, which the mean is not. One run,
exact to round-off, no reproducibility question.

The generalisable habit: for each failure mode you claim a test catches, write down what the broken
implementation actually outputs and check that the test's assertion is FALSE for it. "The values
differ, as expected" is not evidence unless the wrong implementation would have made them agree.

### 2026-08-09 (22) — when the fix fails its own premise, ship the counter-result, not the fix

A constrained least squares for a bolus streamfunction came out sane in the upper ocean and wrong
in the abyss: the predicted flux was 2.4x the target below 1500 m and 2.8x below 3000 m, while the
unconstrained version sat at 0.93-0.95 everywhere. The explanation was easy to reach — the
objective is an unweighted sum of squared flux residuals, so weakly-stratified deep layers carry
almost no weight, and a fit coupled down the column is free to put anything there in the service of
the layers above. Minimum-norm regularisation is the textbook response.

It failed its own test. On a synthetic column built to exactly that description, the UNregularised
solve already returned exactly zero in the weak layers, and the ridge introduced a small nonzero
instead of suppressing one — the opposite of the predicted effect. The ridge also moved
well-determined solutions by ~0.3 %, so it was not free where it was not needed.

The temptation at that point is to ship it anyway: the real-data symptom is real, the fix is
standard, and the synthetic "just doesn't capture it". That reasoning would have put an
unexplained correction into a number headed for a paper. What went in instead was the knob at
default zero, a comment naming the measurement and the failed premise, and a test that pins the
counter-result — the unregularised solve gives exactly 0.0 in the weak layers and the regularised
one does not. A future fix now has to explain that observation rather than rediscover it.

Two habits behind this. **A synthetic case built from your explanation is a test OF the
explanation, not scaffolding for the fix** — when it disagrees, the explanation is what failed.
And **record a failed diagnosis as a test, not as a deleted branch**, because the next person to
see the symptom will reach for the same standard fix within about ten minutes.

### 2026-08-09 (23) — a consistency residual that is a clean 1/N of the value is a missing sample, not round-off

A new online eddy-flux output offers its own control: the interface reconstruction `Tint` is a
plain two-point average of the layer field, so `<Tint> = ½(<T>(k−1) + <T>(k))` must hold exactly.
It failed by 1.75e−2 on values of ~30. The obvious reading is accumulator precision — the stream
is `prec 4` and FESOM's `io_meandata` really does accumulate in the output precision
(`local_values_r4` is `real(real32)`), and 1800 sequential single-precision additions of a
same-signed quantity land in that neighbourhood.

It was wrong, and two measurements said so before any source was read. **The relative residual
was 5.5556e−4 at every depth, for 100 % of 7.3 M nodes, with rms equal to the median** — a
distribution with no spread at all, which round-off cannot produce. And 5.5556e−4 = 1/1800, the
number of timesteps in the five-day window. A deficit of exactly one sample out of N, divided by
N, is that number; nothing else is.

Two generalisable habits. **Take the distribution before diagnosing, never the max** — the first
pass printed only `max|err|`, and a max is consistent with both stories, so it cannot start a
diagnosis. And **find the variable that differs in the suspected cause and read it**: salinity is
written and accumulated in `real64` and showed the SAME relative residual as `real32`
temperature, which excluded precision in one line without any source access. The actual cause was
cold-start — the arrays the flux module fills are still zero when the averaging machinery takes
its first sample of the run — so only the first window of each job segment is affected, which the
second output record confirmed by closing the identity at exactly 0.0.

### 2026-08-09 (24) — a dimensionally correct scale can still be the wrong scale by four orders of magnitude

The Arm B network emits an O(1) number that a local dimensional scale multiplies into a bolus
streamfunction, following the published recipe for making such a parameterization generalise
across resolution. The scale first written was `Δ²·M²/N`, which has units of m²/s, passes every
unit check, and is wrong: that is the scale of a DIFFUSIVITY. A streamfunction is a diffusivity
times a slope, so the right combination is `Δ²·M⁴/N³` — also m²/s, and smaller by `S ≈ 1e−4`.

The fit diverged to an explained variance of −7.7e+10 inside one epoch. That is the cheap
outcome; the expensive one is a scale wrong by 3× rather than 1e4×, which trains to something
plausible and merely underperforms.

**A dimensional argument cannot distinguish two combinations with the same dimensions, so it is
not a check — it is a hypothesis.** The check is to calibrate against a known-good instance of
the quantity itself. Here that instance was free: the per-cell oracle already computes the best Ψ
the class can use, so `median |Ψ_oracle| / Ψ_scale` is a direct measurement of whether the scale
has the right magnitude. It is now printed for every mark at assembly, which turns any future
edit to that expression into a number instead of an argument.

### 2026-08-09 (25) — fit the gauge-invariant quantity, and say which one the bound was fitted on

An eddy flux splits into rotational and divergent parts, the split is not unique in a bounded
domain (Fox-Kemper, Ferrari & Pedlosky, JPO 33, 478, 2003), and the rotational part moves no
tracer. So a skill number computed on the raw flux is gauge-dependent and a diffusivity
diagnosed from it is contaminated — the standard result, and the reason diagnosed κ fields come
out with "unphysically large positive and negative values" (Maddison, Marshall & Shipton, Ocean
Modelling 2015). Measured on this teacher: `η = |∇·F|·Δ/|F|` is 0.466 against 0.610 for a
down-gradient reference field, so the rotational excess is real but not dominant.

Two consequences, and only the first is obvious. Train on the divergence — which is what the
closest published analogue does (Perezhogin et al., GRL 2025, `‖S − ∇·T̂‖²/‖S‖²`) — because it is
both the gauge-invariant quantity and the reported metric.

The second: **a ceiling fitted on the flux and scored on the divergence is a LOWER bound on its
class under a divergence objective, and can legitimately be beaten by something inside the
class.** Every comparison of a trained closure against such a ceiling has to carry that sentence,
or "the network reached 95 % of the ceiling" will be read as "the class is exhausted" when it may
mean the ceiling was measured on the wrong objective.

⚠️ It does not follow that removing the rotational part rescues a down-gradient closure. Here the
same κ fit run against `∇·F` instead of `F` left **43.4 %** of cells wanting a negative
diffusivity, against 34.9 % when fitted on the raw flux — slightly worse, not better. The
rotational reading explains why the raw flux looks the way it does; it does not change the
verdict on the class.

### 2026-08-09 (26) — a per-cell oracle bounds the FORM, never the attainable skill; measure the gap's cause

An oracle row (lesson 18) hands a model class a per-cell parameter chosen against the answer and
reports what it scores. That is a real bound and it closed one arm of this project honestly. It is
also routinely over-read, including by the person who computed it, as "what a trained closure
should be aiming at". It is not. The oracle knows the answer cell by cell; a deployable closure
maps local mean-state features to coefficients and cannot.

Here a bolus-streamfunction network trained on the same objective reached +0.0010 against its own
class's ceiling of +0.6177. Two measurements — both cheap, both worth making BEFORE concluding
anything about the architecture — turned that from a failed fit into a result.

**The best single global coefficient.** The prediction was linear in its two coefficients, so the
optimum over the whole domain is a 2×2 normal-equation solve, not a fit: `(-0.0005, -0.0002)`,
explained variance `+0.0000`. A constant multiple of the default closure, free in sign and
direction, explains nothing at all. That immediately says the trained network's small number is
not "barely better than trivial" — trivial is exactly zero, and it beat it.

**The oracle's own coefficient, projected into the closure's basis and non-dimensionalised.**
Median +0.016 against a robust spread of 0.39, with the default closure's sign winning in 54.6 %
of cells and the orthogonal coefficient symmetric about zero to four digits. So what the oracle
exploits is per-cell, sign-symmetric and centred on zero — eddy phase, not mean state. The gap
between ceiling and closure is therefore not architecture, not features and not training length,
and no amount of any of them will close it.

Two habits. **Compute the best CONSTANT member of the class alongside the oracle**; it costs a
linear solve and it separates "the features add nothing" from "there is nothing to add". And
**project the oracle's answer into the closure's own parametrisation and look at its
distribution** — a coefficient whose median is 4 % of its spread is telling you the target is
mostly unpredictable, before any network is trained. The residual systematic part, small as it
is, is what time averaging keeps while suppressing the rest, which is what makes a time-averaged
target the whole experiment rather than a refinement of it.

### 2026-08-09 (27) — the model's frame is not the frame your table's headings mean

FESOM computes in a rotated frame — pole moved to 50°E/15°N so the singularity leaves the ocean —
and the mesh carries both `coord_nod2D` (rotated) and `geo_coord_nod2D` (geographic). The rotated
one is the attribute that comes to hand: right shape, right units, right dtype, no warning.

Three analysis scripts here labelled latitude bands with it. Measured on core2: up to **15°** of
error, median 10.9°, and **22.8 % of 126,858 nodes in a different band** — the "30N-60N" row held
21,532 nodes instead of 28,720. A second copy of the same mistake rebuilt the Coriolis parameter
as `2Ω sin(rotated lat)` for a resolution stratification, off by more than a factor of two at
17.4 % of nodes, when the mesh already carried `coriolis_node = 2Ω sin(geo lat)`.

Nothing failed. Every table printed, every band was populated, and the physics was untouched —
the model's own computation must stay in the rotated frame and did. Only the HEADINGS were wrong,
which is the hardest kind of error to notice because the numbers under them are real numbers about
a real region, just not the region named.

Two habits. **A derived coordinate used for labelling gets one function, named for the frame it
returns** (`geo_latitude_deg`), so the choice is made once and is visible at every call site. And
**when a mesh offers the same quantity twice, ask which one the OUTPUT means, not which one the
code needs** — the model needed the rotated one and the reader needed the geographic one, and the
same attribute served both until someone asked.

### 2026-08-09 (28) — the architecture screen ranked the rungs backwards, and that IS the result

Lesson (16) said the projection-side metric lives on 2 % of the ocean and must never be quoted
alone. This is that warning turned into a controlled experiment, and it is stronger than the
warning was.

Four widths and depths, same cached sample set, same seed, same guard — so the rungs differ in
nothing but shape. Holdout margin on the gate's own metric against explained variance of the
temperature flux and its divergence on EVERY usable cell:

    rung        gate margin    flux EV      div EV
    8x8           +0.2368      -0.0168     -0.1073
    16x16         +0.2598      -0.0184     -0.1065
    16x16x16      +0.2631      -0.0215     -0.1399
    32x32         +0.2786      -0.0199     -0.1119

**The ranking on the gate is the reverse of the ranking on the flux.** The widest network wins the
gate by the largest margin of the four and is beaten on flux by the smallest one; the deepest wins
the gate over the incumbent and is clearly worst on the divergence. Nothing here is noise-level:
the gate spread is 0.042 against a 0.05 bar, and the div spread is 0.033 on 42.8 M cells.

The mechanism is not subtle once seen. Extra capacity buys a better fit on the 1.5-2.4 % of cells
where the down-gradient projection is well posed — a set inside which the flux is down-gradient by
selection — and that fit does not transfer to the other 98 %. A screen run on the gate metric alone
would have selected 32x32, reported a 7 % improvement, and made the closure worse.

Two habits. **Never select a hyperparameter on a metric computed on a selected subpopulation**,
even one the plan names as the gate — the gate is a bar to clear, not an objective to optimise
against. And **when two metrics disagree in RANK rather than in value, that disagreement is the
finding**; report it instead of picking the metric that gives the cleaner story.

### 2026-08-10 (29) — a test in a manifest and not in a runner is not a test

A cost manifest classified every test file into five groups and a test enforced that no file was
left unclassified. The runner invoked three of the five. The `scripts` group — 11 files, 96 tests,
28 seconds — therefore existed on paper and ran nowhere, for two days, and the manifest's own
header records that this exact discovery had already been made once before: the group was created
in response to it and the runner was never updated.

It surfaced from the far end. An edit to `coarsen_stream.py` could not be checked because its test
file would not even collect — `ModuleNotFoundError: No module named 'nn_data'`, a sibling those
scripts get for free when run as scripts and never get under pytest. A collection error in a file
nothing runs is invisible indefinitely.

Underneath it was a second layer of the same thing. Running the full suite for the first time in
two days found it RED on two meta-tests, both of the form "something was added and not
registered": eight test files missing from the manifest, and an `AdjointConfig` flag added by the
seam work and never classified. Both tests were doing exactly their job; nobody was reading them.

**A guard has two halves and they fail independently — the assertion, and something that executes
it.** Adding the first is the satisfying half and is worth nothing alone. When you add a group, a
manifest or a registry, the same change must add its invocation, and the cheapest way to prove
the invocation exists is to break the assertion on purpose once and watch something go red.

### 2026-08-10 (30) — `--durations` prints descending, so `tail` keeps the tests you do not care about

Measuring which tests to put in a CI budget, the harness ran the group with `--durations=0` and
piped it through `tail -80` to keep the log manageable. The list is sorted by cost, descending, so
the tail is the CHEAPEST 50 entries. The job came back with a 34-minute wall, a clean summary
line, and no information whatsoever about where the 34 minutes went — while looking like a
successful measurement, because the numbers it did print were real numbers.

The generalisable form is not about pytest. **When truncating a sorted stream, the interesting end
is decided by the sort order, not by which end is conventional**, and `head`/`tail` do not know
which one you meant. A truncation that silently drops the signal is worse than no truncation,
because the output still parses.

Two habits. Keep the whole output when the whole point of the run is to find the extreme — disk is
cheaper than a repeated 35-minute job. And when a measurement returns a total with no
decomposition, treat the missing decomposition as a defect in the harness rather than as a
property of the thing measured.

### 2026-08-10 (31) — the fix for a drifting registry grew a new registry one level up

CI used to select its test files with a hand-maintained `--ignore` list. It named three of the
seven sharded suites, so four ran on a 2-core runner. The fix was a cost manifest, one line per
file, with a test asserting no file is unclassified and a second asserting the workflow reads the
manifest instead of restating it. Good fix; it held.

Then a sixth group, `ci`, was added. The manifest got it, `VALID_GROUPS` got it, `ci.yml` got it —
and `run_suite_parallel.sbatch`, which had `SUITE_GROUPS=(unit core2 ice sharding scripts)`
written out by hand, did not. That array would have run five of six groups, passed every task,
printed a summary, and left 35 files untested. Nothing was checking it, because the thing that
checks registries had itself been written as a registry.

**Wherever you replace a hand-maintained list with a derived one, ask what else describes the same
set.** The answer is rarely zero, and the copy that survives is the one nobody thought of as a
list — a bash array, a `--array=0-4` range, a `for` loop. The derived version needs the same
assertion the original got, or the bug simply moves.

One residue is unavoidable and worth naming: a SLURM `--array` range is a static directive and
cannot read a file. So it stays coupled, and the honest response is a runtime guard that refuses
to run when `SLURM_ARRAY_TASK_COUNT` disagrees with the manifest, plus a test on the number
itself. A coupling you cannot remove should be made loud, not left quiet.

### 2026-08-10 (32) — `a[0:len(a)]` is `a`, and the trap only fires in the simplest case

`fesom_jax.adjoint.chunked_grad` takes an `xs_fn(c)` that builds one chunk's forcing, and FREES
what it returns. That is not tidiness: holding every chunk's forcing on the device is ~0.5 GB per
simulated day of pure idle residency, and it is the whole reason the device peak used to grow with
window length (43.1 GB at 1 day rising to 56.9 at 30) instead of staying flat.

Its own test file then wrote the obvious `xs_fn`: slice a cached device array. Four chunks passed.
Two chunks passed. **One chunk failed**, because a full-width slice of a JAX array is the array
itself, so the library deleted the caller's buffer and the reverse walk read a deleted array.

Two things generalise. **A function that frees what a callback returns has an aliasing contract,
and the contract must be stated, not merely survivable** — the failure lands inside the caller's
own slicing expression as `Array has been deleted`, with nothing pointing at who deleted it, so
the library now catches that and re-raises a sentence naming the contract. And **the degenerate
configuration is the one a user tries first**: one chunk, one segment, one rank, one step. A test
matrix that starts at "a few" and works up will not find it, and neither will the author, who is
thinking about the interesting case.

### 2026-08-10 (33) — a directory name is not a partition

A plan to split a research project out of a library said: move `scripts/nn_eddy/` and
`scripts/tests/`. Both names say what is inside them. Reading the tree, three of the 19 files in
`scripts/tests/` test `scripts/archive/`, `scripts/paper/` and `scripts/write_namelist.py` —
library code that is not moving. Filtering by directory would have carried them off and left three
library behaviours untested, and the plan's next step, "delete the `scripts` cost group", would
have deleted a group that still had files in it.

The same reading corrected two more counts the plan had taken from names: `_run_steps` is called
14 times in 8 files rather than 8 times in 3, and half those files are library-side; and a
proposed guard, "no file under `scripts/` imports a private symbol", could never pass, because an
AST census found 23 such files of which 16 are in-repo library tools with nothing to do with the
split.

**A directory groups files by where somebody put them, which is a claim about history, not about
what they depend on.** Before a move, derive the set from the imports and assert the derivation
covers everything; `git ls-tree` piped into an explicit classification with a coverage assertion
takes ten minutes and is the difference between a split and a guess. And when a census feeds a
decision, parse rather than grep: the first pass here reported `from fesom_jax import gm as _gm`
as a private import three times, because a regular expression cannot see that an alias is not a
name.

### 2026-08-10 (34) — the fix that made the test cache its inputs also made the test share them

A test file failed inside its group and passed standalone: XLA's `INTERNAL: Failed to materialize
symbols`, the CPU JIT out of dylib space. Part of the diagnosis was right — the file's `_harness`
helper built a fresh `chunk_fn` per call, so the library cache keyed on that object never hit and
every call left a compiled executable resident. The fix memoised the helper.

The helper returned five things and only one of them wanted memoising. It also handed out
`xs_all`, and one test in the file deliberately passes an aliasing full-width slice of `xs_all` to
a function documented to FREE what it is given — twice, expecting an intact array the second time,
because the second call is the escape hatch. Memoising the tuple shared the freed array between
the two calls, and the test died with `Array has been deleted` raised from inside its own slicing
expression: exactly the error the test exists to stop a user having to interpret, arriving from
the test's own bookkeeping instead of from the contract under test.

**Memoise the object whose identity is load-bearing, not the tuple it arrives in.** A cache
introduced for one member's identity silently gives every other member identity too, and shared
identity is precisely what a test about resource ownership must not have. The tell was available
before the run: the helper's own docstring said "fresh `xs_all` each time, because the violating
call frees it", and the change that broke it did not read that sentence.

And the surrounding trap, which cost the whole round trip: **the re-check job reported `COMPLETED`
with exit code `0:0` while its log ended `2 failed, 209 passed ... rc=1`.** The script computed the
return code and did not exit with it. A green scheduler state is a statement about the wrapper, not
about the tests — the same shape as (a green verdict is not evidence the path ran), one level out.
Read the log, not the state.

### 2026-08-10 (35) — the in-job product check has now lost the product twice, both times to a literal

`coarsen_stream.sbatch` runs a checker on what the job wrote, so that a contaminated product is a
failed job rather than a file somebody trains on. It has been defeated twice, identically. First
the DIRECTORY was written out in the runner; the data root moved and the checker kept looking at
the old path. Then the NAME was written out; `--source accum` appended an `_accum` suffix in the
Python and the runner went on building `coarse_ng5_${MONTH}.nc`. Both times the checker found
nothing, printed "expected product not found; nothing checked", and **exited 0** — so every
accumulated month ever produced ran with its only safety check switched off, and the runs looked
exactly like passing runs.

The first was fixed by asking `nn_data` for the directory. The second was fixed the same way, a
`product_name()` the writer and the runner both call, plus a test asserting the runner contains no
`coarse_ng5_` literal outside comments. **A "not found" branch that exits 0 converts a broken check
into a passing run**; if a check cannot find what it is meant to check, that is a failure, not a
skip. The reason this one survived a fix is that the earlier fix repaired the instance and left
the shape — half the name was derived and half was spelled out, so the next suffix reopened it.

### 2026-08-10 (36) — the mitigation that went green was the one to reject

Four ways of running the same failing test group, all measured to the end on the resource that
actually runs out (`/proc/self/maps` against `vm.max_map_count` = 65,530; job 26854740/26854953):

| arm | result | mappings at end | wall |
|---|---|---|---|
| clear JAX caches per test module | 211 passed | 32,564 (50 %) | 2331 s |
| `MALLOC_ARENA_MAX=4` | 211 passed | **63,883 (97.5 %)** | 2609 s |
| unmodified | SIGABRT | 56,521 | — |
| `--xla_cpu_parallel_codegen_split_count=8` | SIGABRT | 56,431 | — |

Two arms went green and they are not equivalent. Capping glibc's per-thread arenas frees enough
mappings that the run *just* finishes, at 97.5 % of a hard ceiling and 12 % slower — one large
compile from aborting, and certain to break on the next test file anyone adds. Had it been tried
first, and alone, it would have been adopted and the group would have gone red again a week later
for a third apparent reason.

**A mitigation is judged by the margin it leaves on the measured resource, not by whether the run
went green.** That requires knowing which resource, which requires instrumenting before
theorising: the failure says `Cannot allocate memory` at 17 GB resident of a 300 GB request, and
every reading that starts from the word "memory" — a bigger `--mem`, a smaller working set, a leak
hunt — is looking at a number that was never the constraint. Two real bugs were found and fixed on
the way to this one and neither was the cause; **fixing a real bug is not evidence you fixed THE
bug**, and both times the group stayed red and the reason was re-diagnosed from scratch.

### 2026-09-27 (F1) — a result record's label is not the run's configuration; the job log is

Re-reading the D2a TKE-vs-WOA calibration (`scripts/paper/core2_paper_calib_tke_obs.py`) before
building a replacement for it, three facts differed from what the script's defaults suggest:

- **The headline c_k = 0.243 ran the all-on model with the frozen-ice adjoint, not the ocean-only
  `tkegm` config.** The sbatch default is `CONFIG=${4:-tkegm}`, but job 25602108's banner reads
  `config=all3`, and every record in the results JSONL says `"config": "zstar+TKE+mEVP+GM(frozen-ice)"`
  because that string is a literal in `main()` (`core2_paper_calib_tke_obs.py:205`), written whatever
  `--config` was. The later cross-validation jobs did run `tkegm`, but reused the S0 pickle the
  all-on spin-up had written, so they integrated an ocean-only model from an ice-bearing state; their
  full-domain baseline misfit (1005.9 m²) is not the headline's (1075.1 m²) for that reason.
- **The headline was the one-constant fit** (`--params ck`); the two-constant default
  (`ck_ceps`, job 25601631) is the run in which c_eps collapsed to 0.0225.
- **The model's MLD validity flag is discarded** (`mld, _ = obs_compare.mld_density_threshold(...)`,
  :262): a column mixed to the bottom enters the misfit with MLD = 0 m, and only the WOA-side masks
  (`mld_valid`, SST > −1 °C, a wet model node in the cell) weight the cells (:246).

A comparison against an earlier result has to name what that result actually was. The record's
label, the script's default and the sbatch's default were all readable and all wrong here; the
banner the job printed at run time was the only source that recorded the argument that was passed.
Helper added for this track: `scripts/calib/job_cpu.sbatch` (pytest on a CPU node with the checkout
asserted as the imported `fesom_jax`, the `data` link asserted, `-rs`, no persistent XLA cache).

### 2026-09-27 (F2) — a test that compares a transform with itself passes when the transform is wrong

`fesom_jax/controls.py` puts the calibrated constants on a conditioned scale,
`p = p0·exp(sigma·u)` with a standard-normal prior on `u`. Before trusting its tests, the
transform was deliberately broken in a scratch copy (sigma dropped from both `to_physical`
methods, the domain bound in `check` widened by one; job 27734393): 4 of 16 tests failed, and the
one that did NOT fail is the instructive one. `test_to_params_sets_only_the_controlled_leaves`
checks the leaves `to_params` writes against `cs.to_physical(u)`, and both went through the same
broken expression, so it passed. The failures came from the tests with an INDEPENDENT reference:
the round trip against a hand-chosen physical vector, and the chain rule
`∂J/∂u = sigma·p·∂J/∂p` checked against an analytic `∂J/∂p`
(`fesom_jax/tests/test_controls.py::test_gradient_in_u_is_sigma_p_dJdp`). A consistency test
between two paths through one formula proves the plumbing, not the formula.

Also non-obvious: `ControlSet` is a jit static argument and a cache key, so `LogNormalControl`
coerces `p0`/`sigma` to Python floats in `__post_init__` (controls.py) — a spec built from
`np.float64` values must hash and compare equal to one built from literals, or every driver that
builds its control set from a config file would recompile.

### 2026-09-27 (F3) — three budget rules for an expensive-evaluation L-BFGS, each found by a stall

`fesom_jax/optim_lbfgs.py` is a numpy L-BFGS in the style of MITgcm `lsopt` / m1qn3 (two-loop
recursion over the `dgscale.F` diagonal, Fletcher's cold start, loose Armijo/Wolfe constants),
built for costs whose single evaluation is a multi-day adjoint. The plan's line search was "halve
the step, at most two extra evaluations, stop after two consecutive failures". Probing it on the
planned test problems before writing the tests turned up three things:

- **Pure halving cannot repair a bad first scale.** A convex quadratic started at its f = 0 point
  (no 0.2 % expected-decrease rule possible, so a unit step is taken) overshot by ~10³; three
  trials at t = 1, ½, ¼ all increased f, the reset tried ⅛, and the run stopped as stalled after
  7 evaluations on a problem with a perfectly good gradient. The shortened step is now the
  minimiser of the quadratic through f(0), gᵀd and f(t), clipped to [0.01·t, 0.5·t]
  (`LBFGS._backtrack`): still at least a halving, exact on a quadratic, and the same number of
  evaluations. The wrong-sign-gradient stall bound (7 evaluations) is unchanged.
- **A test quadratic with an O(1) minimum value cannot reach ‖g‖ < 1e-8 through Armijo.** Near
  the optimum the decrease ½·gᵀH⁻¹g falls below the last bit of f ≈ 0.55, every trial "fails"
  and the run stalls; the tests use `½·(u−u*)ᵀA(u−u*)` so f keeps its relative precision.
- **"3n + 10 = 22 iterations" holds for a diagonal Hessian, not a rotated one.** Over 50 random
  4-d quadratics with condition number 10³, to ‖g‖ < 1e-8: diagonal Hessian max 19 / median 16
  iterations (scipy L-BFGS-B, maxcor 5: max 46 / median 26); rotated Hessian max 36 / median
  24.5 (scipy: max 44 / median 27). The diagonal case keeps the 22 bound; the rotated case is
  tested at 40. Measuring the reference implementation first is what separated "my optimiser is
  slow" from "the bound was optimistic".

Each gate was then checked against a planted error in a scratch copy (jobs 27734522-25): a
sign-flipped diagonal update fails the diagonal/convergence tests (17 fail), storing every pair
fails the negative-curvature and Wolfe tests, a float32 round trip in the log replay fails the
bitwise-resume test, and disabling the stall rule fails the wrong-sign bound.
Inner products use `math.fsum` (correctly rounded) rather than `np.dot`, so a replayed log gives
the same proposal bitwise whatever BLAS or SIMD width the resuming host has.

### 2026-09-27 (adjoint foundation, task 0) — a fresh worktree tests nothing and says it passed

A `git worktree add` checks out neither the gitignored `data/` link nor anything behind it, and
`fesom_jax/tests/test_core2_step.py:51` turns a missing CORE2 mesh into a module-level `skipif`:
`pytest -q` in the new tree printed "6 skipped" and exit code 0. Every CORE2 gate run from such a
tree is green by construction. The link has to be made right after the worktree, and gates are
run with `-rs` and judged by the skip count as well as the exit code.

The second trap is the import. `fesom_jax` is an editable install that resolves to a different
checkout; `python -m pytest` from the tree's root is safe only because pytest prepends the
rootdir, and `python scripts/...` silently runs the other checkout's library. From
`scripts/` with PYTHONPATH unset the import guard in `scripts/adjoint/job_cpu.sbatch` resolved
`fesom_jax` to the other checkout and failed, which is the failure it exists to catch; the job
scripts therefore export `PYTHONPATH=$WT` and assert `fesom_jax.__file__` lies inside `$WT`
before running anything.

### 2026-09-27 (adjoint foundation, task 1) — `custom_linear_solve` differentiates forward mode with the FORWARD solve

`lax.custom_linear_solve(matvec, b, solve, transpose_solve)` looks like a complete derivative
specification, and for reverse mode it is: the cotangent goes through `transpose_solve`. But
its JVP rule computes the tangent `A⁻¹(ḃ − Ȧx)` with **`solve` itself, closed-over constants
included**. The SSH forward solve stops at an ABSOLUTE residual `soltol·‖ssh_rhs‖` computed
from the primal right-hand side, so a tangent whose right-hand side is small next to the
primal stops after zero iterations and comes out as 0. The adjoint was correct all along;
the tangent-linear model was not, and nothing that only uses `jax.grad` could see it.

Measured with a one-step dot test on pi (linfs, non-rest state after two steps,
`fesom_jax/tests/test_ssh_implicit.py`): relative mismatch 2.3e-6 at tangent amplitude 1,
7.6e-4 at 1e-4, 7.6e-3 at 1e-8 — a dot test at amplitude 1 alone would have looked like
round-off plus a slightly loose solver. After replacing the wrapper by a `jax.custom_jvp`
whose primal is the unchanged early-stopped PCG and whose tangent is a TIGHT solve (relative
tolerance, from zero; `fesom_jax/ssh.py:680-715`): 1.3e-14 / 6.6e-14 / 4.3e-14. The forward
is bit-identical and the adjoint cotangent is unchanged (the transpose of the new tangent
runs the same tight transpose solve the old path ran).

Three details that matter. (1) A dot test must be run at several amplitudes and from a
non-rest state: from rest `ssh_rhs = 0` makes the threshold 0, the old tangent solve runs to
convergence and the defect disappears. (2) The rule gets every differentiated value as an
explicit argument (`b_eff`, `hbar`, the stop threshold) and the operator, mesh and halo as
`nondiff_argnums`: a rule runs under the caller's trace, so a differentiated value it closed
over would escape it. (3) The zstar increment `ΔA(hbar)·x` is bilinear, so `dA·δ` is the
increment evaluated at the tangent `dhbar` (checked against `jax.jvp` to 1e-14), no nested
JVP needed. The pre-change solve is kept in `fesom_jax/tests/_ssh_implicit_common.py` as the
oracle and as the dot test's permanent negative control.

On CORE2 (zstar + TKE + GM + mEVP with the prescribed-ice adjoint, JRA55-do, third step;
`fesom_jax/tests/test_ssh_implicit_core2.py`) the same dot test gives 3.2e-12 / 3.0e-12 /
3.1e-12 after the change and 8.0e-8 / 3.0e-2 / 3.4e-2 before it. The forward CG takes 131
iterations, the tight tangent solve 345 and the tight transpose 351 — the price of an exact
tangent is about 2.6 forward solves per tangent solve, and it applies only in derivative
programs.

A fourth detail, found only in the sharded work: the first version passed
the operator, mesh and halo through `nondiff_argnums`. Everything passed as long as `jax.jvp`
was called INSIDE the jit. Called outside an already-jitted function (`jax.jvp(jit(f))`, or any
shard_map program), the rule is traced lazily after the jit trace has finished, the
nondiff arrays are stale tracers of that finished trace, and lowering fails with "No constant
handler for type: DynamicJaxprTracer". Only static Python values may be nondiff; every array
is an explicit argument whose tangent the rule ignores (`symbolic_zeros=True` keeps those
tangents free). `test_differentiate_an_already_jitted_solve` is the regression test.

### 2026-09-27 (adjoint foundation, task 2) — a symmetric solve is not symmetric in lane space

The sharded SSH solve runs between two node halo exchanges (`fesom_jax/step.py`: `ssh_rhs =
_exch(ssh_rhs)`, solve, `d_eta = _exch(d_eta)`). Its PCG returns exact values on owned lanes
and incomplete partial sums on halo lanes, because the local operator keeps the halo rows it
can only partly assemble (`partition_ssh_operator`). In the forward that is harmless — the
next exchange overwrites the halo lanes. `custom_linear_solve(..., symmetric=True)` then
declares the derivative solve its own transpose, which is true of `S⁻¹` on the global mesh
but not of the lane-space map "exact on owned lanes, partial sums on halo lanes". In reverse
mode the INPUT exchange transposes to a scatter-add of every halo-lane cotangent onto its
owner, so each owner next to a partition boundary received its correct cotangent plus
the partial sums from its halo copies.

Measured on the CORE2 warm-started step-2 solve on 4 CPU devices (solve-level, between the two
exchanges, cotangent of an owned-lane functional): the pre-existing derivative gave owned
cotangents off by 48 % (max-norm, relative to the dense cotangent) and a lane-space dot-test
mismatch of 3.7e-3; the halo lanes of the transpose solve carried values up to half the
largest dense cotangent. Returning zero off the owned lanes from the derivative solve
(`fesom_jax/ssh.py`, `tight` in `_ssh_implicit_jvp`) makes it `E·S⁻¹·Eᵀ` (E the owned-lane
embedding), which IS symmetric: dot test 1.4e-14, owned cotangent equal to dense to 1.1e-15,
tangent equal to dense to 1.5e-15, forward untouched. The existing sharded gradient gate
could not see this: its parameter gradients reach the SSH solve through one step of a
mean-SST loss, with a 5e-3 tolerance on `a_ver`.

The general rule: a derivative rule that asserts a symmetry must hold it on the arrays JAX
actually transposes — lanes, padding and halos included — not on the mathematical operator.
Test it with a dot test in lane space, with every lane of both vectors non-zero.

### 2026-09-27 (adjoint foundation, task 3) — a checkpoint name on a custom_jvp output names the wrong copy

`save_names=("ssh_delta",)` on `scan_steps` / `integrate` gives the per-step `jax.checkpoint`
the policy `save_only_these_names` (`fesom_jax/integrate.py:88`), so the reverse sweep can keep
the SSH solution instead of re-running the early-stopped forward CG. With the name on the
caller's copy of the solve output (`checkpoint_name(_ssh_implicit(...))` in `solve_ssh`, as
Task 1 left it), the policy removed the CG under linfs but NOT under zstar: counted in the
jaxpr of the vjp function (pi, 8 steps through `scan_steps`), CG `while` loops were 9 without a
policy and 7 with it under linfs, 9 and 9 under zstar.

The reason is where a custom_jvp's primal comes from under differentiation. JAX does not run
the primal function there; it runs the rule, and the rule computes its own δ
(`fesom_jax/ssh.py:705`). Under zstar the tangent needs that δ again (`dA·δ` =
`stiff_increment_matvec(mesh, dhbar, δ)`), so the residual the reverse pass depends on is the
rule's internal δ, an unnamed `while` output, and the policy recomputes it with the whole CG.
The caller's named copy was saved too, uselessly. Naming it in both places fixed the count but
stored the same `[nod2D]` vector twice per step (two residuals in `saved_residuals`). The name
now sits inside the custom_jvp, in the primal function (`ssh.py:702`) and in the rule
(`ssh.py:715`), and nowhere else: one residual per step, 7 loops in both modes, gradients
bitwise equal. `saved_residuals` labels the saved value "output of reduce_precision" (JAX
inserts one after every remat residual, `jax/_src/ad_checkpoint.py:_insert_reduce_precision`),
not with the name, so a test must identify it by shape and source line, not by label.

Second finding: the gradient is NOT bitwise equal with and without the policy, although both
are deterministic on CPU (a repeat of either is bitwise). They are different compiled programs;
without the policy the reverse program recomputes the early-stopped CG in its own fusion, and
the absolute early-stop threshold turns a round-off difference into an iterate difference of up
to the solver tolerance. The same mechanism already separates remat from no-remat gradients.
Measured on pi, 8 steps, relative norm over all state + params cotangents (job 27735534):
policy vs none 1.4e-15 (linfs) / 3.6e-8 (zstar) through `scan_steps`, 1.3e-10 / 4.7e-7
through `integrate`'s per-step path; remat vs no remat 6.2e-10 / 2.1e-6. So the gate
(`fesom_jax/tests/test_adjoint_save_names.py`) is "the policy moves the gradient by less than
remat on/off does", not equality. A test that compares gradients of two different programs of
this model at 1e-12 is testing the early stop, not the change.

The general rule: to make a remat policy keep a value produced by a custom derivative, name it
where the RULE produces it, and check the count of the expensive primitive in the reverse
program rather than trusting the name.

### 2026-09-27 (adjoint foundation, task 4) — a linearity test between two GPU calls is not a linearity test

`chunked_grad(check_linear=...)` (`fesom_jax/adjoint.py`, `_check_linear`) checks, on the
first reverse chunk of every call (so once per leg of a resumed sweep), that the chunk VJP is a
linear map of its cotangent. `"zero"` (the default, `True`) is one extra chunk VJP with a zero
cotangent whose state and params outputs must be exactly 0: exact on every platform, because a
linear map sends 0 to 0 whatever the rounding, and it catches a derivative rule that adds a
constant. It does not catch a rule that squares its cotangent (0² = 0), so `"full"` also runs
the VJP of the same cotangent again and of twice it, and requires `‖vjp(2c) − 2·vjp(c)‖ ≤
max(1e-9, 10·s)·‖2·vjp(c)‖` per part, with `s` the measured repeat spread. The spread must be
measured: each call re-runs the rematerialised chunk forward, which on a GPU is not
deterministic, so two calls differ even for a perfectly linear VJP; on CPU `s = 0` and scaling
by 2 is exact, so the error is exactly 0 on the pi chunk. Both planted defects are caught by
the mode meant for them (custom_vjp adding 1 → "zero"; squaring → only "full").

The guard runs AFTER the chunk's own VJP, reusing its inputs before they are freed, so "zero"
costs one chunk VJP and "full" three. Found on the way: `chunked_grad` crashed on any params
pytree with an integer leaf once the window had two chunks — `jax.tree.map(jnp.add, ...)` over
the accumulated gradient hits the leaf's `float0` cotangent, which supports no arithmetic
(`TypeError: Called add with a float0 array`). The accumulation now passes `float0` leaves
through (`_add_grads`).

### 2026-09-27 (adjoint foundation, task 5) — the chunk length is part of the program

`ChunkedGrad` now carries `field_trace` (per boundary, `{state leaf: norm}`, from
`adjoint_stab.field_norms`, aligned with `trace`), `state_cot` (d loss / d init_state, on the
host) and `chunked_grad` takes `on_cot(c, cot_state)` (seed at `c = n_chunks` first, then the
boundary after each reverse chunk, down to `c = 0`); `adjoint_stab.amplification_by_field`
turns the field trace into per-field `Amplification`s. A resumed leg does not repeat the
boundaries an earlier leg reported, so its `field_trace` starts with `None` placeholders to stay
aligned with the restored `trace`.

The non-obvious part was the reference for `state_cot`. Against `jax.grad` of the monolithic
24-step pi window (the same √N `scan_steps`), the ONE-chunk sweep agrees to 1.3e-15, but the
four-chunk sweep differs by 8.4e-9 relative, all of it in the `T` cotangent (job 27735668).
That is not a plumbing error: splitting the window changes the compiled programs (each chunk
has its own segmentation), their round-off differs, and the early-stopped SSH solve turns that
into a small difference in the linearisation point. The monolithic gradient itself moves by
8.7e-9 between remat on and off. The existing `k_ver` checks at 1e-12 pass because that
scalar sums many contributions; a full state cotangent does not hide it. So the test demands
1e-12 for one chunk and "within 10× the remat on/off spread" for four.

### 2026-09-27 (adjoint foundation, task 6) — several costs, one forward, parked cotangents

`chunked_grad_multi` (`fesom_jax/adjoint.py`) runs one forward to the host boundaries, seeds K
costs from the same final state, and in the reverse walk puts each chunk's state and inputs on
the device once and applies the cached chunk VJP K times. Between applications the inactive
cotangents and params gradients are parked on the host (`device_get`, `device_put` before use),
so the device holds one cost's working set plus one State. The result equals K separate
`chunked_grad` runs bit for bit on CPU (losses, grads, traces, field traces, state cotangents),
because the arithmetic is the same and a host round trip preserves every bit; strides 1 and 2
agree to 1e-12. Hook contract for callers that walk the cotangents (a burst search):
`on_cot(k, c, cot_state)` once per cost per boundary, boundaries from `c = n_chunks` (the seed)
down to 0, costs ascending within a boundary; the single-cost `chunked_grad` keeps
`on_cot(c, cot_state)`. The linearity guard runs once (first chunk, cost 0).

Two small points. `jax.device_put` of a pytree with `float0` leaves (the cotangent of an integer
state or params leaf) works and returns them unchanged, so the parking needs no special case.
A `ReverseCheckpoint` is refused rather than half-supported: resuming would have to park K
cotangents and K partial gradients per leg, and no caller needs it yet.

### 2026-09-27 (adjoint foundation, task 7) — a set-valued field in a tuple of flags

`AdjointConfig` gained `diag_cuts`, a set of named derivative cut points (`mix.kv_out`,
`mix.av_out` in `fesom_jax/step.py`, right after the Kv/Av halo exchanges and before
`freeze_mixing`). Three things were not obvious.

First, every registry that enumerated `AdjointConfig._fields` assumed each field is a boolean
flag: `AdjointConfig(**{flag: True})` over all fields would have built `diag_cuts=True`. The
registries (`test_adjoint_config.py`, `_tke.py`, `_prod.py`, `examples/04`) now enumerate
`adjoint_stab.FREEZE_FLAGS`, and `test_every_flag_is_covered` also classifies the non-flag
fields explicitly, so a future non-flag field fails loudly instead of being passed `True`.

Second, a NamedTuple has no constructor hook, and `_replace` bypasses constructors anyway, so
validation is a method: `AdjointConfig.validate()` coerces a set/list/tuple to a `frozenset`
(hashable, so the config can be a static argument or a cache key) and rejects unknown names.
`step()` calls it next to `ale_cfg.validate()`; for the default config it returns the same
object, and the empty-set program is jaxpr-identical to `adjoint_cfg=None`. A bare string is
refused (it would otherwise become a set of characters).

Third, a static field was chosen over a trace-time context on purpose: each cut set becomes part
of the caller's `chunk_fn` closure, so `chunked_grad`'s lru-cached executables (keyed by the
closure) cannot reuse a program traced without the cut, and custom-derivative rules that JAX
traces lazily see the same configuration as the primal. `dcut()` also refuses a call-site name
that is not in `KNOWN_CUTS`, even when the cut is off: a misspelled cut point would otherwise
be a cut that can never fire. The pair `{mix.kv_out, mix.av_out}` gives the one-step VJP of
`freeze_mixing` bit for bit (state and params), and the traced program with one cut has exactly
one more `stop_gradient` than the default.

### 2026-09-27 (adjoint foundation, task 8) — linearise somewhere else with a custom_jvp

`adjoint_stab.differentiate_at(fn, args, alt)` returns `fn(*args)` and takes the derivative of
`fn` at `alt`. It is a `jax.custom_jvp`, not a `custom_vjp`, so forward mode keeps working (the
tangent-linear window maps need it); reverse mode is JAX transposing the rule's tangent
`jax.jvp(fn, alt, dargs)`, which is linear in `dargs`, so the JVP and the VJP are exact
transposes of each other by construction (dot test 1e-14 in the tests, and a VJP taken at
`args` instead fails the same test). `fn` is the only `nondiff_argnums` entry and must be a
static callable; every array goes through `args` — the Task 1 lesson (arrays held in
`nondiff_argnums` or in a closure escape their trace under `jit`/`shard_map`) applies here too.
`alt` is a primal argument whose tangent is ignored, so its gradient is exactly zero. Structure,
shape and dtype of `alt` are checked against `args` before the call: a mismatch would otherwise
surface only inside the rule, at differentiation time. With `alt = args` the VJP is bitwise the
plain autodiff one on CPU (the rule's `jvp` at the same point is the same arithmetic). Inside a
`jax.checkpoint`-ed `lax.scan` body the gradient equals the product of Jacobians at the `alt`
points to 1e-14, forward and reverse.

### 2026-09-27 (adjoint foundation, task 9) — adding 0.0 is exact, the program around it is not

`Params.surface_adj` is an optional dict leaf (`heat` W/m² positive INTO the ocean,
`stress_x`/`stress_y` N/m² model frame) applied at one seam in `fesom_jax/step.py`
(`_apply_surface_adj`, called after the ice / no-ice surface branches join, before EOS and the
mixing closures). The model's `heat_flux` is positive for ocean heat LOSS and T is forced only
through `bc_T = -dt·heat_flux/VCPW`, so the seam does `bc_T += dt·heat/VCPW` and
`heat_flux -= heat` (KPP reads the latter); stress goes to `stress_node_surf` (TKE, KPP) and,
averaged over each element's three nodes, to the element stress. `None` traces nothing: the
jaxpr text and the one-step State of both branches have the same sha256 as the parent commit.

The plan asked for "zeros ⇒ values equal (np.array_equal)". That does not hold on CPU, and not
because of the seam: with all-zero adjustments T differs from the `None` run at ~500-650 nodes by
at most 3.6e-15 K (one ulp at 30 °C) and tke at ~9500 values by at most 1.7e-18; every other
field is bitwise. Three algebraically different seam forms (plain add; recomputing `bc_T` from the
adjusted heat flux with the model's own expression; an `optimization_barrier` before the add) give
identical differences, while two equivalent programs WITHOUT a seam (params passed vs closed over)
are bitwise. So the unchanged producers of `bc_T` and of the nodal stress are rounded differently
once their consumer changes: XLA:CPU fuses them into different kernels and LLVM contracts
multiply-adds into FMAs per kernel (there is no XLA:CPU flag to turn contraction off; only
fast-math flags exist). The test therefore bounds the zero-adjustment difference by 16 ulp of
each field's maximum and prints the counts, and the None-path bitwise identity is checked
against the parent commit instead. A positive 200 W/m² box warms the box SST by 0.81 ×
`dt·Q/(VCPW·h₁)` in one step (the rest mixes down), and the gradient of the box-mean SST w.r.t.
`heat` is exactly zero outside the box after one step.

### 2026-09-27 (adjoint foundation, task 10) — the tangent sweep's primal is not the forward's

`fesom_jax/adjoint_check.py` adds the checks a derivative study needs: `dot_test` (several
amplitudes, plain and normalised mismatch), `fd_sweep` + `plateau`, `forward_states` /
`window_jvp` / `window_vjp` (chunked window maps on pinned chunk-entry states),
`power_iteration` in weighted norms (`volume_weights`), and `fdlin`.

Pinning is not a GPU-only concern. On pi (8 steps, 2 chunks of 4, CPU) the primal that the
jitted JVP program computes for chunk 0 differs from the jitted forward program's output by
8.6e-17 relative: `jax.jvp` of a chunk is a different compiled program, and its primal half is
not bit-identical to `jax.jit(chunk_fn)`. A tangent sweep pinned on `forward_states` therefore
differs from the unpinned sweep by 3e-17 (state tangent) and 2e-16 (params tangent), while one
pinned on the sweep's OWN chunk-0 primal is bitwise equal to it
(`fesom_jax/tests/test_adjoint_check.py`, `test_window_jvp_pinned_and_unpinned`). The adjoint
side is exact: `window_vjp` on pinned states is bitwise equal to `chunked_grad`'s own forward,
because both use the same cached `jit(chunk_fn)`. So M and Mᵀ share a trajectory only when the
tangent sweep is told which one; on a GPU the unpinned difference grows with the window.

Three points that were not obvious. (1) `window_vjp` needed no change to `adjoint.py`: a
`ReverseCheckpoint` whose `have_boundaries` is true and whose `load_boundaries` returns the
stored states makes `chunked_grad` skip its forward and walk back over exactly those states
(`_Pinned` in `adjoint_check.py`); the seed of the linear loss `<w, s_end>` is `w` itself. (2) A
`None` tangent and an explicit zero tangent trace different programs; the tests pass explicit
zeros so the state-tangent and params-tangent sweeps share one compiled JVP. (3) The VJP is the
Euclidean transpose; in a weighted norm the adjoint is `W_in⁺ Mᵀ W_out`, and a leaf with no
weight (e.g. everything but `tke` in a TKE-only norm) is outside the input space, so the seed
and every iterate are projected onto it. Measured against the monolithic maps: the 2-chunk
tangent equals `jax.jvp` of the 8-step window bit for bit (no remat on either side); the
2-chunk adjoint differs from the monolithic `jax.vjp` by 4.9e-16 (state) and 1.4e-16 (k_ver),
inside the monolithic remat on/off spread (5.7e-16 / 2.8e-16); the pinned window dot test
(state + params tangent) gives 7e-15..4e-14 at amplitudes 1, 1e-4, 1e-8.

### 2026-09-27 (adjoint foundation, task 11) — a running cost is a carry, and its reference must be the same program

`fesom_jax/adjoint_costs.py` adds volume-weighted box means with the LIVE zstar thickness
(`hnode·areasvol` on wet layers), area-weighted SST/SSH means, the density-threshold MLD on the
live geometry (`mld_field`), and running accumulators: `with_running_costs(step_fn, accs)`
turns `step(state, x)` into a step on `(state, acc)` that adds every accumulator's value
(scalar or `[nod2D]` field) on the post-step state, so `scan_steps` inside a chunk function
sees every step; `init_accumulators`, `terminal(cost)` (a loss on the carry that ignores the
sums) and `running_mean(name, n)` complete it.

The MLD routine returns 0 with `valid=False` where the density threshold is never crossed,
i.e. where the column is mixed to the BOTTOM — the deepest mixing possible is scored as the
shallowest. `mld_field(invalid="column")` (default) puts the column's bottom depth there
(`column_bottom_depth`: the bottom interface of `ale.live_geometry`, in the same z = 0 datum
as the valid values; below the deepest wet mid-layer, where the deepest valid crossing can
lie), `invalid="zero"` is bit-identical to the routine for comparisons with earlier MLD
calibrations.

The test that needed care was "the accumulator equals the manual sum, bitwise"
(`fesom_jax/tests/test_adjoint_costs.py`, CORE2 2013-01-01 restart, two production-physics
steps). Against the manual sum over two SEPARATELY jitted steps it failed: after two steps
the states of the two programs differ by 4e-7 °C in T, and a scan of the same two steps
differs from the unrolled program by 3.1e-6 °C in T, 1.9e-13 relative in the box mean and
1.0e-2 m in the worst MLD node (a crossing moving between levels). A different compiled
program of this model is a different trajectory at round-off level, amplified by the
early-stopped SSH solve. So the bitwise claim is tested inside ONE program (the wrapped step
applied twice next to the manual sum of the same post-step states: equal to the bit), the
scan path against the unrolled one within 10× the spread of an equivalent pair (a scan of the
plain step vs the unrolled program: the scan sums are at 9.6e-14 box / 1.0e-2 m MLD, the
spread 1.9e-13 / 1.0e-2 m), and the wrapped scan's trajectory is bitwise the plain scan's —
the sums ride along without touching the model.

Registering the core2 test file tripped `test_the_cost_split_is_still_worth_having`
(`fesom_jax/tests/test_suite_groups.py`: the cheap `ci` group must hold more files than
`core2`; it was 35 against 35). The model-free half of the Task 10 tests (dot test, FD sweep,
power iteration, fdlin: 5 s on a login node) moved to `test_adjoint_check_unit.py` in `ci`,
where it belongs by cost; the pi window maps stay in `unit`.

### 2026-09-27 (adjoint foundation, task 12) — one chunk program per process, and a tangent program that spent 13 minutes folding constants

`scripts/adjoint/core2_adj.py` is the shared CORE2 adjoint driver (importable + CLI): the
reference model from `configs/core2_full.yaml` of its OWN checkout (resolved from `__file__`;
an import guard refuses any other `fesom_jax`, found with `importlib.util.find_spec` so the
wrong tree's code is never executed), dense on one device, from a hindcast restart or a State
the `states` action saved; costs on named boxes, named tangent directions, and the actions
`fwd grad screen fd tl dot states restartcheck`, each appending JSONL rows with provenance
(git HEAD, job, device, XLA flags, adjoint mode + sorted cuts, ice mode, window, chunk,
stride, direction, h, compile seconds from JAX's own `backend_compile_duration` events, run
seconds). Tests: `scripts/tests/test_core2_adj.py` (two production steps, 1-step chunks).

What had to be designed rather than written:

- ONE `chunk_fn` per model (`_make_chunk_fn`, core2_adj.py): everything that changes between
  windows — the start state, the dates and their forcing, the cost — enters through
  `init_state`, `xs_fn` and `loss_fn`, and the controls are strong float64 host arrays. A second
  window in the same process (new start date, new start state, two costs instead of one)
  compiled nothing: 0 backend compiles, the chunk programs' jit caches still at one entry.
- The carry `(State, acc)` of the running accumulators renames every traced leaf: field traces
  read `0.T`, `1.mld`, not `T` (the first run of the screen test looked up `T`).
- `xs_fn` rolls the JRA reader across a year boundary per DATE (`reopen_year`), so windows may
  start anywhere; the chunk count must divide the window (a shorter last chunk would be a
  second compiled program), which `build_model` enforces.
- A resumable sweep (`DiskCheckpoint`, a `ReverseCheckpoint` on disk; files written to a
  temporary name and renamed, nothing overwritten): with a zero budget a 2-chunk window takes 5
  legs (forward@0, @1, @2, reverse@0, done) and ends bit-identical to the uninterrupted sweep.

The tangent program of one CORE2 step took **761 s to compile** on a CPU node (forward 63 s,
its VJP 118 s), all of it in XLA's constant-folding pass: `slow_operation_alarm` reported
`scatter-add f64[126858,48]` of broadcast operands with the mesh's constant index arrays
(`jit(tl)/jvp()/while/body/closed_call`) at > 32 s each — zero tangents of mesh-only terms,
instantiated inside the loop, and the mesh closed over as constants. The pass is only an
optimisation here: with `compiler_options={"xla_disable_hlo_passes": "constant_folding"}` the
same program compiles in **27 s** and runs one step in 17.9 s against 17.1-19.2 s (probe jobs
27737173, 27737293). `adjoint_check.window_jvp` takes that as an optional `compiler_options`
(`NO_CONSTANT_FOLDING`; default None = the unchanged program, its own jit-cache entry); the
driver uses it for `tl`/`dot` (`--tl-constant-folding` restores the old compile).

Different compiled programs of the all-on model are not "round-off apart" after even one step.
The tangent program's primal against the forward chunk program, one step from 2013-01-01: ice
skin temperature 1.06 K apart at one node, S 1.6e-3 psu and a_ice 1.6e-4 at the same node, and
then the SSH solve spreads it everywhere (d_eta 6e-6 m at all nodes, `ssh_rhs` 7.5e-4 relative)
— a switch in the ice thermodynamics flipped by round-off. Pinning fixes the chunk ENTRY
states, not the trajectory inside a chunk, where each program linearises about its own. The
2-step dot test therefore holds `rel_norm` (divided by `‖Mx‖·‖y‖`) at 1e-19..5e-19, but the
plain relative mismatch along `ln_tke_c_k` is 1.3e-8 with the no-folding tangent program
(the TL-vs-adjoint `dJ` along a T point inside the box agrees to < 1e-9; FD along it agrees
with the adjoint to 2.1e-8 at h = 0.1 K). The test bounds `rel_norm` ≤ 1e-9 and the plain
mismatch only ≤ 1e-6: a wrong transpose is O(1).

### 2026-09-27 (TKE adjoint, task A2) — cut points inside the column core; a masked cut must not be a `select`

Twelve named derivative cuts now sit inside the classical-TKE column core
(`fesom_jax/cvmix_tke.py`, `integrate_tke_column(..., cuts=frozenset())` and `mixing_length`),
registered in `adjoint_stab.KNOWN_CUTS` and passed down from `step()` as
`AdjointConfig.diag_cuts` (`step.py` → `tke.mixing_tke(cuts=...)` → the core): `tke.km_e` (√tke in
KappaM), `tke.ml_e` / `tke.ml_n2` (√tke / N² in the unconstrained length), `tke.shear` / `tke.n2`
(S² / N² in production resp. buoyancy AND in Ri), `tke.pr`, `tke.prod`, `tke.buoy`, `tke.diss`,
`tke.ke_diff`, `tke.surf`, and `tke.deep` (every output below 500 m, a negative control). The
convective-adjustment increment and the carried tke already have flags (`freeze_convection`,
`freeze_tke_state`); they are documented in the `KNOWN_CUTS` docstring instead of being given a
second name.

- `dcut` now also accepts a plain set of names, so the column core (which has no
  `AdjointConfig`) calls the same helper; an unknown name passed straight to the core raises.
- A cut restricted to a mask (`tke.deep`) is `adjoint_stab.dcut_where`: a `custom_jvp` whose
  primal output is `x` itself and whose tangent is `where(mask, 0, dx)`. The obvious
  `where(mask, stop_gradient(x), x)` is a `select` in the forward program; it is value-identical,
  but after the task-9 lesson (a changed consumer changes XLA:CPU's FMA grouping upstream) a
  forward-only identity should not rely on the simplifier removing `select(p, x, x)`. The mask is
  built lazily (only when the cut is active) and once.
- "Empty set ⇒ identical jaxpr" needs a reference that predates the change. The tests pin the
  sha256 of the jaxpr text of the column core (with and without diagnostics) and of
  `mixing_tke` on pi, computed at the parent commit cd2ba05 by the same functions
  (`fesom_jax/tests/test_tke_cuts.py` `PINNED`, `test_tke_cuts_pi.py` `PINNED_PI`, jax 0.10.1).
  All three matched on the first try.
- Effect table (column VJP, synthetic columns, all ten differentiable inputs): each cut changes
  the cotangent of the inputs it acts on, and the cuts that sever an input's only path zero it
  exactly (`tke.surf` → forc, cd; `tke.diss` → c_eps; `tke.ke_diff` → alpha; `tke.shear` → S²;
  `tke.ml_n2` + `tke.n2` → N²). One table entry was wrong in the first draft and the test caught
  it: `tke.km_e` does NOT change d/dc_k — c_k multiplies √tke, so cutting √tke's derivative
  leaves c_k's own partial untouched.
- On the CORE2 step the full `tke.*` set adds exactly 12 `stop_gradient` (11 cut sites + the
  thickness input of the depth mask) and 3 `custom_jvp_call`: the count is asserted, so a cut
  site that falls off the model path fails a test instead of silently cutting nothing.
- On the CORE2 one-step VJP `tke.km_e` changes the state cotangent (1.6e-1 relative) but leaves
  the params cotangent exactly unchanged: c_k multiplies √tke, the cut removes only the path to
  the incoming tke, and within one step no parameter reaches the incoming tke. `tke.deep`
  changes both (9.0e-1 / 2.4e-1).
- Suite groups: `test_suite_groups.py` requires more `ci` files than `core2` files, and the
  new core2 file made them equal (36/36). The column-core file (`test_tke_cuts.py`, mesh-free)
  therefore goes to `ci` — 22 s on 2 pinned cores including the task-A3 regime tests, once
  their one-hot JVPs are vmapped into one compiled program (10 s of eager JVPs before) — and
  the pi-mesh driver tests to a separate
  `unit` file `test_tke_cuts_pi.py`.

### 2026-09-27 (TKE adjoint, task A3 library part) — the model's own column inputs; regime labels must not use `==` on a recomputed value

`tke.tke_column_inputs(mesh, uv, bvfreq, tke, stress_node_surf, hnode, *, Z3d)` is the
column-input assembly factored out of `mixing_tke` (`fesom_jax/tke.py`), and `mixing_tke` itself
calls it; `tke.COLUMN_INPUTS` names the keys that are the core's positional inputs, so a
diagnostic runs `integrate_tke_column(*(d[k] for k in COLUMN_INPUTS), ...)` on exactly the
model's inputs instead of a re-implemented assembly. Moving the code into a function adds no
equation: the jaxpr of `mixing_tke` on pi keeps the sha256 pinned at the parent commit, and the
core on these inputs reproduces `mixing_tke`'s `tke_new` bitwise.

`cvmix_tke.tke_regimes(...)` (same signature as the core, inputs `stop_gradient`-ed) logs per
interface: tke, tke − tke_min, the floor flag, the mixing-length regime (`REGIMES` = free,
wall_top, wall_other, floor), the analytic dKm/dtke, S², N², Ri, Pr, and the stiffness
F = dt·dKm/dtke·|S² − N²/Pr|.

- The floor flag comes from the core's own `Tbck` diagnostic (`tke_new − tke_solve > 0` ⇔ the
  floor binds), and is checked independently against a run with `tke_min = −inf` (which returns
  the pre-floor solve).
- ⚠️ The first version labelled a cell `free` by `mxl == mxl0` with `mxl0 = √2·√tke/N`
  recomputed in the logger. Eagerly that was exact; under `jax.jit` about half of the free cells
  became `wall_other` and their analytic derivative came out exactly 0.5× the Jacobian (the
  wall formula c_k·mxl/(2√tke) evaluated at mxl = mxl0 is half of √2·c_k/N). XLA evaluates the
  recomputed x/√y differently from the copy inside the scans (by an ulp), so a bitwise equality
  between two copies of the same expression in one jitted program is not reliable. `free` now
  means |mxl − mxl0| ≤ 1e-13·mxl0 (a wall bound that close is a tie whose label does not matter).
  Exact comparisons against values the core itself selected (`mxl == mxl_min`, `mxl == dzw[0]`)
  are safe: `max`/`min`/`where` copy bits.
- Measured on the synthetic columns (`fesom_jax/tests/test_tke_cuts.py`): analytic dKm/dtke vs
  the Jacobian diagonal (one-hot JVPs) max relative error free 3.4e-16 (n = 96), wall_top 1.2e-16
  (n = 3), wall_other 2.2e-16 (n = 58), floor 2.1e-16 (n = 19), 0 at the KappaM cap (n = 8). The
  off-diagonal term of a wall_other length that inherits the upper neighbour's free length,
  ∂KappaM[2]/∂tke[1] = c_k·√tke[2]·√2/(2·N[1]·√tke[1]), matches to 2e-16 and is LARGER than the
  diagonal there (69.9 vs 57.6): the diagonal alone is not the whole one-step tke self-coupling.

### 2026-09-27 (TKE adjoint, derivative-only forms) — keep a value, swap its derivative: straight-through, not increment

`adjoint_stab.freeze_increment(base, out)` (`fesom_jax/adjoint_stab.py:513`) — the operator behind
`freeze_convection` (`pp.mo_convect(freeze_increment=True)`, `fesom_jax/pp.py:147`, used by the
TKE, KPP and PP drivers) — was written in the increment form `base + stop_gradient(out − base)`.
Its derivative is right (d base), but its value is `out` only when `out − base` is exact: for
`base = 0.03046625406612638`, `out = 0.3` the round trip returns `out` off by one ulp. It is now
the straight-through form `stop_gradient(out) + (base − stop_gradient(base))`: the forward is
`out + 0.0`, exact for every finite `base` (only a `−0.0` in `out` becomes `+0.0`), and the
derivative is the same d base. It was never visibly wrong in the model because at the configured
bump `INSTABMIX_KV = 0.1` the round trip happens to be exact for every coefficient below it (no
failure in 2·10⁶ random bases), which is exactly why a planted case is needed: the unit tests raise
the bump to 0.3 by monkeypatch and pick bases whose increment rounds (the old form is off at every
bumped cell; the new one is bitwise), and the closure-level (pi) and one-step CORE2 VJPs under
`freeze_convection` are bitwise the old form's. The same rule holds for every derivative-only
setting still to come (FCT "differentiate as unlimited", mask-based cuts): write the value first
under `stop_gradient` and add the zero-valued derivative carrier `(base − sg(base))`.

### 2026-09-27 (TKE adjoint, task A3 driver part) — the step's own column inputs: record them inside the step, compare inside one program

`scripts/adjoint/tke_diag.py:110` `step_tke_inputs(model, state, x)` returns the inputs the TKE
column core gets in a CORE2 all-on step (zstar + TKE + GM + mEVP, prescribed ice, 2013-01-01
restart) by running `step.step` itself with a stand-in `tke` module (`:46`) whose `mixing_tke`
records `tke_column_inputs(...)` of exactly the arguments the step passes and then calls the real
one. Two versions were measured before this one stuck (CPU, job 27737886):
* Aborting the step at the mixing call (raise from the stand-in, catch in the jitted function)
  gives a SHORTER program; its `forc_tke_surf` differs from the full step's at 4 nodes by one ulp —
  what XLA fuses depends on what comes after, so "the same ops up to here" is not the same bits.
* The full jitted step (plain `jax.jit(step)`, or the recording one) and the driver's chunk
  program (the same step inside `scan_steps` with remat) differ in `tke_new` at 11 914 of
  6 089 184 interfaces by at most 5.0e-16 (max tke 4.6e-2); the remat and no-remat chunk
  programs agree bitwise with each other. The column core on the recorded inputs reproduces the
  RECORDING step's `tke_new` bitwise, and the recording step's State equals a plain jitted step's
  bitwise, so the inputs are exact; the comparison with the chunk program is round-off
  (bounded at 1e-12 of the field maximum in the test).
Rule: "bitwise" is a property of one compiled program. Get the diagnostic quantity out of the
program whose output you compare with, and state the cross-program spread as a measurement.
An eager (un-jitted) core differs from the jitted one at 4.7e-15 relative for the same reason.
The negative control needed care too: the forcing of the NEXT step is identical to this step's
(JRA55-do is 3-hourly and held within the interval), so the planted error uses a step 6 h later.

### 2026-09-27 (TKE adjoint, task A4) — the diagnosis driver; the surface `uvnode` does carry a cotangent

`scripts/adjoint/tke_diag.py` adds `screen` (terminal seed, per-field growth, column-norm maps of
the cotangent of tke/T/S/uv/eta_n), `svd` (power iteration on pinned States, `tke` or `prog`
norm, seeded in a box, top cells logged with their tke regime), `cuts` (singles, then pairs
among ≤ 4 terms that moved σ₁ by > 10 %, all on the exact model's pinned States), `column` and
`fdlin`, all on the shared driver's model and JSONL provenance.
* The one-step tke → tke_new map is block-diagonal by column (tke enters a step only through its
  own column core), so the full model's column blocks of ANY set of columns come from nl
  tangent-linear steps, one per level, seeded at every column at once (`full_column_blocks`,
  `:551`); against `jax.jacfwd` of the core on the recorded inputs they agree to ≤ 1e-12.
* The premise "the incoming `uvnode` cotangent is identically zero" holds only below the surface:
  the forced step's bulk formulae and ice-ocean stress read the previous step's surface current
  `state.uvnode[:, 0]`, so a one-step VJP has a small, real surface `uvnode` cotangent (≈ 5e-14
  per entry for the box-T cost, 253 716 nonzero entries). Norms and maps still use `uv`.
* A setting that cuts the whole map (e.g. `freeze_tke_state` in a tke-only norm) makes `M v = 0`
  exactly; the power iteration then cannot normalise `Mᵀ W M v` and raises, which `run_svd`
  (`:450`) records as σ = 0 ("zero map") instead of failing the sweep.
* A cut that acts only through interior rows is invisible where the floor `max(tke_solve,
  tke_min)` binds (zero derivative): the column negative control first picked shallow columns
  with tke > 10 tke_min at the START of the step only and saw a `tke.diss` cut change nothing
  (1e-16); it now requires tke above the floor before and after the step.
* The CPU forward is deterministic but NOT smooth at small perturbations — most likely because
  the SSH solve stops at a relative residual (`soltol = 1e-5`, `fesom_jax/ssh.py:513`), so its
  iteration count, and the solution, jumps with the perturbation. On the 2-step window the FD error along the leading tke
  vector grows as 1/h (1.7e-2 at h = 1e-4, 3.9e-3 at 1e-6, 0.37 at 1e-8) and along a single-cell
  1 K T perturbation in the global prognostic norm it is 23 at h = 1e-4; in a norm on the
  perturbed column alone the same direction matches to 7e-8. `run_fdlin` therefore measures a
  CPU "roughness" floor, the part of a central difference at h₀ = min(h)/100 the tangent does not
  explain (the GPU floor is a repeat, as before), and marks the rows it explains
  "noise-limited" — it accounts for 94-99 % of the tke-vector errors at h ≤ 1e-6 (3.6e-3 of
  3.9e-3, 0.364 of 0.365), while the own-column T rows stay "linear" (floor 1e-8 of 7e-8). A first
  version took the raw half-difference at h₀ and so called its own linear part noise.

### 2026-09-27 (TKE adjoint, task A1) — the 2013 two-day baseline: a burst at lags beyond a day, and repeats that agree until it

Exact adjoint (prescribed ice), CORE2 all-on, 2-day window from the 2013-01-01 hindcast restart,
box-mean T seed (50-60N 40-20W 0-500 m), 3-h chunks, one A100 (job 27738864,
`tke_diag.py screen --repeats 3 --also long_window`). Per-step growth of the state-cotangent
norm, three repeats: overall (end/seed)^(1/96) 1.104 / 1.083 / 1.165 (×1.3e4 / ×2.2e3 / ×2.4e6
over two days), median of the 16 chunk rates 1.023 / 1.017 / 1.027, log-spread 0.15 / 0.14 /
0.31, worst 4-chunk stretch 1.37 / 1.36 / 1.70. `long_window()`: overall 1.005, median 1.004,
clean. The chunk rates of the three repeats agree to 3-4 digits over the first 15-24 h of lag
(≈ 1.0 per step) and separate after it, where all the growth sits (chunk rates 1.2-2.2): the
reverse sweep reads the same GPU forward differently each time (the losses differ at 4e-11
relative), and the loop amplifies that difference only in the bursts. The median of the chunk
rates (≈ 1.02) hides this entirely: judge a window by the overall rate and the worst stretch,
never by the median alone. The 1960-seed figure (1.21-1.55 overall) is a different state and
season; 2013-01 grows less but just as irregularly.

### 2026-09-27 (TKE adjoint, task A5) — the stage-1 experiments: attribute on the screens, not on the tke norm

`scripts/adjoint/tke_diag.py` gained the actions `locate` (scan → sites → cuts in one set of
compiled programs), `sites`, `colcensus`, the `ts` norm, `--ssh-tol`, `--also 'setting*k,=setting'`
and `--stride`; tables and figures in `tke_diag_summary.py` / `plot_tke_diag.py`. What was not
obvious:

* **The decisive attribution came from screens with single cuts** (2 repeats each, 2-day window,
  job 27743266), not from power iteration: `tke.pr`, `tke.n2` and `mix.kv_out` each take the
  reverse pass from 1.112 [1.083, 1.165] per step to 1.005 (as `freeze_mixing`); every other cut
  stays inside the exact spread. The loop is N² → Ri → Pr → KappaH → T, S → N².
* **The tke-norm leading vector is a different mechanism.** Seeded everywhere, the 6-h power
  iteration always finds the first interior interface of a fresh, strongly stratified surface
  layer (tke at the floor, free mixing length) feeding the surface interface through the TKE
  diffusivity (σ₁ 1.6e3-9.1e3 per 6 h). The screens never excite it (`freeze_tke_state`, which
  removes it, leaves them unchanged). A norm picks a mode; check that the mode is the one the
  gradient suffers from.
* **The `prog` norm grows at the quiet control too** (1-step σ₁ 10-12, 6 h up to 66): the fast
  barotropic `uv`/`eta_n` response. `ts` (T and S only) isolates the tracer loop.
* **Pinned maps on 1-step chunks cost 8 s per tangent+adjoint step** on the A100, 3-4× the plan's
  estimate: every chunk call moves a 2 GB pinned State between host and device. A 1-day power
  iteration (6-10 iterations) takes 40-60 min; the first `locate` job ran into its 11-h limit.
* **The column census is cheap and global**: ∂tke_new/∂tke_old of every column at once by one
  tangent per level (the core is block-diagonal by column; `column_jacobians_all`), then the
  spectral radius per column: 2.6-4.3 % of the columns are unstable at any time; `tke.km_e`
  stabilises 93-99 % of them.
* **fdlin**: a one-step tke → tke map does not read the step's SSH solve, so `--ssh-tol` changes
  nothing there (identical rows); for T/S vectors in near-neutral deep cells the linear range is
  ≈ 1e-10 in the volume-mean norm (≈ 4e-8 K). `switch_distances` knows only the tke switches and
  the State's own `bvfreq` tangent (a T/S seed reaches it a step later), so it reports no bound
  for a one-step T/S map.
* **Job plumbing**: a GPU job without `--mem` gets 1.9 GB (one CPU's default) — fixed with
  `scontrol update ... MinMemoryNode` before the jobs started; an argparse value that starts with
  `-` needs `--box-bounds=-67.9,...` (two CPU jobs died on it); screen maps stored as float32
  overflow above 3.4e38 on 10-day exact windows (now float64); with the GPU account's fairshare
  at 0, pending GPU jobs start only by backfill, so short time limits matter.

### 2026-09-27 (TKE adjoint, task A6) — the stage-1 report: a loop in the Prandtl number, a recursion in the TKE diffusivity

`docs/ADJOINT_TKE.md` (with `docs/figures/adjoint_tke/`) records the diagnosis. What a later reader
would not guess:

* **Two instabilities, two norms.** The gradient-destroying growth (screens seeded by a box-mean T
  cost) is the Prandtl loop N² → Pr → KappaH → T, S → N²: `tke.pr` alone takes the 2-day rate from
  1.112 [1.083, 1.165] to 1.005 per step, and at its fastest site (the Tyrrhenian Sea, 600-2000 m,
  N² within ±1e-6) the one-step T/S σ₁ from 24.2 to 3.85. The tke-norm leading mode is a
  different, TKE-internal recursion in fresh surface lenses (the first interface's tke → KappaM →
  TKE diffusivity → surface tke flux); `tke.ke_diff` removes it (×1.3e-4 in 6 h at Hudson Bay) but
  it does not drive the screens (`freeze_tke_state` leaves them unchanged).
* **Where the Prandtl loop grows, no finite difference can follow it.** One step: FD → TL to 1e-4
  at h = 1e-11 (≈ 4e-8 K). Six hours: the tangent predicts ×5390, the nonlinear map follows at no
  h, because near-neutral cells cross the convective switch within h = 5e-14 and the forward is
  rough at that scale even with a 1e-12 SSH solve. Cutting the Prandtl derivative is therefore not
  a loss of real sensitivity at resolvable perturbations.
* **For a parametric-only adjoint** the census answers the question in minutes: the kept TKE
  recursion is stable where the Prandtl loop grows (Tyrrhenian ρ ≤ 1.00) but unstable in 2.6-4.3 %
  of the columns, including 54 columns of the cost box on 1 January (ρ ≤ 1.55); partial cuts move
  the 2-day TKE-constant gradients by 50-500 % (c_k, c_eps, cd) and ≤ 15 % (α), so its bias will be
  O(1).
* **The A100-40 development nodes cannot run the CORE2 reverse step**: a single-step chunk asks for
  25.6 GB in `jit_bwd` beyond the rest of the pool (34 GB at the default 0.85 fraction), and a 0.97
  fraction leaves no room to load the CUDA modules.

### 2026-09-27 (adjoint foundation, task 13) — on the GPU the all-on model is not one trajectory, so the chunk length is part of every dot test

Task 13 measured the Phase-0 toolkit on an A100 (`scripts/adjoint/p0_acceptance.py`: `dot`,
`guard`, `timing`, `vjprep`; numbers and job ids in `docs/ADJOINT_API.md`, "Measured on the
A100") and wrote the shared 2013 States (`core2_adj.py states`, 16 GB,
`/work/ab0995/a270088/fesom_jax_dev/states_2013/`).

What was not obvious:

- **Round-off flips switches within a step or two, in one and the same program.** A forward
  chunk program run twice over one day from the same State differs by Kv/Av = 0.1 m²/s (the
  convective value) at ~7600 points, by 3.9 K in the ice skin temperature (the warm start of the
  ice surface-temperature solve, at nodes of almost closed ice) and by 1e4 in the EVP stresses.
  The tangent program's primal is no further from the forward than that. "Different compiled
  programs differ by round-off" is false for this model on a GPU after one step.
- **So the dot test has to be read against the chunk length.** With every step pinned (1-step
  chunks) the tangent and adjoint agree to ≤ 5.8e-9 (plain relative, every direction and
  preset), which rules out a transposition error. With 48-step chunks along `ln_tke_c_k` under
  `exact()` they disagree at O(1) — and so does the tangent program with ITSELF on the same pins
  (0.95-50 of its norm). The measured spread of each side, not a fixed tolerance, is the scale.
- **`rel_norm` hides everything on a CORE2 State.** `‖Mx‖` is dominated by `ssh_rhs` and the EVP
  stresses (units, not physics), so `|lhs − rhs|/(‖Mx‖·‖y‖)` was ≤ 3.3e-10 even where the plain
  mismatch was 1.07. The acceptance script also reports `rel_abs = |lhs − rhs| / Σ|y_i (Mx)_i|`.
- **A "full" linearity guard needs a stable spread, and the GPU does not give one.** The same
  48-step chunk VJP repeated to 1.8e-7 in one pair of calls and 4.5e-6 in another; one 1-day
  `long_window()` sweep raised a false alarm (scaling error 4.5e-6 > 10 × 1.8e-7). Under
  `exact()` the repeat spread is O(1) and the check is void. With 1-step chunks the spread is
  ~3e-12 and the check means something. `"zero"` stayed exact everywhere.
- **The exact 1-day TKE gradient is not reproducible on the GPU**: `dJ/d ln_tke_c_k` from five
  sweeps +4.4e-4, −7.1e-5, −6.9e-5, +1.0e-4, −6.5e-5. `long_window()` repeats to 2e-10.
- **The remat policy does not pay on the A100**: `save_names=("ssh_delta",)` saves 1.3-2.0 % of
  the reverse time (timing noise ~1 %), no memory cost; below the 5 % bar, default stays off.
- **Measurement cost**: the 1-step-chunk dot test of one day costs ~30 min per (direction,
  repeat) on the A100, mostly host work (a 1.93 GB State `device_put`/`device_get` per step and
  the per-field comparison); the 48-step one ~5 min. The tangent chunk program compiles in ~30 s
  on the A100 with `NO_CONSTANT_FOLDING`, the chunk VJP in ~100-180 s.
- The restart check on a GPU compares a restarted day with the continuous run against the spread
  of repeated restarted days. With 3 repeats the surface speed of the restarted day exceeded that
  spread by 1.4e-5 relative (a tie at one node) and the strict `<=` reported a failure:
  with 5 repeats the surface speed was well inside but the column-minimum N² exceeded its spread
  by 3 %. The one-day spread of a restarted day is itself a random sample of switch flips, so the
  verdict is "differences of the size of the repeat spread" (they are, for every field, within a
  factor 1.03), and the restart path is bitwise on a CPU.

### 2026-09-27 (adjoint foundation, summary) — Phase 0 before and after

Phase 0 (branch `adjoint-foundation`, tasks 0-14) made the tangent-linear model exact and added
the tools to check a derivative before trusting it; `docs/ADJOINT_API.md` ("Additions of
2026-09") is the reference. Before and after:

| quantity | before | after |
|---|---|---|
| one-step dot test, amplitude 1e-8, pi (linfs) | 7.6e-3 | 4.3e-14 |
| one-step dot test, amplitude 1e-8, CORE2 all-on (zstar, 3rd step) | 3.4e-2 | 3.1e-12 |
| sharded SSH solve, lane dot test (2/4 devices) | 3.7e-3 | 4e-14 |
| sharded owner cotangents next to partition boundaries (one solve) | 48-63 % wrong | exact to 1e-15 |
| 1-day window dot test on the A100, every step pinned, worst over presets/directions | — | 5.8e-9 |
| reverse s/step on the A100, CORE2, 48-step chunks (1 day / 10 days) | 1.209 / 1.209 (no policy) | 1.193 / 1.185 (`save_names=("ssh_delta",)`) |
| device peak, same runs | 49.68 GB | 49.63 GB |
| forward s/step on the A100 (same runs) | 0.292 / 0.271 | 0.284 / 0.270 |
| CORE2 tangent-chunk compile (CPU, one step) | 761 s | 27 s (`NO_CONSTANT_FOLDING`) |

The policy row is not a recommendation (below the 5 % bar; the default stays off). The
forward of every default program is bit-for-bit the old one; the SSH tangent is the only
intended change of a default program.

What carries over to the tracks that build on it: pin the chunk entries AND keep chunks short
when a dot test must isolate the transpose on a GPU; read the plain relative mismatch next to
`rel_norm`; use `check_linear="zero"` on the GPU and `"full"` only with 1-step chunks or on a
CPU; expect the `exact()` adjoint of the all-on model to differ between identical GPU runs
already over one day, and repeat any number that matters.

### 2026-09-27 (F4) — finite differences of an MLD cost carry a bias that does not shrink with h

`scripts/calib/tke_lbfgs.py` calibrates the four TKE constants against the window-mean
density-threshold MLD (conditioned controls u, host-summed chunked gradients per window). Its
FD test on a 2-step CORE2 window first asked for 1e-3 agreement at h = 1e-2..1e-4 and failed on
c_k alone: 1.8e-2, 2.1e-3, 4.9e-3 — not converging. A probe (job 27738136; eight step sizes,
every forward's MLD field kept) separated the causes:

- The MLD field has **jumps**, not only kinks: `obs_compare.mld_density_threshold` takes the
  FIRST level below 10 m whose density excess crosses 0 (`argmax(crossed)`), so a shallower level
  that starts to cross moves the MLD by up to a layer; and a column that becomes fully mixed
  goes from its deepest crossing (at most the deepest wet MID-layer depth) to
  `column_bottom_depth` (the bottom INTERFACE) in the default `invalid="column"` mode — a jump
  of half the bottom layer, smaller than `"zero"`'s whole column but not zero. At h = 3e-2 five
  columns jumped by up to 17.5 m. A jump inside [u − h, u + h] adds O(jump/h) to one FD value
  with probability O(h): an O(1) bias that no step size removes.
- Replacing the jumping columns (|ΔMLD| > 1 m) by their midpoint brings c_k's FD to 3e-4 of the
  adjoint at h = 3e-3; the other three constants agree to ≤ 1e-4 for h in [1e-5, 1e-3]; c_k at
  h = 1e-5 is off by 18 % with no metre-scale jump left (sub-metre ones remain).
- A smooth functional of the same model, controls and compiled programs (terminal area-mean
  SST) agrees to ≤ 1e-5 at h = 3e-4 for all four constants, so the adjoint and the u chain rule
  are right; what disagrees is the cost's own differentiability.

So the test bounds the MLD-cost FD at 5e-3 (h = 1e-3, 3e-4) and adds the strict SST check at
1e-4; a planted chain-rule error (gradient in ln p instead of u, factor 1/ln 2) is rejected by
both. For F5's window-length check this means an MLD-cost FD "plateau" can be a jump artefact:
compare against the smooth-functional FD and count jumping columns before calling a constant's
gradient wrong.

The other half of the task was keeping ONE compiled program across windows and iterations:
every window-specific input (State, dates, WOA month target, weights) goes in through
`init_state` / `xs_fn` / a loss closure that calls two process-wide jitted functions (cell map,
misfit) with the window's arrays as ARGUMENTS. Two windows × two L-BFGS iterations on CPU: the
first window compiles 83 programs (182 s: chunk forward + VJP + the small eager ones), the other
three compile nothing (`n_compiles` = 0 in `windows.jsonl`); the linearity guard runs `"full"`
on each window's first evaluation (≈ 2× the 61 s gradient) and is off afterwards. The twin at
its truth gives a data term of exactly 0.0 and a data gradient of exactly 0 because the targets
are made by the SAME jitted forward and cell map as the evaluation (a separately compiled
mapping would not guarantee a bitwise zero).

### 2026-09-27 (adjoint foundation, follow-up) — the fill value of an invalid MLD is part of the cost's smoothness

Task 11 filled columns mixed to the bottom (`valid=False`) with the depth of the column's bottom
INTERFACE. The threshold routine can never return that depth: `obs_compare.
mld_density_threshold` (`fesom_jax/obs_compare.py:249-265`) takes `kc` = the shallowest WET level
below `ref_depth` whose σ-excess is `>= 0` and interpolates between the MID-layer depths
`Z_3d_n[kc-1]` and `Z_3d_n[kc]` with a weight clipped to [0, 1], so a valid MLD is at most
`-Z_3d_n[kd]`, `kd = nlevels_nod2D - 2` (the last True of `node_layer_mask`), and tends to it as
the excess at `kd` falls to 0⁺. The old fill therefore made the MLD jump by half the bottom layer
(`hnode[kd]/2`, hundreds of metres at depth) the moment a column became fully mixed, and the
calibration track measured it as an O(1) finite-difference bias for `tke_c_k`. The fill is now
`deepest_wet_mid_depth` = `-Z_3d_n[kd]` from `ale.live_geometry`, the same array the routine
interpolates on (`fesom_jax/adjoint_costs.py`, `mld_field`); `invalid="zero"` stays bitwise the
routine. It removes this one jump only: an excess that is non-monotone in depth (the last
crossing disappearing at a shallower level) and the crossing hopping between levels still jump —
those belong to the threshold criterion.

The test (`fesom_jax/tests/test_adjoint_costs.py`, the continuity sweep) builds one CORE2 column
that is uniform except for the salinity of its deepest wet layer, finds by bisection the salinity
offset `s0` where the σ-excess there crosses 0, and sweeps `(s - s0)/s0` from 0.5 down to 1e-8
and across to -0.5: the gap to the fill value shrinks like `d/(1+d)·Δz` and the invalid side
equals the fill exactly. The same sweep under the old fill must fail the check (the negative
control) and shows the jump equal to `hnode[kd]/2`. σ is referenced to the surface, so the root
is one number for every column; the smallest offset (1e-8, an excess of 3e-10 kg/m³) is still a
thousand ulps of σ.

Also corrected: `adjoint_check` said the cotangent of the incoming `uvnode` is identically zero.
Only below the surface: the forced step's bulk formulae and the ice-ocean stress read the
previous step's surface current `state.uvnode[:, 0]` before the mixing scheme recomputes it (a
one-step box-T VJP on CORE2 gives 2.1e-7 there against 2.6e-4 for `uv`). Norms still use `uv`.

### 2026-09-27 (adjoint foundation, closing) — a tolerance measured from the data can make a check vacuous, so the check must say so

`check_linear="full"` bounds the scaling error by 10 × the measured repeat spread `s` of the
chunk VJP. That is the right tolerance while `s` is small, but on the A100 the all-on `exact()`
adjoint with 48-step chunks repeats only to `s` = 0.06-4.5: the bound then admits any VJP, linear
or not, and the guard "passed" while proving nothing. The result now records `informative`
(every part's `s` ≤ `INFORMATIVE_SPREAD` = 1e-6 relative, `fesom_jax/adjoint.py:264,330`) and
issues a `RuntimeWarning` when it is not; the pass/fail rule is unchanged. General rule: a gate
whose tolerance is derived from a measured noise level must report when that noise level makes
the gate void, or a green result is indistinguishable from no test.

Planting the non-determinism for the test: a Python counter inside a `custom_vjp` backward is
read once, at trace time, and then baked into the compiled VJP, so every call returns the same
value. The test (`fesom_jax/tests/test_adjoint_chunked.py:499,520`) reads the counter through
`jax.experimental.io_callback`, which runs on every call of the compiled program, and scales the
cotangent by `1 + 1e-3·k`: the VJP stays exactly linear in each call (so "zero" passes and the
scaling error stays within 10·s) but differs between calls by ~2e-3, as a non-reproducible GPU
chunk would. Negative control: with the bar raised to 1.0 the same run is reported informative.

### 2026-09-27 (adjoint foundation, closing) — "within the repeat spread" needs a tie margin when the spread is a sample

The restart check compares a restarted day with the continuous run and accepts the difference
if it is within the spread of repeated restarted days. On a GPU that spread is the maximum over
two to four sampled differences, so a restart that is exactly as good as a repeat lands above it
about as often as below: the A100 checks of 2013-07-01 put surface speed at 1.000015 × its spread
(3 repeats, job 27737934) and column-minimum N² at 1.032 × (5 repeats, job 27739111), with every
other field well inside, and the strict `<=` reported `pass: false` (the 5-repeat job exited 1).
`run_restartcheck` now passes a field at ≤ `RESTART_TIE_MARGIN` = 1.05 × the spread
(`scripts/adjoint/core2_adj.py:1275-1289`) and records `tie_margin` and `over_margin` in the row;
a zero spread (CPU) still needs a bitwise match, and a NaN difference never passes
(`not diff <= bound`). `scripts/tests/test_core2_adj.py::test_restartcheck_tie_margin` pins the
two measured ties (pass at 1.05, flagged at 1.0) and a planted field 6 % over (fails).

### 2026-09-28 (TKE adjoint, task A7) — candidate settings: a live fixture needs shear, and the field registry has four copies

The stage-2 candidates are derivative-only `AdjointConfig` fields: `tke_pr_cut` / `tke_pr_mode`
(the Prandtl-number cut: no dPr/dRi where N² < N²*, `inf` = everywhere, or with `"at"` the Pr
derivative taken at `max(N², N²*)`, `fesom_jax/cvmix_tke.py:261`), `tke_kme_tke` /
`tke_kme_scope` / `tke_kme_term` (the near-floor km_e cut in columns whose first interior
interface has `tke_old < tke*`, any mixing-length regime, `cvmix_tke.py:251`) and the flag
`freeze_mixing_state` (the parametric-only adjoint: the column inputs S², N², dzw, dzt and the
surface flux enter the closure as constants, `fesom_jax/tke.py:211`). Non-obvious points:

* **From rest the Prandtl cut is dead.** The CORE2 test fixtures start from PHC with `uv = 0`, so
  S² = 0, Ri = N²/1e-12 is far above the clip band and dPr/dRi = 0 everywhere: a Pr-cut effect
  test on them passes vacuously or fails for the wrong reason. `test_tke_candidates_core2.py`
  seeds a random velocity (and near-floor first interfaces on every second node); the
  forward-identity cases in `test_adjoint_config_tke.py` stay on the old fixture.
* **The `"at"` variant with N²* = inf would make NaN in the backward**: Ri at the regularised point
  is inf, the clip selects the constant branch, but the transposed tangent still multiplies a zero
  cotangent by an infinite coefficient. `validate()` requires a finite N²* for `"at"`
  (`adjoint_stab.py:388`); `+inf` is the plain cut's "everywhere".
* **The ke_diff variant is not bitwise in unflagged columns.** It keeps a second copy of KappaM
  (same arithmetic, same value) for the TKE diffusivity, so the cotangent of KappaM is accumulated
  in two parts; unflagged columns differ from the exact VJP at round-off (the km_e term, one copy,
  is bitwise there).
* **Family 6 does not switch on `freeze_convection`.** The convective switch has no derivative;
  the straight-through bump would give c_k a path through a Kv value the forward overrides
  (instabmix). The stage-1 proxy used it; the flag leaves the adjustment exact.
* **A fourth registry.** Besides the three files the plan names, `test_adjoint_diag_cuts.py::
  test_freeze_flags_and_known_cuts` asserts `FREEZE_FLAGS` = every field but `diag_cuts`; it
  failed on the new non-boolean fields (gate 27751870) and now excludes `TKE_CANDIDATE_FIELDS`.
* **A new core2 file tips `ci > core2`** (`test_suite_groups.py`): the column-core tests went to
  `ci` (`test_tke_candidates.py`), the pi `mixing_tke` tests to `unit`
  (`test_tke_candidates_pi.py`), the CORE2 step to `core2`.

### 2026-09-28 (TKE adjoint, task A8) — the unstable TKE recursion is not a near-floor effect, and a regularised Pr derivative adds growth

Thresholds from the column census and one-step maps (CPU, 2013 States): `tke_diag.py colcensus`
now takes candidate settings and a two-step product `J(t1)·J(t0)` (`scripts/adjoint/
tke_diag.py:1345-1367`), and `prcensus` (`:1431`) measures where the Prandtl derivative lives:
the wet interior interfaces with `1 < 6.6·Ri < 10` and their `G = |∂KappaH/∂N²|` at fixed KappaM.

* **tke\***: the first-interface tke of the columns whose TKE-only recursion is unstable is NOT
  concentrated at the floor — median 4e-6 to 1e-5, 90 % quantile 1.3-1.8e-4 m²/s² (1 Jan,
  2 Jan 12:00, 1 Jul). A near-floor threshold (3e-6) stabilises only 29-43 % of them; the share
  reaches the km_e-everywhere value (92-99 %) only at tke* = 1e-3, which flags 93-97 % of the
  columns. The "near-floor" family-1 idea therefore reduces to the km_e cut almost everywhere.
  The first-interface-only scope stops at 50-73 % and the ke_diff term at 49-71 % while making
  up to 333 stable columns unstable: the column scope and the km_e term are the ones to keep.
* **N²\***: `G` is concentrated at tiny N² (half of it below 1e-12 s⁻², 98-99.6 % below 1e-8)
  where S² is equally tiny. At the Tyrrhenian growth site the one-step T/S σ₁ is 24.2 (exact),
  24.2 / 16.0 / 16.0 / 3.85 / 3.85 / 3.85 for N²* = 1e-11 … 1e-6: N²* = 1e-8 reproduces the full
  cut while touching 0.5-0.7 % of the Pr-live cells.
* **The `"at"` variant (Pr differentiated at max(N², N²*)) is WORSE than exact** at N²* = 1e-10
  and 1e-9 (σ₁ 839 and 118 against 24): moving N² up moves cells with Ri below the clip band
  (dPr/dRi = 0 exactly) INTO the band, where the derivative is 6.6/S² with a tiny S². A
  regularisation of the linearisation point can create derivatives the exact model does not
  have; at 1e-8 it happens to equal the plain cut.
* **Resumable CPU bar runs** (`scripts/adjoint/tke_cbar.py`): every window starts at the same
  instant, so one base forward with its boundaries on disk serves every window and every
  derivative-only setting (bitwise forward); an adjoint run links the boundaries
  (`link_base`, `:243`) and runs only the reverse sweep under a wall-clock budget
  (`DiskCheckpoint`). A 10-day CPU forward is 6.9 s/step.

### 2026-10-06 (TKE adjoint, step C1) — the pr8 burst is one column whose smoothed N² is a cancellation residual

The `tke_pr_cut=1e-8` (pr8) 5-day box-T reverse sweep from 2013-01-01 jumps ×2.7e4 while
reversing forward chunk 7 (2013-01-04 12:00 to 2013-01-05 00:00). Locating it needed no new
reverse sweep: the resumable driver's `reverse_<c>_cot.npz` files are the full carry cotangent
entering the reverse of chunk c, so `reverse_7` (before) against `reverse_6` (after) gives the
site, and one 12-h pinned reverse with one step per chunk, seeded with `reverse_7`, gives the
per-step maps (`runs/tke/c1/c1_burst.py`, 0.34 CPU node-hours).

* **Site:** one column, node 95302 (168.4E 69.9N, East Siberian Sea shelf), 4 layers / 29.6 m,
  ice-covered (a_ice 1, 1.8 m), near freezing, 27 psu over 30.4 psu below 20 m. 96 % of the tke
  cotangent norm is in this column, at interface 2 (9.8 m). The growth is not one step: about
  ×2 per step for 16 consecutive steps (6e-5 → 372 in the column's tke cotangent).
* **The forward there oscillates:** N² at interface 2 swings between 6e-8 and 9e-7 every 3-4
  steps, Ri between 0.3 and 5, Pr between its clip (10) and 2-7, KappaH between 8e-5 and 1.1e-3.
  Interface 1 is unstable (N² ≈ −2e-7, Pr = 1), interface 3 strongly stable (2.7e-3).
* **The diffusion-number hypothesis is wrong for this site:** D = dt·KappaH/Δz² ≤ 0.04 at the
  burst interface, so a "cut the Pr derivative where D > D*" criterion would not touch it.
* **What the TKE sees is a residual:** the raw N² at interface 2 is −8.0e-5 (layer 2 is
  0.062 kg/m³ lighter than layer 1), the patch neighbours' raw values are +8.1e-5, +4.0e-5,
  +4.8e-5, −1.9e-7, −1.9e-5, and the one-sweep area-weighted smoother (`eos.smooth_nod3D`,
  recomputation matches the step's `bvfreq` to 4e-16) returns +3.3e-7: R = |raw|/|smoothed| = 240.
  In the unclipped Prandtl range dKappaH/dN² = −KappaH/N² is taken at the residual, while a
  change of the column's own T/S moves the smoothed N² by a share of the raw value, so the
  one-step loop gain is roughly 2D·(self weight)·R, of order 1-10 instead of 0.05. The stage-1
  Tyrrhenian site shows the same structure (raw ≈ −1e-8, smoothed ±1e-11 to 1e-9, R up to 3e3)
  but below 1e-8, which is why pr8 cured it and not this one.
* **How common:** at that instant 51,616 of 3.7 M wet interior interfaces are masked inversions
  (raw < 0, smoothed > 0), 15,072 of them with Pr unclipped and smoothed N² > 1e-8 (the class
  pr8 keeps); R > 100 at 1,483 interfaces, of which 108 are unclipped with N² > 1e-8.
  (`runs/tke/c1/c1_smooth.py`, `c1_smooth.json`.)
* **Reproducibility:** rerunning the chunk with one step per chunk instead of 24 changes the
  forward by up to 6.5e-3 K / 1.4e-2 psu after 24 steps (where is not yet located), and the
  adjoint ends at norm 379 against the saved 119 — same site and the same order of growth.

Lesson: before choosing the variable of a derivative cut, look at what the closure actually
reads. A smoothed field that is a near-cancellation of large raw values makes any 1/field
derivative large by the cancellation ratio, whatever the field's own size; a threshold on the
smoothed value (pr8) or on a diffusion number cannot see that, the ratio raw/smoothed can.

### 2026-10-06 (TKE adjoint, step C2) — the smoothing-cancellation Prandtl cut, and a raw field the step did not keep

`AdjointConfig.tke_pr_ratio = R*` omits the Prandtl-number derivative where
`|raw N²| > R*·|smoothed N²|` (forward values), joined with the `tke_pr_cut` N²* mask when both
are set. The C1 diagnosis decided the variable: the closure reads the smoothed N², and the cut has
to see how much of it is a cancellation residual.

* The step never kept the raw N²: `eos.compute_pressure_bv` returns only the smoothed field. When
  the option is on, `step.py` calls the same two functions itself (`pressure_bv`, then
  `smooth_nod3D(…, 1)`) and keeps both; off, the original call is traced, so the default program
  is unchanged (pinned jaxpr tests) and the forward is bitwise either way (CORE2 step test). The
  raw field is a per-node function of halo-complete T/S, so unlike the smoothed one it needs no
  halo exchange.
* It flows as a forward value only: `stop_gradient` in the step, `bvfreq_raw` →
  `tke_column_inputs` (`Nsqr_raw`, zeroed where `Nsqr` is) → `integrate_tke_column(n2_raw=…)`.
  The core raises if the ratio cut is on and the raw field is missing, so a caller that forgets
  it cannot silently get the plain pr8 adjoint.
* Limits checked on the column core: R* → ∞ exact, R* → 0 the `tke.pr` cut, the mask acts
  point-wise. On the CORE2 one-step fixture R* = 2 changes the state cotangent by 1.3e-6
  relative on top of N²* = 1e-6.
* Test time: `test_adjoint_config_tke.py`'s CORE2 non-boolean cases build a multi-step TKE
  fixture (~5 min each), so they and `test_tke_candidates_core2.py` do not fit one 30-min job
  together; run them as separate jobs.

### 2026-10-07 (TKE adjoint, step C3) — the ratio cut removes the burst; what is left of the J_T error is not the burst

The bar (`tke_cbar.py`, 2013-01-01, central FDs over h = 3e-3, 1e-2, 3e-2 from the A8 runs) for
`tke_pr_cut=1e-8` joined with `tke_pr_ratio` R* = 3, 10, 100, 2 and 5 days, CPU, 24-step chunks
(`runs/tke/a8/cbar/bar_table_4.json`).

* **The burst is gone.** The 5-day reverse traces of the three R* agree to 3 digits with each
  other and with `pr_all`'s smooth growth (J_T ×2.3 over 8 chunks), where pr8 alone jumps ×2.7e4
  in chunk 7. pr8 alone is off by 1e3-5e4 at 5 d, pr_all by O(1) except J_T alpha.
* **J_MLD passes for every R*** at 5 d: R* = 100 gives c_k 0.2 %, c_eps 0.2 %, cd 3.1 %,
  alpha 0.13 %; the 2-day values are within 0.3 %.
* **J_T passes only c_k** (R* = 100: 1.1 %); c_eps 20 %, cd 14 %, alpha 11 % are outside the
  FD range over h. The J_T FDs have no plateau (spread over h 24 % for c_eps, 11 % for cd) and
  each perturbed run flips 15-33k mixing switches, so the reference itself is uncertain at the
  10-20 % level. The errors fall monotonically as R* grows (c_eps 29 → 24 → 20 %), so the
  cancellation cut is not what costs accuracy.
* **J_T alpha is a separate offset:** ~11 % for every R* and already at 2 d, i.e. present in
  pr8 before any burst, while pr_all gives 0.4 %. Cutting the Prandtl derivative where N² > 1e-8
  as well fixes alpha and breaks everything else, so the offset sits in the kept Prandtl
  derivative of stable, uncancelled cells, not in the cancellation class.
* **Cost:** a 30-min CPU leg reverses one 24-step chunk (~32 s/step, 0.26 node-h), so a 5-day
  gradient is ~10 legs and a 10-day one ~21; the C3 set as first submitted was ~53 node-h, not
  the 7-8 estimated from forward step times. Time a reverse leg before sizing a sweep.

Lesson: a derivative cut aimed at one instability should be judged on the functional it was
meant to save (J_MLD here, which it fixes completely) and checked for side effects separately;
a residual error on another functional that is independent of the cut's parameter and present
before the instability is a different problem, and the FD spread over h says how far the bar
can be trusted to tell. 10-day rows for R* = 100: pending (chains 27935445/6).

### 2026-10-07 (TKE adjoint, step C3 at 10 days) — a second burst class, and what MITgcm's GGL90 reads instead

The 10-day sweeps of `tke_pr_cut=1e-8` + `tke_pr_ratio=100` burst again: J_Tfull ×490 while
reversing chunk 9 (2013-01-05 12:00 to 01-06 00:00) and ×8.6 in chunk 6; J_MLD ×46 in chunk 9,
and its 10-day gradient came out wrong (c_k −0.22 against FD +0.77, c_eps ×58). The 5-day windows
could not see it: their reverse starts at chunk 9 with only the cost seed in it.

* **Site** (column maps from the saved `reverse_10` against `reverse_9`, `runs/tke/c1b`): a
  cluster of neighbouring Norwegian-shelf columns at ~16-17E 69N, 13-15 levels (135-200 m),
  weakly stratified and strongly mixed, full of masked inversions (raw N² < 0 under a positive
  smoothed N², raw mostly −2e-5 to −1e-6) whose ratio R is only 1-30, so no useful R* reaches
  them; Pr flips between its clips there.
* **Attribution in one chunk:** reversing chunk 9 alone from the saved `reverse_10` (one leg per
  variant instead of a full sweep): as before ×490; + `tke.ml_n2` ×645; + `tke.ml_wall` (no
  derivative of wall-bound mixing lengths) ×486; + `tke.kh_floor` (no derivative of KappaH below
  1e-5) ×491; `pr_all` ×1.19. Neither the mixing length nor the missing background is it; the
  Prandtl loop is, at cells both earlier cuts keep.
* **MITgcm's GGL90 for comparison** (its source, and a GGL90 adjoint setup that runs long
  windows with mxlMaxFlag 2-3 in forward and adjoint alike and diffKr = 1e-5):
  (1) GGL90 forms Ri from the local N², so an inverted cell has Ri < 0, Pr = 1 and no Prandtl
  derivative, while FESOM's TKE reads the horizontally smoothed N², which hands an inverted cell a
  positive residual and an unclipped Pr; both burst sites are such cells. (2) GGL90's background
  is a floor, `max(KappaM/Pr, diffKr)`; FESOM's TKE adds none. (3) TAF's "store the previous
  level" in the Blanke-Delecluse scans is bookkeeping for a correct adjoint; `lax.scan` needs none.
* **`AdjointConfig.tke_pr_raw_cut = N²_raw*`** (97054b0): no Prandtl derivative where the raw
  N² < N²_raw*, i.e. GGL90's local-N² behaviour in the derivative only (forward bitwise). With 0:
  chunk 9 ×1.19, the same as `pr_all`, and no further jump over the 10 days.
* **Bar** (`bar_table_5`, the three cuts joined, raw* = 0): J_MLD passes at 5 days (c_k 1.9 %,
  c_eps 0.3 %, cd 5.9 %, alpha 0.3 %) and at 10 days for c_k 4.8 %, cd 4.2 %, alpha 8.0 %. The
  10-day c_eps sensitivity is near zero (FD −0.007 with a 67 % spread over h, adjoint +0.028: an
  absolute miss of 5 % of the c_k gradient). J_T is worse than with R* = 100 alone (5 d: 6 / 46 /
  23 / 17 %; 10 d: 93 / 15 / 52 / 15 %): the Prandtl derivative of inverted cells carries real
  box-T sensitivity, so the cut trades J_T accuracy for stability. Next: a threshold below zero.
* **GPU (Levante GH200 partition):** the chunked reverse runs at 0.69 s/step against 37 s/step on
  16 CPU cores, so a 10-day gradient takes ~6 min in one job instead of ~21 half-hour legs. With the
  CPU forward's boundaries the chunk values equal the CPU ones to 5e-10. GPU runs are not
  bit-reproducible (atomic scatter-adds in the assembly): repeated gradients differ by ≤ 1e-4
  relative, three orders under the bar. `--xla_gpu_deterministic_ops` did not finish compiling a
  6-step CORE2 forward in 2 h, and `--xla_gpu_deterministic_reductions` no longer exists in the
  XLA of jax 0.10.1.

Lesson: a longer window can expose another instance of the same loop below the threshold that
fixed the first one. Comparing with a scheme whose adjoint is known to work over long windows
pointed straight at the variable (which N² the closure reads). Localize from the saved reverse
checkpoints and test each candidate on the one chunk that bursts before paying for full sweeps.

### 2026-10-08 (sea-ice adjoint, task I2) — a tangent scaling must take its factor as a primal argument

`adjoint_stab.scale_tangent(x, f)` (`fesom_jax/adjoint_stab.py:606`) returns `x` in the forward and
`f·dx` as the tangent: the per-sub-cycle factor of a Newtonian friction term in the tangent stress
equations (Panteleev et al. 2020, The Cryosphere 14, 4427-4451, doi:10.5194/tc-14-4427-2020).

* `f` is a primal argument of the `custom_jvp` whose own tangent is dropped
  (`_scaled_tangent_jvp`, :649), not a `nondiff_argnums` entry. As a non-differentiated argument it
  would have to be hashable, so an array factor could not be passed and every damping time T_N
  would compile its own program. As a primal it can be a jit argument: one compiled 120-sweep
  program serves every T_N and every per-element pattern.
* A `custom_jvp` is enough for both modes: scaling by a diagonal factor is its own transpose, so
  reverse mode transposes the linear rule into `f·g`. `cotangent_op` (a `custom_vjp`) has no
  forward mode and could not serve the tangent-linear and Arnoldi runs of the mode study.
* The rule broadcasts `f·dx`; a factor wider than `x` would return a tangent of the wrong shape,
  so the shape check (:637) refuses it at trace time. Integer and bool inputs return before the
  `custom_jvp`.
* Gates (`test_adjoint_stab.py:452-`): forward bitwise, JVP/VJP = f×, f = 1 bitwise plain autodiff,
  a per-step factor in a checkpointed 10-step scan gives the product of the factors. Each was
  checked against a planted error (factor ignored, primal off by 1e-15, no shape check, f² in
  the rule): all four caught (job 27982790).

### 2026-10-08 (sea-ice adjoint, task I3) — where a stress-tangent hook sits in the mEVP sweep decides which damping it is

`ice_mevp.mevp_iterate(..., sigma_in_f=None, sigma_out_f=None)` (`fesom_jax/ice_mevp.py:147`,
`:175`) scales the tangent of the incoming σ (explicit form, δσ' = det1·f·δσ + det2·δS(u)) or of
the new σ (implicit form, δσ' = f·(det1·δσ + det2·δS(u))) with `scale_tangent`.

* The implicit hook must act after the element skip and BEFORE `stress_div_scatter`. Placed
  after the scatter it would only damp the σ carried into the next sweep, while this sweep's
  velocity update still sees the undamped δσ', so the stress-velocity loop gain per sweep would
  not drop, which is the whole point of the implicit form (the two-variable model in the plan).
  The gate: the one-sweep velocity tangent must be affine in a scalar f and must move with it
  (`test_mevp_hooks.py`); a planted "hook after the scatter" fails it (job 27982791, with three
  other plants: hook ignored, hook traced when None, explicit hook moved onto the new σ).
* `None` traces nothing: the one-step jaxpr of all four `adjoint_mode`s, primal and JVP, keeps
  the 2fc07c2 hashes (`runs/ice/baseline/jaxpr_hashes.py`, job 27982792).
* The factor applies to the σ of skipped (ice-free) elements too, which is only carried; callers
  pass a per-element factor of 1 there.
* Test grouping: a file that loads the CORE2 mesh belongs to `core2`, but one more `core2` file
  makes `ci` and `core2` both 39 and trips `test_the_cost_split_is_still_worth_having`; the file
  is in `ice` (sea-ice kernels on the CORE2 mesh, like `test_ice_evp.py`).
* `test_mevp.py::test_evp_graph_identity` skips in every worktree: its baseline
  `fesom_jax/tests/data/evp_baseline_jm1.npz` is git-ignored (`*.npz`) and exists only in the
  main checkout; link it like `data` before reading a skip there as a gate result.

### 2026-10-08 (sea-ice adjoint, task I4) — a bitwise replay of the mEVP needs its inputs as jit arguments, because the forward amplifies one ulp

`scripts/adjoint/ice_modes.py` captures the inputs of one model step's `mevp_dynamics` call (a spy
on the module attribute while `step.step` is traced) and replays the 120 sweeps in its own loop.
On CPU the replay is bitwise equal to the step's `u_ice` only with three precautions, each found
by a diagnostic that compared one ingredient at a time against the captured output:

* The captured fields (a, m, m_snow, SSH, ocean velocity, wind) must be jit ARGUMENTS
  (`ice_modes.py:349`). Closed over, they are compile-time constants and XLA's constant folding
  evaluates `mevp_setup` (an `exp` per element) with different rounding: max |Δu| 4.8e-8 m/s.
  This is the mechanism behind `core2_adj.TL_COMPILER_OPTIONS = NO_CONSTANT_FOLDING`.
* The controls go in as multipliers that are exactly 1 at c = 0: P* on `pressure_fac`
  (linear in it), C_d on `inv_thickness`, with the air-stress term divided back (`:372`).
  A traced `cfg.cd_oce_ice` changes how XLA rounds the drag product.
* The wind stress on the ice is recomputed from the entry velocity; it matches the step bitwise
  standalone, and inside the replay it is passed in for the bitwise check.
The dense step hands `mevp_dynamics` an identity `exch` (`step.py:150`), not `None`.

Why a rounding difference matters at all: the forward 120-sweep map itself amplifies a one-ulp
change of P* to 1.2e-7 m/s at one Arctic node (76.2N, 170.6W, a = 0.997, m = 1.7 m), growing about
x10 per 10 sweeps. So the nonlinear map has no useful derivative at small scales: the drift
functional D responds to relative P* changes of 1e-12 / 1e-9 / 1e-6 / 1e-3 with slopes
+43 / −14 / +0.09 / −0.0023. Only h ≥ 1e-3 gives a consistent slope (h = 1e-3 and 1e-2 agree
to 4 % for ln P* and 0.2 % for ln C_d at 2013-01-01), so the go/no-go compares the tangent with
that coarse-grained FD. Gates: synthetic eigen/SVD/Arnoldi tests on the two-variable sweep model
and the CORE2 bitwise replay (`scripts/tests/test_ice_modes.py`), each checked against a planted
error (Ritz values unsorted, eigen type swapped, SVD with the JVP twice, no zero-start check, a
table row dropped, the rhs anchor moved to the current iterate, the local-γ cut inverted, γ
without the mass): 8/8 caught (jobs 27983660, 27985617, 27985607). A negative control is only
evidence if the plant applied and the unplanted gate passes: two earlier "caught" runs of the
anchor plant were a gate that failed anyway and a plant whose pattern no longer matched.

### 2026-10-08 (sea-ice adjoint, task I5) — the mEVP tangent blows up in single near-rigid elements at 6-18 per sweep, so no fixed Newtonian damping time can work

Mode study (`scripts/adjoint/ice_modes.py`, GH200 jobs 27985709/27985710, tables and figures in
`runs/ice/modes/`, decision table `modes_decision_20261008.md`) on the 2013-01-01 and 2013-03-01
states, 120 sweeps, the ice-only step map with the model's frozen-entry anchor:

* The dominant eigenvalue of the single-sweep tangent is real and negative (a sign flip per sweep)
  with |λ| = 6.5-12 (January) and 10-18 (March) at sweeps 1/30/60/120, not the 1.18 per sweep
  that was inferred in August from 4e8 per ice step. Its eigenvector sits entirely in the stress
  (σ share of the energy 1.00) of a handful of elements (top 10 hold ~100 %), never at the
  ice-mask edge, in compact (a ≈ 1) near-rigid ice (Δ = 2-35 δmin) where the local mEVP stability
  number γ = P/(Δ+δmin)·Δt·M/(1+M²)/A exceeds αβ by 6-130 (top 0.1 % of ice elements). It
  moves between elements as Δ evolves within the step (Canadian Archipelago, Baffin Bay, the
  Bering coast). This is the mEVP pseudo-time iteration violating αβ ≫ γ locally (the reason
  aEVP sets α, β per element), seen through the linearization; the nonlinear iteration stays
  bounded but is itself ulp-sensitive there (task I4).
* Hence the failure of every fixed-T_N variant of Panteleev et al. (2020): a per-sweep factor of
  0.75 (T_N = 3) or more cannot touch |λ| ≈ 7-18. Implicit T_N = 3 leaves 3 per ice step
  (1e23 per day); T_N ≥ 7 and all explicit forms blow up within the day; explicit is worse than
  implicit, as the two-variable model predicted for an oscillating mode. The thick-and-converging
  switch selects 56 of 63819 ice elements and not the mode's (1.2-3.5 m, mostly not converging),
  so no choice of div* helps: the selector should be γ/αβ.
* The August verdict: what was tested (one global factor on the whole sweep carry) does
  annihilate the tangent at T_N = 4 (8e-94 per day) and blows up at T_N = 7, as recorded, but it
  also keeps only 5 % of the C_d response and 0.3 % of the P* response; the reason a global
  constant cannot be right is the local strength of the mode, not a uniform 1.18/sweep growth.
* What survives: C_d acts mainly through the drag, so any stable stress damping keeps it (the
  zero-stress tangent: r = 0.99, corr 0.85 at one step). P* acts only through the stress and is
  lost by every stable approved variant (r ≤ 0.12). A local damping from the per-sweep stability
  number, f = min(1, κ/(γ/αβ)) on the new-stress tangent, is stable at κ = 0.25 (0.10 and 0.007
  per day) and keeps the size of both responses (r P* 0.76/0.74 at one step, 0.78/0.77 over a
  day; r C_d 1.00), but not the P* pattern; κ = 1 has the pattern (corr 0.87 in January against
  the h = 1e-2 FD field) and is unstable.
* The FD reference FIELD for P* is not well defined at h = 1e-3: the FD fields at h = 1e-3 and
  1e-2 correlate at only 0.27 (January) and 0.13 (March), against 0.93/0.82 between 1e-2 and 3e-2,
  because the forward amplifies small perturbations at many nodes. The scalar dD/d ln P* is fine
  (4 % and 19 % spread over h), so a pattern criterion needs the larger h.
* Cost: the unrolled 120-sweep mEVP backward is 0.025 s per ice step on a GH200 (forward
  0.006 s), small next to the 0.69 s/step model adjoint.

### 2026-10-08 (sea-ice adjoint, task I8) — ice controls ln P*, ln C_d: a traced constant is not the same program

`Params.ice_pstar` / `Params.ice_cd` (default `None`, no leaves) replace `IceConfig.pstar` /
`cd_oce_ice` inside `ice_surface_step` by `cfg._replace` (`fesom_jax/ice_step.py:100`). Nothing
downstream needs those two fields static (P* only in the mEVP/EVP pressure, C_d only at the four
drag sites), so the traced value goes straight through.

* **Not bitwise at the configured values.** The controls set to exactly 30000 and 5.5e-3 give the
  constant-config step to rounding only: each control alone moves the jitted ice step by ulps,
  and the 120 mEVP sweeps carry that to u_ice 2.4e-11 and σ11 1.2e-8 relative after one step
  (P*; C_d alone 7.8e-12 / 4.0e-9; job 27984560, CPU). A compile-time constant lets XLA fold
  and reassociate; a jit argument does not. The gate is now a calibrated rounding bound
  (`test_ice_controls.py`), and every run that is compared with another (base, repeat, replay,
  full FD) carries the controls, so they share one program. Unset, the ice step traces the same
  jaxpr as a call without `params`.
* **Testing an intermediate exactly.** The mEVP and EVP drag products are not outputs. A probe
  object monkeypatched in for the module's `DENSITY_0` (`test_ice_controls.py:178`) receives the
  operand `rdt·C_d·|Δu|` through `__rmul__`, so `d(site)/d ln C_d = site` is checked bitwise
  at the site.
* **The negative control has to be traced.** Planting `pstar = jnp.asarray(cfg.pstar)` in the
  dead branch did NOT change the jaxpr: operations on a concrete array evaluate eagerly at trace
  time and fold to the same literal. Only a plant that touches a traced value
  (`cfg.pstar + 0·a_ice[0]`) shows that the jaxpr comparison can fail.
* 2-step drift tangent vs central FD under "exact" with 4 sweeps (cold-start ice): ln P* agrees
  to 1.5e-9 and ln C_d to 3.5e-10 at h = 1e-4. One such CORE2 JVP test takes ~20 min on CPU,
  so the two controls run as separate jobs.

Lesson: "a parameter at its default value gives the same program" holds for the jaxpr but not for
the compiled numbers. When a comparison needs bitwise equality, both sides must hold the value
as a jit argument, or both must hold it as a constant.

### 2026-10-08 (sea-ice adjoint, task I9) — `ice_cbar.py`: one compiled forward for base, replay and full FD

`scripts/adjoint/ice_cbar.py` adds the Arctic drift cost (box `arctic`, lat ≥ 70N; per step
Σ w·a·|u_ice| / Σ w·a, `J_drift(n) = S(n)/n`), the opt-in controls `ln_ice_pstar` /
`ln_ice_cd`, and the replay FD that the stage-1 bar is measured against.

* **One program for every forward** (`fwd_program`, `ice_cbar.py:281`). Replay on/off is a
  traced boolean and the base ice fields are a per-step scan input (zeros when off), so the base,
  its repeat, the replay runs and the full-model runs all run the same compiled chunk; the
  per-step ice state the replay needs leaves the scan as its `ys`. On CPU a replay at h = 0
  reproduces the base bitwise and saving the ice state changes nothing (CORE2 smoke). The
  overwrite happens before the accumulator, so the replay's drift is weighted by the base
  concentration, the nonlinear counterpart of an ice-state cut; a test against a plain Python
  loop fails if the two are swapped.
* **A no-ice guard that hid NaN.** `where(Σ w·a > 0, num/den, 0)` returns 0 for a NaN state,
  so a blown FD run would have entered the table as a zero drift. The guard now tests `== 0`
  (`ice_cbar.py:128`); the synthetic NaN-run test found it on its first run.
* **The bar's rule at every window.** `tke_cbar.bar_verdict` returns no verdict below 5 days, so
  `ice_cbar.verdict` reimplements the same rule (plateau median or middle-h reference, 10 % or
  inside the FD range) for 1 and 2 days, drops non-finite FDs, and a test checks that it agrees
  with `bar_verdict` field by field at every window.
* **Prescribed is a structural zero.** Under `adjoint_mode="prescribed"` the drift gradient
  w.r.t. ln P* and ln C_d (and every other control) is exactly 0.0 on CORE2. With `exact` and
  `evp_rheol_steps=4` passed through `--ice-settings`, a 4-step adjoint agrees with the central
  FD to 4e-5 (P*) and 1.3e-7 (C_d), also when the reverse sweep is cut into legs and resumed.
* **Naming.** A test file named `test_ice_*` must be in the `ice` group and anything under
  `scripts/tests/` in the `scripts` group (`test_suite_groups.py`), so the driver's tests are
  `test_cbar_ice*.py`.

Lesson: when an FD reference needs a variant of the model (here: the ice state replayed), put the
variant inside the same compiled program as a traced switch instead of building a second
program, so differences between runs cannot come from compilation.

### 2026-10-08 (sea-ice adjoint, task I5b) — local stability-number damping of the mEVP tangent: the stable κ window and the P* pattern do not overlap

* Scan of f = min(1, κ/(γ/αβ)) per sweep, κ = 0.25-1, on the GH200 at 2013-01-01 and 2013-03-01.
  The reverse chain is stable (≤ 10 per day) only up to κ = 0.3 in January (κ = 0.35 gives 20 per
  day, 0.4 gives 6e5) and up to κ = 0.5 in March (0.6 gives 2e6). The edge is sharp.
* The one-step P* pattern correlation against the h = 1e-2 FD field rises steadily with κ
  (January 0.58 at κ = 0.25 to 0.85 at κ = 0.8; March 0.42 to 0.65). It reaches 0.8 only where
  the chain is unstable, so no κ passes. The C_d tangent passes everywhere (r ≈ 1, corr 0.99).
* Two identical GPU runs disagree. The 1-day FD reference at h = 1e-3 moves by 7-8 %, while the
  tangent moves by less than 1 %. So a 1-day ratio measured against the h = 1e-3 FD has ±8 % noise.
  Near the stability edge the reverse growth also moves (January κ = 0.25: 0.10 and 0.012 per day).
  Use the h = 1e-2 FD for 1-day ratios, and repeat a run before trusting a borderline κ.

### 2026-10-09 (sea-ice adjoint, tasks I6/I7) — `adjoint_mode="dynamics"` and the local mEVP tangent damping

`IceConfig` gains `adjoint_damping` ("none"/"local"), `adjoint_kappa` (κ, default 0.25) and
`adjoint_sweeps` (−1 = all). "local" scales the tangent of each differentiated sweep's new stress
by f = min(1, κ/(γ/αβ)), computed from that sweep's input iterate
(`ice_mevp.mevp_local_damping`). The new mode "dynamics" cuts a_ice, m_ice, m_snow and t_skin at
entry. At exit it cuts only the carried copies, after the step's own stress blend and shortwave
gate.

* **The exit cut goes after the in-step uses.** Inside a step, the live ice velocity moves
  a_out through advection, and a_out then feeds the ice-ocean stress blend and the shortwave
  gate. The replay FD overwrites the ice state only after the step, so it keeps that path.
  Cutting before the blend, as "prescribed" does, would have built a derivative that the
  reference does not measure.
* **Validation at trace time.** The drivers build the config with `_replace`, which skips the
  validating `__new__`. So `ice_step.validate_adjoint_settings` runs inside `ice_surface_step`
  before anything else and raises ValueError for:
  - an unknown damping form;
  - κ < 0 or a non-finite κ;
  - `adjoint_sweeps` < −1;
  - "dynamics", damping or `adjoint_sweeps` with standard EVP;
  - damping or `adjoint_sweeps` under a mode that does not unroll the sweeps.

  The last case would otherwise be a silent no-op.
* **Same program when inactive, same signature.** The damping fields live in `IceConfig`, so
  `mevp_dynamics` keeps `evp_dynamics`' parameter names (the dispatch-parity gate). With
  "none", the hook is not traced at all: the jaxpr hashes of the four old modes are unchanged
  (27987614, against the 2fc07c2 baseline).
* **Forward unchanged.**
  - Every "dynamics" setting gives the "prescribed" step bitwise on CPU (27987616).
  - On a synthetic mesh, the damped one-sweep stress tangent is exactly f times the undamped one.
* **The coefficient is equal to the mode study's only to rounding.** `ice_modes.py` computes
  the per-call coefficient rdt·M/(1+M²)/(A·det2·αβ) in numpy, the library under jit: 12.5 % of
  the elements differ, by at most 7.3e-16 relative. Given the same coefficient, the factor is
  bitwise the script's.
* **Cost on GH200 (27987630).** A one-day "dynamics" + local κ = 0.25 drift gradient from the
  GPU base takes 29 s of run time (0.61 s/step, all 120 sweeps unrolled with remat) plus 116 s
  of compilation.
* **First numbers.** C_d is −0.03084 against the replay FD −0.0309 (0.2 %). P* comes out at
  +3.7e-4 against −0.0282: the local damping removes almost all of the P* response in the
  coupled model, and with the wrong sign. That is far from the 0.77 one-day ratio of the
  ice-only mode-study chain.

Lesson: an FD reference that freezes part of the model defines the derivative to build. Put the
adjoint's cut exactly where the reference freezes, not where an older mode put its cut.

### 2026-10-09 (sea-ice adjoint, diagnostic) — the "dynamics" + local κ = 0.25 blow-up is an ice-ocean loop with two parallel channels each way

`IceConfig.adjoint_cuts` adds diagnostic stop_gradients inside the "dynamics" step. The names are
`advect` (new ice velocity into fct_solve and the friction velocity), `fct`, `ssh` (hbar into
the mEVP tilt), `ocean_vel` (ocean surface velocity into the mEVP) and `ice2ocean` (ice velocity
into the ice-ocean stress). Measured with 2-day drift gradients on the GH200 from 2013-01-01
(jobs 27988134, 27988135, 27989176; replay FD ln P* −0.0268, ln C_d −0.0343):

* Uncut, κ = 0.25 grows ×1e4-1e6 per 24 steps, carried by u_ice / v_ice, then hbar / eta_n.
  κ = 0 (zero stress) is stable, with C_d at 0.95 of the FD and P* = 0. So the loop needs the
  live stress tangent and the ocean.
* No single cut stops it. `ocean_vel` comes closest (one ×1.4e5 burst in the first 24 steps
  after the restart). `advect`, `fct`, `ssh`, `ice2ocean` and `advect+ssh` blow up by 1e5-1e10.
* Two cuts on the same side are enough: both ocean → ice inputs (`ocean_vel+ssh`: P* 1.28,
  C_d 1.09 of the FD) or both ice → ocean outputs (`ice2ocean+advect`: P* 1.17, C_d 0.76). All
  four cuts give P* 0.75 / C_d 1.08 at 2 d and 0.62 / 1.08 at 5 d, stable apart from a ×5-20
  bump in a single chunk.
* The cuts buy back part of P* but bias C_d, because the replay FD keeps the coupled paths.
  No cut set puts both controls within 10 %.

Lesson: an instability that survives every single cut can still be a loop. When each direction
of a coupling has two parallel channels, cut one whole side, not one channel.

### 2026-10-09 (sea-ice adjoint, task I5c) — aEVP does not tame the mEVP tangent, and a tangent-only α from the entry state is not enough

* aEVP (FESOM2 whichEVP=2) sets α = β = sqrt(ice_dt·c·P/(Δ+δmin)/ρ_ice/A), with a floor of 50. That
  caps the local stability number γ/(αβ) at about ρm/M / c ≈ 6.7 at the step's entry state; it does
  not bring it below 1. The floor puts 60-72 % of the CORE2 ice elements at α = 50, five times less
  relaxation than mEVP's 250.
* Result on CORE2 (GH200, 2013-01-01 and 2013-03-01): the exact aEVP tangent grows faster than
  mEVP's: |λ| ≈ 18 per sweep at both dates, σ1 ≈ 1e16-1e18 per step. Holding α fixed in the
  tangent changes nothing. The forward also converges worse: the last sweep's RMS change is 2.7-6
  times mEVP's. The P* FD field stays inconsistent between h = 1e-3 and 1e-2 (correlation 0.07-0.14).
* The mode moves to elements whose γ/(αβ), measured at the sweep-60 iterate, is 45-73: well above
  the entry value, because Δ falls during the iteration while α stays fixed for the whole step.
* The same thing defeats the tangent-only variant (TLa: the mEVP forward, linearized with
  α_t = max(250, 250·sqrt(s/κ0)) from the entry state). It cuts the one-step growth from 1e12 to
  1e5-1e9, but the chain still grows 600-1e5 per step at κ0 = 0.1-0.5. Local damping from the
  CURRENT iterate (Bloc) was stable. A stability coefficient has to follow the iterate.

### 2026-10-09 (sea-ice adjoint, task I5d) — raising α in the tangent from each sweep's iterate keeps the P* pattern, but the 1-day chain still grows

* TLai: the mEVP forward, linearized with α_t = max(250, 250·sqrt(s/κ0)) per element, where s is
  γ/(αβ) at each sweep's input, and β_t is the maximum over the node's elements. Unlike damping,
  this leaves the tangent's fixed point unchanged. It gives the best one-step P* pattern measured
  so far: against the h = 1e-2 FD field, January 0.80-0.91 and March 0.68-0.74, with r 0.53-0.83.
* The chain still grows. Per step it is 6.7 (January) and 9.5 (March) at κ0 = 0.05, rising to
  420-570 at κ0 = 0.25. Lowering κ0 helps only slowly. With γ/(α_t β_t) ≤ κ0 already guaranteed at
  every sweep, the remaining growth cannot come from the local stability number alone.
* Bloc κ = 0.25 repeated on the GH200 gave a reverse growth of 77 per day for January 2013. The
  same setting gave 0.10 and 0.012 per day in earlier runs. Its stability is not reproducible.

### 2026-10-09 (sea-ice adjoint, task I5e) — freezing the sweep tangent at the final iterate does not make it contracting

* TLf: one mEVP sweep, linearized once at the step's final iterate x_N with TLa coefficients
  evaluated there, then applied 120 times with the anchor and control forcing each time. The
  transposed iteration provides the adjoint. Measured on CORE2 (GH200, 2013-01-01 and 2013-03-01).
* Frozen with the plain coefficients (α = β = 250), the one-sweep map is still unstable:
  λ = −8.0 and −9.5, real and negative, located in single near-rigid elements. So the main mode is
  not a parametric effect of the forward iterates' sweep-to-sweep oscillation: the stiff
  linearization is unstable at any single iterate.
* With raised α_t (κ0 = 0.05-1), the frozen map's dominant eigenvalues form a complex pair at
  |λ| = 1.02-1.03 (0.99 for March at κ0 = 1). The pair is spread over many elements, not localized.
  The step map's |λ| is about 1, but the 1-day chain still grows 1.2-1.7 per step (3e3-3e11 per day).
  Lowering κ0 does not move the pair inside the unit circle.
* The expectation that a positive semi-definite VP tangent gives a contracting relaxation does not
  hold for this map. Plausible reasons, not separated here: the replacement-pressure term
  −P·Δ/(Δ+δmin) acts only on the divergence component, so the stress Jacobian is not symmetric;
  and the momentum half of the sweep adds Coriolis and drag.
* Bloc κ = 0.25 for January has now given 0.10, 0.012, 77 and 3.2e3 per day in four GH200 runs. It
  is at the stability edge, and GPU round-off decides which side it lands on.

### 2026-10-09 (sea-ice adjoint, task I5f) — the Picard (frozen-viscosity) sweep tangent, frozen at the final iterate with raised α, is stable

* TLfP: one mEVP sweep, linearized at the step's final iterate x_N, with ζ, η and the replacement
  pressure all taken from stop_gradient(Δ). P* keeps its live dependence. The coefficients are
  α_t = max(250, 250·sqrt(s(x_N)/κ0)), with β_t the maximum over each node's elements. The sweep
  is applied 120 times. On CORE2 (GH200) the 1-day reverse chain contracts at both dates:
  0.76-0.86 per step, 1e-6 to 1e-3 per day.
* Against the h = 1e-2 FD field at one step:
  - January passes for κ0 = 0.1-1: r P* 0.72-0.87, corr 0.86-0.89; r C_d 0.89-0.98, corr 0.99.
  - March passes at κ0 = 1: r P* 0.77, corr 0.81. κ0 = 0.1 and 0.25 just miss (corr 0.75 and
    0.79), while the March FD field's own consistency is about 0.8.
  - At one day: r P* 0.56-0.68, corr P* 0.87 (January) and 0.92 (March); r C_d 0.80-0.87, corr
    0.98. These one-day numbers are the same for every κ0. α and β set only the pseudo-time
    path, not where the tangent converges, so this shows the tangent reaching that end point.
* Freezing the replacement pressure alone (TLfS) changes nothing: it grows like TLf, 1.05-1.67 per
  step. So the destabilizing term is the derivative of the viscosity ζ(Δ), even though the
  symmetrized Newton stress Jacobian is symmetric positive semi-definite (tested). The non-symmetry
  explanation of I5e is refuted. The frozen one-sweep spectrum, |λ| about 1.02 with Arnoldi
  residuals of about 1e-2, does not separate the stable P from the unstable S. Only the 120-fold
  step map over the chain does.
* With the plain coefficients (α = 250) every frozen variant is unstable (λ = −8 to −15), and
  per-sweep coefficients (TLaiS) grow 40-870 per step. Both ingredients are needed: freezing at
  x_N and raising α.
* Contrast with docs/ADJOINT_HORIZON.md: freeze_viscosity was "measured ineffective" on the
  UNROLLED exact tangent. That flag also leaves the −Δ term live. It becomes effective only
  together with freezing at x_N and raising α.

### 2026-10-09 (sea-ice adjoint, task I5g) — Picard needs the freeze at x_N; part of the viscosity derivative can be restored

* Per-sweep coefficients with the Picard stress (TLaiP, α_t from the current iterate) are unstable
  at both dates: the chain grows 7-18 per step at κ0 = 0.1-0.25 and about 1e6 at κ0 = 1. So a
  per-sweep tangent change inside mevp_iterate is not enough. Linearizing once at the final iterate
  x_N is the essential ingredient.
* TLfθ (frozen at x_N, κ0 = 1, P_r frozen, viscosity derivative scaled by θ) is stable at both
  dates for θ = 0.25-0.75. The chain contracts at about 0.75 per step in January and 0.86 in March,
  unchanged by θ. The one-day magnitude rises steadily with θ:
  - r P* in January: 0.56 at θ = 0, 0.61, 0.68, then 0.77 at θ = 0.75. In March 0.69 rising to 0.89.
  - r C_d: 0.85 to 0.95 (January) and 0.81 to 0.93 (March).
  - The pattern also improves: one-day corr P* rises from 0.87 to 0.94 (January) and from 0.92 to
    0.96 (March).
  θ = 1 (TLfS) was unstable (11 and 1.9e3 per day), so the edge lies between 0.75 and 1.
  The missing plastic softening is what made the Picard tangent too stiff.

### 2026-10-09 (sea-ice adjoint, stage-1 bar, I10) — the zero-stress mEVP tangent gives a working ice adjoint for C_d, with the ice state given or live; κ > 0 is not robust in the coupled model

`IceConfig(adjoint_damping="local", adjoint_kappa=0.0)` sets f = 0 on every ice element: the
stress tangent is off, while the ice velocity, drag, Coriolis, wind and the ocean coupling stay
differentiated. Measured on CORE2 (GH200, TKE setting `tke_pr_cut=1e-8+tke_pr_ratio=100+
tke_pr_raw_cut=-1e-6`) with the Arctic drift cost (window-mean a-weighted ice speed north of
70N). FD over h ∈ {3e-3, 1e-2, 3e-2}: spread ≤ 0.8 %, GPU noise ≤ 0.6 % of the smallest
signal. Ratio of the adjoint ln C_d gradient to the FD, at 2 / 5 / 10 d:

| start | mode (FD reference) | ln C_d adjoint / FD |
|---|---|---|
| 2013-01-01 | "dynamics" (replay FD) | 0.953 / 0.955 / 0.961 |
| 2013-01-01 | "exact" (full FD) | 0.954 / 0.951 / 0.948 |
| 2013-03-01 | "dynamics" (replay FD) | 0.939 / 0.958 / 0.954 |
| 2013-03-01 | "exact" (full FD) | 0.938 / 0.940 / 0.934 |

* The amplification screen is clean everywhere. The one exception is a single TKE-switch spike
  at January 10 d, which pushes the log-spread to 0.021.
* TKE no-harm: J_T 5 d, J_MLD 5 d, J_Tfull 10 d and J_MLD 10 d, against the prescribed-ice
  gradients of the same setting. No verdict gets worse in either mode.
* The 4-7 % low bias is the stress's share of the drag response: with κ = 0.25 over 1 d the
  ratio is 0.998.
* "exact" here means the full ice adjoint (advection, thermodynamics and the ice-state
  recurrence) with the zero-stress tangent. It stays stable for 10 d at both dates.
* In thick March ice the full-model ln P* FD differs from the replay FD by up to −13.5 % at
  10 d. So for P* the ice-state path matters there; for C_d the gap is ≤ 3 %.
* κ > 0 keeps part of the stress tangent and is not robust in the coupled model:
  * At 2 d the scan κ = 0.05 / 0.1 / 0.15 gives P* 0.76 / 0.86 / 0.90.
  * κ = 0.1 then swings to 0.74 / 1.08 at 5 / 10 d. Under "exact" it ranges from −0.39 to 2.6,
    and in March from 0.45 to 2.1.
  * κ = 0.15 blows up within 5 d, and κ = 0.25 within 2 d, through the ice-ocean loop of the
    diagnostic entry.

Lesson: when one part of a coupled tangent cannot be made stable (here the near-rigid mEVP
stress), switching off only that part can leave a working adjoint for the controls that act
elsewhere (C_d, through the drag). Measure the bias against FD at more than one window rather
than cutting the whole component out, as the old "prescribed" ice did.

### 2026-10-09 (sea-ice adjoint, task I5h) — the frozen-sweep backward in the library: a custom_vjp, and what it must not close over

* `IceConfig.adjoint_damping="frozen_sweep"` (fesom_jax/ice_mevp_frozen.py) wraps the mEVP solve
  in a custom_vjp. The forward is unchanged and bitwise. The backward linearizes one sweep once, at
  the final iterate, with raised α_t / β_t (κ0 = 1) and softening θ = 0.95, and runs the transposed
  frozen map 120 times, accumulating the anchor and input cotangents. On a captured CORE2 step it
  equals the mode harness's TLfT vjp to 4e-15 relative. The jaxpr of the other modes is unchanged.
* Gotcha: the first coupled GH200 runs died after 30 s with UnexpectedTracerError on a bool
  [nod2D]. The model computes the coastal mask inside its jit, and the custom_vjp backward had
  closed over it. Every traced value the solve reads must be an explicit custom_vjp argument:
  the traced P* / C_d config fields, and also masks built inside the model's trace. A synthetic
  test passes when the mask is a constant, so the regression test builds the mask inside the jit.
* Coupled CORE2 drift gradients, January, 2/5/10 d, GH200. Against the replay FD ("dynamics"):
  ln P* 0.926-0.928 and ln C_d 0.995. Against the full FD ("exact"): ln P* 0.93-0.94 and ln C_d
  0.997-0.999. The cost is 0.57-0.59 s per step, the same as the unrolled local-damping backward.

### 2026-10-09 (sea-ice adjoint, stage-1 bar, I11) — `frozen_sweep` at both windows, and the TKE gradients with the full ice adjoint

The completed bar for `adjoint_damping="frozen_sweep"` (θ 0.95, κ0 1) on CORE2, GH200 drift
gradients. Tables: `bar_table_final_jan.json` and `bar_table_final_mar.json` under the ice runs
directory. Ratio = adjoint / FD at 2 / 5 / 10 d.

| start | mode (FD reference) | ln P* | ln C_d |
|---|---|---|---|
| 2013-01-01 | "dynamics" (replay) | 0.926 / 0.926 / 0.928 | 0.995 / 0.995 / 0.995 |
| 2013-01-01 | "exact" (full) | 0.935 / 0.934 / 0.929 | 0.997 / 0.997 / 0.999 |
| 2013-03-01 | "dynamics" (replay) | 0.950 / 0.940 / 0.947 | 0.992 / 1.000 / 1.003 |
| 2013-03-01 | "exact" (full) | 0.936 / **0.886 / 0.885** | 0.994 / 1.000 / 1.002 |

* Every row passes the 10 % bar except "exact" ln P* in March at 5 and 10 d, which is 11.4-11.5 %
  low.
* That miss is the ice-state path:
  * Against the replay FD the same gradients are 0.975 / 1.004.
  * In thick March ice the full-model FD sits 10-13.5 % below the replay FD.
  * So the dynamics part of P* is right, and most of the extra P* sensitivity carried by the
    live ice state (strength → drift → advection / thickness) is not.
* The amplification screen is clean everywhere except January 10 d. There the flag is one
  TKE-cotangent transient in chunk 12, which is also present with the zero-stress tangent; the
  ice fields stay smooth.
* TKE no-harm with "exact" + `frozen_sweep`, for J_T 5 d, J_MLD 5 d, J_Tfull 10 d and J_MLD 10 d
  against the prescribed-ice gradients:
  * no verdict gets worse;
  * J_Tfull 10 d c_k goes from fail to pass (0.136 → 0.091);
  * most changes above 1 % move towards the FD.

Lesson: when a full-model FD and a replay FD (ice state given) differ, check the adjoint against
both. Here that separated an accurate dynamics part from a missing state-path part. A single
reference would only have said "11 % off".

### 2026-10-08 (TKE adjoint, step C4) — the raw-N² threshold has a cliff, and below it the TKE adjoint holds to 30 days in two seasons

* **Threshold scan** (`tke_pr_cut=1e-8` + `tke_pr_ratio=100` + `tke_pr_raw_cut=raw*`, January,
  against the CPU FD references): raw* = 0, −1e-7, −1e-6, −3e-6 improve monotonically (J_T at
  10 days, c_k: 93, 69, 42, 38 %); raw* = −1e-5 bursts again in chunk 10 (×500 in one chunk, J_T
  10-day errors of 1e3-1e5 %). The burst cells sit between −1e-5 and −3e-6. We chose −1e-6: a
  factor 10 from the cliff for 0.3-3 points of accuracy.
* **FD on the GPU.** The GH200 forward is not bit-reproducible, but J_T differs from the CPU
  forward by 1e-11 (5 days) to 1e-9 (10 days) against FD signals ≥ 3.4e-8, and the January FDs
  on GPU equal the CPU ones to ≤ 1 % (worst 3.9 %; a near-zero c_eps J_MLD aside). The 30-day and
  July references were therefore made on GPU: 48 perturbed forwards in ~50 min on three GPUs.
* **The reference has to be checked too.** Spread of the FD over h ∈ {3e-3, 1e-2, 3e-2}: July
  ≤ 10 % at every window, January J_MLD ≤ 1 % at 15-30 days, but January J_Tfull for c_k and cd
  22-1150 % at 15-30 days (a small, nonlinear winter box-T response). A pass or a fail there is
  weak evidence either way.
* **Bar at raw* = −1e-6.** July: J_T and J_Tfull pass at 5, 10, 20 and 30 days (1.7-4.7 %);
  J_MLD passes except at 10 days for cd (20 %) and 20 days for c_eps (13 %); at 30 days all eight
  cells are within 4.4 %. January: J_MLD within 1.3 % at 20 and 30 days, J_Tfull passes at 20
  days, at 30 days alpha 3.9 % and c_eps 10.0 % (at the bar), c_k and cd 71 and 46 % against the
  noisy FDs. The January J_T at 5 days stays 23 / 15 / 11 % for c_eps / cd / alpha at every
  threshold: that error is not the Prandtl cut.
* **No blow-up to 30 days:** the largest one-chunk cotangent growth is ×1.2 for J_Tfull and ×2.1
  for J_MLD, apart from the first reverse chunk, where the window-mean MLD seed enters.
* **Host memory.** The bar driver loaded every linked base boundary: 61 × 1.93 GB = 118 GB per
  30-day job. Four such jobs on one 877 GB GH200 node left 5 GB free, and the XLA compile took
  46 min instead of 2. `chunked_grad(boundary_stride=…)` exists for exactly this; the driver now
  passes `--stride` (7b31efd), and its checkpoint loads only every Nth file of the fully saved
  shared base: 46-50 GB per job, a 30-day reverse in 18 min.

Lesson: scan a threshold cut until it fails and choose a setting at a distance from the cliff,
not the best number. A forward saved at every boundary for sharing changes what a loader reads;
a driver that reuses it must choose the stride explicitly. Before reading a failed bar, look at
the spread of the FD reference itself.

### 2026-10-09 (TKE adjoint, step C5) — beyond 30 days the burst is the mixing length's N² derivative in deep near-neutral water

* **Bar at 30, 60 and 90 days** for `long_window_tke()` (C4's FD setup on 90-day bases from 2013-01-01 and
  2013-07-01): July passes at 30 days and J_Tfull at 60, but J_MLD is 51 % to ×37 off at 60 days and both costs
  ×1e2-1e7 at 90. January J_MLD passes at 30 and 60 days and misses at 90 (57/25/99/7 %, one event on day
  16.5). January J_Tfull misses at every window; at 30 days c_k and cd are 62 and 87 % off with an FD spread
  of 2.5 % on the merged code, so C4's "noisy FD" reading of that number was wrong: it is an adjoint error.
* **`freeze_gm_slope`**, the slope freeze that made the frozen-mixing adjoint usable at 60 days, does not help:
  the July burst stays or grows, January J_MLD at 90 days passes, the January J_Tfull bias grows.
* **Locating it.** A hook on the reverse sweep kept per-column cotangent norms for every chunk and the full
  cotangent at five boundaries. The July J_MLD 60-day sweep grows ×1e3 over 6-14 August in five deep
  Tyrrhenian columns (15.5°E 39.3°N, 27-31 levels); one column holds 92 % of the tke cotangent. Below about
  400 m the raw N² is −1e-8 to −4e-7 and the smoothed one ±1e-10: free mixing lengths of 100-490 m, KappaH up
  to 0.55 m²/s and a Prandtl number flipping between 1 and 10 up to 23 times in half a day at one
  interface. The Prandtl cuts already act on those cells.
* **Segment tests.** Reversing only chunks 89..79 from the saved cotangent costs ~6 min per setting on a
  GH200: preset ×2906; `freeze_convection`, `tke.km_e`, `tke.diss`, `freeze_tke_state` ×1e3;
  `mix.av_out` ×5e12; `freeze_mixing` and `mix.kv_out` ×0.38; `tke.ml_n2` ×0.92; `tke.ml_wall` ×1.12. The
  loop is N² → mxl0 = √2·√tke/N → KappaH → Kv → T, S → N², and dmxl0/dN² = −mxl0/(2N²) has no bound as
  N² → 0. MITgcm's GGL90 warns the same about the adjoint of its Blanke-Delecluse length (`adMxlMaxFlag`).
* **Blanket cuts fail the bar.** `tke.ml_wall` cures July (within 15 %) but moves January J_MLD at 60 days
  from 0.8 % to 14-20 %; `tke.ml_n2` has no burst at all and is 20-90 % off already at 30 days. Wherever N²
  is not tiny, the free length's N² derivative is a large, real part of the gradient.
* **Targeted cut** `tke_ml_cut` = N²* (only where the smoothed N² < N²*). Segment 89..72: ×8.9 at 1e-9 and
  1e-8, ×7.2 at 1e-7, ×1.22 at 1e-6. At 1e-8 the sustained growth is gone; a second event on 8 August in the
  same columns (cells with N² between 1e-8 and 1e-6) spikes ×11 and decays. On the bar, 1e-8 passes J_MLD at
  30/60/90 days in both seasons (within 7.7 %) and July J_Tfull (within 2.2 %), and leaves January J_Tfull
  where the preset had it. 1e-6 also passes, with clean traces, but raises the January J_Tfull error (c_k 62
  → 84 % at 30 days). The preset takes 1e-8, the threshold the Prandtl cut already uses.
* **GPU scatter of a burst.** The same preset segment grew ×2906 and ×199 in two runs: round-off flips the
  closure's switches. Stopping the gradient of the FCT limiter factors (the cure of a March ice-cost burst
  in near-tied deep cells) gave ×173, inside that scatter, so the limiter is not part of this loop.

Lesson: when a closure derivative has no bound at a state the ocean visits (N² → 0 in deep homogeneous
water), cutting it in every cell removes a large part of the true gradient; cut it only near the
singularity, and judge the cut on the full bar as well as on the burst. Reproduce a burst from a saved
cotangent over a few chunks: one setting in minutes instead of an hour-long sweep. Compare against more
than one baseline: a single GPU run of a burst segment can be off by ×15.

### 2026-10-10 (TKE adjoint, steps C6-C7) — the January box-T error is not one cut, and the preset holds its shape over 180 days

* **What the January J_Tfull miss is not.** Without `tke_pr_cut` the 30-day c_k is −2.25e-5 against −2.37e-5
  with it, and identical at 60 days. With the FCT limiter factors frozen, c_k moves further from the FD
  (−1.80e-5 vs FD −6.35e-5) and the other constants change by at most 6 %. The adjoint with no cuts bursts by
  day 6, so there is no cut-free reference to compare against.
* **Judge the vector, not the worst constant.** Over the four constants, |adj − fd|/|fd| is 6.2, 8.5, 12.7,
  19.6 and 13.4 % at 6, 12, 30, 60 and 90 days (projections 0.996, 0.931, 1.063, 0.829, 0.869). The 63 % c_k
  error at 30 days is on a small component: its FD swings from −1.4e-5 to −7.4e-5 to −2.3e-5 between 2, 6
  and 12 days.
* **The bar driver held the ice as given** (`IceConfig.adjoint_mode="prescribed"`), chosen 2026-09-14 after a
  ×462 a_ice tangent jump at the Okhotsk ice edge. With `"rheology"` (ice thermodynamics, advection and
  coupling differentiated, ice velocity not) and no other change, the January vector error falls from
  19.6 to 14.7 % at 60 days (c_k 14 → 8 %, cd 17 → 4 %) and from 13.4 to 12.8 % at 90 days; July J_MLD at 60
  days drops from ≤5.4 % to ≤1.2 % and its reverse-trace maximum from 91 to 13. The ice mode should follow
  whatever the ice adjoint can carry, not stay at the setting of a month-old burst.
* **Screen without FDs (C7).** One reverse sweep per case, window-mean MLD, preset unchanged: 90 days from
  2013-04-01 and 2013-10-01 grow smoothly (largest one-chunk growth ×1.7 and ×2.0, against ×4.9 and ×11
  for the January and July 90-day runs that pass the bar). 180 days from 2013-01-01: the salinity cotangent
  rises ×43 over 16-17 March and settles ×2.2 above its earlier level. 180 days from 2013-07-01: the TKE
  cotangent rises ×187 in one chunk on 8 July and is gone a day later; the 8 August transient of C5 returns
  at ×10.5. Neither runs away; whether they bias the gradient needs a 180-day FD.
* **Cost on a GH200:** 90-day sweep 47 min, 180-day sweep 92 min, forward bases 29 min for 90 + 180 days.

Lesson: a relative error on one small gradient component can read as failure while the gradient vector
is within 13 %; report the vector error and the projection next to the per-constant table. Hardcoded
choices in the measuring script (here the ice adjoint mode) are part of what is measured; revisit them
when the parts they protected against change. A sweep without FDs settles stability cheaply but not
accuracy: isolated spikes that decay are only harmless once an FD says so.

### 2026-10-09 (sea-ice adjoint, task I18) — the frozen-sweep backward under shard_map: a pad node has no element, and the max over no elements is −inf

`adjoint_damping="frozen_sweep"` had only run dense. New gate
`fesom_jax/tests/test_mevp_frozen_sweep_sharded.py`: CORE2, PHC IC with the ice seed, one dense
forced step, then the second step differentiated dense and on 2 CPU fake devices (default
all_gather transport), loss = area-weighted mean ice speed² over owned nodes.

* **First run (27995039): NaN.** Loss sharded vs dense rel 4.5e-16, d/dP* rel 2.6e-13, the live
  lanes of the u_ice / m_ice cotangents matched, but d/dC_d was NaN and every pad lane of the field
  cotangents was NaN.
* **Cause.** `raised_coefficients` (`fesom_jax/ice_mevp_frozen.py:114`) takes β_t per node as
  `jax.ops.segment_max` of α_t over the node's elements. A pad lane of a sharded mesh belongs to
  no element, and segment_max returns its identity, −inf. The pad node's solve then has
  obd = 1 + β_t + drag = −inf and β_t·u = −inf·0 = NaN. The forward value is masked by
  `where(ice_nod, …)`, but the backward multiplies the zero cotangent by NaN, and C_d's
  cotangent sums over all node lanes, pad lanes included. Every node of the dense mesh has an
  element, which is why the dense tests could not see it. The other suspects (halo nodes missing
  elements, a closed-over tracer, stale halo values in the stability number) were not involved.
* **Fix:** `be = jnp.maximum(be, α)`. Since α_t ≥ α, nothing changes at a node that has
  elements, so the dense backward is unchanged. The regression test is
  `test_a_node_without_elements_gets_a_finite_backward` in test_ice_frozen_sweep.py: the
  synthetic mesh plus one node without elements. Before the fix that node's cotangent was NaN;
  after it, the cotangent is finite and the real lanes match the unpadded mesh to 1e-13.
* **After the fix (27995348):** d/dP* sharded −2.287154580508e-10 vs dense −2.287154580509e-10
  (rel 2.6e-13); d/dC_d −3.441293239172e-2 vs −3.441293239173e-2 (rel 5.1e-14). The
  reconstructed u_ice / m_ice cotangents (owner + halo copies scatter-added) match dense to
  max|Δ|/max|g| = 1.3e-10 / 8.7e-12. All lanes are finite and the pad lanes are exactly 0.
  test_ice_frozen_sweep.py and scripts/tests/test_frozen_sweep_core2.py still pass (27995349).
* **Negative control (27995038).** With the halo exchange dropped from the backward's linearized
  sweep (the forward untouched), the errors become 3.0e-2 (P*), 5.3e-2 (u_ice) and 1.1e-1
  (m_ice), seven to eight orders above the floor. The tolerances are 1e-9 (controls) and 1e-8
  (fields).
* The plan's name, test_ice_frozen_sweep_sharded.py, breaks the suite-group convention:
  test_ice_* belongs in the 'ice' group and *_sharded.py in 'sharding'. The file is therefore
  named test_mevp_* and registered in 'sharding'.

Lesson: a reduction over a node's elements has an identity value. In a sharded mesh, pad lanes
reach that identity, and in a dense mesh no node ever does. A max (−inf), min (+inf) or mean (0/0)
computed only for the forward still enters the backward through a masked branch. Clamp it to a
finite value that cannot change a real node. A dense gate cannot find this; a sharded run with a
scalar control whose cotangent sums over all lanes finds it at once.

### 2026-10-09 (sea-ice adjoint, task I19) — the March P* gap came from the plastic softening θ, not from a missing ice-state adjoint

With `frozen_sweep` at θ = 0.95 (adjoint-ice 5f70a9b, TKE adjoint live), the "exact" adjoint, which keeps the ice
state live, gave ln P* at 0.886 / 0.885 of the full-model FD in March at 5 / 10 d. Against the replay FD it gave
0.975 / 1.004.

* **The full FD is clean.** Its central values agree to 0.5 % across h ∈ {3e-3, 1e-2, 3e-2}, and the ±h one-sided
  slopes differ by ≤ 3 %, so the forward has no kink there.
* **Path split.** Comparing (exact − dynamics adjoint) with (full − replay FD), the ice-state path carries 98-100 %
  of its true size for C_d, but only 51 / 35 / 42 % for P* at 2 / 5 / 10 d. The sign is right; the size is too
  small.
* **Knob scan** (March, 5 d, "exact", 0.31 GPU-h, `runs/ice/bar_table_knob_mar.json`):

  | setting | ln P* vs full FD | ln C_d vs full FD |
  |---|---|---|
  | θ 0.95, κ0 1 | 0.886 | 1.000 |
  | κ0 2 | 0.887 | 1.001 |
  | κ0 4 | NaN: the transposed iteration diverges | NaN |
  | θ 0.97 | 0.943 (1.038 of replay) | 1.004 |
  | θ 0.99 | 1.084 (overshoot) | 1.010 |

  Every finite row passes the amplification screen.
* **Confirmed on the drift-fixed physics** (adjoint-ice-df 8f2e0f5, TKE and GM adjoint frozen, Task 17a; full FD
  for Jan and Mar at 2 / 5 / 10 d):
  * θ 0.97 puts all 12 rows inside the bar: P* 0.954-0.995, C_d 0.997-1.003.
  * θ 0.95 gives P* 0.897-0.948 and misses March 5 d at 0.897.
  * All 24 rows pass the amplification screen (median per step ≤ 1.0007, sustained ≤ 1.0013).

**Reading.** The two knobs act on different things:
* θ is the share of dζ/dΔ that the backward keeps. It moves the fixed point of the stress tangent, and with it
  the size of the P* response that reaches the ice state.
* κ0 only sets how far α_t, β_t are raised. That changes the pseudo-time path of the transposed iteration but not
  its fixed point, so accuracy stays flat and only the stability margin moves.

C_d acts through the drag term and hardly depends on θ. θ 0.99 overshooting shows that θ is a calibrated setting,
not a step towards the exact derivative: the forward's 120 sweeps do not reach the viscous-plastic fixed point
either.

Lesson: when a stabilized tangent misses a feedback path, first scan the knob that moves the tangent's fixed point.
A knob that only changes the iteration path cannot fix the size of a response. The P* gap looked like a missing
state-path adjoint, but the path was there and only too stiff.

### 2026-10-09 (sea-ice adjoint, task I17) — the frozen-sweep ice adjoint on the drift-fixed physics: 2-30 days, both hemispheres, θ 0.97 the default; one salinity burst in March

Setup:
* Code: adjoint-ice-df, i.e. adjoint-ice + adjoint-tke, which carries main's drift fixes (ice FCT scale_area,
  top-of-step uvnode, mid-step forcing).
* Ice adjoint: "exact" (ice state live) + `frozen_sweep`, κ0 1.
* TKE and GM adjoint frozen (`--setting freeze_mixing+freeze_gm_slope` = `AdjointConfig.long_window()`), so that
  a miss belongs to the ice. The full FD still runs the whole nonlinear model.
* Cost and reference: drift cost over the Arctic box (lat ≥ 70N) or, for the Southern Hemisphere, the Antarctic
  box (`ice_cbar --box antarctic`, lat ≤ 60S), against the full-model central FD over h ∈ {3e-3, 1e-2, 3e-2}. The
  Arctic cost's adjoint never reaches the Antarctic ice within a month, so the Arctic rows say nothing about the
  south.
* Machine: GH200.

Adjoint / full FD:

| start | θ | windows | ln P* | ln C_d |
|---|---|---|---|---|
| 2013-01-01 | 0.95 | 2 / 5 / 10 d | 0.947 / 0.947 / 0.948 | 0.996 / 0.997 / 0.998 |
| 2013-03-01 | 0.95 | 2 / 5 / 10 d | 0.948 / **0.897** / 0.904 | 0.992 / 0.998 / 0.998 |
| 2013-01-01 | 0.97 | 2 / 5 / 10 / 30 d | 0.978 / 0.977 / 0.983 / 1.020 | 1.000 / 1.001 / 1.003 / 0.996 |
| 2013-03-01 | 0.97 | 2 / 5 / 10 d | 0.995 / 0.954 / 0.972 | 0.997 / 1.003 / 1.003 |
| 2013-07-01 | 0.97 | 2 / 5 / 10 / 30 d | 0.992 / 1.003 / 0.986 / 0.986 | 0.987 / 0.990 / 0.989 / 0.987 |
| 2013-03-01 | 0.97 | 30 d | 1.025 | 0.988 |
| 2013-07-01, Antarctic box | 0.97 | 2 / 5 / 10 / 30 d | 0.980 / 0.986 / 0.955 / 0.965 | 1.001 / 1.000 / 0.999 / 1.003 |

* **Verdict.** θ 0.95 misses March 5 d (outside 10 %). θ 0.97 passes every row on the value, and the amplification
  screen in every row except March 30 d.
* **Amplification screen.** The per-step median is 1.0002-1.0022 everywhere. The sustained growth is ≤ 1.0056 in
  the Arctic rows and ≤ 1.018 at Antarctic 30 d.
* **March 30 d is not clean** (sustained 1.054/step, bar 1.030). Read back in time (`field_trace`), the
  salinity cotangent ‖λ_S‖ jumps:
  * ×43 within one half-day chunk, days 16.5 → 16.0 (2013-03-17, 00-12 UTC);
  * ×3 more to day 15.5;
  * then ×0.054 down to day 14.5, leaving the total norm ×2.4 above its pre-burst level.

  During the burst S carries the whole norm (S_old likewise). The ice cotangents stay flat: u, v, a and m within
  ×1.1, σ within ×2.6. So it is not the mEVP rheology.
  * The gradient is still within 2.5 % of the FD, but the source is open: the brine / freezing-point loop of the
    ice thermodynamics, or the under-ice ocean with TKE and GM frozen.
* **The Antarctic FD in P*** spreads 4 % across h, well above the repeat noise (≤ 0.5 % of the signal). The
  response is not smooth there (plastic switching), which is why the bar takes the plateau / middle-h
  reference.
* **FD quality.** Central values agree across h to ≤ 1 %. The GPU repeat noise (base vs repeat) is 1e-6-1e-5
  relative, which is ≤ 1 % of the smallest FD difference.
  * The noise job takes `--windows`. Left at its 1-10 d default, it skipped the 30-d window, so the 30-d floor
    was added afterwards (`noise_floor_w30.json`).
* **30-d storage.** The base keeps every 6th (Jan, 30 d only) or every 2nd (Jul) boundary
  (`fwd --save-every`), and the gradient recomputes the forward between kept boundaries (`grad --stride`). That
  is 21 / 60 GB instead of 116 GB each.
* **Cost.** 6.0 GPU-h in total:
  * 17a 1.5 h: two dates, 12 FD forwards each, two θ × three windows of adjoint;
  * 17b 2.3 h;
  * 17d 2.25 h: March 30 d and the Antarctic.
* **The ice-state path.** With the TKE and GM adjoint frozen, the "exact" adjoint stays within 3.5 % of the full
  FD at 30 d. For the drift cost, the mixing and eddy feedback on P* and C_d within a month is that small.
* **Default.** θ is now 0.97 (Nikolay: "if 17b passes, change the default to 0.97"), commit e0ce694. CPU tests:
  * 28006081: 35 passed, including library == harness at θ 0.97.
  * 28006082: sharded == dense at the new default — loss 4.5e-16, P* 2.6e-13, C_d 4.9e-14 (relative).

Lesson: a stabilized adjoint with a calibrated knob has to be checked away from where the knob was set. θ was
picked from one March 5-day scan on the old physics. It then held to 0.95-1.03 for P* on the new physics, at
2-30 d, in three seasons and both hemispheres, with the other adjoints frozen so that a miss would have been the
ice's. Two further points:
* A cost confined to one region tests only the adjoint it reaches. The southern ice needed its own cost.
* Read the amplification trace even when the values pass. March 30 d matches the FD to 2.5 %, yet carries a
  ×44 salinity burst that a longer window may not come back from.

### 2026-10-09 (sea-ice adjoint, task I17e) — the March salinity burst was the FCT limiter's subgradient on near-tied deep cells in the Bismarck Sea, not the ice

Setup:
* The March 30 d gradient of I17 again: "exact" + `frozen_sweep` θ 0.97, TKE and GM adjoint frozen, Arctic drift
  cost, the same base.
* New option `ice_cbar grad --dump-cot 28-34 --dump-primal` (5765f75). It writes the carry cotangent at those
  chunk boundaries, and the forward carry re-run from the nearest base boundary.
* Three variants of the same gradient (GH200, 18-20 min each).

Where:
* **Location.** At the peak (boundary 32, 2013-03-17 00 UTC), 99.9 % of ‖λ_S‖² sits in four entries on two
  adjacent nodes in the Bismarck Sea, 149.1-149.5E, 2.2-2.4S, bottom 1920 m.
  * The four entries are levels 27, 28 and the bottom level 29 of one node, and the bottom level 29 of its
    neighbour, 1.4-1.9 km deep.
  * Their signs alternate (−, +, −, +). λ_T there is 1e5 smaller.
* **The forward S comes in near-tied pairs on exactly those cells.** The two bottom cells hold a local S maximum
  (34.5936) and differ by 5e-8 psu. Levels 27 and 28 of the first node differ by 4e-6 psu.
* **How it grows.** In the cut variants below, λ_S on the four cells stays at a background of ~5e-9. In the
  plain gradient it is already ×80 above that at day 17 (boundary 34). From there it grows ×30 to day 16.5, ×600
  to day 16.0 and ×3 to day 15.5, then decays.
* **Run-to-run.** Two identical GPU runs give the same gradient to 1.2e-4 (P*) and 3e-5 (C_d), but burst peaks
  4 % apart: the derivative switches at round-off.

March 30 d, adjoint / full FD (`df/bar_table_mar30_17e.json`):

| variant | ln P* | ln C_d | worst 12 h | sustained (bar ≤ 1.030) | clean |
|---|---|---|---|---|---|
| I17 as before | 1.025 | 0.988 | ×13.9 (chunk 32) | 1.0536 | no |
| repeat with the dumps | 1.025 | 0.988 | ×13.4 | 1.0530 | no |
| ice `dynamics` (ice-state recurrence cut) | 0.966 | 0.925 | ×12.0 | 1.0518 | no |
| + `freeze_advection` (whole limited antidiffusive flux cut) | 1.025 | 0.988 | ×1.07 (chunk 55) | 1.0020 | yes |
| `FESOM_FCT_STOPGRAD_AE=1` (only the limiter factors frozen) | 1.025 | 0.988 | ×1.07 | 1.0021 | yes |

* **The amplifier is the derivative of the Zalesak limiter factors.** Freezing them alone removes the burst. Both
  cuts move the ice gradients by ≤ 0.05 % (P* −2.9665e-2 → −2.9668e-2 with the factors frozen).
* **The ice is not involved.** `dynamics` keeps the burst, and at 30 d it is itself 7.5 % low in C_d.
* **Mechanism.**
  * In `zalesak_limit` the per-node bounds are max/min selections, and the factor is min(1, Q/P) with
    Q = bound − LO.
  * Where the limiter is active, ∂Q/∂S is a selection with weight 1, and P is made of the same small
    differences. So the limited flux's derivative with respect to the tracer is O(1) per step, not O(CFL).
  * On two cells tied to round-off, the selections hand the cotangent back and forth between the twins: an
    alternating mode that grows.
* **This overturns the expectation in ADJOINT_HORIZON.md §3** that freezing the factors deletes the stabilizing
  term. Here their derivative was the destabilizing one.
* **Provenance.** The factor switch is a process-wide environment variable read at import, and an inert copy of it
  once voided an A/B. Every `ice_cbar` row now records `fct_stopgrad_ae` as the library read it (95111da). The
  run above shows `true`.
* **Cost.** 1.25 GPU-h (four 30-d gradients), plus two CPU unit jobs (45 and 37 passed) and four CPU analysis
  jobs.

Lesson: a cotangent norm is a sum over the globe, and the cost's region says nothing about where the
cotangent grows. I17 named two ice-side suspects for a burst that sat 1.9 km deep at the equator. Dump the field
before naming a mechanism. And the exact subgradient of a limiter is a selection: where the forward ties two
values to round-off, it routes the cotangent between them with weight one. That is a growing mode, not a
sensitivity.

### 2026-10-09 (sea-ice adjoint, task I20) — the FCT limiter freeze as an `AdjointConfig` flag, and a test premise the limiter broke

Setup:
* I17e found the cure as a process-wide environment variable read at import (`FESOM_FCT_STOPGRAD_AE`).
* Task 20 makes it a per-config flag (37b76a9):
  * `AdjointConfig.freeze_fct_limiter` → `advect_one_fct(freeze_limiter=)` → `zalesak_limit(freeze_factors=)`.
  * There it puts `stop_gradient` on the vertical and horizontal factors `ae`. The forward is unchanged.
* The environment variable stays as the process-wide spelling of the same operation.

Results:
* **Registries.** Both flag registries pick the flag up (CPU 28011111, 28011112). On pi the forward is
  bit-identical and the gradient changes.
* **Kernel test on a sharp front.** The forward is bitwise, the gradient changes, and the flag equals the
  environment switch.
* **A test premise was wrong.** A second kernel test assumed the limiter is off on a smooth Gaussian blob, so the
  frozen-factor gradient should equal the plain one. It failed: 3981 of 150 720 entries differ, by up to 4.6. The
  limiter binds at a few % of the entries even there, and at those entries the factor derivative moves the
  gradient by O(1). The rewrite (a484946) checks two things instead:
  * the frozen-factor gradient against central FD at probes where the limiter is off;
  * that it moves only a few % of the entries, by O(1) (CPU 28011936: 37 passed).
* **End to end.** March 30 d with `--setting freeze_mixing+freeze_gm_slope+freeze_fct_limiter` (GH200 28011790,
  18 min):
  * P* 1.0252 and C_d 0.9882 of the full FD; the screen is clean (sustained 1.0020).
  * The environment-switch run of I17e gave 1.0250 / 0.9882 / 1.0021.
  * The 2e-4 difference in P* is the GPU run-to-run noise measured in I17e (1.2e-4).

Lesson: "the limiter is off on a smooth field" is a guess about a forward branch. A gradient test built on it
tests the guess, not the code. A test that needs a branch to be inactive should count the cells where the branch
is taken before it compares gradients.

### 2026-10-09 (sea-ice adjoint, task I22) — a larger α = β in the forward mEVP does not make the exact adjoint stable

Setup:
* The suggestion: raise α = β in the forward (1000 or more; a CD-grid discretization uses 1500), so that the mEVP
  stability condition αβ ≫ γ holds everywhere.
* The mode-study harness with a constant α = β = A field, through the aEVP code path with c_aevp = 0 and α_min = A.
  * Settings: 120 sweeps, the captured steps of 2013-01-01 and 2013-03-01, A = 1000 / 1500 / 3000 / 10000.
  * Cost: GH200 28013118, 5 min.
  * The exact tangent is the row `afrozen`.

Results (`runs/ice/modes/alpha_scan/summary.md`):
* **γ/αβ over the ice elements, maximum:**
  * January: 5.1 / 2.3 / 0.56 / 0.05.
  * March: 3.2 / 1.4 / 0.36 / 0.03.
  * At α = 250, about 10 % of the ice elements exceed 1, and the worst reach 30-130.
* **The exact tangent still grows at every A.** Largest |λ| of the one-step map:
  * 10^10-10^11 at 250;
  * 10^2-10^3 at 1000 and 1500;
  * 15-190 at 3000;
  * ≈ 4 at 10000.
* **The tangent-linear 1-day chain** (48 steps):
  * It passes 1e200 at step 30-33 for A = 1000 and at step 45-46 for A = 1500.
  * At 3000 it ends 10^40-10^55 times the FD.
  * At 10000 it is still −53× (Jan) and 21× (Mar) the FD of ln P*.
* **The forward, over one day of ice dynamics with the ice state held.** The ln P* sensitivity of the drift falls by:
  * 1-4 % at 1000, 9-13 % at 1500, 38-45 % at 3000, 86-87 % at 10000.
  * For ln C_d: ≤ 0.4 %, 1-3.5 %, 10-16 % and 41-48 %.
  * One step from the same entry state moves the velocity by 3-5 % rms at 1000-1500.
  * With 120 sweeps, a larger α means the stress relaxes less per step.
* **Reading.** αβ ≫ γ stabilizes the pseudo-time iteration, not the linearization: with γ/αβ ≤ 0.05 everywhere the
  exact tangent still grows about 4× per step.
  * This agrees with the frozen-sweep studies (I5e-I5g). There the full plastic term dζ/dΔ (θ = 1) was unstable
    at every raised α_t, and θ ≤ 0.97 was needed.
  * The forward stays bounded because the yield curve caps the stress. The linearization has no such cap.
* **Harness pitfall.** c_aevp = 0 puts sqrt(0) under jnp.maximum / jnp.where.
  * Forward mode only selects, so it is fine.
  * The VJP multiplies the zero cotangent by sqrt'(0) = inf, so the reverse 1-day chain was NaN from its first
    step in every run.
  * The tangent-linear chain carries the same growth (‖J_n…J_1‖ = ‖J_1ᵀ…J_nᵀ‖), and the table reports it.

Lesson: the mEVP stability condition is a property of the iteration, not of its derivative. A forward setting that
makes the iteration behave does not make the linearization contract when the linearized physics, the plastic
softening, has growing directions. And a constant written as a degenerate case of a formula (c = 0 in a sqrt)
carries that formula's derivative with it. Write the constant.

### 2026-10-09 (sea-ice adjoint, task I23) — the full plastic derivative breaks the mEVP iteration, not the VP problem; but stabilized it overshoots

Setup:
* Danilov's reading of I22: the problem is the derivative with respect to Δ. Then VP would share it, and the finding
  is "keep slightly less than 100 %". His question: is it partly the forward-backward pseudo-time stepping of
  EVP/mEVP, which has no built-in dissipation?
* Two tests at the captured steps of 2013-01-01 and 2013-03-01 (adjoint-ice-df f3b99b7, GH200 28014747, 5 min).
* T1, `ice_modes.py operator`: positivity of the linearized implicit VP operator at the step's final iterate u_N,
  A = C·(I − G').
  * Element level: the symmetric part of the stress Jacobian in the σ:ε pairing.
  * Global level: Lanczos on A's mass-weighted symmetric part.
  * Modes: θ 1 with P_r live, θ 1 with P_r frozen, θ 0.97, θ 0.
* T2: the frozen backward at θ = 1 with a fixed-point-preserving damped iteration,
  x ← (1−ω)·x + ω·F(x) with ω 0.5 and 0.8 (`frozen_tangent(omega)`, variants TLf*w).

Results (`runs/ice/modes/t23/summary.md`):
* **The VP problem is fine at θ = 1.**
  * No ice element has a negative symmetric part in any mode, including the exact derivative with P_r live
    (63 819 and 61 779 elements).
  * The divergence scatter is minus the transpose of the strain rate, metric term included (tested). So the
    mass-weighted symmetric part of A is ≥ 1 + drag: positive definite.
  * The implicit step's tangent is non-expansive in the mass norm. Lanczos finds nothing below 1.8.
  * The softest stiffness at θ = 1 is ~1e-9 ζ, along the plastic flow direction. At θ 0.97 it is 0.0075 ζ.
* **Damping the iteration makes θ = 1 stable.** Chain growth drops from 1.08-1.26 per step to 0.80-0.94, with P_r
  frozen or live. The instability is the undamped forward-backward iteration, as Danilov suspected.
* **But the stable θ = 1 adjoint is inaccurate.**
  * One-day P* is 1.29-1.36 (Jan) and 1.41-1.49 (Mar) of the FD, with pattern correlation 0.75-0.94.
  * θ 0.97 gives 0.99 / 1.03 with correlation 0.98-0.99, damped or not.
  * The FD itself is linear over h 1e-3 to 3e-2 (within 1 %), so this is not FD smoothing a kink.
  * Damping costs one-step C_d (0.69 at ω 0.5, 0.86-0.90 at ω 0.8); it recovers over the day.
* **Reading.** The full derivative leaves almost no stiffness along the plastic flow direction. The frozen
  linearization at the end of a 120-sweep, non-converged step then responds more strongly than the forward does.
  3 % of the viscous stiffness restores the forward's response.

Lesson: "the adjoint is unstable" and "the adjoint is wrong" were two problems with the same knob. Separate them
before reading a knob as a physical regularization. Here θ < 1 started as a stability fix. Damping shows that
stability does not need it, but accuracy does. And a positivity check of the linearized problem (element pairing
matrices plus the transpose identity of the discrete divergence) is cheap. It answers "would an implicit solver have
this problem too?" without writing one.

### 2026-10-10 (sea-ice adjoint, task I24a) — more sweeps cure the full derivative's instability, not its bias; θ ≈ 0.97 does not depend on the sweep count

Setup:
* Danilov after I23: the main reason is how EVP time stepping is organized, but extra steps are needed to keep
  the accuracy.
* The question: is θ < 1 a correction for the non-converged 120-sweep forward?
* Test: the one-day dynamics-only chain at 120, 500 and 1000 sweeps (α = β = 250), each against the FD of the same
  N-sweep forward. Rows: θ 0.9 / 0.97 / 0.99, θ 1 (P_r frozen) undamped and damped. GH200 28016284, 18 min.

Results (`runs/ice/modes/t24/summary.md`; ratio to the FD at h = 1e-2):
* **Stability comes back with sweeps.** θ 1 undamped blows up at 120 sweeps (1.23 / 1.13 per step). From 500
  sweeps on it decays like every other row (0.75 / 0.76).
* **Accuracy does not come back.**
  * θ 1 overestimates the one-day P* sensitivity by 23 % (Jan) and 37 % (Mar) at 500 and 1000 sweeps alike.
  * Its pattern correlation is 0.92 / 0.77, against 0.99 / 0.98 for θ 0.97.
  * θ 0.97 gives 0.98 (Jan) and 1.02-1.03 (Mar) at all three sweep counts; θ 0.99 gives 1.06-1.12.
  * C_d does not care about θ (0.98-1.00).
* **The FD itself.**
  * The forward's one-step P* response grows 5× from 120 to 1000 sweeps (the step converges further), but the
    one-day FD stays the same (−0.0262 Jan, −0.0209 Mar).
  * h 1e-2 and 3e-2 agree within 0.5 %. h 1e-3 is up to 6 % off, which is ulp noise of the forward. The harness's
    own reference picks h 1e-3 when the spread is ≤ 10 %, so ratios should be read against h 1e-2.

Lesson: separate a knob's two jobs by varying the thing it supposedly corrects. θ < 1 looked like a fix for 120
non-converged sweeps. With 1000 sweeps the instability is gone, but the best θ stays at 0.97-0.98, so θ is a
property of linearizing the plastic rheology, not of the solver. A converged VP solver whose adjoint uses the full
Newton derivative would overshoot the same way. A frozen-viscosity (θ = 0) adjoint undershoots.

### 2026-10-10 (sea-ice adjoint, task I24b) — the frozen-viscosity (Picard, θ = 0) ice adjoint loses half the P* sensitivity over 1-3 months

Setup:
* θ 0 freezes the viscosities in the adjoint (Picard). This is the usual simplification of VP adjoints.
* Coupled CORE2, Jan 2013, Arctic drift cost, exact + frozen_sweep. Setting
  freeze_mixing+freeze_gm_slope+freeze_fct_limiter.
* Gradients from the 21A base at 30/60/90 d (GH200 28016294-98, ≈ 1.9 GPU-h), against the 21B full FD
  (`df/bar_table_jan90_theta.md`).

Results, adjoint / full FD (all three h agree within 0.5 %; reverse traces clean in both):

| window | θ 0 P* | θ 0 C_d | θ 0.97 P* | θ 0.97 C_d |
|---|---|---|---|---|
| 30 d | 0.61 | 0.81 | 1.02 | 1.00 |
| 60 d | 0.55 | 0.77 | 1.05 | 0.98 |
| 90 d | 0.54 | 0.76 | 1.05 | 0.97 |

* **Picard's bias grows with the window and is not small for C_d.** In the one-day dynamics-only chain C_d was at
  0.80-0.87. In the coupled model it is 0.76 at 90 d, because the stress response feeds back through the ice
  state and the ocean.
* **A cross-check from independent runs.** The 21A gradients against the year-long FD runs of 21D give the same
  ratios at 30/60/90 d, to 0.004. The FD is reproducible.

Lesson: a "frozen viscosity" adjoint is stable for free, but at 1-3 months it reports about half the ice-strength
sensitivity and three quarters of the drag sensitivity of the model it differentiates. Its gradients point the
right way and are too small, by a factor that depends on the window. That is harmless for a descent direction and
harmful for any quantitative use (sensitivity maps, uncertainty, step sizes).

### 2026-10-10 (sea-ice adjoint, task I21) — the frozen-sweep ice adjoint holds for a year; the screen trips on one ice-thickness spike in October

Setup:
* Coupled CORE2 (zstar + TKE + GM + mEVP, dt 1800 s, float64), from 2013-01-01, Arctic ice-drift cost (window mean).
* Ice adjoint: exact + frozen_sweep θ 0.97. Setting freeze_mixing+freeze_gm_slope+freeze_fct_limiter.
* One GH200 per job:
  * 21A/B: 90-d base, grads, full FD.
  * 21C: 365-d base, every 10th boundary, 134 GB; grads at 180 and 365 d.
  * 21D: year-long FD runs at h 3e-3 / 1e-2 / 3e-2. They record the cost at 30/60/90/180/365 d, so they also re-check the
    90-d bar from independent runs. Plus one repeat of the base for the noise floor.
* Cost: 21C 5.1 GPU-h, 21D 6.5 GPU-h.

Results, adjoint / full FD at h 3e-3 / 1e-2 / 3e-2:

| window | P* | C_d | reverse trace (median / worst 3-chunk per step) |
|---|---|---|---|
| 60 d | 1.052 / 1.047 / 1.044 | 0.987 / 0.982 / 0.982 | 1.0003 / 1.009, clean |
| 90 d | 1.045 / 1.047 / 1.044 | 0.973 / 0.972 / 0.975 | 1.0002 / 1.009, clean |
| 180 d | 1.021 / 1.027 / 1.027 | 0.959 / 0.962 / 0.967 | 1.0001 / 1.008, clean |
| 365 d | 1.059 / 1.049 / 1.050 | 0.980 / 0.972 / 0.980 | 1.0003 / **1.055, flagged** |

* **The gradient passes at every window to a year.** The FD agrees across h to 0.8 %. A repeat of the year base
  differs by 1.4e-5 relative to the cost (GPU non-determinism), about 1 % of the smallest-h FD signal.
* **One flag at 365 d, in the ice-thickness cotangent.** The total-norm screen's worst 3-chunk stretch is 1.055 per step,
  around 2013-10-03.
  * The per-field trace puts it in the ice-thickness cotangent m_ice. In the half-day chunk that ends at
    2013-10-04 00:00 it jumps ×220 (×37 in the total norm).
  * One chunk further back, half a day earlier, the total norm is back at its level before the spike (1.35e-4 vs
    1.55e-4).
  * Smaller spikes of the same kind, all during the autumn freeze-up: m_ice on 2013-09-19 (×37), m_snow on
    2013-10-18 (×14) and on 2013-11-16 (×7.5).
  * Over the whole year the norm grows ×520 (10^2.7, 1.0003 per step). The net change over October is negative.
  * In that chunk the ice velocity cotangents change by ×0.99-1.00 and the stress cotangents by ×0.7-1.04.
    The spike is in m_ice alone; at the next boundary back m_ice is at 2.9e-5 again (2.6e-5 before).
  * The cell has not been located yet. Two candidates:
    * the ice advection's own Zalesak limiter (`ice_adv._fem_fct`, on m_ice, a_ice and m_snow). freeze_fct_limiter
      cuts only the ocean tracer FCT, so this limiter's derivative is live;
    * the thermodynamics at a freezing edge (cf. the ×462 one-day jump of the a_ice tangent at the advancing
      Okhotsk ice edge, 2014-01-04).
* **How the screen's sustained statistic sees a spike.** The statistic is the maximum over all 3-chunk windows, and
  the window that ends at the spike sees the jump without its recovery. So any single-boundary jump larger than
  1.03^72 ≈ 8.4× (24-step chunks) trips it, even when the norm recovers at the next boundary. The docstring says
  such a spike "cancels inside the window"; that holds only for the windows that straddle it.
  * Per field, apart from the spikes: S_old and T_old cross 1.03 only in the first reverse chunks (the ocean
    cotangent spinning up from zero, as at 60 d). t_skin and the stresses fail the log-spread test with isolated
    switches; none of these shows in the total norm.
* **Cost of a one-year adjoint.**
  * The reverse pass takes 2.98 h on one GH200: 17,520 steps at 0.61 s per step, the forward recompute from the
    stride-10 boundaries included. 180 d take 1.47 h.
  * The 365-d forward base takes 35 min; its boundaries take 134 GB on /work.

Lesson: once the plastic softening is right (θ ≈ 0.97, I19 and I24a), the mEVP ice adjoint of the coupled model is
stable and accurate for a full annual cycle. A year-mean drift sensitivity to P* comes out 5 % high and to C_d 2 %
low against FD, at 3 GPU-h. The one thing a year adds that 180 days do not is the autumn freeze-up. There the
ice-thickness and snow cotangents spike for half a day at a time, and the sustained statistic flags them. The spikes
do not compound and do not move the gradient. A spike the norm recovers from at the next boundary is a
switch-like event to localize, not a horizon.

### 2026-10-10 (sea-ice adjoint, task I25) — the full plastic derivative is exact for the converged VP step; θ ≈ 0.97 pays for linearizing at the unconverged mEVP iterate

Setup:
* One ice step on the stand of I23/I24a, Jan + Mar 2013, Arctic drift D, controls ln P* and ln C_d.
* Forwards:
  * the model's mEVP (α = β = 250) at 1000 sweeps;
  * the same sweep with a constant α = β = 3000 at 24000 and 48000 sweeps;
  * the same sweep with α = β = 10000 at 80000 sweeps.
* They share the fixed point, the implicit VP step. The large-α iteration is stable everywhere. FESOM's aEVP is not a
  converged control (I5c).
* Per forward we measured:
  * GPU repeat noise and the residual of one more sweep;
  * central and one-sided FD over h 3e-2 … 1e-6;
  * the one-step frozen-sweep tangent at θ 1 (S and live, undamped and damped), 0.99, 0.97, 0.9 and 0;
  * the θ = 1 excess over the FD, per node.
* The mEVP runs were repeated on CPU, which is deterministic.
* Code `ice_modes.py why` (9caea3b); GH200 28024620 (25 min), CPU 28024621/22.

One-step tangent / central FD of the same forward at h 1e-2, ln P*:

| forward | Jan θ 1 | θ 0.99 | θ 0.97 | θ 0 | Mar θ 1 | θ 0.99 | θ 0.97 | θ 0 |
|---|---|---|---|---|---|---|---|---|
| mEVP 250, 1000 sweeps, GPU | 1.28 | 1.11 | 1.03 | 0.71 | 1.50 | 1.18 | 1.08 | 0.82 |
| mEVP 250, 1000 sweeps, CPU | 1.43 | 1.13 | 1.04 | 0.71 | 1.65 | 1.20 | 1.09 | 0.82 |
| α 3000 (24000, 48000) and 10000 (80000) | 1.00 | 0.98 | 0.96 | 0.69 | 1.00 | 0.99 | 0.98 | 0.79 |

* **On the converged step the full derivative is exact.**
  * θ = 1 gives 1.00 in all three converged runs, in Jan and Mar. This is the form with P_r frozen, the stable form of
    the frozen iteration.
  * The damped live form also gives 1.00 once it has converged (48000 sweeps).
  * The converged FD is flat over h 3e-2 … 3e-4 (within 1.5 %) and noise-limited below 1e-4, so the linear regime is
    wide. The plasticity explanation (a linear regime narrower than the FD amplitudes) is refuted.
  * On the converged step θ 0.97 is 2-4 % low and Picard 21-31 % low.
  * C_d is 0.99-1.00 throughout.
* **The model's own sensitivity barely depends on convergence.** FD of the converged forward / FD of mEVP-250: P*
  1.04 (Jan) and 1.06 (Mar), C_d 1.00.
* **The overshoot comes from the linearization point.**
  * θ = 1 at the mEVP-250 iterate is 1.23 (Jan) / 1.41 (Mar) × θ = 1 at the converged state.
  * It depends on the round-off realization of that iterate: against the same FD, GPU gives 1.28 / 1.50 and CPU
    1.43 / 1.65.
  * θ 0.97 gives 1.03-1.04 / 1.08-1.09 on both.
* **Where: nearly rigid ice that the α = 250 iteration leaves deforming.**
  * In the converged solution, 28 % (Jan) / 31 % (Mar) of the box nodes touch an element with Δ < 10 δmin.
  * In the mEVP-250 iterate those nodes show Δ/δmin 70-420 (median 183-194).
  * They carry 63 % / 56 % of the θ = 1 excess, but only 7 % / 11 % of the FD response.
  * By the stability number at α 250, 87-90 % of the excess sits at γ/αβ 0.1-5 and 2 % above 5. These are not the few
    unstable elements of I5.
  * At a spurious Δ ≫ δmin the plastic tangent has almost no stiffness along the flow, where the converged ice is rigid
    with viscosity P/δmin. The linear response leaks through.
* **The mEVP-250 forward is not differentiable at small amplitude.**
  * Two GPU repeats differ by 7e-4 m/s. The large-α runs differ by 2-6e-5 at 24000-80000 sweeps and by 6e-16 at 120.
  * On CPU (bitwise repeatable) the central FD of D is flat over h 3e-2 … 1e-3 and erratic below 3e-4. The one-sided
    differences split by ±0.25 at h 1e-5 (Jan).
  * This is a deterministic but non-smooth dependence on P* below δ ln P* ≈ 3e-4, and it comes from the unconverged
    elements.
* **The live replacement-pressure derivative diverges undamped on the converged forward** (1e40-1e285). There the
  frozen iteration needs P_r frozen (S) or damping; once converged, live = S.

Lesson: θ < 1 is not a property of plastic rheology. For the VP step solved to convergence, the full (Newton)
derivative reproduces the FD to 1 % in both months, and the linear regime is wide.

The mEVP iteration at α = 250 is FESOM's setting, and its 120 or 1000 sweeps leave the nearly rigid part of the pack
deforming at 70-420 δmin. That barely changes the model's own sensitivity (4-6 %). But linearizing there makes those
elements plastically soft, and the full derivative overshoots by 25-65 %. Keeping 3 % of the viscous stiffness
re-stiffens them about enough.

So θ ≈ 0.97 is the price of differentiating a solver that has not converged. A converged forward could use θ = 1:
a large α with ~10^4 sweeps, or a Newton-type VP solver. At α = 250, more sweeps do not converge it (I24a).

### 2026-10-10 (sea-ice adjoint, task I21b) — the autumn cotangent spikes of the year adjoint sit on ice-free and snow-free nodes

Setup: the year reverse was rerun (GH200 28024222; a 1.3-h budget, so it stops after boundary ~470 by design). It
dumped the cotangents and the forward state at boundaries 521-523, 549-553, 580-582 and 637-639.

* **2013-10-03 (boundary 551).**
  * 84 % of |λ_m|² sits on one node and 99.98 % on ten. They form a cluster at 74.0°N 15.3°W, at the East Greenland
    ice edge.
  * The nodes are ice-free at 550, 551 and 552 (a = m = m_snow = 0).
  * λ_m there is 1e-7 at 550 and 552 and 5e-3 at 551. The node's other cotangents (a, snow, t_skin, u, v, T, S) do not
    change.
* **2013-09-19 (522), m_ice:** the same, at 74.0°N 16.7°W, ice-free.
* **2013-10-18 (581), m_snow:** at 72.3°N 157.7°W, on ice with a = 0.84 and m = 1.23 m but no snow.
* **2013-11-16 (638), m_snow:** at 70.3°N 62.9°E, on new ice with a = 0.02 and no snow.

Lesson: the spikes are the cotangent of a tracer at a node where that tracer is exactly zero.

* The zero is re-imposed every step (cut_off, clipping), so the spike does not travel further back.
* The parameter gradient gets nothing from it, because the tracer's sensitivity to the parameters is zero there. This
  is consistent with the year gradient matching the FD.
* The sustained statistic of the screen flags it anyway (I21).
* Not pinned: which operation inside the half-day chunk makes the derivative at the m = 0 or m_snow = 0 boundary
  (thermodynamics or advection).

### 2026-10-11 (sea-ice adjoint, task 26, farc) — the farc ice adjoint runs sharded over the 4 GH200 of one node

Setup: the farc one-step VJP needs ~100 GiB against ~80 on one GH200, even at chunk 1 with nested remat and the
batched PGF. Unified memory fits it but runs no reverse step in 3 h. The step had long been sharded and its gradient
tested, but only as one `jax.grad` over a short window; the long-window driver (`adjoint.chunked_grad`: chunks,
host boundaries, resumable legs) was one-device only. The joint is `adjoint.ChunkProgram`,
`integrate_sharded.sharded_chunk_program`, `core2_adj.build_model(dist=)` and `ice_cbar grad --dist N --transport`.
The dense base boundaries are folded on load, and a gradient chunk may span several base chunks (`base_factor`).

* **farc dist_4, coloured, per GPU:**

  | chunk | bwd temp | peak | reverse |
  |---|---|---|---|
  | 1 step | 31 GiB | 42 GiB | 0.9 s/step |
  | 24 steps | 40 GiB | 52 GiB | 1.2 s/step |

  With allgather the peak at chunk 24 is 70 GiB. A 2-day gradient takes 11 min.
* **Against the dense FD (fd_jan10):**

  | θ | window | P* | C_d | trace growth |
  |---|---|---|---|---|
  | 0.97 | 2 d | 1.017 | 0.999 | ×2 |
  | 0.97 | 5 d | 1.146 | 1.002 | ×961 |
  | 0.97 | 10 d | blows up | blows up | ×1.7e11, in u_ice/v_ice |
  | 0.9 | 2 d | 0.927 | 0.989 | ×1.05 |
  | 0.9 | 10 d | 0.936 | 0.978 | ×19 |

  The farc frozen sweep (4 km, α 500) contracts less than CORE2's, so farc uses θ 0.9.

Traps, in the order they were hit:

* **`jax.jit` embeds closed-over arrays in the program as literal constants.** A 400 k-element sharded array came out
  as one dense HLO constant. A sharded chunk program therefore takes its mesh, operator and halo maps as jit
  ARGUMENTS (`ChunkProgram.consts`).
* **A custom_vjp that closes over the mesh or the halo exchanger is fine on one device and broken when sharded.**
  On one device those are constants. Under `shard_map` they are tracers of the body, and remat re-traces the rule
  in the reverse sweep. Lowering then fails with `TypeError: No constant handler for type: DynamicJaxprTracer`.
  The frozen-sweep rule now takes both as explicit arguments (`halo.exchange_arrays`), as `ssh._ssh_implicit` already
  did.
* **XLA:CPU fake devices start independent collectives in a different order on each device.**
  * The 4-step chunk VJP deadlocked in a rendezvous (all-reduce against all-to-all or all-gather).
  * Worse, the padded and coloured transports returned wrong cotangents with no error: u_ice relative 0.9 and 1e5,
    d ln P* −1.6e6 against −0.0097.
  * With `XLA_FLAGS=--xla_cpu_enable_concurrency_optimized_scheduler=false` the three transports agree to 2e-7
    (gradients). The same programs agreed on GH200 throughout.
* **The sharded gradient equals the dense one only to the trajectory noise, not to rounding.** The sharded forward is
  not bitwise (FCT upwind flips, SSH cancellation; test_step_sharded gates the ice scalars at 2e-2), and the drift
  adjoint amplifies that:
  * one step: 1e-15;
  * 4 steps on CPU: 4.7e-5 (P*) and 2.5e-4 (C_d), and 0.23 relative L2 on the frozen-sweep u_ice cotangent;
  * GH200: the dense gradient alone spreads 7e-4 between runs.

  The check of the sharded adjoint itself is its own FD with an exact adjoint: C_d 3.8e-7, P* 2.1e-5.
* **An FD check under `freeze_mixing + freeze_gm_slope + freeze_fct_limiter` is not an adjoint check.** C_d reaches
  the ocean through the ice-ocean stress, so the frozen terms put the 4-step AD 1.7 % off the FD. At the same time
  the sharded and dense AD agreed to 3e-8. That 1.7 % was read as a sharding bug for an hour.

Lesson: the sharding of a long adjoint is glue around a tested sharded step, and its bugs are in the glue: closures,
placement, and the test harness's own device runtime. Check a sharded adjoint against its own FD with an exact
adjoint setting, and against the dense one only to the trajectory noise.

### 2026-10-12 (sea-ice adjoint, task 26, farc) — the farc long-window bursts were the ice FCT limiter's derivative; the low-order tangent ("fct_flux") removes them

Setup: the sharded farc ice adjoint (θ 0.9, exact ice mode, frozen sweep, `freeze_mixing + freeze_gm_slope +
freeze_fct_limiter`) passed at 2 and 10 days but blew up at 90 d (P* −9.67 and C_d +115 against FD −0.0244 and
−0.0385 at 10 d). Its reverse trace showed separate m_ice and m_snow events at days 3.25 (×278 and ×345), 12.5, 18,
24.5 (×7760) and 37.5 (×1200). The 10 d run at stride 1 had the day-3.25 event too (trace ×19), with AD/FD still
0.936/0.978.

* **Where:** a field-cotangent dump at day 3.5 put 99.6 % of |cot m_ice|² on ten coastal nodes in the Gulf of
  Anadyr (62° N, 175° E). The signs alternated, u_ice was 0 on the coast and 0.3 m/s offshore.
* **What:** one ice FCT step linearized offline at the base state (`runs/ice/shard_diag/fct_jac.py`, m_ice, other
  inputs held). Top singular value σ of the one-step tangent and the growth of (Jᵀ)²⁴, one 6 h chunk:

  | tangent | σ_max | (Jᵀ)²⁴ random | (Jᵀ)²⁴ Anadyr pattern |
  |---|---|---|---|
  | live limiter (the model) | 3.1e3–3.9e3 | 5e46–2e51 | 71 – 7.5e8 |
  | limiter factor ae frozen | 1.0007 | 0.81 | 0.27–0.29 |
  | low-order only | 1.0026 | 0.16 | 0.16 |
  | unlimited high-order (ae = 1) | 1.032 | 0.99 | 0.89–0.90 |

  The Zalesak factor ae = min over the element's vertices of min(tmax/fp, 1) has a derivative that the forward
  never sees: it divides by the antidiffusive flux sums and switches with the minimizing vertex.
* **A ratio mask is not the cure.** Freezing ae only where max|flux|/fp > R (R = 10, 100) left σ_max unchanged;
  R = 3 damped the Anadyr pattern but not the random one.
* **Freezing ae alone makes it worse.** The `IceConfig.adjoint_cuts` entry "fct_limiter" (ae under
  stop_gradient) blew the 10 d gradient up to P* −71, C_d −63, trace ×1.7e6, although its offline m → m tangent is
  stable. With ae frozen the limited flux stays linear in the antidiffusive flux, and that flux depends on u_ice: the
  loop u_ice → antidiffusive flux → m, a → ice strength → u_ice is then open. Cutting that path as well
  ("fct" + "fct_limiter") gives trace ×1.16 at 10 d.
* **The cut that holds is "fct_flux":** the whole limited antidiffusive correction enters the tangent as a constant,
  so the tangent of the ice FCT is the low-order tangent. It is the ice twin of the ocean's
  `AdjointConfig.freeze_advection`. The forward is bitwise unchanged. On CPU (CORE2 C-dump inputs) the cut's tangent
  equals the `_solve_low_order` tangent to 1e-15 (test_ice_adv::test_fct_derivative_options).

  | window | P* AD/FD | C_d AD/FD | trace max/first |
  |---|---|---|---|
  | 10 d, no cut | 0.936 | 0.978 | 19 |
  | 10 d, fct_limiter | blows up | blows up | 1.7e6 |
  | 10 d, fct + fct_limiter | 0.940 | 0.965 | 1.16 |
  | 10 d, fct_flux | 0.944 | 0.980 | 1.12 |
  | 30 d, fct_flux | 0.937 | 0.964 | 1.33 (largest chunk jump ×1.022) |

Lesson: an FCT limiter has three tangents, and only the low-order one stayed bounded here: the live limiter's
derivative is unbounded where the flux sums nearly cancel, and a frozen limiter factor leaves the antidiffusive flux
live and coupled back to the velocity. (It removed every FCT event; the 90 d window then failed on a different
burst, at day 35.75, in the next entry.) The ocean tracer advection had taught this already (freeze_advection); the
ice advection needed the same cut, and the measurement that decided it was a one-step tangent spectrum, which took
minutes on one CPU node, not another 90 d GPU run.

### 2026-10-12 (sea-ice adjoint, task 26, farc) — the day-35.75 and spring bursts were the mEVP load derivative on flickering thin ice; `adjoint_thin_mass` removes them

Setup: the farc ice adjoint of the previous entry (θ 0.9, exact ice, frozen sweep, cut "fct_flux") at 90 d gave
P* +0.0432 and C_d +0.0063 against FD −0.0305 and −0.0301. The reverse trace grew ×332 and the jump started at
day 35.75: chunks 143–140 grew ×6.4, ×5.9, ×2.7 and ×2.2, with m_ice in the lead (×28 in chunk 144 → 143).

* **Where:** a cotangent dump from a 37 d window reproduced the jump. 79 % of |cot m_ice|² sat on node 483043, a
  Franz Josef Land polynya at 63.9° E 81.0° N, 65 m deep. The node is nearly ice-free: concentration 0.002–0.05,
  thickness 0.03–0.7 mm in a saw-tooth with a period of about six steps.
* **The first guess was wrong.** cot m_ice ≈ 13 cot T(top) is the latent-heat ratio, which pointed at the
  thermodynamics and the top ocean layer. The tangent with the mEVP solve dark (every input stop_gradient) decays at
  the node instead: m 1 → 0.05 and T 1 → 0.007 in 24 steps.
* **Per-step VJP.** Walking 24 steps back from the dumped cotangent (sharded one-step VJP; the dense one needs
  ~85 GiB) showed the following:
  * a seed on the node alone reproduces the growth (cot m ×34, cot T ×56 in 24 steps), so the loop is local;
  * the growth is removed by:
    * the mEVP dark;
    * the cut of the new ice velocity into advection;
    * the cut of the velocity into the ice FCT;
    * stop_gradient of the mEVP load where it is below 50 or 200 kg/m²;
  * the ice–ocean stress cut and the ssh/ocean-velocity cut leave it.
* **The loop:** the node's m_ice changes its load (ρᵢm + ρₛmₛ)/a. Through the inverse load 1/max(load, 9 kg/m²) and
  the regularized mass in `mevp_setup`, the load sets the free-drift velocity of the nearly ice-free node. That
  velocity advects thicker neighbour ice into the node, and the incoming ice changes m_ice again. The node's load
  was 15–35 kg/m², above the 9 kg/m² floor, which bounds the forward velocity but not its derivative.
* **The cut:** `IceConfig.adjoint_thin_mass` [kg/m², 0 = off] puts inv_thickness and mass under stop_gradient
  where the load is below it, in the forward and in the frozen-sweep backward (which calls `mevp_setup` again). The
  values are bitwise unchanged. The setting is validated for mEVP under "dynamics" and "exact", and is available as
  `--ice-thin-mass`. Its tests are in `test_ice_adjoint_mode.py`:
  * the tangent is exactly 0 on thin-ice nodes and unchanged elsewhere;
  * a threshold of 0 traces the same step;
  * a positive threshold keeps the forward.
* **The spring bursts are the same thing.** The 180 d run with fct_flux alone blew up (P* −1.8e15). Going back from
  the window end, it first met one-chunk jumps at day 137.75 (×2e6), 133.25 (×25) and 124 (×5e5). A 139 d window
  reproduces all of them at the same boundaries. At day 137.75, 86 % of |cot m_ice|² is on node 592309 (135.0° E
  71.7° N, Laptev Sea near the Yana mouth), where the ice flickers: concentration 0, then 0.18 with 3 mm (load
  16 kg/m²), then 0 again, over two 6 h chunks. With the cut at 100 kg/m² the same 80 reverse chunks stay clean: the
  trace grows ×1.41 at most and no chunk jumps more than ×1.25.

  | run | P* AD/FD | C_d AD/FD | trace max/first |
  |---|---|---|---|
  | 30 d, fct_flux | 0.937 | 0.964 | 1.33 |
  | 30 d, fct_flux + thin 100 | 0.939 | 0.964 | 1.33 |
  | 90 d, fct_flux | −1.42 | −0.21 | 332 |
  | 90 d, fct_flux + thin 100 | 0.917 (0.890) | 0.880 (0.900) | 2.05 (largest chunk jump ×1.04) |
  | 139 d → 119 d reverse, fct_flux | — | — | 1.1e20 |
  | 139 d → 119 d reverse, fct_flux + thin 100 | — | — | 1.41 |

  The FD reference is fd_jan90; the values in brackets use fd_jan365. The two FD runs differ by 2–3 % at 90 d.

Lesson: a floor that regularizes a division bounds the forward, but not the derivative just above it. Ice that
appears and vanishes inside one chunk sits in exactly that range. A cotangent ratio is a hint, not a mechanism: the
latent-heat ratio pointed at the thermodynamics, and only the tangent with candidate paths cut, one step at a time
on the burst node, found the loop.

### 2026-10-13 (sea-ice adjoint, task 26, farc) — toward a year: θ trades accuracy for margin, a summer loop runs through the strength, and the freeze-up burst is a round-off lottery

Setup: the farc ice adjoint of the previous entry (exact ice, frozen sweep, κ0 1, cuts fct_flux, thin mass 100,
TKE and the GM slope's N² frozen), January start, Arctic drift cost.

* **180 d is stable at θ 0.9, but the ratio drifts down with the window.** It goes P* 0.939 / C_d 0.964 at 30 d,
  0.917 / 0.880 at 90 d and 0.865 / 0.854 at 180 d (fd_jan365), with no chunk jump above ×1.04. Thin mass 50
  gives the 90 d numbers to a relative 3e-5, so the thin cut costs nothing.
* **θ is the P* knob, not the C_d one.** θ 0.95 gives P* 1.015 / C_d 0.976 at 30 d and 1.026 (0.997 against
  fd_jan365) / 0.894 at 90 d. The 90 d trace has one u_ice spike at day 21.5 (×5, back to the background two
  chunks later). θ 0.97 blows up at 30 and 90 d (smooth u_ice-led growth from day ~27), although it is the default
  that passes on CORE2: the 4 km mesh has less margin. The TKE adjoint live with the C4 masks (long_window_tke)
  bursts on farc (S/T-led, days 60–70), so whether freeze_mixing explains the C_d shortfall is still open.
* **A year fails twice, for two different reasons.** The 365 d trace jumps ×3.5e49 in one chunk at day 279.5, and
  a 215 d window shows that days 213 → 204 also grow ×2 per chunk on their own (×1.7e5 in all). Both sit in thick
  compact ice (Chukchi Sea, west of Banks Island; A 0.8–0.98, h 2.4–3.2 m), not in thin ice.
  * **Summer: a loop through the strength.** Per step over one chunk (×1.85): the mEVP dark ×0.74, the whole
    strength frozen ×0.83, only its concentration factor exp(−C(1−A)) frozen ×0.84, only its thickness factor
    ×1.80, θ 0.5 or 0 ×1.25, cut "advect" ×1.22, κ0 0.5 or 0.25 ×1.83–1.90. The loop is A → strength → stress →
    u_ice → advection → A through the steep exp(−20(1−A)). New cut "strength_conc" (fffc271): ×0.83 at any θ
    0.9–0.97.
  * **Freeze-up: single ice steps, and not reproducible.** The day-279.5 chunk bursts ×1e21–1e34 in ONE ice step
    (one sweep's tangent |λ| ~1.5–2 at the frozen point, over 120 sweeps). In the first probe θ 0.9, 0.95 and 0
    burst and θ 0.8, 0.5 and κ0 0.5, 0.25 do not. In the second, from another checkout with the same code, θ 0.9
    is clean and θ 0.95 with κ0 0.25 bursts. GPU round-off moves the final iterate of the near-rigid, unconverged
    sweep, and with it the linearization. κ0 0.5, clean in the first probe, blows the full 30 d gradient up at
    day 25. No setting is safe, so the backward now checks itself: `adjoint_sweep_guard` (dfcda33) drops a
    step's mEVP derivative when its transposed sweeps grow past G (a contracting CORE2 step reaches 0.7–0.9).

Lesson: a per-step probe answers only for the round-off it ran with. When two probes of the same setting disagree,
the instability is a property of where the unconverged forward happens to stop, and a fix that "removes it" in one
probe has not been tested. Guard the step that can diverge, and measure how often the guard fires, instead of
tuning a parameter on one realization.

### 2026-10-14 (sea-ice adjoint, task 26, farc) — the year adjoint verified: the 1e-2 FD was summer noise, and the C_d shortfall is a constant bias, not frozen mixing

Setup: the year candidate of the previous entry (θ 0.95, κ0 1, cuts fct_flux + strength_conc, thin mass 100,
sweep guard 1e3; TKE, the GM slope and the FCT limiter frozen), January 2013 start, Arctic drift cost.

* **The year is stable.** Three legs, no burst, the guard never fired; the largest one-chunk jumps (×3.4 at days
  230–236) return to the background. Backward through the first half-year the cotangent becomes ocean-led and
  grows about ×1.04 per day (w_e, S, uv) while the ice cotangents stay at their 90 d size: the chaotic ocean.
* **The first year verdict (P* 1.22, C_d 0.73 against an h 1e-2 FD) was FD noise.** A twin forward restarted
  from the same day-90 boundary, with nothing perturbed, differs from the base by 0.00001–0.00035 (in h 1e-2 FD
  units) at 100–180 d, then 0.0039 at 210 d, 0.022 at 240 d and 0.007–0.010 at 270–365 d: 58 % of the FD of P*
  and 29 % of that of C_d at 365 d. GPU run-to-run round-off, amplified by the summer.
* **A larger step fixes it, if the forward survives the step.** At h 0.1 the noise drops tenfold and the central
  FD of P* agrees with h 1e-2 to 1–6 % through 240 d (linear); the year adjoint gives P* 1.033. The C_d ×1.105
  forward goes NaN at day 214 (summer, dt 900). The one-sided h 0.1 difference (0.913) and the central h 0.03
  pair (−0.02756 vs −0.02751 one-sided) agree: year adjoint C_d 0.911.
* **The C_d shortfall does not grow with the window.** Against the central h 0.03 FD it is 0.908 / 0.900 / 0.911
  at 90 / 180 / 365 d (30 d: 0.977). The FD itself moves ~3 % between h 0.01 and 0.03 at 60–180 d. A constant
  ratio points at the cost of a cut, not at an instability.
* **Frozen mixing is not the cause.** With the TKE + GM-live preset long_window_combined (merge of adjoint-gm4,
  branch ice-farc-tke 10419fa) the 90 d reverse bursts ×80 in one day at day 62, in one place: a polynya in a
  Franz Josef Land strait (47.7°E 80.7°N, a 0.015) where the convective column has weak stable interfaces,
  N² 1e-7–3.5e-7 at 70–80 m and 135–190 m, with Kv dropping from 0.1 to ~3e-3. These interfaces lie between the
  preset's 1e-8 cut and 1e-6. The TKE session's year masks ml6 (tke_pr_cut and tke_ml_cut 1e-6) remove the
  burst: 90 d stable (max/first 23, transient ×2–3 jumps), P* −0.03064 and C_d −0.02600 against −0.03075 and
  −0.02593 with mixing frozen (0.3 %). The bias sits in the ice cuts (strength_conc ~3 points at 90 d, θ 0.9 → 0.95
  +1.4 points, the low-order ice advection tangent, the raised α/β of the backward sweeps).
* **θ 0.95 is the farc limit.** θ 0.97 with strength_conc and the guard still blows up at 90 d (×4e133): smooth
  ice-velocity-led growth of ×10–80 per 6 h from the first reverse day (~30 March), with no single-step event and
  no guard trip, since each step's sweeps stay below 1e3 and the growth runs across steps.
* **Plotting a sharded cotangent.** The dense cotangent of an entity is the SUM over all its copies, owned and halo
  lanes (`core2_adj.dense_cotangent`). Taking the owned lanes only draws the partition seams as lines across the
  sensitivity maps.

Lesson: before blaming the adjoint on a long window, rerun the base from a shared boundary and measure the FD noise.
The FD step then has to beat that noise, stay linear, and keep the perturbed forward alive; on farc in summer no single
h does all three for C_d, so two different FDs (one-sided h 0.1, central h 0.03) were needed to pin the year value.

### 2026-10-15 (sea-ice adjoint, task 26, farc) — a 6 h chunk from a fixed start does not measure the window bias

Setup: the year candidate (θ 0.95, κ0 1, cuts fct_flux + strength_conc, thin mass 100, sweep guard 1e3; TKE, the
GM slope and the FCT limiter frozen), January 2013 start, Arctic drift cost; C_d 0.908 at 90 d against the central
h 0.03 FD.

* **The probe.** For 6 h chunks started from the stored base boundary (12 January, 3 March, 23 March), the AD
  derivative of the chunk's own drift contribution, compared with a central FD at h 1e-2. Running the base twice
  puts the GPU noise at ≤ 0.4 % of the difference (`runs/ice/shard_diag/step_cd.py`, `step_cd2.py`).
* **What the chunks say.** The candidate gives C_d 0.95–0.97. Without strength_conc, or without both cuts, the
  ratio is the same to three digits; θ 0.97 and 0.99 do not move it; θ 0 loses 10–17 %. Two or four times as many
  transposed sweeps overshoot (1.16–1.43), because the fixed point of the linearised sweep map responds more than
  the unconverged 120-subcycle forward does. κ0 2 (half the raise of α/β) gives 0.992 on all three chunks with no
  guard trip; κ0 4 and κ0 → ∞ (no raise) trip the guard on every step.
* **The 90 d window does not follow.** κ0 2 and 1.5 at 90 d give C_d −0.02595 / −0.02594 and P* −0.03086 /
  −0.03083, against −0.02593 / −0.03075 with κ0 1 (< 0.4 %); both stable (max/first 2.07, no guard trip). The λ
  that the 120 transposed sweeps leave unconverged passes to the start state of the iteration, the previous step's
  u_ice and σ, and is collected there. A chunk started from a fixed state drops that remainder, the window counts
  it: κ0 moves sensitivity between steps without losing any. The cuts are invisible per chunk for a related reason,
  since strength_conc and fct_flux act through the ice state that later steps inherit.

Lesson: a per-step or per-chunk derivative check from a fixed start state tests how the gradient is split in time,
not the total over the window. When the backward of an iterative solver hands its unconverged remainder to the
previous step, a deficit at the chunk level can vanish on the long window. Before acting on a chunk-level bias,
check it on the window it is meant to explain.

### 2026-10-16 (sea-ice adjoint, task 26, farc) — the C_d shortfall is the sum of the cut costs

Setup as in the previous entry (θ 0.95, κ0 1, thin mass 100, sweep guard 1e3, January 2013, 90 d, Arctic drift
cost). One 90 d run per variant, ratios against the central h 0.03 FD for C_d (−0.02857) and the h 0.1 FD for P*
(−0.03003):

| ice cuts | ocean FCT limiter | C_d | P* | reverse max/first |
|---|---|---|---|---|
| fct_flux + strength_conc (year candidate) | frozen | 0.908 | 1.024 | 2.1 |
| fct_flux + strength_conc | live | 0.907 | 1.024 | 2.1 |
| fct_flux | frozen | 0.942 | 1.042 | 15 |
| fct_limiter + strength_conc | frozen | 0.921 | 1.013 | 112 |
| fct_limiter | frozen | 0.960 | 1.021 | 11 |

* **The costs add up.** strength_conc costs 3.4 points of C_d with fct_flux and 3.9 with fct_limiter; the low-order
  ice advection tangent (fct_flux instead of fct_limiter) costs 1.8 without strength_conc and 1.3 with it. Freezing
  the ocean FCT limiter costs nothing (0.1 point), frozen mixing 0.3 % (earlier entry). θ 0.9 → 0.95 added 1.4
  points; the remaining ~4 % at θ 0.95 with fct_limiter alone is within what θ < 1 and the FD itself (~3 % between
  h 0.01 and 0.03) can explain. No hidden error is left.
* **Accuracy costs stability.** fct_limiter keeps the high-order ice advection tangent but brings back transient
  u_ice-led spikes (×4 per chunk with fct_limiter alone, ×13–77 above the candidate with strength_conc, each gone in
  1–2 days, no guard trip). Without strength_conc the year fails in summer. The year candidate keeps fct_flux +
  strength_conc; for winter windows up to 90 d, fct_limiter alone gives C_d 0.96 and P* 1.02.
* **The summer year reverse is not reproducible.** A 6-hourly repeat of the year candidate (for an animation) has a
  u_ice-led burst on 19–21 August (max |λ_u| ×1e4, no guard trip, since the growth runs across steps), absent from
  the verified year run. It leaves a local m_ice sensitivity patch in the Lincoln Sea that holds 60–90 % of
  Σ|λ_m|² from 20 August back to June. One guard trip (×2.9e80) in the repeat's first leg, none in the verified run.

Lesson: when an adjoint is stabilised by several derivative cuts, measure each one's cost on the window that
matters, one run per cut, before looking for a deeper error. Here the cuts explained the whole C_d shortfall, and
the trade-off between them (accuracy against summer stability) is a choice to state, not a bug to fix.

### 2026-10-10 (combined adjoint, branch adjoint-combined) — the TKE preset and the frozen-sweep ice adjoint run together to 90 days; freezing the GM slope is what costs accuracy

Setting `comb`: `long_window_tke()` cuts + `freeze_gm_slope`, ice `adjoint_mode="exact"` with
`adjoint_damping="frozen_sweep"`, θ 0.97, α-κ 1. TKE costs (J_MLD, J_Tfull, North Atlantic subpolar box)
on the C5 bases and FDs; ice drift costs on the ice-session bases and FDs. GH200, ≈15 GPU-h for 10, 30,
60 and 90 days.

* **The merge does not change the forward.** One CPU day from 2013-01-01 on adjoint-tke and on the merged
  branch: all 42 carry leaves at both boundaries, the MLD and the box-T sums are bitwise equal. On GPU the
  merged forward differs from the old bases by drift 1e-6 to 4e-6 relative and T sums 2e-9, the same as a
  repeat of the same code (7e-6 to 1.2e-5, 2e-9). A GPU bitwise check cannot tell a code change from
  atomic-add noise; the CPU check can.
* **The ice adjoint barely moves the TKE gradients, the GM slope freeze does.** At 10 days `comb` and
  "preset + GM slope freeze, ice prescribed" agree to a few %, and both miss where the preset with GM live
  passes: July J_MLD c_k 44 / 53 % against 3.8 %, January J_MLD alpha 28 % against 6.9 %. At 30 days the
  July c_k miss is gone (4 %) and January J_Tfull c_k is better frozen (32 % against 63 %). At 90 days
  January J_MLD c_k and cd miss (12 and 15 %; preset with GM live 3.5 and 7.7 %) and January J_Tfull is
  about twice the reference error (28-57 % against 11-22 %). July passes every constant at 90 days.
* **Ice gradients stay inside the bar with TKE live.** Adjoint/FD for P* and C_d: 10 d Jan 0.970 / 1.003,
  Mar 0.955 / 1.007, Jul 0.992 / 0.987; 30 d Jan 1.008 / 0.997, Mar 1.011 / 0.996, Jul 0.985 / 0.989,
  Antarctic 0.918 / 1.008; Jan 60 d 1.035 / 0.988, 90 d 1.031 / 0.983. The frozen-TKE references are
  1.020-1.047 for P*, so live TKE is as close or closer.
* **What the traces show.** No runaway anywhere. January ice drift: one shallow Beaufort-shelf column
  (134.6°W 69.4°N, 5 levels) holds 100 % of the TKE cotangent at day 6 (×80-×111 for half a day, gone the
  next); it reproduces on a repeat and the gradient does not change. The March 30-day and January 90-day
  salinity spikes (×10, ×12) are the FCT-limiter event of I17e: with `freeze_fct_limiter` the traces are
  clean (max/final 1.9 and 1.35) and the gradients identical to four digits.
* **GM live with the ice adjoint, one window.** January 30-day drift with the GM slope live: the first run
  burst ×327 at day 22.5 (TKE cotangent 0.36), P* 0.958. A repeat of the same job did not burst
  (max/final 1.47) and gave P* 1.007, C_d 0.998. The burst is a switch decided at round-off, not a
  property of the setting; one run says nothing about how often it fires.

Lesson: when two fixes were each validated with the other part frozen, run the combination with each
freeze toggled on its own, so the cost can be attributed. Here the expected risk (ice and TKE adjoints
interacting) was small, and the measurable loss came from a freeze carried over as a precaution. A
burst seen once on GPU needs a repeat before it counts against a setting.

### 2026-10-11 (combined adjoint, branch adjoint-gm4) — the GM-live burst was the mixing length's N² derivative in one inverted shelf cell; masking it as the Prandtl derivative is masked lets GM stay live

Setting `gmlm`: `long_window_tke()` + `tke_ml_ratio=100` + `tke_ml_raw_cut=-1e-6` + `freeze_fct_limiter`, GM/Redi
differentiated in full, ice frozen-sweep as in the 2026-10-10 entry; now `AdjointConfig.long_window_combined()`. GH200,
≈ 40 GPU-h for the GM stages 4-10.

* **Where the burst sits.** January 30-day ice drift with GM live burst in two of four runs (P* 0.958 and 1.525 of the
  FD); a repeat of the same job gives 1.007, so GPU round-off decides which run fires. Cotangent dumps at boundaries
  38-47 put both stages in one cell: node 44012 (14.7°W 80.2°N, Northeast Greenland shelf, 13 levels), interface 10.
  The TKE cotangent jumps ×1000 there at boundary 45 and is kicked again ×77 at boundary 41, after which the salinity
  and TKE cotangents stay high for the rest of the window. The cell is inverted (raw N² −3.7e-5 … −6.9e-5) while the
  smoothed N² is a small positive residual (4.7e-6 → 1.5e-7 → 9e-8), above `tke_ml_cut` = 1e-8, so dmxl0/dN² =
  −mxl0/(2N²) is live and large. The Prandtl cuts already covered the cell; the mixing length did not.
* **Every GM-side fix missed.** Masking the GM N² inputs at inverted / residual interfaces: three of four runs burst.
  An ECCO-like steep-slope cut (|s| > 2e-3): one of three runs 9 % off. Cutting only the slope's N² path: clean in five
  runs, but as inaccurate as `freeze_gm_slope` (January box T at 90 days 23.5 % vector error, July MLD 12.9 %).
  Freezing the K33 term: all three runs ×1e6 from the window start (K33 = Ki s² ∝ 1/N⁴ is anti-diffusive in the
  tangent once its derivative is dropped from the rest).
* **The fix and its accuracy.** Three January 30-day ice runs: P* 1.007, C_d 0.999, equal to four digits. Ice adj/FD − 1
  (P*/C_d): January 60 d −3.1/+0.4 %, 90 d −2.8/+1.1 %, March 30 d −0.9/+0.2 %, July 30 d +1.6/+1.1 %, Antarctic
  30 d −8.2/+0.8 % (the same with GM frozen). TKE: window-mean MLD within 8.4 % for every constant at 30, 60 and 90 days
  in January and July, July box T within 2.3 %, January box T within 5.1 % at 90 days (vector 4.6 %; unmasked GM
  live 8.8 %, slope frozen 33 %) and missing at 30 and 60 days (vector 26 / 28 %; unmasked 15 / 18 %), the January box-T
  error every setting has.
* **Milder masks.** R* = 100 with raw* −1e-5: clean in three runs, January box T at 30 / 60 days 19.7 / 19.8 %. R* = 100
  alone: clean in two runs, 14.5 / 18.2 %, i.e. the unmasked accuracy. The raw mask is what costs January accuracy; it
  is kept in the preset until R* alone has the full 30-90-day check.

Lesson: when a burst sits in one cell, list every derivative that cell feeds before cutting a whole scheme. GM was the
switch that let round-off pick the run, so the GM fixes treated a symptom; the amplifier was a TKE derivative whose
sibling, the Prandtl number, had been masked days earlier for the same reason. A mask added to one derivative of a
quantity belongs on every derivative of that quantity.

### 2026-10-11 (combined adjoint, branches adjoint-gm5 / adjoint-gm6 / adjoint-fwd) — the January box-T error sits on the convective switch, and neither a smooth convection nor the unsmoothed N² in the forward model fixes it

Setting `gmlm` / `gmlmr` as in the previous entry, ice frozen-sweep θ 0.97, GH200. Cost: January J_Tfull (box mean of
full-depth temperature in the subpolar North Atlantic) against central differences at h = 0.01 (h = 0.03 within a few %);
6-day values come from the difference runs' running sums. About 12 GPU-h for stages 11-15. Every forward change below is
an opt-in `TkeConfig` field; the defaults stay FESOM2, bitwise.

* **Ratio-only masks (`gmlmr` = `gmlm` without `tke_ml_raw_cut`).** No burst. January J_Tfull vector error at 30 / 60 /
  90 days goes from 26.0 / 27.7 / 4.6 % to 14.5 / 18.2 / 8.2 %; at 90 days alpha goes from 4.6 to 18.5 %. January MLD
  stays within 6.6 %, July MLD alpha is 10.2 % at 30 days. The preset keeps the raw mask.
* **Where the switch acts.** In the box interior (0-500 m), smoothed N² < 0 at 11-44 % of the January interfaces over
  days 0-45 (July 0.3-10 %). At 80-95 % of those the bump to 0.1 m²/s binds, so Kv has no N² derivative there. Over the
  whole mesh about 250k of the 300k interfaces with N² < 0 have |N²| < 1e-6 s⁻².
* **The switch differentiated as a ramp, backward only (`AdjointConfig.conv_surrogate`).** A centred ramp
  w = clip(1/2 − N²/(2d), 0, 1) blows the reverse sweep up in its first chunk (×1e15 to ×1e30 for d = 1e-5 to 1e-7). On
  the stable half of the band the forward Kv is the closure's (1e-5 to 1e-3), so the linearised flux Kv·N² has the
  diffusivity Kv_in − 0.1·N²/(2d), which is negative at a depth that does not depend on d. The one-sided ramp
  w = clip(−N²/d, 0, 1) is stable. Vector error at 6 days: 6.0 % without it, 11.6 % with d = 1e-6, 18.1 % with 1e-5. At
  30 days: 14.9 % → 4.9 % with d = 1e-6 (c_eps 10.4 → 4.3, c_k 74 → 11, cd 102 → 0.8 %). The onset derivative carries
  the sensitivity missing at 30 days and costs accuracy at 6. It stays an option, not in the preset.
* **The same ramp in the forward model (`TkeConfig.convection = "ramp"` / `"ramp_kv"`).** The exact adjoint explodes in
  every form. Ramp on Kv and Av with smoothed N²: ×1e40 by day 6. With unsmoothed N²: ×2e5 by day 6, ×1e25 by day 30. Kv
  only, Av on the switch: ×1e5 by day 6, ×6e26 by day 30. With d = 1e-6 about 180k interfaces sit at partial mixing (the
  switch gives about 232k the full 0.1), each with dKv/dN² = 1e5. The backward-only ramp applies the same slope to cells
  the forward model mixes fully, which is likely why it survives; that is not measured. The forward model hardly moves:
  J_Tfull changes by −6.8e-5 to +1.1e-4 of 5.94 at 30 days, and the 30-day mean MLD by 0.7-3.3 % rms.
* **Unsmoothed N² in the TKE closure (`TkeConfig.n2_source = "local"`).** No TKE masks are needed at 6 days: 9.1 %
  vector error with only `freeze_fct_limiter`. By 30 days the reverse sweep grows smoothly ×1.5e8, carried by the TKE
  cotangent. Neither the small-|N²| cuts nor the full `gmlm` masks change that growth (×1.5e8; 12.5 % at 6 days). The
  ratio and raw masks are idle here, since the N² the closure reads is the raw one. The growth is not located.
* **The reference moves with the forward model.** The 30-day difference quotient for c_k is −6.3e-5 with the FESOM2
  forward and +2.8e-5 with unsmoothed N², while h = 0.01 and 0.03 agree within each forward. Part of the January error
  is a weak sensitivity whose sign depends on the trajectory.

Lesson: a switch with a zero derivative is a mask the forward model applies to itself. Count how many cells sit next to
its threshold before smoothing it in the forward model: here 85 % of the convecting cells are within 1e-6 of N² = 0, so
a smooth convection turns that population into a large, real sensitivity, and the exact adjoint follows it. A field the
forward model smooths (here N²) can be the reason several masks exist, but removing the smoothing exposed a growth that
none of those masks cover.

### 2026-10-17 (combined adjoint, branch adjoint-yr-y3) — the one-year preset; FDs that perturb from a given date show which months the error comes from

Setup:
* Cost: the one-year window-mean MLD in box `natl_subpolar`, from 2013-01-01, 2013-07-01 and 2007-07-01.
* Controls: ln c_k, ln c_eps, ln cd, ln alpha and ln k_gm.
* Physics: the all-on model with the frozen-sweep ice adjoint (sweep guard 10, thin-ice cut 100, ice cuts `fct_flux`
  and `strength_conc`).
* GPU runs: 28176673, 28196034-6, 28201390-3.

Results:
* **The first year setting missed k_gm.** It cut the mixing length's N² derivative below 1e-6 to stop a 1995 burst.
  With it, k_gm was 18 % small on both July windows, while the four TKE constants passed.
* **When the gradient builds up.** A new `tkegrad --grad-trace` option writes the accumulated control gradient after
  every reverse chunk. Its value at boundary c is the sensitivity to the control over chunks c to the end. A central
  FD whose perturbation starts at boundary c (from the base run's saved state) measures the same number.
* **The 1e-6 cut cost k_gm in every month.** It removes the derivative on 33-46 % of the box's interfaces in winter.
  The k_gm shortfall was already 9 % for perturbations starting in late February. Relaxing that cut to 1e-8 removed it.
  Relaxing the Prandtl cut or unfreezing the FCT limiter did not.
* **With 1e-8 (`year_window_combined`), late winter and spring are exact.** For perturbations from late January to
  mid-April, the adjoint matches the FD within 1 % for cd and k_gm (July 2013). All five gradients rose together over
  those months, by about 11 %.
* **The remaining error comes from July to January.**
  * On July 2013, cd ends 15 % and alpha 14 % too large. The cd excess comes from three periods: +0.12 in July-August
    (FD +0.005), +0.19 in September-October (FD -0.42) and +0.20 in November-January.
  * The 1e-6 setting has the same July-January excess. Its TKE pass on July 2013 was a winter shortfall cancelling it.
  * On July 2007, k_gm is 12 % small, again from July-January.
  * The window from January 2013 passes all five within 5.8 %.
* **The FD reference holds.** h = 1e-2 and 3e-2 agree within 0.9 % (cd, July 2013) and 1.6 % (k_gm, July 2007).
* **A repeat of the run** agrees with the first one to 1.2 % in cd and 4 % in k_gm through the winter.

Lesson: on a year window, check every control, and check when the gradient builds up, not just its final value.
* A cut can cost one control while the others still pass because errors from different seasons cancel.
* A per-chunk gradient trace, set against FDs that perturb from a given boundary, shows which months are wrong.
* Not pinned: the source of the July-January error.

### 2026-10-20 (CORE2 GPU speed, A6) — a chunk call that blocks the host serialises everything the host does between chunks

The production loop builds each chunk's forcing on the host after the previous chunk returns. The
chunk call blocks: the CG's while loop syncs the host every iteration, so the call does not return
early and leave the GPU running. On 4 A100 the forcing build was 12.6-13.2 ms of an 84.4 ms step
(job 28282453), all of it serial. `fesom_jax/run.py` now submits chunk i+1's build to a single
worker thread before it dispatches chunk i (`FESOM_FORCING_PREFETCH=0` turns it off), and the gap
fell to 0.08 ms/step: 73.92 ms, -12.4 % (job 28284314). The build itself is unchanged and runs in
the same order, so the result is bitwise the serial loop on CPU
(`test_run_entry.py::test_forcing_prefetch_bitwise`, both forcing modes). General rule: measure the
host time between device calls separately from the time inside them (`gpu_profile.py time` prints
both); when the call blocks, async dispatch does not hide host work and a thread does.

### 2026-10-20 (CORE2 GPU speed, protocol) — a noise floor measured inside one job is too tight for a run from another job

The GPU judge compares a candidate's state after 96 steps with a base run, field by field, against
the base's noise floor: the largest relative difference over all pairs of 4 repeat runs in one job.
A same-code run from another job fails it almost always. Leave-one-out over 5 same-code runs (4 in
job 28282453, 1 from job 28284314, whose single-chunk noise run never prefetches and so compiles the
same program) put the held-out run's worst field at 1.12-1.85x the floor in all 20 draws (median
1.45x, job 28286319), and the cross-job run sat at ~1.75x in `ssh_rhs_old` against every one of the
four in-job runs. Runs inside one job resemble each other more than runs in different jobs do. The
compare step now defaults to `--factor 2` (`scripts/perf/gpu_profile.sbatch`, `NOISE_FACTOR`). A
change that is round-off only should look like that A/A draw: no field consistently above ~1.8x
against every base run. By that test the gathered SSH solve's uv at 1.54x (job 28283307) is a
rerun. Compare the 1.05 tie margin of the restart check (2026-09-27 above): that margin covers a
sampled spread; this one covers a spread sampled in the wrong place.

### 2026-10-20 (CORE2 GPU speed, A5) — a cheaper halo transport made the step slower because XLA re-laid the whole step level-major

On 4 A100 the default all_gather halo spends 34 ms of a 74 ms step in NCCL: each exchange gathers every
device's whole local array. Two cheaper transports moved far fewer bytes and gained nothing: padded
all_to_all (NCCL 4.3 ms of cost, step unchanged, job 28283046) and a compact all_gather of only the lanes
other devices read (NCCL 13.8 ms, step -4 %, job 28286769). In both builds the other kernels grew by 14-23
ms, single-launch 3-D kernels by 5-10x. An `optimization_barrier` around the exchange did not help (+4 %,
jobs 28286309-11), so it was not fusion. The optimised HLO showed the cause: the node arrays turned
level-major (`f64[48,32073]` 4610 times against 1059) and the transposes went from 70 to 205-293. The level
sweeps (`ops.tdma`, the TKE min-scans and Thomas solve) `moveaxis` the level axis to the front for
`lax.scan`; under all_gather the full-array all-gathers pin every exchanged field node-major and those
transposes are materialised, but once the collectives touch only a small buffer, layout assignment makes the
sweeps' transposes free by laying the whole step out level-major, and the gather-heavy kernels pay.
`FESOM_COLUMN_UNROLL=1` runs the sweeps unrolled on the `[..., K]` arrays, with no transpose: compact +
unroll is 56.89 ms, -23 % (job 28287270). fesom3-jax hit the same flip next to a Pallas call (83 -> 142 ms).
General rules: count transposes and layouts in the optimised HLO whenever a change that should be cheaper
is not; a `moveaxis` around a scan is a layout decision handed to XLA. The unrolled sweeps are bitwise in
isolation but 1 ulp off in the full CPU step (XLA:CPU contracts across the now-fused producers), and the
C-replay gates still pass with them on (job 28287269).

### 2026-10-20 (CORE2 GPU speed, mEVP wide halo) — a redundant halo is bitwise only if the redundant nodes sum in their OWNER's order

The sharded mEVP refreshed its node halo after each of 120 subcycles. The wide halo gives each shard K rings of
ice lanes and refreshes (u, v | sigma) once every K subcycles (`fesom_jax/ice_wide.py`; 240 instead of 344
collectives per CORE2 step on 4 A100 at K = 8, -9 to -10 % at K = 4-12). The plan's rule "standard lanes
first, in the standard order" keeps an OWNED node's `scatter_add` order, but it is not enough: an outer-ring
node that shard r computes redundantly must also get its owner's bits, and r's lane order is not the
owner's, so a segment-sum on the ice lanes would round differently and the difference would reach the owned
lanes K subcycles later. The fix is to not scatter on the ice lanes: each ice node carries its elements'
`[elem, vertex]` slots in its owner's standard lane order and sums them from zero one add at a time (a
trailing `+0.0` for a pad slot changes nothing), and the precompute (the ssh-tilt scatter) stays on the
standard lanes and travels with the inputs. With that the owned lanes are bitwise on CPU at K = 2..60, over
96 steps of full physics. Two smaller traps: (1) XLA removes a trip-count-1 loop and inlines its body; the
inlined subcycle rounded differently (K = 7, remainder 1: 1-ulp differences on 8.6 % of owned velocities),
so no block may be a single subcycle. (2) A negative control is needed and must use a small K: a skipped
refresh at K = 2 must break the owned lanes; at large K a stale outer ring has decayed before it arrives.
On GPU the same arithmetic in another order (deterministic gathers instead of atomic scatters) sits above the
2x noise judge in 5 of 7 draws (worst 10x, under Hudson Bay ice), away from every partition seam; the noise
floor measures one program's atomics, not a program change in the most amplifying component, which is a
question for the judge, not a bug in the halo. Also: the noise states are the folded arrays with pad and
halo lanes, so a change that only touches garbage lanes (here sigma on extended-halo elements) fails the
folded compare at 15-25x; compare owned lanes before reading a FAIL.

### 2026-10-20 (CORE2 GPU speed, protocol) — a max-based noise judge fails a pure reordering when the noise has rare discrete events; compare pair distributions instead

The mEVP wide halo (one exchange every K subcycles, `ice_wide.py`) is bitwise the per-subcycle mEVP on CPU over 96
full-physics steps, yet on 4 A100 it failed the single-draw judge in 5 of 7 draws, once at 10x the floor in
density and salinity at one Hudson Bay node under ice. Its ice lanes sum node contributions by ordered gathers
instead of atomic scatters, so on the GPU it is another summation order; over 96 steps such round-off grows
chaotically and sometimes flips a discrete switch at one node, which a floor taken as the maximum over 6 pairs has
not seen. `scripts/perf/noise_ab.py` runs the right test: 4 runs of each program, every within pair and every cross
pair per field on owned lanes. On 4 GH200 (job 28290759) the cross pairs looked like the within pairs (largest
median ratio 1.30, at most 2 of 16 cross pairs above the within maximum, in fields whose within pairs hold the same
rare events), so the change is round-off only; it is -10 to -11 % (K = 8 / 12, jobs 28290739-40). Rule: a GPU
fidelity judge for a value-preserving change needs repeats of BOTH programs and a distribution comparison; one
draw against a max floor is a screen, not a verdict.

### 2026-10-20 (CORE2 GPU speed, A2) — a Python-unrolled level sweep fuses into one kernel that recomputes the recursion O(K²) times; a one-thread-per-column Pallas kernel is O(K)

Unrolling the level sweeps in Python (`ops.unrolled_scan`, `gpu.column_unroll`) fixed the layout flip, but XLA then
fused each sweep into ONE kernel whose root concatenates the 48 level columns: every output element re-evaluates the
recursion from the first level (the back-substitution of `impl_vert_visc` on the elements: a fusion of 46 subtracts
and 46 multiplies feeding a concatenate, 1.35 ms per CORE2 step on 4 GH200, plus 0.65 ms on the nodes; job 28291187).
`fesom_jax/column_kernel.py` runs the sweeps as Pallas (Triton) kernels instead — one thread per column carrying the
recursion in registers through all levels, the inputs as level-major copies made by a Pallas transpose kernel (an
opaque copy, so XLA's layout assignment cannot re-lay the step around it), the tangent taken from the XLA sweep
(`custom_jvp`). On 4 A100 the step went 45.55 -> 37.85 ms (-17 %, job 28291852) and the host syncs per step 34 ->
10. The design is fesom3-jax's `ops/column.py` (read, not imported). General rule: when a fused kernel is far slower
than its byte count, look at its root — a concatenate of a recursion is quadratic.

### 2026-10-21 (single precision) — XLA:GPU folds f64→f32→f64 convert pairs unless told not to; CPU tests cannot see it

The rounding carry of FESOM2 #1206 (`carry = f32(acc − f64(f32(acc/h))·h)`) is exactly such a pair. With XLA's default
`xla_allow_excess_precision=true`, XLA:GPU removes it on A100 (job 28288484: 3748 of 4096 carries 0, a rounded state
off by one ulp) as fesom3-jax found on GH200; XLA:CPU keeps it, so every CPU test passes. `reduce_precision` and an
`optimization_barrier` also survive, but only the per-jit compiler option protects every rounding of a program at once
(the fold also removes roundings between the two carry sites). The option goes on single-precision programs only, so
double-precision programs compile exactly as before. Rule: any test of a deliberate float32 rounding needs a GPU run
with a negative control (default flags), not a CPU run.

### 2026-10-21 (single precision) — an id()-keyed executable cache plus a per-call cast recompiles every chunk

The forced runner's executable cache keys on `id(params)`. The single-precision path cast `params` to float32 on
every chunk call, a new object each time, so with `FESOM_REUSE_EXE=1` every chunk recompiled: SP looked 13x slower
than DP on 4 A100 (470 vs 36 ms/step, job 28292758) while the CPU diagnostic (reuse off, both precisions recompiling)
showed them equal. Fixed by keying on the caller's object (e8f1e77): SP −31 % (job 28295120). Rule: a host-side
transform inside a cached call path must not change anything the cache key reads; when a speed number is off by an
order of magnitude, look at compiles per chunk before kernels.

### 2026-10-21 (single precision) — the DP-lock hash depended on the host thread count

The lowered `core2_gpu` program embeds the Chebyshev preconditioner's coefficients, computed on the host by a power
iteration. BLAS `nrm2` summed in a thread-count-dependent order, so 32- and 64-CPU jobs produced constants one ulp
apart and different hashes (the program text was otherwise identical). Fixed in the model (2db760b, pairwise numpy
sums) and in the hash tool (one host thread, one process per program — a second program lowered in the same process
could also be handed the first one's cached executable through a reused id()). Rule: a program-identity test must
pin every host input of the trace, including the thread count of host numerics.

### 2026-10-21 (CORE2 GPU speed) — a host-side constant baked into the program inherits the host BLAS's thread count

The Chebyshev preconditioner's bounds (`ssh.enable_cheb_precond`) come from a fixed-seed power iteration in numpy on
the host, and they enter the compiled program as f64 constants. The norm was `np.linalg.norm`, i.e. OpenBLAS `nrm2`,
whose summation order depends on the number of host threads: the same CORE2 forward program hashed differently on a
32-CPU and a 64-CPU job (the SP branch's DP-lock test; the diff was the last digit of the Chebyshev coefficients),
and on a 127k-node vector the norm differs by 1-3 ulp between 1, 16 and 64 threads. So every `cheb_degree` run
depended, at round-off, on the node it ran on. Fix (`ssh._power_lam`): numpy's own pairwise `np.sum(w * w)`, which
is single-threaded and fixed-order; scipy's CSR matvec already was. Test: the same `lam` with 1 and 16 host threads
in two subprocesses (the old loop fails it). Rule: anything computed on the host and baked into a program as a
constant must avoid threaded BLAS reductions (norm, dot, matmul) — or be computed with the thread count pinned.

### 2026-10-21 (CORE2 GPU speed, ordered sums) — replacing atomic scatters by ordered gathers needs a barrier on the sum, and "bitwise in isolation" does not carry into the step

`ops.scatter_add` (a masked `segment_sum`, atomic scatter-adds on a GPU) can run as ordered gathers: per target
row the flattened entry positions in ascending order (`ops.inverse_map`, built on the host per device from the
LOCAL connectivity), added left to right from 0 with a fill-0 sentinel for short rows (`ops.ordered_sum`). Three
things were learned. (1) The plain gather chain lets XLA's GPU fusion merge many sums with their consumers: on
4 A100 about 90 gathers and the PP/TKE column work became one 8.6 ms multi-output kernel, so the change gained
only 5.9 %; an `optimization_barrier` on each sum's output keeps the chains apart and gives -13.7 %
(45.9 -> 39.6 ms/step); a barrier on the values as well changes nothing more. The barriers do not change values.
(2) Every assembly was bitwise the `segment_sum` on CPU in isolation, and one unforced ocean step from rest was
bitwise too, but the rest state had zero fluxes and so proved nothing; a forced step with real velocities
differs by a few ulp. The cause is on the default side: XLA rewrites `x + scatter(0, ...)` into a scatter that
starts from `x`, so the default program does not compute the order the source code writes. A unit test of the
primitive is not a test of the program; test a step with non-trivial values. (3) Read the per-field rows, not a
grep of PASS lines: an earlier "bitwise" verdict for the barrier modes came from a grep that dropped every
`bitwise=False` row. Also: a deterministic program B makes `noise_ab.py`'s pooled within-pair median zero-heavy
(B's within pairs are 0), so compare the cross pairs with A's within pairs alone. Gradients: the default AD of
the gathers (a scatter of the cotangent) matches the `segment_sum` gradient to 1e-13 and keeps `jax.jvp`
working, so no `custom_vjp` (which would break forward mode) was added.

### 2026-10-21 (CORE2 GPU speed, A6) — a fixed per-chunk host cost shows up only once the step is fast; and "deterministic" on the GPU is per process, not per program

With single precision and ordered sums a CORE2 step on 4 GH200 is ~11 ms, and the production loop at chunk 32 (one
model day at dt 2700) was 13.5 ms/step: chunk 32 against chunk 96 gives a fixed ~67 ms per chunk call INSIDE the call
(job 28295867). `run_steps_sharded_forced` re-folded, re-cast to float32 and re-placed (`make_array_from_callback`,
per leaf and per device) the whole mesh, SSH operator, halo arrays and forcing constants on every call; the device
time for those copies is small (2.3 ms of H2D per chunk in nsys), the cost is the host work. In double precision the
same cost (~50 ms) was 7 % of a 21 ms step and nobody saw it. Fix: with `reuse_executable` the run-constant inputs are
built and placed once per run (`integrate_sharded._PLACED_CACHE`, keyed like the executable cache by the identity of
their source objects, LRU-bounded, `FESOM_PLACE_CACHE=0` off); inside-call time 13.0 -> 11.07 ms/step at chunk 32,
the production loop 13.5 -> 11.7 ms/step (~630 SYPD at dt 2700). Bitwise: on GPU the cache-on and cache-off runs are
identical over 3 noise runs (both deterministic) and over 3 model months of the production loop.
Second lesson from the same check: of four 3-month runs of the same program (same snapshot code, same node type), three
were bitwise equal and one (the first, job 28295760) differed by up to 0.86 C in T. So a run being deterministic in a
repeat test does not make every process bitwise reproducible; a likely source is a per-process choice such as XLA
autotuning. Rule: a bitwise A/B on the GPU needs a rerun of the base, not just one base run.

### 2026-10-21 (CORE2 GPU speed, B1) — FESOM2's sea ice every N steps zeroes the ocean velocity before "averaging" it; the shadow port copies that, and every loop over the State fields had to learn about optional fields

`ice_ave_steps = N` (Task 12) mirrors `fesom_module.F90:1100-1166` (e96a2b13; the same in 4ccdd35a, the R2
binary's source, `:657-692`). `ocean2ice` runs every step BEFORE the update decision, so it sees the previous
step's `ice_update` and `ice_steps_since_upd`: after an update step it copies the current surface T, S, hbar and
velocity, otherwise it forms `(old*k + new)/(k+1)`. The counter starts at `N-1` with `ice_update = .true.`
(`:600-601`), so step 1 updates; the ice step (EVP/mEVP, FCT, cut-off, thermodynamics) runs on update steps only,
at `ice_dt = N*dt` (`ice_setup_step.F90:56`); `oce_fluxes_mom` and `oce_fluxes` run every step from the last
thermodynamics outputs. Three details are easy to miss because with N = 1 the arrays coincide: the bulk formulae
(`update_atm_forcing`, `gen_bulk_formulae.F90:175-221`) read `srfoce_temp/u/v`, i.e. the running means, every step;
the SSS relaxation and virtual salt in `oce_fluxes` read the CURRENT `salt(1,n)`, not `srfoce_salt`; and the zstar
freshwater balance on a step without an update combines the held evaporation / growth / `a_ice_old` with this
step's precipitation and runoff, so it is exact only on update steps.

**The quirk (verified in both sources).** `ocean2ice` sets `u_w = v_w = 0` on every node (`ice_oce_coupling.F90:169-174`;
4ccdd35a `:213`) and then "averages" `u_w = (u_w*k + uw)/(k+1)` (`:194-195`; 4ccdd35a `:238`), so a step after a
non-update step gets `uw/(k+1)`, not a mean. With N = 2 the update step (the second of each pair) gives the EVP
drag and the thermodynamics half the surface current, and because `oce_fluxes_mom` and the bulk read the same
`srfoce_u/v` every step, the ice-ocean stress and the atmosphere-ocean stress the OCEAN receives on that step use
`uw/2` too; with N >= 3 the in-between steps see `uw/(k+1)` as well. `ice_coupling.ocean2ice_avg` copies it line
by line (a zero array, then the averaging formula) and says so in its docstring; a fix is a FESOM2 change and the
user's decision.

**Implementation lessons.** (1) The counter, the flag, the five means and eight held thermo outputs are optional
State fields that are None when N = 1; None is an empty pytree, so the N = 1 programs keep their leaves, and the
lowered StableHLO of the production chunk (core2_full_bench + the core2_gpu.yaml options, dist_4, 4 fake CPU
devices) has the same sha256 before and after, with and without the `gpu:` env set (job 28295377). (2) The price is
that every loop over `dataclasses.fields(State)` must skip None: 27 test loops, the restart writer/reader, the
partitioner, the diagnostics — and `zarr_output._all_state_fields()`, which several readers use to rebuild a State
from a restart (`core2_adj.load_state`): with the optional names in it they failed on every old restart, so it lists
the required fields again and the optional ones are written when present and read when the store has them. A
`for i, f in enumerate(dataclasses.fields(State))` loop escaped the first sweep (a regex for `for f in`). (3) The
counter is a node field holding the same value on every lane, so the entity-leading partition / fold / canonical
restart carry it with no new code path; it is read from lane 0, which is always owned. (4) The update runs under
`lax.cond` on that replicated value, so all devices take the same branch and the halo exchanges inside it stay
matched. (5) Restart semantics: a restart written with N > 1 carries the counter and the held fluxes (as FESOM2's
derived-type restart, `MOD_ICE.F90:468-469, 484-490`) and resumes mid-cycle; one without them starts a new cycle,
as a FESOM2 run restarted from its netCDF restart does (`io_restart.F90:343-360` has no counter).

**Measured.** CPU gates (`test_ice_ave_steps.py`, the new teacher-forced dist_4 test in `test_step_sharded.py`, the
restart / suite / ice / step gates; jobs 28295509 and 28295379-82): the means match a numpy copy of the Fortran loop
bitwise at N = 2 (1 ulp at N = 3, where XLA:CPU divides by `k+1` through its reciprocal); N = 2 at dt equals N = 1 at
2*dt on a cycle's first step to 1e-16; dense and dist_4 agree bitwise on every ice field at all three steps; the
restart written at an odd step resumes at 2e-8 and odd chunk lengths differ less than the same comparison at N = 1.
On 4 A100 the step goes 38.56 -> 35.62 ms (-7.6 %, job 28295418): the ice update is ~5.9 ms, ~15 % of the step, and
`lax.cond` showed no cost worth a static schedule. But one year of CORE2 at N = 2 is NOT inside the noise: against
the same code at N = 1 on the same machine the SST differs by 0.18 °C rms after six months (noise 0.005) and the NH ice
area is +3 % (jobs 28295449/28295530); against the ice-1 dt 1800 twin the SH ice volume is +36 % by December. Rule: a scheme that is "only" a
cheaper schedule can still be a physics change; certify it like one, and keep it opt-in until the user decides.
The Fortran pair (R2 binary, namelist only, 1990 from the R2 1989 restart, jobs 28296443/44, 1.9 node-h) answered it:
FESOM2's own ice-2 minus ice-1 is the same as the port's in every month (December SH ice volume +38 % vs +36 %, SH
area +33 % vs +32 %, April NH area +3.4 % in both, SST rms 0.17 vs 0.18 °C, volume-mean T +7.4e-4 vs +7.5e-4 °C). A
mirrored scheme that changes the climate is the scheme's property, and the Fortran pair is the cheap way to show it.

### 2026-10-21 (CORE2 GPU speed, combining SP with ice every second step) — two opt-in options that each pass alone can still clash; an explicit float64 in a mirrored formula is a precision decision

`ice_ave_steps = 2` and `precision: single` each had green gates on their own branches; the first GH200 run with
both stopped at trace time: the ice update branch of the `lax.cond` returned float64 and the hold branch float32.
The running-mean weights were `k.astype(jnp.float64)`; in single precision (x64 off, explicit float64 allowed) that
promoted the means and through them the whole ice update to float64. Upstream writes
`real(ice%ice_steps_since_upd, WP)` (`ice_oce_coupling.F90:206-208, 240-241`), so the shadow port uses
`precision.wp_dtype()` (float64 in double, the double program unchanged). Rules: (1) in code that a single-precision
run traces, an explicit dtype is a precision decision — write the upstream kind (WP or WP_full), never "float64" for a
counter cast; (2) two options merged on one branch need one run with both on before a speed claim — the
`lax.cond` dtype check caught this one; a `where` would have run silently in mixed precision. The two branches'
tests also each counted only their own optional State group (`test_state`); the merged test subtracts both.

### 2026-10-21 (CORE2 GPU speed, host forcing) — once the step is fast the host forcing is the floor; the C reads both bracket ends at every roll

With the ice every second step the chunk calls fell from 10.85 to 9.70 ms/step, but the steady step only from 11.2
to 10.95: the main loop waited for the forcing prefetch (one thread building the next chunk's on-device tables),
which needed 10.7 ms of Grace host per model step at dt 2700 (job 28298486). `getcoeffld` (C and port alike) reads and
bilinearly gathers BOTH slices of the new bracket at every roll, though the new start is the old end; keeping the
bracket's two gathered slices on the field halves the reads and the gathers (the same arrays, the tables bit for bit
the same; 10.7 → 7.8 ms/step), and the steady step became 9.75 ms (758 SYPD). The decoding of the netCDF-4 records is
the next half (300 of 640 ms per chunk); fesom3-jax moved it into spawned processes (HDF5 is not thread-safe), here
`gpu.forcing_procs` (off by default). Rule: after every device-side gain, re-read the "host between chunks" column —
a host stage that was hidden behind a slower step becomes the step.

### 2026-10-21 (sharded tracer FCT) — the "FCT flip floor" at the partition seams was a port bug: the halo nodes need their owners' limiter FACTORS, not the sums

The sharded tests have budgeted since Phase 8 for T/S differences of up to 5e-2 (relative) at the owned/halo
interface after one step ("the documented FCT upwind-flip floor, not a missing exchange"). A lane-order experiment
(the same partition, only the order of the lanes inside the shards changed) moved T at the seams by 1e-5 after one
step while uv and eta stayed bitwise, which a pure reordering cannot do. Two cheap checks settled it (pi, dist_4,
DP, one step): (1) the single-device step perturbed by 1e-15 and 1e-13 relative in T and S moves nothing above
1e-12 — the scheme is continuous at round-off, there is no flip to amplify; (2) the 4-way step against the
single-device one: interior bitwise, seams off by 1.5e-5 (T) and 2.1e-6 (S) at 26 / 35 points, with or without GM,
TKE and every GPU option. `oce_adv_tra_fct.F90:376-401` computes the limiter factors on the OWNED nodes and then
exchanges the factors ("fct_minus and fct_plus must be known to neighbouring PE"); the port read line 401 as an
exchange of the antidiffusive sums and computed the factors on every lane, so a halo node's factor came from a
cluster max/min over only the cells on its device. Exchanging the factors (af5429a) makes the sharded step bitwise
the single-device one on pi without the GPU options (round-off with them). Rules: (1) a tolerance that "explains" a
seam-only difference needs the experiment that would refute it — a round-off perturbation of the single-device run
— before it goes into a gate; seam-only + interior-bitwise is the signature of a halo bug, not of chaos; (2) when
porting an exchange, check WHAT the Fortran array holds at that line (here `fct_plus` is overwritten in place by the
factors just above the exchange); (3) reordering the lanes is a cheap halo-bug detector: anything that is not
round-off under a permutation reads a lane it should not.

### 2026-10-21 (split-explicit SSH, Task 1) — an oracle dump that overwrites itself every step is a determinism check, not an oracle

The Kokkos port's `FESOM_SE_DUMP` writes `step, eta^{n+1}, Ubt^{n+1}` per rank in local lane order and overwrites the
file every step (`fesom_ssh_se.cpp` @ 29e443b): the four existing dump sets are all step 10 of a 10-step 8-rank run.
That served its purpose (cross-backend byte comparisons of one state) but cannot gate a port: one step after ten
coupled steps, on a partition whose partition-dependent C IC fesom-jax does not have. The usable rail was already in
the binary: the ALE dump (`FESOM_ALE_DUMP_DIR`, gid-keyed `%.17g` text) also fires in SE mode, so its `hbar` tag gives
eta per step on the exact configuration of the C oracle fesom-jax gates against (z2_cdump: private 2026-05-28 mesh,
dist_16, KPP+GM+EVP, zstar). Rules: (1) before asking for new oracle runs, list which dump rails the frozen binary
already has and which of them fire on the new path; (2) the oracle run must use the configuration the existing gate
uses (mesh levels, partition, IC partition), not the one the dumps happened to be made with.

### 2026-10-21 (split-explicit SSH, Task 2) — the SE invariants close at round-off when the trim weights are the thickness the next substeps read

Sergey's AB3-AM4 subcycling on the FESOM2 path (the Kokkos port's design: velocity predictor reused, R = sum h du/tau,
r-term with H_e = sum helem, trim with h^n weights, eta_n = hbar = eta^M, the zstar tail reused) gives on 100 wind-driven
pi steps eta^{n+1} - eta^n - tau T(sum_k h^n u^{n+1}) = 3.0e-16 m, the cumulative layer sum 3.7e-12 m and a volume
drift of 4.7e-19 relative (job 28310231): the trim makes the 3-D transport exactly <<U>>, and the zstar tail reads that
transport with the same h^n. What made the gates cheap: the substep algebra is tested on random inputs (eta compatibility
and the trim to 1e-12 of the change, every switch) separately from the model (where the compatibility is checked through
the trim, sum_k h^n u^{n+1}). Rule: when a scheme has an exact algebraic invariant, test it on random inputs at the block
level first; a model run then only has to show the composition does not break it.

### 2026-10-21 (split-explicit SSH, Task 3) — a bitwise resume test has to put the chunk boundary at the restart step in BOTH runs

The driver's restart seam is not bitwise in general (the boundary step is a separately compiled bootstrap call,
~5.7e-8). Running the continuous reference with `chunk_steps` equal to the restart step makes the only difference the
disk round trip, and then 26 = 13 + 13 is bitwise on every owned lane of every field, rings included (CORE2, KPP + mEVP +
zstar + SE). The guards live in one host function (`ssh_se.init_state`): an SE restart into a CG run is refused (the
carried eta_n = eta^M and the rings mean something else under the CG), a CG restart into SE starts from flat rings and
says so. Rule: to prove a restart exact, compare against a continuous run with the same chunk boundaries, not a
single-chunk run.

### 2026-10-21 (split-explicit SSH, Task 4) — the CFL guard on the discrete operator reproduces FESOM_F's numbers on the same mesh

Power iteration on the substeps' own divergence-gradient operator gives CORE2 omega_max = 3.1518e-2 1/s, the value
FESOM_F's guard reports for its CORE2 (the plan discounted it as "the FESOM3 mesh"; it is the same horizontal mesh,
FESOM3's vertex-bottom variant, and the 2-D gravity-wave operator evidently agrees to four digits), and
M_min 40 at dt 1800 / chi 0.1 — the Kokkos port's resolution estimate gave 35 and M 35 blew up. At dt 2700: M_min 60
(chi 0.1) and 68 (chi 0.2), so the default M 50 is below the guard there. Rule: estimate a stability bound from the
discrete operator the scheme actually applies, never from a resolution formula; and check whether "the other model's
mesh" is in fact the same file before discounting its numbers.

### 2026-10-21 (split-explicit SSH, Task 5) — dense vs sharded bitwise needs the mesh as a jit argument; a 1-substep block breaks the wide halo's bits

Two traps on the way to "owned lanes bitwise". (1) A dense reference jitted with the mesh CLOSED OVER is not the program
the step runs: its arrays become constants and XLA:CPU compiled the 48-level column sum 2.8e-14 off the sequential numpy
sum, while the same function with the mesh as an argument (and the sharded program) matched numpy exactly (pi probe).
With the mesh as an argument the per-substep sharded block is bitwise the dense one on every owned lane (CORE2 dist_4).
(2) The wide halo (K+1 rings, ice_wide's construction) was bitwise for K = 2, 3, 5, 10, 12, 50 but 1 ulp off for K = 7:
M = 50 left a final block of ONE substep, XLA removes a trip-count-1 scan and inlines its body, which rounds differently
— the mEVP wide halo had met exactly this; the fix is the same (shorten the first block). And a gradient check of a
sharded program against the dense one must sum over all lanes that hold a copy of an input: an element owned by two
devices is two inputs of the sharded program, and the two exchange schemes split its gradient differently between the
copies (35-70 % per lane) while the sum matches the dense gradient to 1e-16. Rules: (1) never jit a bitwise reference
with the data closed over; (2) any windowed scan: assert no block of length 1; (3) compare sharded gradients per global
input, not per lane.

### 2026-10-21/22 (CORE2 GPU speed, split-explicit Tasks 6-8) — once the device step got short, the host and /work set the pace

Split-explicit took ~1.1 ms of kernels off the CORE2 step (the CG 1.75 ms, the SE substeps 0.69), yet `gpu_profile`
showed only -5 % and the 10-year loop none. The time had moved to the host, in four places, found one after another:
(1) a `lax.cond` with a device predicate (sea ice every second step) syncs the host every step — real, but removing it
(`gpu.ice_static`) changed no loop time, because "inside the calls" is dispatch time, not device time; (2) the forcing
worker thread decoding JRA slices under the GIL slowed the main thread's chunk dispatch (read-ahead processes,
`gpu.forcing_procs` 8: -0.5 ms/step although the measured forcing wait was already small); (3) the forcing tables
were copied four times per chunk (take, pad, stack, and the fold's moveaxis on the main thread) — one copy into the
runner's folded layout, float32 rows written directly, threads per field made it slower; (4) output and restarts
shared one writer thread with two writes in flight, so a 22-40 s restart store on a slow /work held the loop at every
year end. With these and the padded transport, SE + the wide halo + the unroll run 7.39 ms/step steady (1001 SYPD) and
the 10-year job is decided by compiles (3 x 65 s) and /work stalls. The final 10-year run is bitwise the first SE run.
Rules: (1) once a step is short, time the production loop (`loop_ab.sbatch`), never only the steady benchmark — a
host gap that the steady number hides or exaggerates decides the loop; (2) a "dispatch got shorter" number is not a
device gain until the loop shows it; (3) a slow file system is a condition, not an exception: give every writer its
own thread and the reader a deep prefetch.

### 2026-10-22 (CORE2 fast adjoint, Tasks 0-5) — merging the fast stack into the adjoint line, and what a check is worth

Merging perf/core2-gpu into the year-window adjoint line touched ten files by hand. What decided that the merge was
right was not the tests passing but four comparisons against the parents: the dense CORE2 adjoint gradient bitwise
the adjoint line's (CPU), the fast forward bitwise perf's (pi, 4 devices), a 12-day GPU adjoint within the repeat
spread of the adjoint line's (5e-5 against 3e-5), and the TKE-cut tests' pinned jaxpr hashes, which failed — and the
failure was benign: perf's column-kernel dispatch moved the scans' `moveaxis` after their `init`, and the merged
cut-free program hashed exactly to perf's. Two more traps on the way to a sharded adjoint chunk: (1) JAX 0.10.1 embeds a
closed-over array in the HLO as a constant (a 400 k-float sharded array: 3.2 MB of HLO, one parameter; the flag
`jax_use_simplified_jaxpr_constants` does not change it), so a chunk function must take its sharded run constants
as arguments — the dense adjoint closes over the whole CORE2 mesh, which is part of its ~220 s compile; (2) the adjoint
library frees every chunk's `xs` after use, so constants passed there are marked with `adjoint.keep`. And the first
"adjoint vs FD" table of the fast pieces was meaningless: a 10-day window of the window-mean MLD with one h fails for
the reference adjoint too (c_k +14 %, alpha +21 %, c_eps FD ~0), the same as for ice-every-second-step. Rules: (1)
judge a merge by comparisons against each parent, and a pinned-hash failure by hashing the parent; (2) never close
over large arrays in a program meant to be sharded or compiled often; (3) validate a changed adjoint with the protocol
the reference already passed (here 30 days, h 1e-2 and 3e-2), never with a cheaper one invented for the occasion.

### 2026-10-22 (CORE2 fast adjoint, Task 5) — a sharded adjoint pays for every garbage value its forward tolerates

The sharded forward had always been right on the owned lanes, so the pad lanes were never looked at. The adjoint
looked at them. The pad elements carry the generic float pad 1.0, including the Coriolis parameter, so their split-
explicit substep is unstable and their barotropic U overflowed within days (every pad lane of the U ring NaN after
30 days) — invisible in the forward, because nothing reads a pad lane except a dead viscosity slot whose term is
masked. In the reverse pass the mask is a select, but the partial behind it is a product: the dead slots read lane
0 as a stand-in neighbour, their coefficient was infinite, and zero cotangent times infinity put NaN into lane 0 and
from there everywhere — every control gradient NaN while the dense gradient was fine. Found by bisection (P=1 finite,
coloured transport NaN, viscosity off finite), fixed twice: the dead slots' velocity difference is 0 before the
coefficient, and a pad lane keeps its U. Two more findings on the way: with the CG, no two compiled programs agree to
round-off even at the same trip count (the 1e-5 relative stop leaves the unconverged error to the rounding: 2e-5
after two steps), so a sharded-vs-dense gate needs the explicit SE; and the "s/step" of the adjoint rows included the
compile (reverse_seconds does), which made 4 GPUs look x1.38 instead of x2.05. Rules: (1) a sharded adjoint needs every
lane finite in the forward, not only the owned ones — keep pad lanes inert, and mask a value before it enters a
product, not after; (2) gate sharded against dense on a physics without iterative solves; (3) time the run without
the compile (run_s), and say which one a number is.

### 2026-10-22/23 (CORE2 fast adjoint, Tasks 6-7) — a window that is too short, a dt that is too long, a comma that set four options

The fast stack passed every 30- and 45-day adjoint-vs-FD check (January windows) at dt 2700, and the year window from
January 2013 blew up: equal to the dt-1800 reference to ~1 % from day 365 back to day ~255, then the ocean state
cotangent (S first, then T, tke, w_e, uv; not the ice) grew x10 per 15 days backward, fastest in summer and spring and
x1.3 in January — so a January window cannot see it. Nikolay had seen the 45-min forward fall apart and chose dt 1800
for the adjoint ("we would chase its instabilities forever"); the dt-1800 year windows (Jan, Jul 2013) are clean and the
January one passes its own FD (0.2-7 %). On the way: the split-explicit substep count is tied to dt (dtbt = dt/M at the
CFL bound, 45 s); the dt-2700 M 60 carried over to dt 1800 made the SE work 1.5x — now M scales with dt. And an A/B of
GPU options measured nothing at first: `sbatch --export=...,VARIANTS="a:X=1,Y=1 b:..."` splits at the commas and
exports the pieces job-wide, so every variant ran with four options set (the recorded FESOM_* environment showed it).
The clean A/B: the five options take one adjoint chunk from 216.5 to 132.8 ms/step (-39 %, the Pallas column kernel
the largest share); the SE wide halo halves nothing in the reverse pass (forward -12 %, reverse +1 %); without the ice
derivative the chunk is 105 ms, so the ice adjoint is ~21 %; the reverse pass is ~11x the forward, its largest
compute item the transpose of the SE divergence's gather (an atomic scatter). Rules: (1) validate a long-window
adjoint on a window as long as the use, and in the season where it is weakest; a short window passing says nothing
about months; (2) a timestep change re-derives every count tied to it (SE substeps, mEVP subcycles, chunk lengths);
(3) never pass a list through sbatch --export with commas, record the environment each variant actually ran with,
and check a re-chained job has not started before submitting behind it.

### 2026-10-23 (Fram plan, Tasks 1-4) — a NamedTuple is a tuple, and a per-node gradient gate meets the clamps

The monthly forcing maps put a per-step schedule next to the forcing in the chunk's xs, as a pair `(forcing,
schedule)`, and the sharded chunk told the two apart with `isinstance(seq, tuple)`. A `StepForcing` is a NamedTuple,
so the plain chunk took the scheduled branch and died in shard_map with an in_specs structure error; the scheduled
test passed, because it is scheduled. Exact-type test (`type(seq) is tuple`) fixes it. Second: the sharded and dense
gradients of a monthly Tair map, two steps, agreed in sum (6e-7) and on all 1216 halo nodes of dist_4 (the lanes the
localize transpose sums), but 3 (Tair) / 7 (u_air) interior nodes differed by up to 1.2e-4 of the map maximum, 51 % and
190 % of their own ~1e-8 values: compact snow-free Antarctic summer ice at the freezing point, two of them with the
skin temperature at the 0 C clamp. The forward agrees to 1e-12; the derivative of a forward-continuous clamp
(min(t, 0)) is 0 on one side and 1 on the other, and round-off picks the side. The scalar gradients, sums over every
node, never showed it. The end-to-end FD tool (base, ±h forwards, tkegrad, score) then passed four directions on two
steps: ln C_d 0.986, an Arctic Tair box 1.004, a southward wind over the Fram box 0.999, an initial T box 1.0000.
Rules: (1) never tell pytree variants apart by isinstance on a container type that NamedTuples and dataclasses share
— use the exact type or a marker; (2) a per-node map gate compares the paths that can be wrong (the halo lanes, the
sum) to round-off and allows a counted handful of switch nodes, printed with their location and state; a per-node
max is not a round-off measure in a model with clamps. (3) The same test's FD of a North Atlantic Tair box against the
box SST after two steps missed by 9.6 % at h 1 and 13 % at h 0.1 — not the derivative cuts (the exact adjoint is 0.6 %
from the year setting) but the FD: an h sweep (job 28375980) scatters 9-37 % at h 1e-2..1, the forward and backward
one-sided differences 2x apart at h 3e-3 (the forward jumps at switches in the winter subpolar box), and lands on the
AD to 1e-6 at h 1e-4, central, forward and backward. A CPU gate in DP takes h small enough to step over no switch;
the finite h that a chaotic multi-month FD needs is a different question, judged by its own h dependence.

### 2026-10-24 (Fram plan, Task 5) — a derivative cut tuned on one cost biases another one by its memory

The two-year adjoint of the 2013 Fram Strait ice volume export ran stably through 2013 with the year-window ice
settings (frozen sweep θ 0.97, sweep guard, thin_mass, and the cuts fct_flux + strength_conc), but its 2013 directions
missed the FD by 26-40 % (southward wind over Fram Jan-Mar 1.40, ln C_d 1.33, Arctic Tair 0.74). Narrowing the window
localized it: 30 d passes (1.06 / 0.97), 90 d misses (1.31 / 1.09), 90 d without any ice cut passes (1.04 / 1.01), and
dropping one cut at a time names "fct_flux" alone (1.002 / 0.996 without it). fct_flux holds the whole limited
antidiffusive correction of the ice FCT constant, so the ice advection tangent is the low-order one: diffusive, it damps
the memory of the ice mass, and the export cost has a long memory (a stronger January wind exports ice early and
starves the later export, a delayed negative response the AD then under-represents). The cut was accepted on farc
with P* and C_d against an area-mean cost, where that memory hardly matters. Without it the two-year run gives 1.07 /
1.01 (Tair) / 0.84 (wind), the one-year 2013 window 1.08 / 1.04 / 0.88, and 2013 stays stable; dropping strength_conc
as well brings back the summer strength loop (x31 by May), as on farc. ln P* moves −50 -> −464 with the cut gone. The
2012 tropical growing mode (equatorial W Pacific, FD-confirmed artefact) is untouched — a separate problem. Rules: (1)
a derivative cut is validated per cost family, not once: a cut that is harmless for an area-mean cost can bias a
transport cost whose answer lives in a delayed response; re-run the FD for each new cost before trusting the cut set;
(2) localize a long-window miss by shortening the window until it passes, then bisect the cuts at the shortest window
that fails — the 90-d bisection cost 2 h where a two-year one costs 6; (3) the first stable cut set is not the right
one: after the year is stable, try removing each cut again, because stability often came from one of them only.

### 2026-10-25 (REcoM plan, Task 1) — a stack of salinity copies is the identity test of an added tracer stage

REcoM's tracers go through the T/S tracer stage of `step()` with the same transport fields (`recom/transport.py`,
`State.bgc` as `(nod2D, nl, ntr)`, optional like `SE_FIELDS`). Given the salinity surface BC, a stack of salinity
copies must equal S after every step, which tests the whole stage at once: FCT with w_split and the GM bolus velocity,
Redi + K33, implicit vertical diffusion under zstar, the halo refreshes. Forced pi, 3 steps of dt 2700, zstar + mEVP +
TKE + GM: one tracer at a time (`loop`) is bitwise dense and on FESOM2's pi `dist_4`; the batched pass (`vmap`) is
within 4 ulp dense and differs on 10 of 158400 values sharded, by at most 1.2e-15 relative (the batched edge sums run in
another order). The physics with the stage on is bitwise the physics without it. Rules: (1) keep a one-at-a-time
layout as the bitwise reference and test the batched one against it with a stated ulp bound; (2) the environment's
editable install points at `~/port_jax`: a script run from another directory silently imports the main checkout, so
set `PYTHONPATH=<worktree>` (pytest from the worktree root is fine); (3) on pi, `cold_start_state` falls back to the
CORE2 IC cache (shape error in `seed_ice`), `mesh.Z` has `nl-1` entries while tracers have `nl`, and
`synth_block_partition` gives halos too narrow for the zstar SSH operator: use a synthetic T/S and FESOM2's
`/pool/.../MESHES_FESOM2.1/pi/dist_4`.

### 2026-10-25 (REcoM port, Task 8 / lane M) — mocsy at round-off, and an iteration count decided by an exact zero

`fesom_jax/recom/carbonate.py` ports the mocsy routines REcoM 692f804 calls (`vars_sprac` for the interior,
`pistonvel` + `flxco2` + `o2flux` at the surface) with REcoM's options only, gated (G1) against a standalone driver
(`scripts/recom/fortran/mocsy_driver.F90`) that links REcoM's own mocsy sources with REcoM's Intel flags, on a
4324-point grid of ocean values plus edges. Every output matches to <= 1.9e-13 and the constants to <= 4.7e-13 (Kb:
ln Kb is ~-20 assembled from terms of ~150), pH to 1e-13 absolute, p / rhoSW / kw660 bitwise. Three things were not
obvious.
(1) The pH-solver iteration counts disagree by one on ~4 % of points, in both directions, although the values agree.
Near the root the residual of the alkalinity equation is pure round-off, and SolveSAPHE EXITs without counting when it
is exactly 0.0; which code hits an exact zero is decided by the last ulp, and the extra step moves [H+] by round-off
only. The driver cannot read the count from `vars_sprac` (it runs the solver three times, for pH and twice for the
Revelle factor), so it repeats the solver set-up and calls `solve_at_general` itself, and checks that this replica's
pH is bitwise the `vars_sprac` pH. (2) At REcoM's DIC floor (tiny*1e-3 = 2e-19 mol m-3) the species do not converge
between the codes (7.7e-5): mocsy forms CO2* from `2*DIC - Ac`, with `Ac` an O(1e-3) alkalinity balance, so both codes
return the round-off of that cancellation (CO2* ~1e3 x DIC). Gate those points loosely and say why, rather than chase
them. (3) mocsy's Revelle factor is a centred difference with a 5e-5 relative DIC step, so it carries the solver
round-off x2e4 (7.7e-11), and it divides by the pCO2 of the LAST perturbed solve, not the base one; REcoM computes and
discards it, so it is opt-in (`betad=True`). Design: the solver is a fixed `n_iter` (default 50 = Fortran's cap, so
the failure value h = -1 is reproduced too) fori_loop in which a point freezes once Fortran would EXIT, and the root's
derivative is a custom JVP (implicit function theorem), so reverse mode stores no iterates; G1's worst count is 12.
Rules: (1) for an iterative Fortran solver, gate the values and allow the count to differ by one where the stopping
test can fire on an exactly-zero residual; (2) a gate on a difference of two outputs (air-sea flux, dpCO2) is relative
to the cancelling terms, not to the difference itself; (3) jit vs eager in XLA is not bitwise for this code (1.3e-13),
so a G1 comparison states which path it measured (here jit). The login node ran out of threads compiling it (XLA
pthread_create failed, 1405 of 2048 user threads in use); pytest goes to a compute node.

### 2026-10-25 (REcoM port, lane F) — the Fortran REcoM reference: read the switches, dump on one rank, check the dumps against themselves

FESOM2 e96a2b13 + REcoM 692f804 built in DP with `RECOM_COUPLED=ON` (Intel 2022, FESOM2's own flags) and ran on pi
from the `bin_2p3z2d` namelists with the 5-degree pi inputs and JRA55-do + `l_mslp`. Reference and dumps:
`docs/recom/FORTRAN_REFERENCE.md`. What was worth knowing: (1) `bin_2p3z2d` is not the plan's physics as it
stands: it sets 36 steps/day, `whichEVP 0` and no wsplit (overridden by the fixed choices), and its mixing is
FESOM-native KPP with `opt_visc 5` (kept); the pi CI test initialises DIC from the PRESENT-DAY file against 278 ppm
and outgasses 11 PgC/yr on day 1, while the preindustrial 5-degree DIC that `bin_2p3z2d` implies sits in the same
input directory (2.1 PgC/yr uptake on day 1). (2) FESOM2 has no `dist_1` for pi; `fesom_meshpart` with
`n_part = 1` writes one (identity `myList_nod2D`), so full-field dumps need no gather. (3) Reading the code for
the hooks turned up three facts the port must mirror: `__usetp` is always on with REcoM, so the sinking benthos is
buffered per tracer and added to `Benthos` only after the whole tracer loop, in tracer order; `GloHplus` / the
`HPlus` restart field hold the surface pH, and `flxco2` takes `ph` as `intent(out)`, so it is no first guess and
restarting it changes nothing; the SLP term divides `press_air` by 1000, not rho0. (4) A FESOM2 run split at a
restart matches the unsplit run bitwise up to the restart and differs from the first day after it IN THE PHYSICS
TOO (salt 3e-3 on day 16, T 0.36 degC by day 30), so the split pair tests restart semantics as a whole, not only
REcoM's `mstep` reset. (5) The instrumentation is a no-op (30-day restarts and daily output bitwise equal with and
without the env variable, and the 1-day run equal to the uninstrumented binary), and numpy rebuilds the T* update
of every tracer bitwise from the dumped `values`, `del_ttf`, `dtr_bf`, `vert_sink`, `str_bf`, `hnode`,
`hnode_new`, which shows the dump stages are labelled where they are taken. (6) One rank costs 2.3 s/step on pi
(tracers 65 %, `recom()` 29 %): a 30-day run is 37 min and needs more than the 30-min debug QOS. Rules: (a) diff a
borrowed namelist set against the plan's fixed physics switch by switch before the first run, and look in the
input directory for the file the namelist actually means; (b) a dump hook is checked twice: bitwise no-op on
the model, and the dumped stages recombined offline into the next dumped stage; (c) run the split-vs-unsplit
comparison day by day, so a restart discontinuity shows at the restart day instead of as drift.

### 2026-10-25 (REcoM plan, Task 2b) — BGC every k steps: test the mass, not the concentration

The k-step mean transport (`recom.bgc_every`) sums each step's `uv·helem` (the FCT sees the velocity only through the
edge volume flux, so the summed product IS the mean mass transport), `w`, `Kv` and the surface BC, and advects once
with k·dt from the interval-start thickness to the new one. Three things the tests taught: (1) "a uniform tracer stays
uniform" is FALSE under zstar for any scheme, the every-step one included (precipitation and runoff add water without
tracer: 4.8e-3 after 4 pi steps at river mouths); test free-stream preservation under linfs (exactly 1.0 at k = 1 and
2) and test the CONTENT under zstar (constant to 1e-12); (2) the decisive k > 1 check is an inventory identity —
salinity copies with the salinity BC hold S's inventory to 1e-12 at every interval end although they differ from S
pointwise (0.03 psu after two intervals); (3) a sharded-vs-dense test must be judged against the physics' own
sharded-vs-dense difference of the same run (here 0.030 psu in S after 4 forced pi steps with w_split + mEVP + TKE +
GM — itself a finding, not bitwise), not against round-off. Speed on 4 GH200, SP + 31 tracers: 156 / 276 / 430 SYPD at
k = 1 / 2 / 4, i.e. 7.6 + 39.7/k ms/step; the lax.cond and the sums cost nothing visible.

### 2026-10-25 (REcoM port, lane S, Tasks 6/9/10) — REcoM's sources and sinks at round-off on the first gate run

`params.py` (every namelist REAL as a pytree NamedTuple, every switch in a frozen dataclass, a strict namelist
reader, `NotImplementedError` outside `bin_2p3z2d`), `tracers.py`, `sms.py` (REcoM_sms + init + update),
`forcing.py` and `stage1.py` (`recom_sources_sinks`, all of `recom()` as one pure function). Gate G2 from the 8
dumped `recom_in` of lane F: every tracer, 3-D/2-D diagnostic, PAR, surface flux and cache field within 1.3e-13 of
its field max (tracers <= 1.2e-14, benthos bitwise), and the carbonate refresh mask cell-for-cell equal to where
Fortran's cache changed (101749 / 54986 / 51799 cells at steps 1 / 224 / 960, none elsewhere). What made it pass
on the first run: (1) strip the comment-only lines of the Fortran before reading (`grep -v '^\s*!'`: recom_sms.F90
shrinks from 4072 to 1253 lines, and every multi-line flux keeps its terms in order); (2) port only the switch set
the reference runs and raise for the rest, so each `if (enable_coccos)`/`is_coccos` branch disappears instead of
being half-ported; terms multiplied by `is_coccos = 0` add an exact zero and can be dropped, factors
`is_3zoo2det = 1` too; (3) write every sum in Fortran's textual order and parenthesisation (Python's
left-to-right `*` and `+` then reproduce ifort's association; e.g. `N_assim` and `N_assim_dia` associate
differently, `grazmeso_tot` sums in two groups); (4) find the cross-layer couplings before vectorising: only the
light (cumulative attenuation) and `calc_diss_ben`, a module variable the benthic decay reads AFTER the layer
loop, i.e. the value of the bottom layer (`zF(Nn)`, the top of the last wet layer); (5) mirror quirks found on the
way: REcoM's `pi = 3.14159265358979` in the solar declination, `mod(daynew, ndpyr)` (day 365 = day 0), the
default `visc_ref_water = 0.d00158` and `depth_scaling1 = 0.d015` are ZERO in Fortran (mantissa `0.`), DiaN's cold
start uses `Chl2N_max` not `_d`, `vertNNAd` uses `lossN` not `lossN_d`, REcoM overwrites FESOM's `kappa` (the von
Karman constant of `oce_modules`) with the last light attenuation, harmless because no physics reads it (the bulk
formulae use a local parameter). (6) At night every layer counts as LIT for the cache refresh (`PARave =
max(tiny, ...) > 0.01 * SurfSR = 0`), which the dumps confirm (step 224 refreshes in all 3140 columns); the parent
plan's "at night no layer refreshes" was wrong. Rules: (a) gate the refresh MASK, not only the values; a value
gate misses cells refreshed to an unchanged value; (b) a dead or print-only Fortran switch (`UseFeDust`,
`HetRespFlux_plus`, `Diags`) is accepted with a comment, not raised, or the reference namelist itself fails;
(c) a jitted closure over numpy arrays reaches `.at[]` with a numpy array: convert inputs with `jnp.asarray`
at the entry of a public stage function.

### 2026-10-25 (REcoM port, lane P: Tasks 4b + 5) — l_mslp, and the physics floor of the pi pair

`l_mslp` in fesom-jax: the JRA55-do `psl` is a ninth reader field (`JRA55Reader(mslp=True)`, `I_MSLP`), time- and
mesh-interpolated like the other eight, into `StepForcing.press_air` [Pa]; `momentum.compute_vel_rhs(press_air=)`
adds `press_air/1000` to the SSH pressure before the gradient, `pre = -(g·eta + p_air)`, as
`oce_ale_vel_rhs.F90:208-224`; `forcing.mslp` in the run YAML, required when REcoM proper (not the passive-tracer
mode) is on. Off, `press_air` is None, an empty pytree node: no leaf, and the DP lock (`test_dp_lock.py`) is
unchanged. What was worth knowing: (1) a NamedTuple field defaulting to None is invisible to `jax.tree` but not to
the loops that walk `_fields` with `np.asarray` (partition, fold, local scatter, the stackers in `surface_forcing`
and `core2_adj`): each needed a None branch, and the spec tree must carry None where the data does. (2) GP: the
JAX `press_air` is 1.5e-11..4.3e-11 relative off the Fortran dump (up to 4e-6 Pa) on every step past the first
JRA55 record and 4e-16 on steps 1-2 (the clamped bracket before the first record, slope 0). The cause is the
evaluation form, not the reader: FESOM2 e96a2b13 evaluates every field in the point-slope form
`coef_b + (rdate - t0)·coef_a` in double precision too (#940), at `timenew - dt/2`, while fesom-jax's DP path keeps
`rdate·coef_a + coef_b` at an absolute Julian day (~2.4e6, one ulp = 4.7e-10 d). The same bracket evaluated in
FESOM2's form from the JAX reader's state matches to 3e-16..8e-16 (asserted). The other eight JRA fields carry the
same few-1e-11 difference against this FESOM2 version; the SLP momentum term from Fortran's own pressure matches to
3.4e-13. (3) The physics floor (JAX `configs/pi_recom.yaml` from the Fortran step-0 state, 1 step): forcing 1e-14,
`press_air` 4e-16, a_ice 2.7e-7, uv 1.1e-6, w 1.8e-7, hnode 9e-12, Kv bitwise, but T 3.4e-3 degC (1.1e-4 rel) and
S 1.4e-3 psu in the top four layers of cold, ice-covered high-latitude columns (6352 cells above 1e-6, 117 above
1e-3); after step 2 a convective switch flips Kv by 0.1 m2/s and T reaches 0.1 degC. With Kv equal and the velocities
at 1e-6, the step-1 tracer gap enters in the tracer step (advection or GM/Redi), not in the mixing; G4b must be judged
against this floor, not at round-off. Rules: (a) when a FESOM2 field is read "like the others", check which form
the pinned FESOM2 version evaluates it in; the reference may have moved since the port; (b) give an added optional
pytree field a test that walks every `_fields` consumer with the field off and on; (c) measure the physics floor of a
twin pair at step 1 per field in model order (forcing, ice, momentum, ALE, mixing, tracers) before using the pair to
judge anything that rides on it.

### 2026-10-25 (REcoM port, lane T, Task 11) — sinking and benthos at round-off; an out-of-bounds read decided by `nm`

`fesom_jax/recom/sinking.py`: `recom_sinking.F90` (return flux, viscosity, particle density, ballast, DST3 sinking,
benthos deposit) plus the TEOS-10 chain its `ballast` calls (`gsw_sa_from_sp` with the 91x45x45 SAAR table and the
Baltic branch, `gsw_ct_from_pt`, `gsw_rho`), and `recom_tracer_loop_terms`, which runs the per-tracer sequence over
the BGC stack in Fortran tracer order and calls stage 3's `finish` (T* + implicit diffusion) per group. Gate G3 from
the per-tracer dump stages of all 8 dumped steps: every field within 1.7e-15 of its max on the first run (TOL 1e-12,
nothing loose). What carried it: (1) rebuild the stack Fortran holds at each tracer's turn from the dumps
(`tra_out` for the tracers before it, `tra_in` for it and those after, T/S from `tra_out`): the particle density
reads the CURRENT detritus tracers, so the order dependence is gated tracer by tracer instead of guessed; (2) only
the detritus speeds read that density, the two detritus classes read disjoint ones, so a value-identical schedule is
one batch of 23 tracers plus four rounds of two (bitwise equal to the sequential loop with an oracle `finish`);
(3) compare transcribed polynomials (`gsw_specvol`, `gsw_ct_from_pt`) to the Fortran text by normalising both
strings, not by eye. Quirks mirrored: the benthos deposit uses its own speed (`VDet/VPhy/VDia + Vdet_a|zbar|`, so
phytoplankton and diatoms deposit although `VPhy = VDia = 0` skips their water-column sinking; the chlorophylls lose
`str_bf` into no pool); the ballasted detritus speed sits inside `allow_var_sinking`, `|w| > max` sets `w = +max`;
FESOM's dumped `SinkingVel1/2` are never written (zero). The finding: mocsy's `gsw_saar` accepts the land flag 999
of its integer `ndepth_ref` as a depth index and reads `p_ref(999)` past the 45-entry table (72 coastal pi nodes).
`nm -S libfesom.so` places that address in a zero `.bss` I/O-message buffer, so the pressure cap is 0 and those
columns take the surface SAAR at every depth; the dumped density scaling of exactly those columns matches with
cap 0 and misses by > 1e-9 with any real cap (test `test_saar_out_of_bounds_quirk`). Rules: (a) when Fortran reads
out of bounds, find what it reads (`nm`/`readelf` on the reference binary) and let the dumps decide, then name it
as build-dependent undefined behaviour; (b) `jit` vs eager and two fusions of the same terms differ by an ulp on XLA
CPU (a division by a constant, an FMA): bitwise tests only between programs of the same structure.

### 2026-10-25 (REcoM port, lane I, Task 13 IC part) — REcoM's cold start bitwise, once the compiler's divisions are mirrored

`fesom_jax/recom/ic.py` (`bgc_initial_state(mesh, ic_files, switches, params, *, ic_dir, geo_coord) -> BgcIC(bgc,
bgc_old, alk_surf, benthos, hplus)`, `with_bgc_ic`) builds the cold-start state as FESOM2 `do_ic3d` + `oce_initial_state`
+ `recom_init` do; gated against the `recom_in` tracers, `tra_in.valuesold`, `Alk_surf`, `Benthos` and `GloHplus` of
the pi step-1 dump: all 31 tracers on all `nl-1` levels BITWISE (74 tests). What it took: (1) read the init ORDER, not
only the routines: `recom_init` runs after `ocean_setup`, whose `valuesold = values` copy precedes it, so FESOM2's AB2
history at step 1 holds Fe in the file's unit (no x1e9, cap or floor) and ZERO for the constant-start tracers; and the
constants are set on every level, below the bottom too (Fe below the bottom = `tiny`), which the dump confirms; (2) the
reference binary's `-no-prec-div` changes the result at 1 ulp: with plain divisions 1e5 of 9e5 file-tracer cells
differed (rel <= 2e-14). Trying the variants against the dump pinned it down: `geo/rad` and the bilinear `/denom` are
reciprocal multiplies (divisor loop-invariant), except the LAST depth of an odd-length column (33-depth Fe file), which
is a true division — the scalar remainder of the 2-wide SSE2 vector loop; `(d2-d1)/delta_d` and the extrapolation mean
`val/cnt` stay true divisions. That is a property of the build, written down as such; (3) FESOM2's `rad` uses the full
`pi`, while `fesom_jax.config.RAD` is the C port's truncated one (0.017453292519943278): use `math.pi/180` for anything
mirrored from the Fortran; (4) the JAX meshes' `geo_coord_nod2D` (C export) differ from FESOM2's by ~1e-14 rad and keep
lon in `[0, 2 pi)`; with them the interpolated fields move by <= 8e-13 relative, so the gate takes the dumped Fortran
coordinates (`geo_coord=`) for bitwise and a second test bounds the mesh-coordinate version at 2e-12; (5) differences
from the older C-ported `phc_ic`: per-node `Z_3d_n` from `init_ale` for the depth bracket, the `nc_depth` sign flip,
the extrapolation runs only while the SURFACE layer has a hole and has no sweep cap. CORE2 smoke (1-degree set of
bin_2p3z2d, 46 s on one node): finite, DIN 0.008-53, DIC 1083-2468, Alk 1103-2715, DSi 0.34-245, DFe tiny-5.7 (11904
cells at the 0.3 vent cap), O2 1.8-461. The CORE2 Albani dust file is in our node order: annual log-dust differs by 0.027
across mesh edges against 0.92 for random pairs, and by 0.13 when shifted by one node index; no 1000-node block is
rough; the maximum is off Senegal. Rule: when a gate is a few ulp off everywhere and the algorithm is right, check the
reference's compile flags before blaming the formula; enumerate the cheap variants against the dump.

### 2026-10-25 (REcoM port, lane P part 2: Task 7) — REcoM's per-step inputs, and the clock FESOM2 reads at `call recom`

`StepForcing.fe_dust` (the held Albani dust), `.daynew` and `.ndpyr` (int32 scalars), built by
`surface_forcing.BgcForcing` through the host, local and on-device-tables paths, serial and sharded; None unless full
REcoM is on. What was worth knowing: (1) FESOM2 calls `clock` before the forcing and `recom`, so REcoM sees the step
END: `timenew = timenew + dt` and only `timenew > 86400` (strict) moves the day on, so the last step of a day ends at
`timenew == 86400` of THAT day. JAX's `dates_for_steps` gives the step START; `recom_clock` converts, and the gate
compares both `daynew` and the dump header's `timenew`. (2) The dust is a HOLD with a segment-dependent rule
(`sbc_do_recom`): update on the last step of a month (to month + 1, so that step already sees the next month) or
at `mstep == 1` (to the current month). A segment that starts on a month's last step therefore keeps the old month
for the whole next month; a `dt` that never ends a step at 24:00 never switches after `mstep == 1`. The hold is a
function of (date, segment start), and the object answers by replaying the rule from the last answered step, so
the prefetch worker, a repeated stack and an out-of-order query give the same answer. (3) Scalars per step do not
fit the node-partition helpers (`_node_axis` would also misread a `[T]` leaf whose length equals `nod2D`): name
them (`STEP_SCALARS`) and replicate them; on the tables path they belong to the schedule, which is replicated
already. (4) Every place that builds a spec tree by iterating `_fields` (here the folded-tables spec in
`run_steps_sharded_forced`) must emit None where the data is None, or `jax.tree.map` refuses the prefix: the DP lock
caught it, not the new tests. (5) Synthetic tests that fill every `StepForcing` field with node data need to know
which fields are scalars. Rules: (a) read the clock at the call site, not at the step start, and gate both the day
and the time of day; (b) a held input is a function of the run segment, so build its owner once per segment and make
the answer independent of the query order; (c) run the program lock as part of every forcing-plumbing change.

### 2026-10-25 (investigation D, branch physics/sharded-dense) — the sharded ice had no coast when the caller passed no coastal mask

Symptom: on pi `dist_4` (4 host devices, forced 1958-01-01, dt 2700, zstar + w_split + mEVP + TKE + GM/Redi) the
sharded forced run differed from the dense one by 0.03 psu in S after 4 steps. Per-field comparison on owned nodes and
elements after every step (dense `step_jit` loop against `run_steps_sharded_forced` chained one step at a time): the
FIRST step already differs, and only through the sea ice: sigma11/12/22 O(1) relative, u_ice 0.065 m/s (rel 0.53),
then uv, eta, T, S downstream. Switching w_split, GM/Redi or TKE off, mEVP to EVP, or the halo transport to padded
changes nothing (w_split is the identity on this cold start: cfl_z < 1). Cause: the runners take the partitioned GLOBAL
coastal mask as `boundary_node_p=None` by default, and with None the ice step rebuilds it per device with
`ice_evp.boundary_node_mask(local mesh)` (`ice_evp.py:270`, `ice_mevp.py:306`), i.e. `arange(edge2D_local) >=
edge2D_in`. The local edge lanes are not global edge ids and a device holds fewer edges than `edge2D_in` (pi: at most
2332 local lanes against 8531), so the local mask is EMPTY: none of the 455 coastal nodes had u_ice zeroed (EVP) or
`bc_index` 0 (mEVP). Production was not affected: `run.py`, `adjoint_sharded.py` and the sharded ice tests partition
the global mask themselves; the callers that did not were `tests/test_recom_transport.py` (the symptom) and
`scripts/adjoint/sharded_grad_ab.py` (mEVP "rheology", so its sharded-vs-dense gradients had the same defect). Fix:
`ShardedMesh.boundary_node` (the global mask partitioned by `build_sharded_mesh`, kept by export/load) and
`integrate_sharded._coast_mask`, which the three runners use when no mask is passed with ice on, and which refuses a
P > 1 sea-ice run that has neither. With it, every State field agrees to <= 2e-11 relative (Kv), S to 5e-13 psu after
4 steps. DP lock unchanged (the production programs pass the mask explicitly). Tests:
`test_sharded_physics_equals_dense` (pi, every field, every owned lane), `test_boundary_node_is_the_global_coast`
(CORE2 dist_2/4, and that the local recompute is wrong). Rules: (a) a sharded default that silently recomputes a
GLOBAL property from the local mesh is a bug even when every production caller overrides it — carry the global value in
the sharded bundle or refuse; (b) bisect a sharded-vs-dense gap per field and per step on owned lanes before reading
halo schedules: here the first-step field list (ice only, all ocean fields downstream) pointed at the ice BC in one run.

### 2026-10-26 (REcoM port, lane W: Tasks 10/12/13/14 wiring) — the connected model matches its twin; the adjoint needed two 0*inf fixes the forward never showed

Full REcoM is now in `step()` (`fesom_jax.recom.wiring.full_bgc_step`: stage 1 = FESOM2's `recom()`, stage 3 = the BGC
part of the tracer loop) and in `run_from_config`. Against the physics-matched twin: one step (G4b) leaves every BGC
tracer below the pair's own T error (<= 1.8e-8 against 4.1e-8); 30 days (G5) keep the daily DIC/Alk/DIN/DSi/DFe/O2
inventories within 1.1e-9; the JAX budget closes to <= 7e-15 per tracer; sharded == dense to 4e-13. Lessons:
(1) Stage 1 does not have to sit where Fortran calls it. Nothing in the physics reads a BGC tracer, so the step runs
stage 1 next to stage 3 from the values it had at its Fortran position (T/S/hnode of the step start, a_ice after the
ice step); that also lets `bgc_every = k` put both inside one `lax.cond`. (2) Per-run constants that need host work
(SAAR interpolation, an element scatter) fit as optional fields of an existing partitioned bundle (`ForcingStatic`):
partitioning, folding, placement and the placed-constants cache come for free, and a None field adds no leaf, so the
REcoM-off program stays byte-identical. A bundle helper that `np.asarray`s every field must skip None first
(`partition_forcing_static` turned None into an object array). (3) A forward-faithful masked expression is not
reverse-safe: `where(wet, x / areasvol, 0)` with areasvol = 0 below the bottom, and `max(deg/10, deg*(1 - exp(a)))`
with `a` = +1706 where N:C < NCmin (exp = inf, the max picks deg/10 as in Fortran), both gave `jax.grad` = nan
through 0 * inf in the unselected branch. The NaN appeared only after one step (from a state the cold start never
produced) and only under jit; `jax_debug_nans` and the eager re-run found nothing. What found it: evaluate the jaxpr of
the gradient equation by equation on a two-column subset and report the first primitive whose output is non-finite
while its inputs are finite (it named `exp` in `chlorophyll_degradation`). Fix by making the masked operand safe (a 1
divisor on dry layers, the exponent capped at 700), which leaves every forward value unchanged. A real (not symbolic)
zero cotangent is enough to trigger it: a diagnostic stacked next to the cost (`bgc_diag`) sends zeros through every
path that feeds the other columns. Note: FESOM2 built with `-fpe0` would trap that exp overflow, so a Fortran run
reaching such a cell would stop. (4) Comparing a split run with a continuous one bitwise needs the same chunking on
both sides: a 3-step chunk and 2 + 1 chunks round differently by an ulp in T (different programs), unrelated to the
restart. (5) A cold-start state makes some derivatives numerically zero (the mesozooplankton grazing rate after 30 days:
dJ/dlog p = -14 against J = 2.7e17); FD then returns exactly 0, so the gate checks such a parameter as "both below
1e-12 J", and the gradient test starts from a grown state. Rules: (a) gate the reverse pass separately from the forward,
from a state the model actually reaches, and treat a nan gradient as a masked-branch singularity until proven otherwise;
(b) for a gradient-only defect, bisect on the gradient jaxpr itself, not with debug_nans.

### 2026-10-26 (REcoM port, Task 15 smoke) — the XLA:CPU all_gather rendezvous abort also hits 4 in-process devices on CORE2

The first CORE2 + full REcoM run through `scripts/run_from_config.py` on 4 in-process CPU devices (`dist_4`) aborted in
the final restart write: `np.asarray` of a sharded leaf (`zarr_output._write_state_global`) runs an all_gather, and
XLA:CPU's rendezvous failed its `id < num_threads (4 vs. 4)` / `use_count == num_threads (5 vs. 4)` checks. The same run
without REcoM died at the same line (segfault), and pi with full REcoM on `dist_4` ran (job 28425055), so the defect is
the runtime's, not the port's: the `docs/PARALLELISM.md` all_gather bug, documented so far only at >= 32 devices, also
fires at 4 when the leaves are CORE2-sized. The test captured `stdout[-4000:] + stderr[-4000:]` and showed one line:
the abort's message goes to the C++ log, so rerun the command bare with `PYTHONFAULTHANDLER=1` to get the Python stack.
`fesom_jax/tests/test_recom_core2.py` now runs CORE2 on one device (`--partition serial`, 3 steps, 4 min; volume means
DIN 21.0, DIC 2201.5, Alk 2380.4, DSi 48.4, O2 219.3 mmol m-3). Rule: a multi-device CPU crash inside XLA's collective
code is checked first with the feature off and on a smaller mesh before reading one's own changes.

### 2026-10-26 (branch physics/ramp-midstep) — a dt ramp moved the calendar right but left the forcing's mid-step offset at the base dt

Drift fix 2 evaluates the forcing at the middle of the step (FESOM2's `timenew - dt/2`) by adding
`midstep_days = 0.5 * dt / 86400` to every step start, with the `dt` the forcing was built with. A run with a dt
ramp (the CORE2 runs from the dt-1800 v3 restart: `dt: 1800` + `dt_ramp: {after_step: 561024, dt: 2700}`, the se10/sp10
runs and the REcoM year) builds the forcing with the base dt, so after the switch every step read the forcing at start
+ 900 s instead of start + 1350 s: 450 s early. The calendar itself was right (`run._elapsed_seconds` is piecewise).
Fix: `surface_forcing.set_midstep` gives the JRA reader the switch time and the post-switch offset, and
`JRA55Reader._midstep` picks the offset by the step start; without a ramp it is the same number as before (DP lock
unchanged). Test `test_forcing_ramp.py`: past the switch a ramped reader returns, bitwise, the fields of a reader
built with dt 2700. The same oversight had stopped REcoM's dust hold (`BgcForcing`, fixed in 91b8210). Rule: every
quantity derived from `dt` at setup time (offsets, grids, step counts) has to be checked against a mid-run dt change;
grep the builders for `dt` when a ramp is added or used for the first time.

### 2026-10-26 (REcoM port, lane SP) — float64 islands inside a float32 trace, and an SP-vs-DP step that cannot see the scheme

Single precision with full REcoM (an opt-in deviation; FESOM2 refuses the build) keeps REcoM's own code in float64
(REcoM's module sets `WP = 8`) inside the x64-off single-precision trace. Three things learned:

1. **A nested `jax.enable_x64(True)` around the float64 code traces but does not lower.** The jaxpr built inside the
   nested scope carries int64 index types (`jnp.select` -> `argmax`), and the whole program is lowered once in the
   outer x64-off context, where the reduction's init value is canonicalised to int32: `TypeError: reduce operand dtypes
   should match` (job 28437901). What works: stay in the one x64-off scope, widen every WP input at the island's
   boundary (`PR.full`) and give REcoM's dtype-less constructors an explicit dtype. The promotion check of
   `test_precision.py` (patching `dtypes.lattice_result_type`) found the two such sites in seconds (a `jnp.full` and
   a `jnp.zeros` that were float32 in the x64-off trace; the `jnp.full` held `finfo(float64).max`, i.e. inf in
   float32). Both edits are dtype-identical in double precision (`scripts/recom/dp_hash_recom.py`: equal StableHLO).
2. **`jnp.log10` fails on a float64 argument in an x64-off trace** (JAX 0.10.1): it multiplies by a numpy float64
   constant that `lax.mul` narrows to float32, then refuses the dtype pair. `precision.log10` is `jnp.log10` in double
   precision and the same product with the constant in the argument's dtype in single precision. Expect the same of
   any jnp function that builds a numpy constant from `finfo(x.dtype)` and calls `lax` directly.
3. **An SP-vs-DP model step is not a test of an SP scheme.** One pi step from the twin's state: T differs by 7.7e-3 of
   its max (1.2e-3 rms) between SP and DP, but only by 7e-6 when DP starts from the float32-rounded state. The
   difference is the physics' own SP path, not the BGC tracers (which do not feed back): with `l_mslp` off the numbers
   are the same, and the first-step `Kv` (TKE spun up from zero) differs by ~36 % rms (not traced further: the physics
   SP is the accepted #1207 port). Every BGC tracer's SP - DP (DIN 4e-2) sits on top of that. The scheme was tested by
   feeding stage 3 the same transport fields (the G4a dumps) in SP and DP: <= 2.5e-7 of each tracer's max, a few f32
   ulps. Rule: test a reduced-precision scheme with its inputs held fixed, and keep the step-level pair only as a
   "same order as the physics" check; and measure the float32 envelope (DP from the float32-rounded state) before
   calling any SP - DP difference a floor.

### 2026-10-26 (REcoM plan, Task 15) — every-k BGC conserves the mass and still gets the biology wrong: measure the rates

Task 2b's lesson was to test the mass. On CORE2 the mass test passes and the biology fails: one January 1990 at
`bgc_every = 4` against k = 1 on the same code (k = 1 twice as the floor) holds the inventories to <= 2e-5 and leaves the
physics at the floor, but NPP is -8.1 %, the CO2 flux -6.0 %, the 100 m export -14.4 % and Chl -5.5 % (end state PhyC
-9 %, DetC -13.5 %). The transport identities and budgets test what the k-step mean transport does, not what one
3-hour source/sink step does to a nonlinear ecosystem; which of the two (the long source/sink step, or one step's light
standing for the interval) causes the error is not separated. Rule: a time-stepping shortcut for a nonlinear source
term is judged on the rates it produces (NPP, fluxes, export) against the run-to-run floor, over at least a month, not
on conservation. `RecomConfig.bgc_every` says so; production is k = 1.

### 2026-10-26 (branch perf/recom-2node) — CORE2 on two GH200 nodes: the heavy REcoM step scales, the light physics step does not; and srun eats a `while read` loop's input

`gpu_profile.py time` now runs one process per node (`JDIST=1` under `srun`; run_from_config's import initialises
`jax.distributed`, so the harness loads it before any jax call), and `scripts/perf/time_2node_gh200.sbatch` times
variants on `dist_8` in one allocation (the async output/restart writers off: single-process only). Job 28446572: the
physics-only fast stack 7.36 ms/step on 8 GH200 against 7.39 on 4 (coloured 7.95), full REcoM DP 67.1 against 120.1
(1.79x, 110 SYPD) and SP 43.1 against 76.6 (1.78x, 172 SYPD). The REcoM step is ~16x heavier per step with about the
same number of exchanges, so the exchanges' cost across the nodes hides in it; the 7.4 ms physics step is all
exchange latency at two nodes. fesom3_jax's CORE2 gains +26 % on two JUPITER nodes from a grouped NCCL exchange (one
FFI call per exchange, real rows only) plus joined exchanges, after its plain all_to_all gave +16 %
(fesom3_jax docs/PERFORMANCE.md, JUPITER). The first try (28446432) timed only its first variant: `srun` inside
`while read ... done <<< "$VARIANTS"` read the rest of the list from stdin. Rule: give every `srun` in a read loop
`< /dev/null`.

### 2026-10-26 (branches perf/recom-opt, perf/recom-opt2) — the 31-tracer stack was strided in memory; a logical axis move does not change that, a layout constraint does

CORE2 + full REcoM on 4 GH200 ran 120 ms a step in DP (76.6 in SP) against 7.4 for the physics alone. FESOM2 does the
same work per tracer, so the gap was ours. Three causes, found by comparing the passive-tracer profile (job 28417424)
with the full one (28430158) kernel by kernel and then with Nsight Compute on ONE GPU (`scripts/perf/ncu_gh200.sbatch`;
on four the NCCL kernel replay hangs, job 28455372): (1) the BGC stack is entity-leading `[nod, nl, 31]` in the State,
the vmapped transport works tracer-major, and in full mode XLA kept the node fields tracer-minor, so every gather of
the advection, Redi, limiter and ordered sums read one tracer's levels at a stride of 31 (8 useful bytes per 32-byte
sector): the HO-LO edge flux alone moved 247 GB a step on one GPU, ~55x its output; (2) REcoM's tracer-loop terms wrote
each finished group back into the full stack, ten full-stack copies a step; (3) the FCT limiter's node clusters used
atomic float64 `segment_max`/`segment_min` (FESOM2 loops over `nod_in_elem2D`). Fixes: per-slot columns, a gather chain
over `inv_elem_nodes` (`ops.segment_extreme`, exact), and the stack moved to `[31, entity, level]` and held so by
`jax.experimental.layout.with_layout_constraint(x, Layout(major_to_minor=(0, 1, 2)))`. What did NOT work: `jnp.moveaxis`
alone (XLA made it a bitcast and fused the move into each gather, job 28455642) and `moveaxis` behind
`lax.optimization_barrier` (layout `{0,2,1}`, the same bytes, job 28457487). Result: DP 119.8 -> 66 ms, SP 76.6 -> 39.5
ms (187 SYPD; 5.3x the physics step). Rules: (a) read the physical layout (`{...}` in the optimized HLO) of a gather's
operand before blaming the algorithm; (b) a logical transpose is free for XLA and therefore does nothing; force the
copy with a layout constraint; (c) profile bytes per kernel on one GPU with ncu: the ratio of bytes to output size
finds strided and recomputing fusions at once.

### 2026-10-27 (branch perf/recom-opt3) — a layout constraint at a jit's output leaks its layout, and the next jit reads the buffer as row-major

After the tracer-major transport (above) the 19 ms a step of tracer-major copies were 17 ms of ONE fusion: the T* input
of REcoM's 23 non-detritus tracers, which gathered them from the tracer-minor copy of the stage-1 stack (XLA kept that
stack in both layouts) at 0.68 TB/s (ncu, job 28457954). The fix holds the stage-1 stack, each group's T* input and
stage 1's input tracer-major with `with_layout_constraint(x, Layout(major_to_minor=(2, 0, 1)))` on the entity-leading
array (`transport.hold_major`); DP 65.4 -> 62.4 ms on 4 GH200, the copy gone (jobs 28470553/54). The first version
also held the step's OUTPUTS (the new `State.bgc` and the SP carry), and the CPU tests failed with O(1) errors
(`test_sharded_equals_dense`, `test_budget_closed`, NaN SP budgets). Cause (JAX 0.10.1, reproduced on tiny arrays): a
constraint that is itself the jit's output sets the output's layout; `y.format` reports it and `np.asarray(y)` is
right, but a second jit reads `y` as row-major, silently: the tracers come back permuted. A constraint on an input or an
intermediate (`hold(a) * 2`, `where(w, hold(a), s)`, a scan body) leaves the output row-major. My first sanity check
compared sums, which a permutation does not change. Rules: (a) a layout constraint goes on inputs and intermediates,
never on a value a jit returns; (b) check a layout change element by element THROUGH A SECOND JIT, never by sums; (c)
run the sharded and budget tests before any GPU timing of a layout change: they caught it in eight minutes.
The same constraint on stage 1's result stack did nothing (DP 62.36 against 62.34, job 28471929): XLA lowers it to a
copy, the one place a layout may change, so it never reaches the producer, and the stack was still built tracer-minor
(14 ms on one GPU at 0.42 TB/s: the 31 tracers' expressions alternate within every warp) and copied after. A small
one-GPU reproduction did not reproduce it (XLA chose tracer-major there by itself). What worked was taking the choice
away: each updated column as its own kernel behind `lax.optimization_barrier`, then a plain stack (14.0 -> 6.2 ms;
DP 65.7 -> 60.1, SP 36.3 -> 32.6 ms on 4 GH200, job 28473598). Rule (d): a layout constraint fixes the layout of
its own result, not of what feeds it; to change how a producer is laid out, change what it is fused with.

### 2026-10-10 (Fortran restart converter, CORE2) — a FESOM2 restart becomes a fesom-jax restart

Why: farc needs a spun-up state. JAX-farc runs 0.62 s/step on one GH200 and 0.38 s/step on a node, i.e. one to
1.5 days for five years. Fortran FESOM2 on CPU does the same in hours. The missing piece was the restart conversion.

What FESOM2 restarts (fesom27 `io_restart.F90`):
* Format: a directory per group, `fesom.<YYYY>.oce.restart/` and `fesom.<YYYY>.ice.restart/`, with one NetCDF per
  variable. Dimensions are (time, nz_1 or nz, node or elem).
* Ocean: ssh, hbar, ssh_rhs_old, hnode, u, v, urhs_AB, vrhs_AB, temp, salt, temp_AB, salt_AB, temp_M1, salt_M1,
  w, w_expl, w_impl, tke.
* Ice: area, hice, hsnow, uice, vice. `ice_temp` is optional and is not written by this build.
* Not stored: the mEVP stresses, Kv/Av, and the per-step diagnostics.

Which State fields one fesom-jax step reads (`scripts/fortran_restart/carried_fields.py`; each field perturbed,
one CORE2 step, outputs compared): 24 of 40.
* From the restart: T, S, T_old, S_old, uv, uv_rhsAB, w_e, eta_n, hnode, hbar, tke and the ice state.
* Rebuilt as the JAX commit does: helem, the element mean of hnode.
* Set to the value FESOM itself restarts with:
  * d_eta = 0. It is only the CG warm start.
  * t_skin from the initial state. It is not in the restart.
  * The mEVP stresses = 0.
* del_ttf and uvnode_rhs feed only their own outputs.
* The other 16 fields the step recomputes, ssh_rhs_old and hbar_old among them.

`fesom_jax.fortran_restart.SOURCES` records this table, and a test fails when a State field is added without an
entry.

Validation on CORE2:
* Setup:
  * The Fortran run uses the JAX's pre-2026-07-03 levels; the mesh copy is
    `fesom_jax_dev/fortran/meshes/core2_prefix`.
  * Fortran January 1958 from the PHC cold start, then the Feb-1 restart.
  * Fortran February continued with daily means.
  * JAX February started (a) from the converted restart and (b) from its own cold start in January.
* The conversion takes 17-37 s on CPU. The wet lanes match the Fortran files bitwise (test).
* The JAX start shows no shock: first-day cfl_z 0.63, then 0.4-0.5; the cold start has 1.07.
* RMS difference to the Fortran daily means (area-weighted), converted / cold:

| day | SST °C | SSS | SSH mm | a_ice | m_ice mm | NH ice area 10^6 km² (Fortran) |
|---|---|---|---|---|---|---|
| Feb 1 | 0.004 / 0.033 | 0.0014 / 0.050 | 0.44 / 1.5 | 0.0011 / 0.010 | 1.3 / 15 | 15.450 / 15.463 (15.453) |
| Feb 7 | 0.015 / 0.030 | 0.006 / 0.040 | 0.10 / 1.4 | 0.0035 / 0.010 | 5.1 / 15 | 15.722 / 15.740 (15.734) |
| Feb 28 | 0.016 / 0.026 | 0.007 / 0.019 | 0.10 / 1.0 | 0.0070 / 0.011 | 10 / 14 | 16.443 / 16.466 (16.459) |

Lesson: restarting from the converted Fortran state puts fesom-jax 9-35× closer to Fortran on the first day than its
own spin-up does. What remains, growing over days, is the difference between the two codes, not the conversion.
* The axis order of a restart variable is decided by the dimension NAME (node/elem): with as many levels as nodes
  the size is ambiguous, which the synthetic test caught.
* FESOM writes `_FillValue` (~1e37) in the ice fields wherever there is no ice (69 % of the CORE2 nodes in
  February). Any comparison has to read it as 0.
* The Fortran mesh must carry the same levels as the JAX export; /pool's CORE2 changed on 2026-07-03.

Code: branch fortran-restart (fesom_jax/fortran_restart.py, scripts/fortran_restart/{convert,carried_fields,
compare_daily}.py, fesom_jax/tests/test_fortran_restart.py).

### 2026-09-27 (F5) — a reproducible adjoint gradient does not make a finite-difference check possible

The window-mean MLD gradient of the TKE-constant calibration cost repeats on an A100 to
≤ 1e-6 (3 h), ≤ 3e-5 (6 h) and ≤ 4e-3 (12 h, worst window and constant) relative, although two
runs of the same compiled window already differ in the window-mean MLD at 7-27 thousand nodes.
The finite differences are the hard part: a perturbation of a constant by h moves the density
pick between levels and flips discrete switches (convective mixing) at 2-25 thousand nodes per
h, so the full cost has no FD plateau at 3, 6 or 12 h. Even the area-mean SST, meant as the
smooth control of the machinery, has none (errors 1e-3 … 1e-1 against a forward noise of 1e-5
relative; the same on the CPU, where the forward is deterministic). What works:
`scripts/calib/tke_lbfgs.py:745` `jumping_nodes` flags, per node, a second difference larger
than half the central difference; `run_fd_rule` (:784) holds those nodes fixed in the FD and,
through `stop_gradient` (`masked_loss_fn`, :385), in the adjoint — agreement ≤ 1.7e-2 for all
four constants at 3, 6 and 12 h. The machinery itself is checked without differences: the
forward-mode data gradient from `window_jvp` against the adjoint (`run_ident`, :981), ≤ 5e-5
per window at 6 h.

Two driver faults found on the way. `adam_minimize` entered `jax.default_device(cpu)` around
the whole loop, so every CORE2 forward and adjoint of an Adam run executed on the host CPU
(~50× slower, GPU idle) — only the optimiser's own arithmetic belongs there (`host()`, :597;
the test reads `jax.config.jax_default_device` inside the callback). And the linearity guard
"full" is noise for multi-step GPU chunks (the repeated VJP re-runs a rematerialised forward
that flips switches differently): the first evaluation now uses "zero" on a GPU unless the
chunks are single steps (`resolve_check`, :244).

The optimiser met the same non-smoothness. On the 12-hour twin the first six L-BFGS steps were
accepted without storing a single (s, y) pair: along the short first steps the adjoint gradient
GREW (sᵀy < 0, although the Gauss-Newton curvature there is about +120), because thousands of
nodes change MLD level per 1e-3 of u and the gradient switches between smooth pieces of the
cost. With the memory empty the cold start reused the last step's length, so the run crawled at
the 0.2 %-rule first step (f −0.5 %, constants +0.1 % per evaluation) until the seventh pair
happened to pass; the quasi-Newton steps that followed took J from 2.66 to 0.075 in two
evaluations. A Wolfe line search
(m1qn3, lsopt) would extrapolate there; `LBFGSOptions.expand` (fesom_jax/optim_lbfgs.py) makes
the cold start after a dropped pair `expand` times longer (library default 1 = unchanged; the
calibration passes 4, `LBFGS_EXPAND` in the driver).

### 2026-09-28 (F5/F6) — calibrating on CPU in multi-job evaluations, and what 12-hour MLD windows can decide

With the GPU account's fairshare exhausted, and the 40 GB devel GPUs unable to hold the CORE2 12-hour
backward program (one 31-33 GiB buffer at 6- or 12-step chunks), the twins and the WOA calibrations
ran on CPU with one job per window and evaluation: `tke_lbfgs.py mjstep` replays the optimiser log and
sums `eval_<k>/win_<MM>.json` (or posts `eval_<k>/u.json`), `winjob` writes one window,
`scripts/calib/mj_drive.py` packs the ready windows of several runs into multi-node jobs
(`mj_batch.sbatch`, one window per node). The iterates equal the single-process optimiser's bit for
bit, and CPU results do not depend on the CPU count (16/52/128 bit-identical). Traps met on the way:
the per-user limit of 20 running jobs (hence multi-node jobs); Slurm raising SLURM_CPUS_PER_TASK to
cover --mem, which srun then refuses against SLURM_TRES_PER_TASK; `--export` splitting on commas;
argparse reading `--u -2.3,...` as an option (use `--u=`); and a quasi-Newton step through a nearly
flat curvature pair proposing cd = inf — the multi-job path now rejects points outside the controls'
domain before posting them (`mj_fun_and_grad`).

The window-mean MLD cost decides little. J(c_k) moves by under 0.7 % over a factor 12 in c_k; the
c_k-only fit stops at 0.020 (misfit −0.57 %); the four-constant fit walks to c_eps 84, cd 1384, alpha
3.7 for −2.45 % (at N_eff = 500 the data term, ~1.8e4, makes the prior negligible); and the sign of
dJ/dc_k flips between the 2013 hindcast state (equilibrated at c_k = 0.1, wants less mixing) and a
10-day spin-up state (wants more). Near a twin truth, L-BFGS stalls at J ~ 0.04: over steps of
0.01-0.02 in u the MLD level switches, not the smooth gradient, decide the cost change, so line
searches fail. A smooth mixed-layer metric (a sigmoid-weighted threshold crossing, or a
potential-energy anomaly) is the change to test before longer windows.

### 2026-10-10 (sea-ice calibration, task 1) — ice-calib merges adjoint-ice-df, fortran-restart and adjoint-calib; a queued job tests the tree it finds when it starts

Branch `ice-calib` = `adjoint-ice-df` (ed164ba) + `fortran-restart` (merge 465ae2a) + `adjoint-calib`
(merge af5413c), both `--no-ff`. Conflicts: `docs/PORTING_LESSONS.md` (one hunk from fortran-restart,
two from adjoint-calib, all appended blocks, kept both) and `scripts/runs/suite_groups.txt` (one
hunk from adjoint-calib: the four scripts-group lines of the ice/TKE work against
`test_tke_lbfgs.py`, kept both). `suite_groups.txt` merged cleanly with fortran-restart.

* The baseline on the merged tree (job 28030428; eight files: controls, optim_lbfgs, ice_controls,
  ice_frozen_sweep, fortran_restart, suite_groups, tke_lbfgs, cbar_ice_core2) gave 126 passed,
  3 failed, 0 skipped. All three failures are inherited, not caused by the merge resolution:
  * `test_suite_groups.py::test_the_cost_split_is_still_worth_having`: ci = core2 = 39 files.
    fortran-restart puts `test_fortran_restart.py` in core2, and that branch alone already has
    37 = 37. New data-free files in `ci` lift ci above core2 again.
  * `scripts/tests/test_tke_lbfgs.py::test_gradient_matches_central_fd`: the strict check on the
    smooth terminal-SST functional gives c_k adjoint −3.236e-3 against FD −3.264e-3 (rel 8.7e-3,
    bound 1e-4); the MLD rows pass their 5e-3 bound except c_k at h = 3e-4 (4.7e-3, still inside).
    `::test_ident_tangent_gradient_matches_adjoint`: the tangent matches the adjoint to 1e-7, but
    the Gauss–Newton H is not bitwise symmetric. Both bounds were measured on adjoint-calib, whose
    model predates the drift fixes on adjoint-ice-df (surface-velocity refresh, mid-step JRA55
    instant); not investigated here.
* A job submitted on a live worktree runs whatever the tree holds when it STARTS, not when it
  was submitted. The first baseline (28030348) waited in the queue while the Task 2 edits began,
  so the baseline was repeated on a `git archive af5413c` export under /scratch (28030428). Run a
  baseline from an export, or do not edit the tree until the job has started and imported.

### 2026-10-10 (sea-ice calibration, task 2) — the ocean-to-ice Stanton number becomes `IceConfig.st_oce_ice`; a Python-float field traces the literal's program

The basal heat flux `o2ihf = (T_oc − T_f)·0.006·u*·cc·A + …` (`fesom_jax/ice_thermo.py:209`;
`ice_thermo_oce.F90:582` in FESOM2) now reads `cfg.st_oce_ice`, a new `IceConfig` field next to
`h_ml` (`fesom_jax/ice.py:124-127`), not at the end of the tuple: `test_ice_frozen_sweep.py:78`
pins the last two fields.

* A NamedTuple field holding a Python float enters `make_jaxpr` as the same scalar literal as the
  inline constant, so the default changes nothing: the sha256 of the canonicalised jaxpr of one
  CORE2 `thermodynamics` call, of one ice step with standard EVP and of one with mEVP + frozen
  sweep on the zstar path were pinned at af5413c BEFORE the edit (job 28030375) and are unchanged
  after it (`fesom_jax/tests/test_ice_stanton.py`, job 28030390: 6 passed, 0 skipped). A
  default of 0.0060000001 in a scratch copy changes all three hashes (job 28030391).
* The jaxpr text prints closed-over arrays (mesh, forcing) by shape only, so such a hash sees the
  code and every scalar literal but not the data; that is what makes it a cheap cross-commit
  pin of "the program did not change".
* Linearity is checked on a snow-free synthetic cell: with hsn = 0 nothing melts snow and
  flooding is a no-op, so h_new = h + rh_atm − o2ihf·ice_dt/cl and dh_new/dSt =
  −(T_oc − T_f)·u*·cc·A·ice_dt/cl exactly (rtol 1e-9, A = 1 and 0.7).

### 2026-10-10 (sea-ice calibration, task 3) — generic ice controls `Params.ice_ctrl`; a 2-step FD check needs a start state where every control acts smoothly

`Params.ice_ctrl = {IceConfig field: scalar}` (`fesom_jax/params.py:141`, a pytree leaf; `None`
or `{}` ⇒ no leaves). `ice_surface_step` validates it with `ice.check_ice_ctrl` and swaps it in
with `cfg._replace(**ice_ctrl)` (`fesom_jax/ice_step.py:180-188`), AFTER `ice_dt` is derived
from the ocean dt and after the `ice_pstar`/`ice_cd` swap. Allowed names: `ice.ICE_CTRL_FIELDS`
(`fesom_jax/ice.py:325`), the 44 fields whose default is a Python float, minus `ice_dt` and the
`adjoint_*` settings; integer and string fields select code paths or loop lengths and are
refused, as is a non-scalar value and a field set both here and through `ice_pstar`/`ice_cd`.

* Unset, the ice step traces the program pinned in test_ice_stanton before either change (EVP and
  mEVP + frozen sweep, `params` None / defaults / `ice_ctrl={}`).
* The ten thermodynamic controls traced together at their configured values give the
  constant-config step to 3.9e-13 relative (eta_n; every other State field ≤ 3.1e-13; bound
  1e-11), and a second control vector reuses the executable (`_cache_size() == 1`).
* The frozen-sweep custom_vjp passes a traced field the mEVP does not read (albsn) with an exact
  zero cotangent next to a non-zero P* one. Comparing its forward with a jitted program is
  bitwise only against another jitted program: against the eager call it differs by 2e-13.
* 2-step CORE2 gradient (exact + frozen sweep, J = Σ area·(a_ice + m_ice)/1e12 = 65.2) against a
  central FD of the IceConfig fields set directly (traced through `ice_cfg`, one compile; the
  `ice_ctrl` path is not used, and two separately compiled constant configs agree with it to
  6.5e-9 relative for st_oce_ice at h = 1e-4), h = 1e-4/1e-5/1e-6 (job 28031396):
  con 3.8e-7, consn 3.7e-7, h0 4.0e-6, st_oce_ice 7.0e-6, albsn 1.2e-5, c_melt 1.28e-4 (a
  stable gap, not FD noise: the FD agrees with itself across h to 1e-8; cause not pinned), h0_s 3.3e-4 (dJ = −1.3e-7, January: little new ice in the south),
  albsnm 3.1e-3 with an FD that itself moves 0.6 % between h — the dry/melting albedo switch
  `t < 0` of `ice_thermo._budget`, re-evaluated for each thickness class, which the pathwise
  adjoint does not see (the forward-jump gap expected in S1). Bound 1e-2: a plumbing error is O(1).
* albi and albim: FD and adjoint exactly 0, because `seed_ice` puts snow on every ice node and the
  bare-ice albedos are never read. Giving half the Antarctic pack bare ice made the 2-step FD of
  EVERY control jump by O(1) between h (jobs 28030810, 28031160; also with snowfall switched off),
  so the gradient test keeps the seeded start and a separate one-step test covers the plumbing:
  one ice step with `ice_ctrl` equals the step with `cfg._replace` of the same traced values
  bitwise, for each control moved by 1 % in turn, and every move changes a_ice/m_ice/m_snow
  (albi 2.6e-5, albim 1.7e-5).
* Negative control (scratch copy, the swap skips c_melt, job 28031397): the gradient test fails
  on c_melt only (adjoint 0 against FD −3.53e-2) and the one-step test fails on c_melt only.

### 2026-10-10 (sea-ice calibration, task 4) — ice controls in `controls.py`: `ice.<field>` names, one `ice_ctrl` dict, a σ table that only a table test can check

* A control named `ice.<IceConfig field>` is valid for the float fields of `ice.ICE_CTRL_FIELDS`;
  `ControlSet.to_params` (`fesom_jax/controls.py:158`) collects every `ice.*` control into ONE
  `Params.ice_ctrl` dict, merged over the base's own dict, and keeps the `dataclasses.replace`
  path for scalar fields, so TKE, `ice_pstar` and ice-dict controls mix in one set.
  `surface_adj` and `ice_ctrl` joined `_NON_SCALAR_FIELDS` (:50): both are pytrees, and before
  this the generic scalar path would have accepted `surface_adj` as a control name.
* `ice_thermo_control_set()` (:258): p0 from `IceConfig()` (`Params.defaults()` carries no ice
  values), σ = 0.05/p0 for the four albedos (±0.05 absolute at u = ±1) and ln 2 for the other six.
  The test asserts the plan's table value by value (p0 exactly; σ and p(u = ±1) to the table's
  three significant figures). A wrong albedo σ (0.06/p0 for albsnm, scratch copy, job 28030591)
  fails that test and nothing else: the chain-rule test g_u = σ·p·∂J/∂p still passes, because
  `to_physical` and `grad_u` use the same wrong σ.
* `ControlSet.out_of_domain(u)` / `in_domain(u)` (:203): albedos in (0, 0.95], every other control
  within a factor 10 of p0, a wrong shape or non-finite u out. A log-normal albedo passes 1 at
  finite u (albsn at u > 3.4), which a prior-off line search with `expand=4` can reach; the
  calibration coordinator (Task 8) is to turn such a point into a failed evaluation without
  running the model.
* Tests: `fesom_jax/tests/test_controls.py` 31 passed (job 28032067, with suite_groups,
  ice_stanton, frozen_sweep, ice_thermo, ice_step and optim_lbfgs: 119 passed, 1 failed = the
  inherited ci/core2 balance, 0 skipped). `scripts/tests/test_tke_lbfgs.py` on this tree (job
  28030590) fails the same two tests with the same numbers as the baseline (task 1).

### 2026-10-10 (ice-parameter calibration, Task 5) — sea-ice super-observations on the CORE2 nodes: what the OSI-SAF and CCI files actually contain

`fesom_jax/obs_seaice.py` moves every observed EASE2 cell (25 km) to its nearest wet surface node (KD-tree on unit
vectors, cap 30 km north / 50 km south, `assign_cells` :118) and averages per node and month; the weight is the
observed area, n·625 km² / (100 km)² (`obs_weight` :81). `scripts/icecal/prep_obs.py --years 2013` (CPU job
28030451, 57 s) wrote `runs/icecal/obs/obs_2013.{npz,json}` and the cached assignment `assign.npz`.

* **The JAX node order is the Fortran output order.** `data/mesh_core2/geo_coord_nod2D.npy` equals /pool's
  `core2/nod2d.out` to 2e-13 deg, and every CORE2 surface node is wet (ulevels 1, nlevels ≥ 5).
* **OSI-SAF `status_flag` is a bit mask; only two of the kept bits are zeros.** In 2013 every kept
  `open_water_filtered` and `max_ice_climo` cell is exactly 0. `high_t2m` is a caution flag on the retrieved value:
  32 268 of the 223 619 kept NH high_t2m cell-days are above 0, up to 100 % (check job 28030473). Dropped:
  land, lake, land_spill_over, spatial_interp and the fill value (`OSI_DROP_BITS` :71, `osisaf_valid` :138). A
  generic "flag ≠ 0 → drop" would have removed 82 % (NH) and 86 % (SH) of the kept cell-days (the whole open-water
  side).
* **Kept cells can lack an uncertainty.** All `temporal_interp` cells and ~1 % of the `open_water_filtered` cells
  carry the fill value in `total_standard_uncertainty`. They add nothing to the monthly σ (`MonthlyCellMean` :192);
  the 0.1 floor dominates anyway.
* **Raw integers, not percent.** `ice_conc` is an int with `scale_factor` 0.01 and units "%", so fraction = raw·1e-4.
  The reader switches auto-scaling off and asserts the attributes (`prep_obs.py:120`). A synthetic test file written
  after `Dataset.set_auto_maskandscale(False)` is still auto-PACKED: the Dataset call covers only variables that
  already exist, so a variable created later needs its own `set_auto_maskandscale(False)`
  (`test_icecal_prep_obs.py:48`; the first test run read 65 instead of 0.65).
* **CCI has no `_FillValue`; missing is NaN.** Flag 0 cells with a NaN concentration exist (2-20 per month) and are
  dropped; flag 0 thicknesses below zero (24-77 cells per month, down to −0.46 m) are kept, as the product intends,
  for unbiased averaging (`cci_effective_thickness` :205). The CCI and OSI-SAF NH cell centres agree to 4e-6 deg, so
  one NH assignment serves both.
* **The open-water zeros dominate the node counts.** Valid concentration nodes per month: NH 46 970-47 754 (of 79 233
  NH nodes; 8 696-22 116 with C > 0), SH 24 430-24 887 (4 268-11 537 with C > 0); thickness nodes 8 214-15 748 in
  Jan-Apr and Oct-Dec. The `max_ice_climo` zeros reach 16° latitude, so Σw per month is ~4 500 (NH) and ~9 150 (SH),
  not the 1-2·10³ of the ice-covered area. They add no misfit where the model has no ice, but they count in N_eff.
* **Cells beyond the cap:** NH ~24 400 of ~96 400 valid cells a month, SH 6 844 of ~153 000; median |lat| 36°, 99 %
  below 56° (the coarse subtropical mesh). On 2013-03-15, 253 ice-covered NH cells fell beyond the cap (up to 83°N).
* Negative control: an off-by-one in the cell → node index (scratch copy, job 28030443) fails both assignment tests.

### 2026-10-10 (ice-parameter calibration, Task 6) — monthly-mean accumulators from a per-chunk month scalar, and one cost formula for JAX and Fortran output

`fesom_jax/seaice_cost.py`: `monthly_accumulators(month)` (:41) returns `a_mon`/`m_mon` [12, nod2D] and `n_mon` [12]
for the existing `adjoint_costs.with_running_costs`, as closures over the chunk's month index. `cost_terms` (jnp) and
`cost_terms_np` (numpy, :168) evaluate the same `_terms` (:130), so the Fortran scoring of S4 cannot drift from the
cost the adjoint differentiates.

* **The month enters as data, not as a closure constant.** The month is a traced int32 scalar in the chunk's xs, and
  the increment is a one-hot row times the state (linear, so its cotangent is the accumulator cotangent's row). A
  jitted toy chunk run with months [0, 1, 1] traces once (`test_seaice_cost.py`). Closing over a Python int instead
  would compile one chunk per month, which breaks the one-`chunk_fn`-per-process rule of the executable cache.
  `init_accumulators(monthly_accumulators(0), state)` gives the shapes (eval_shape only).
* **Which month owns a step:** the month of its MID-step time (`chunk_months` :71). The step that ends at 00:00 on
  the 1st belongs to the month before, as in FESOM's monthly output. `chunk_months` refuses any chunk whose first
  and last mid-step times lie in different months, and any window that leaves its start year (the 12 rows would
  alias two years). With 24 steps of 1800 s from 00:00 or 12:00 no chunk straddles; a 06:00 start does, on 31 Jan.
* **NaN never reaches the jnp graph.** `cost_obs` (:108) replaces the observation NaNs on the host by 0 values with
  weight 0, and folds w/σ² into one array. The residual is masked with `where` (:142), not multiplied by a 0 weight,
  so NaN rows of a Fortran field outside the scored months, or at unobserved nodes, are harmless in numpy too.
* **Months without a model step are skipped.** A partly covered month (a 30-day window from 1 Jan ends on 30 Jan)
  is still compared with the full-month observation; for the S1 gradient checks this does not matter, for a reported
  misfit it does.
* Negative control: a weight without A_corr (scratch copy, job 28030444) fails the numpy-loop reference by a
  factor 1e10.

### 2026-10-10 (ice-parameter calibration, Task 17 tool) — the multi-year sea-ice score: Fortran fill = no ice, and an extent the super-observations cannot give back

`scripts/icecal/score.py` scores a Fortran run directory (monthly `a_ice`/`m_ice.fesom.YYYY.nc`) or JAX
`fields[_YYYY].npz` files (keys `C_mean`, `H_mean`, `n_mon`, `year`) against the `obs_<YYYY>.npz` files: J per year
and term through `seaice_cost.cost_terms_np`, hemispheric area and extent, NH March/September extent trends and RMSE,
the SH seasonal-cycle RMSE, the IIEE, CCI winters' J_H and thickness bias, per-decade means; JSON and three line plots.

* **FESOM's monthly ice files hold the netCDF fill value (9.96921e36) at ice-free nodes** (Jan 1958, one-month
  test run: 85 831 fill nodes, 41 027 with ice). The reader turns it into 0 (`score.py:109`). Decoding it to NaN
  and dropping it would remove every ice-free node from J, area and IIEE; averaging it would put 1e36 into J.
* **Record i is month i + 1** (paper_jax's `fortran_iter_months` logic). The record's `time` is the start of the
  month's last step (e.g. 1960-02-29 23:30), so the reader also checks that stamp's year and month and refuses a
  file whose records do not match (`score.py:118` for the mapping). A record-offset planted in a scratch copy fails
  five of the seven tests, J among them (job 28030624).
* **The cell-level extent is lost in a super-observation.** A node's mean of up to 16 cells says nothing about how
  many of its cells exceed 15 %. `prep_obs.py` therefore now also writes `nE`, the number of the node's cells whose
  monthly mean exceeds 15 % (`obs_seaice.count_above` :243). The observed extent is `nE · 625 km²`, the same number
  paper_jax's `grid_ice_area` gives on the cells (frozen in the test). obs_2013.npz predates `nE`; the score falls
  back to `nC · [C_obs > 0.15]` and works either way.
* **"Same masks" has two readings, and both are reported.** The model on its own node areas over the whole
  hemisphere (`area_model`) is what the climate literature compares with satellite area, but it includes cells
  the observations drop (beyond the cap, land spill-over, the pole hole). The observation-space companion
  (`*_model_obsspace`, each observed cell takes its node's model value) uses exactly the observed cells. The IIEE
  is computed the same way: each observed node's cells take the model's ice/no-ice verdict of the node, so a node
  with 3 icy cells of 4 contributes 1 cell of overestimate where the model says ice (`score.py:218`).
* Gaps: a month without observations keeps its model numbers and has no observed ones (None, not 0); a missing
  observation year is listed and not scored; a partial model year is scored on its months.

### 2026-10-10 (ice-parameter calibration, Tasks 5/6/17 revision) — high_t2m dropped, active weights for N_eff, near-empty months as gaps, and the 1980-2019 observation files

Decisions taken after the Task 5 numbers: drop every OSI-SAF `high_t2m` cell (bit 16, zeros included, also combined
with a kept bit; `obs_seaice.py:73`), keep the far-field `max_ice_climo` zeros in J but count only ACTIVE
super-observations in N_eff, keep negative CCI thickness.

* **Active weights.** `cost_terms`/`cost_terms_np` return `Nact_C_NH`, `Nact_C_SH`, `Nact_H_NH` next to `N_*`: the
  observed-area weight of the node-months where the observation or the model mean is above 0 (`seaice_cost.py:165`).
  The boolean on the model mean only selects weights, so the J gradient is unchanged. On the superseded R2 run in 2013
  (job 28031096) the active weight is 29 % of the scored weight in the north (15 600 of 53 596) and 17 % in the south
  (18 964 of 109 762); thickness observations are all active.
* **What dropping high_t2m changes** (R2, 2013, score against obs_v2 vs obs): J_C_NH 19 773 → 19 602 (−0.9 %, almost
  all in May-August: June 1 995 → 1 935, July 2 823 → 2 744), J_C_SH and J_H_NH unchanged; NH valid nodes in July
  47 110 → 45 792. The high_t2m cells are a summer, marginal-ice feature in the north (980 cell-days in the south).
* **Near-empty months.** The OSI-SAF record has months with almost no files: 1986-04/05 none, 1986-06 four,
  1987-12 two (the 1st and 2nd). The half-of-available-days rule alone would turn the two December 1987 files into a
  "monthly mean". `prep_obs.py` now requires at least 8 daily files (`MIN_FILES` :52, applied at :218); the
  every-other-day months before mid-1987 have 10-16 (1987-01: 9). Skipped months are flagged in the provenance.
* **One assignment for 40 years.** `--assign` reuses a cached cell → node assignment read-only after checking the
  mesh and grid hashes and the caps (`get_assignment` :163); every year 1980-2019 matched the 2013 cache, so all
  observation files share it.
* **1980-2019 files** (`runs/icecal/obs_v2/`, jobs 28031048 for 2013 and 28031092-95, 35 min in total): 12 months
  of concentration every year except 1986 (9; April-June missing) and 1987 (11; December); valid NH nodes 44 500-47 800
  per month (monthly maxima 45 900-46 100 in 1980-1986, 47 500-47 800 from 1988), SH 24 300-24 900;
  thickness Nov 2010 - Apr 2017, 6 844-16 034 nodes per month.

### 2026-10-11 (ice-parameter calibration, Task 7) — the evaluation driver `scripts/icecal/icecal.py`; the CORE2 forward is round-off sensitive at 1e-4 within four steps

`eval` (one `chunked_grad`, boundaries in host RAM), `fwd` (`--save-state-at`) and `fdbatch` (perturbed forwards in
ln p, one subdirectory each) on one chunk function per process. Outputs `eval.json`, `fields.npz` (the score.py
schema), `trace.json`.

* **The month reaches the program through xs.** The local chunk function (`icecal.py:452`) takes xs = (StepForcing
  chunk, int32 month of the chunk from `seaice_cost.chunk_months`) and closes `monthly_accumulators(month)` over the
  traced scalar inside `AC.with_running_costs`; `core2_adj` is untouched (the step is reachable from the model's
  mesh/op/forcing/phys). The model's own `chunk_fn` is replaced by it, so anything that would run the month-0 program
  with plain StepForcing xs fails on the tuple instead of silently filling January. The test window starts on Feb 1
  so a month stuck at 0 would show.
* **Getting the final accumulators out of `chunked_grad`.** The library returns loss and gradient, not the final
  carry. `chunked_grad` evaluates `loss_fn` once on the concrete final carry and once more under `jax.vjp`; the
  driver's loss (`icecal.py:369`) keeps the accumulators and cost terms only when its input is not a
  `jax.core.Tracer` (:377). No second forward, no library change.
* **One compile.** u enters as `{"u": jnp.asarray(u, float64)}`, the month as a device int32: the first eval made
  137 backend compiles (2 model programs + eager ops), the next two (another stride, another u) and all 24 forwards of
  the FD test made none (job 28034222). Stride 2 equals stride 1 bitwise on CPU (one span rebuilt). First eval of the
  8-step window on a CPU node: 799 s wall (130 s compile), VmHWM 87 GB.
* **Round-off sensitivity (the finding of this task).** A 1-ulp change of the start `T` (or of `a_ice`) moves `a_ice`
  by 1.3e-4, `m_ice` by 4.5e-4, ocean `T` by 1.4e-5 and `t_skin` by up to 4.3 K at ~30 nodes after 4 steps, in one
  and the same compiled program (diagnostic job 28032950, 2013-04-01 State; differences on ~22 000 nodes, both
  hemispheres; the single-step program itself repeats bitwise). The chunk scan and a single-step loop of the same step
  therefore differ by 1.0e-4 in a node's 8-step mean concentration (jobs 28032252, 28032664 for Feb, 28032829 for Apr),
  and `J_data` (~3e3) carries a round-off noise of a few 1e-4. Seeding the ice (`ice.seed_ice`, as test_ice_ctrl)
  does not remove it (4e-6 in the fields, and an FD of `con` that changes sign between h, job 28032663). For S1 this
  means the J noise floor is set by this sensitivity, not by GPU non-determinism alone; the FD steps must be large
  (u-steps 0.03-0.3 resolve `c_melt` here) and the noise must be measured (repeats).
* **Testing under that noise.** The independent step-by-step mean is compared with a bound of 20x the measured
  program-to-program spread (2e-3 in C, 6e-3 in H) and the test asserts the bound can still tell a one-step shift of
  the average apart (3.4e-2); the saved State is compared bitwise with the chunk program's State after one chunk; the
  FD noise is measured in the test (J at u + 1e-12 e_j, three probes) and a step size counts only where it is below a
  quarter of the tolerance.
* **Adjoint vs FD at 8 steps: two kinds of controls.** `c_melt` and `h0` (act on A directly: the melt and
  lead-closing terms) agree: `c_melt` -3.4539 vs -3.4580 at u-step 0.03 (1.2e-3), `h0` 0.41851 vs 0.41863 at 0.1
  (2.8e-4; job 28034222); `c_melt` the same with the exact derivative (9e-4). `st_oce_ice` and `con` (act through
  the heat budget) do not: `st_oce_ice` -0.536 (calibration setting, job 28033085) and
  -0.532 (exact derivative, job 28033589) against an FD of -0.493 ... -0.510 at u-steps 0.03-0.3 with a measured
  noise of 0.1-0.8 %; `con` 0.051 against 0.039 and 0.018 at u-steps 0.1 and 0.3 (noise 2-3 %, job 28034222). The setting changes the
  `st_oce_ice` adjoint by 0.7 %, so the frozen mixing is not the cause; forward switches and kinks the pathwise
  adjoint does not see (the plan's S1 gap (a): albedo at t < 0, `active`, the h < 1e-6 cut, the 5-iteration
  skin-temperature Newton whose output moves by kelvins under a 1-ulp change) are the likely one. The driver test
  asserts the FD for `c_melt` and `h0` and reports `st_oce_ice` and `con`; S1 decides what the gap means for
  the calibration.

### 2026-10-11 (ice-parameter calibration, Task 8) — the L-BFGS chain reuses the TKE coordinator by import; no-clobber window files with `os.link`

`scripts/icecal/icecal.py chain-init` / `chain-step` and `scripts/icecal/job_chain_gh200.sh`: one evaluation per
dolpung job, the next job submitted by the one that completes an evaluation.

* **Reused by import, not factored.** `tke_lbfgs.mj_fun_and_grad` (`scripts/calib/tke_lbfgs.py:1143`) names a
  window file `win_{m:02d}.json` (:1179), which is `win_2013.json` for a year, so window ids may be years. Its only
  month-specific demand is the key `month` in each window file (read at :1204): the ice chain writes the window year
  there. `run_mjstep` (:1212) and `_mj_try_coordinate` (:1269, the `O_EXCL` `coord.lock`) take any `ControlSet`,
  so `tke_lbfgs.py` is unchanged and its tests are not affected (no `mj_core.py`).
* **The physical domain plugs into the coordinator through `check`.** `mj_fun_and_grad` turns a `ValueError` from
  `cs.check(u)` (:1161) into a failed evaluation (f = g = NaN, logged, counted, never posted). `DomainControlSet`
  (`icecal.py:591`) is a `ControlSet` whose `check` also raises when `out_of_domain(u)` is not empty, so a
  line-search trial with an albedo above 0.95 costs no model run. The prior-off test with an albsn target at
  u = 6 (p = 1.17) produces such trials, and the evaluator asserts it never sees one.
* **`run_mjstep` compares `run_config.json`.** With a `config`, `tke_lbfgs._write_config` (:493) refuses a file whose
  `calib`, `optimizer`, `options` or `free` differ. `chain-init` (`icecal.py:614`) writes exactly those keys in the
  coordinator's shape (`options` = `vars(LBFGSOptions(expand=4))`, `free` = all ten names), so the coordinator only
  ever compares and never writes the file.
* **No-clobber publication.** `tke_lbfgs._write_json_atomic` (:1135) ends in `os.replace`, which would replace an
  existing window file. `publish_json` (`icecal.py:157`) writes the whole file under `eval_<k>/.tmp/`, fsyncs it
  and `os.link`s it to the target: atomic for readers, and `FileExistsError` if the target exists. Nothing is
  unlinked, so the temporary name stays as a second link to the same inode (no extra space). Negative control: with
  `os.replace` in its place (scratch copy) the no-overwrite test fails and the other nine pass.
* **Who submits what.** The orchestrator starts one step per window by hand; afterwards only the process that
  completes evaluation k and wins `eval_<k+1>/coord.lock` submits, one job per window of k+1. A step that finds
  evaluation k complete but never coordinated (its last job died after writing its window file) coordinates and
  submits the OTHER windows of k+1 itself. `STOP` is checked at the start of a step (nothing evaluated) and before
  submitting; `maxeval` is enforced by `minimize` and checked again before submitting. A failed submission (the
  dolpung cap of 4 jobs, sbatch error) keeps the window file, is logged in `chain.jsonl` and exits 3; rerunning
  `job_chain_gh200.sh R W` resumes at the posted point.
* **Tests without Slurm.** Fake `sbatch`/`squeue` executables first on `PATH` let the real job script run; an
  emulator runs every submitted step in-process. The chain reproduces `optim_lbfgs.minimize` on the same function
  bitwise (iterates, f, g, stop status) with the prior on, with the prior off and out-of-domain trials, with a NaN
  gradient at evaluation 3 (a failed Armijo trial; the chain goes on), and with two windows (J summed with
  `math.fsum` as the coordinator does).

### 2026-10-13 (ice-parameter calibration, Task 12) — a JAX year from a converted Fortran restart tracks the Fortran sea ice to 0.1 %; a year evaluation needs ~245 GB of host memory

Start state, GPU smoke and JAX–Fortran parity of 2013 (`runs/icecal/states/`, `smoke/`, `parity/`).

* **Which record is the start state.** The default Fortran hindcast keeps monthly restarts in yearly directories,
  so the state at Jan 1 of year Y is the LAST record of `fesom.<Y-1>.*.restart` (time = year length − 1800 s), not a
  record of `fesom.<Y>`. The conversion script checks that record (12 records, time 31620600 s, iter 964272) before
  it submits `convert.py` (job 28101372). This build writes no `ice_temp`, so `t_skin` comes from the reference
  state, as in the converter's validation; at the precision below it does not matter.
* **Parity.** `icecal.py fwd` over 365 days at u = 0 (job 28104887) against the Fortran default's 2013 monthly
  means (`parity.py`, job 28104888): per month, ice area within 0.0024 (NH) / 0.0022 (SH) 10⁶ km² (≤ 0.02 % /
  0.07 %), volume within 0.0018 / 0.0014 10³ km³ (≤ 0.012 % / 0.06 %), node-area RMS of the concentration
  difference ≤ 0.005 / 0.016 and of the effective thickness ≤ 0.8 / 1.6 cm. The largest differences are in the
  Southern Ocean melt season (Nov–Feb, thin ice over small areas); extent moves most there (0.028 10⁶ km² in
  November) because the 15 % threshold turns small C differences into whole cells. So the forward the adjoint
  differentiates is, for sea ice over a year, the Fortran model the transfer test scores: a model–model gap will not
  confound S3 → S4.
* **Costs measured, and one that would have failed.** The 30-day `eval` (job 28103981): forward 216 s, reverse 977 s,
  compile 203 s, host VmHWM 47.7 GB of which the stride-8 boundaries are 17.6 GB, device peak 46 GB. The boundaries
  grow with the window and the device peak does not, so a year needs ≈ 214 GB of boundaries and ≈ 245 GB host
  memory: the chain's default `--mem=200G` would be killed. The plain `fwd` is faster per day than the `eval`
  forward (1779 s per year against 216 s per 30 days) because it saves no boundaries; one year evaluation ≈ 4.1 h.
* `sbatch --test-only -p dolpung` from inside a dolpung job returns 0, so the chain can submit its successor from
  the node.

### 2026-10-13 (ice-parameter calibration, correction to Task 12) — a year evaluation needs 123 GB of host memory, not 245 GB

* The Task 12 entry above projected ≈ 214 GB of boundaries and ≈ 245 GB host memory for a 365-day `eval` by scaling
  the 30-day smoke linearly at its stride 8. That was wrong: `adjoint.chunked_grad` defaults the boundary stride to
  √n_chunks, so host memory grows like (n/k + k) States, not like n/8. Measured by the S1 year eval (job 28106248,
  730 chunks): stride 27, boundaries 56.7 GB, MaxRSS 123 GB, forward 31 min + reverse 2.9 h (3.5 GPU-h, below the
  4.1 h projected). The chain's default `--mem=200G` is enough; `--mem=300G` is not needed.
* Lesson: project a checkpointed reverse's memory with the stride rule the driver actually uses, not from one
  measured point.

### 2026-10-14 (ice-parameter calibration, Task 13) — the thermodynamic ice adjoint passes the winter thickness cost and under-estimates the concentration cost by 25-65 %

* **What was measured.** Ten thermodynamic controls (p = p0·exp(σu)) against central finite differences in ln p
  (h = 1e-2, plus 3e-2 for four controls) over 30 days from January and July and over 365 days of 2013, cost =
  monthly-mean super-observations (NH/SH concentration, NH CS2 thickness), setting freeze_mixing + freeze_gm_slope +
  freeze_fct_limiter, mEVP frozen sweep θ 0.97. 34.9 GH200 GPU-h in all (plan ≈ 40 with probe and localisation).
* **The split is by cost term, not by window or control.** Year, adjoint/FD: NH thickness con 1.01, consn 1.00,
  h0 1.05, albim 0.97 (pass, FD consistent across h); NH concentration 0.36-0.75 for every control. At 30 days the
  same pattern, weaker: Jan thickness 1.02-1.10, Jan concentration con 0.59, consn 0.63. Controls that act through
  summer melt (snow albedos, c_melt) fail in thickness too (0.51-0.67), because CS2 sees only winter and the summer
  signal reaches it through the concentration. So the gradient the adjoint loses is the one that passes through the
  concentration update (lateral melt/freeze, `min(A, h·1e6)`, `h < 1e-6 → 0`, `cut_off`) or through the ice drift
  of the marginal ice zone; the FD response sits 84-96 % in MIZ node-months.
* **Not the frozen mixing.** A live-TKE 30-day eval moves no ratio beyond noise (con 0.89 → 0.87). A live-TKE year
  bursts in the TKE cotangent on 26-27 Dec 2013 and is unusable; that question stays open.
* **The year Gauss–Newton Hessian from h = 1e-2 FD is noise-dominated** (diagonal noise 1.0e5 against a top
  eigenvalue 8.7e4; 4 of 10 corrected eigenvalues are negative or below 40). Year FD for SH concentration is
  inconsistent between h = 1e-2 and 3e-2 (con 321 vs 81, h0 228 vs −55): one year of SH concentration is chaotic at
  this step, so a Hessian or an FD bar for it needs larger h or more repeats.
* **Per-term reverse traces tell the terms apart.** The J_H_NH year trace grows ×69 with four spikes below ×3; the
  J_C_NH trace grows ×3644 and has a one-boundary m_snow spike ×81 at the November freeze-up. The total-J trace
  showed only the December spikes; per-term seeds are worth the extra reverse when a bar fails.
* **Subtracting reverses is not a gradient.** J_C_SH = full − J_C_NH − J_H_NH from three separate year reverses
  gives ratios like −5.9 and 4.9: each GPU evaluation follows its own round-off path (the three evals' J_data are
  33249-33264, a spread of 15 against the FD base repeats' sd of 1.24). Seed every needed term in one
  `chunked_grad_multi` pass instead.
* Tooling: `s1sum` must get `--eval` explicitly when a window holds runs of another setting (the default glob would
  pick up the live-TKE eval, and the window check refuses mixed settings).

### 2026-10-15 (ice-parameter calibration, Task 13 follow-up) — the concentration-gradient bias and the year spikes both run through the ice-advection derivative; freezing the FCT limiter and the u_ice → advection derivative removes the spikes and the length shortfall, not the angle

* **What was tried.** The farc ice session's derivative-only cuts, picked onto `ice-calib-cuts` (forward bitwise, so
  the S1 FD runs serve): "fct_flux" (low-order ice-advection tangent), "strength_conc", `adjoint_thin_mass` 100 kg/m²
  and `adjoint_sweep_guard` 10, all together, then one at a time, then two narrower FCT cuts. 33.9 GH200 GPU-h
  (19 jobs) + 9.3 CPU node-h.
* **The farc bundle is wrong for concentration costs.** It removes every year spike (J_C_NH trace max ×3644 → ×47)
  but halves the gradients (year J_C_NH adj/FD con 0.58 → 0.20, consn 0.60 → 0.21, albim 0.71 → 0.31; July h0_s
  flips sign). The CORE2 year-window session's TKE/drag costs pass with the same bundle: a cut is validated per cost.
* **One cut at a time (January 30 d) names the culprit.** "fct_flux" alone gives the whole loss (h0 0.82 → 0.44,
  c_melt 0.85 → 0.32); thin mass 100 changes no ratio by more than 0.03; "strength_conc" is mixed. The high-order
  (antidiffusive) part of the ice-advection tangent carries most of the marginal-ice-zone concentration sensitivity.
* **The narrow fix.** Cuts "fct_limiter" (Zalesak factors constant, the antidiffusive flux derivative kept) + "fct"
  (no u_ice derivative into the advection) + thin mass 100 + guard 10. Year J_C_NH: no one-chunk growth above ×1.2,
  0 guard trips, adj/FD albim 1.00, h0 0.92, consn 0.90, con 0.84-0.87, c_melt 1.21, albsnm 0.71-0.74, albsn 0.52
  (S1 0.36-0.75). Cutting u_ice → advection RAISES the ratios: the adjoint's ice-dynamics path opposed the
  thermodynamic response more strongly than the model does. The limiter cut alone (with thin mass and guard) is
  not enough for the year: J_C_NH 0.38-0.85 (S1 + 0.02-0.10), one-chunk growth up to ×4; the u_ice → advection
  cut carries the fix. Year J_H_NH keeps con/consn/h0 at 1.02/1.02/0.98 (albim 0.97 → 1.15, c_melt 0.67 → 2.17
  on a small term); year J_data con 0.87-0.94, consn 1.12, h0 0.84-1.05, albim 1.08, albsnm 0.75-0.77, c_melt 1.30,
  h0_s 0.80 (S1 0.39-0.95), one-chunk growth ≤ ×1.09, 0 guard trips. Cost: July albsnm 0.61 → 0.39.
* **Per-control ratios are not the verdict for an optimizer; the direction in u is.** The cut moves the year J_data
  gradient from 0.75 to 1.17 of the FD length, but its angle to the FD gradient in u (σ-scaled) grows from 5.5° to
  9.0°, because c_melt, the largest u-component, now overshoots (1.30). In u the albedos are 5-20× weaker than
  c_melt/con/consn, so the alarming 0.36-0.5 albedo ratios of S1 hardly turn the gradient. Report the angle and the
  scale next to the ratio table, and let an optimum found WITHOUT the adjoint (FD Gauss–Newton) decide whether a
  biased adjoint moves the optimum.
* **The spikes do not move the year gradient.** A repeat of the S1 year (guard 10, 0 trips) gives the same ratios to
  0.01-0.03 although its spikes fall on other dates; the 25-65 % S1 shortfall is systematic, not spike noise.
* **Where the spikes are.** `icecal eval --cot-maps` (cotangent maps at every chunk boundary): each spike is ONE node
  holding 93 % of the m_ice or m_snow cotangent, ×13-×233 in one 12-h chunk, then decaying; Okhotsk (W Kamchatka,
  NE Sakhalin), N Iceland, Greenland Sea, E Siberian coast. The saved states show every such node ICE-FREE at the
  chunk start (a = m = 0) with a nonzero ice velocity and ice around it, near freezing (Okhotsk) or at +1.7 °C (N
  Iceland): ephemeral ice at an empty node, the farc polynya-node class (m → free-drift u_ice via the load → FCT
  advection of neighbour ice → m), which "fct" and thin mass cut.
* Tooling: a year reverse on a busy GH200 node ran at half speed (0.5 vs 0.25 min per 12-h boundary) and hit its
  6 h limit; give year evals 8 h. A CORE2 57-day forward does not fit 3 h on a CPU node; a GPU forward takes 7 min.

### 2026-10-20 (ice-parameter calibration, Tasks 15/15b + dynamics probe) — FD Gauss–Newton finds the 2013 minimum; an adjoint that passed at the start stalls near it; the uncut adjoint reaches 98 % of the gain; adding P* and the two drags lowers J by another 5.5 %

* **Setting.** 2013 year window, J = J_C_NH + J_C_SH + J_H_NH + ½uᵀu, seven thermodynamic controls (con, consn,
  h0, c_melt, albim, h0_s, albsnm). Main track: adjoint L-BFGS; cross-check: FD Gauss–Newton (`icecal fdgn`,
  central Jacobian at Δu 0.3-0.7σ, GPU-noise term, trust-radius trials).
* **FD Gauss–Newton** reached J 24946 (−25.0 % from 33249) in 6 Jacobian/step rounds, ~28 GH200-h. The optimum sits
  outside every plausibility range (con 0.45 W/m/K vs 2.17, h0_s 0.14 m vs 0.5, consn 0.89 vs 0.31): one year of
  concentration and thickness pins combinations (conduction through ice + snow, summer albedo), and the unit prior
  (~9 against J ≈ 2.5e4) cannot hold the weak directions. Gates stayed report-only (Nikolay).
* **The adjoint with the FCT cuts stalled at J 27927 (−16 %)** after 10 evaluations (~35 GH200-h). At the FD-GN
  optimum its gradient is 73° and 5.7× off the FD of J (9.5° / 1.13 at u = 0): the cuts carry an absolute c_melt
  bias ≈ −3000 that is harmless where the gradient is ~1e4 and dominant where it is ~100. The uncut S1 adjoint
  (frozen sweep θ 0.97, guard 10) at the same point: 35.9° / 1.66. Rule: certify an adjoint for an optimizer near
  the optimum, and rank settings by the expected loss ½ bᵀH⁻¹b (b = g_adj − g_FD, H from the FD Jacobian:
  S1 ≈ 125, the cut candidate ≈ 1050), not by the per-control ratios at the start (which favoured the cuts).
* **The S1 L-BFGS chain** reached J 25110.6 (−24.5 %) in 15 evaluations (13 jobs, 45 GH200-h; two trials fell outside
  the control domain and cost no job), 165 above FD-GN = 98 % of its gain, close to the predicted ½ bᵀH⁻¹b ≈ 125.
  It agrees with FD-GN on the implausible values (con 0.65, h0_s 0.08 m). The last three evaluations gained nothing.
* **Dynamics probe.** `ice_joint_control_set` adds P*, cd_oce_ice and cd_atm_ice (σ ln 2). The atmosphere–ice stress
  used the module constant, so a cd_atm_ice control changed nothing until `atm_ice_stress` took the drag from
  `IceConfig` (default bitwise unchanged). FD columns at the FD-GN Jacobian centre u5: all three far above the GPU
  noise (|A|²_W cd_atm_ice 37400, the largest of the ten; P* 6900; cd_oce_ice 4400; noise 112). The joint GN model
  predicted −784 (radius 1σ) and −891 (2σ) against −250..−360 for thermodynamics alone; year forwards gave −1199
  and −1403 (J 23958 at 2σ, 988 below the thermodynamic FD-GN optimum). The gain is all NH concentration (J_C_NH
  −11 %); J_C_SH −2 %, J_H_NH +9 %. The step wants cd_oce_ice +46 %, P* −6 %, cd_atm_ice +5 %, and leaves con
  (0.57), consn (1.66) and h0_s (0.13) implausible: the thermodynamic values compensate something the ice dynamics
  does not explain (forcing, ocean). The model − observation maps after the thermodynamic fit show a thickness
  dipole (too thick on the Siberian–Pacific side, too thin north of Greenland and the Archipelago).
* Tooling: Levante `DependencyParameters = kill_invalid_depend`: an afterok job whose parent fails is cancelled by
  Slurm itself (no DependencyNeverSatisfied left in the queue), so a failed gate job means resubmitting the chain.
  A new worktree needs its `data` link or every CORE2 test silently skips. The heavy `test_icecal` evals take
  ~55 min on a CPU node. A100 year forward 4355 s = 2.35× the GH200 (1850 s); the A100 J at u5 matched the
  GH200 to 2 in 25360.

### 2026-10-14 — what a control transform can and cannot do for the calibration (raw, linear, log)

The calibration optimises log controls, p = p0·exp(σu) (`fesom_jax/controls.py`); the older Adam
scripts used linear ones, u = p/p0. `scripts/calib/norm_ab.py` compares raw, linear and log on the
same cost by changing variables on the host only: the model and its adjoint always run in u, and
the gradient in the arm's variable v is (dp/dv)/(σp)·∂J/∂u. A transform is a fixed diagonal change
of variables, so it cannot change the adjoint (growth, bursts and relative FD ratios are the same in
every arm); it changes only the geometry the optimiser sees.

The conditioning, from track F's Gauss-Newton Hessians of the MLD twin cost (four TKE constants):
κ is 3e6-1.5e7 in raw units and 237-1080 in either normalised form. Linear and log are the same
matrix at the first guess (dp/dv = σp0 in both) and differ by at most a factor three elsewhere. The
remaining κ ~ 1e3 is identifiability (the c_eps−cd trade-off, a weak α), which only the prior
removes. On a surrogate cost with that Hessian, L-BFGS in raw units needs 11-15 evaluations to
reduce J a hundredfold from two of three starts, against 5-6 for linear (5 for both from p0): the
optimiser's own diagonal scaling (the lsopt `dgscale` update) absorbs most of a 1e4 condition
number, not all of it. Adam in raw units misses that reduction from two of three starts.

Three traps in the A/B itself. (1) The log arm must return the base function's result object
unchanged and the linear arm must form the ratio (dp/dv)/(σp) before multiplying: computed the
other way, round-off breaks the "log run = plain run" and "linear at v = 0 = log at u = 0" identities
the tests rely on. (2) A point with p ≤ 0 is rejected without running the model, but the L-BFGS
still counts it against `maxeval` and as a failed line-search trial, so equal `maxeval` gives the
linear arm fewer model evaluations; the budget is counted in model evaluations instead. (3) Two GPU
evaluations of the same program are not bitwise equal, so the GPU check that linear and log agree at
the first guess compares against the repeat spread; bitwise agreement is a CPU test.

### 2026-10-14 (result) — log vs linear controls on a far-truth TKE twin: no practical difference by the rule, log ahead on the margins

The A/B of the entry above, run on the real model (A100, four 6-hour windows Jan/Apr/Jul/Oct 2013, window-mean MLD
twin cost, prior off), truth (c_k, c_eps, cd, α) = (0.3, 0.233, 7.5, 15), i.e. ×3, ÷3, ×2, ÷2 from the first guess,
L-BFGS (expand 4) from three shared physical starts, 25 model evaluations per run, plus one replicate of the log run
from the first guess as the GPU noise baseline. Evaluations to J/J0 ≤ 1e-2 (log / linear): first guess 12 / 20,
plus 17 / 18, minus 21 / 17; to ≤ 1e-3: 19 / 21, 20 / never, 25 / 23; the replicate moved by 1 and 4. The rule
fixed before the runs (all three starts the same way, median gap ≥ max(3, 2·noise)) gives "no practical difference"
at both milestones. Outside the rule, log ended lower at every start (minimum J/J0 1.2e-7 vs 9.7e-5, 1.3e-4 vs 2.0e-3,
4.2e-4 vs 9.7e-4) and never left the domain, while every linear run proposed 4-6 steps with a negative constant
(rejected without a model run). Forward-only cost profiles through the truth explain part of it: in c_eps and α the
cost is quadratic in ln p (J(2p*)/J(p*/2) ≈ 0.9-1.2, R² 0.99-1.0 in ln p against 0.55-0.92 in p); in c_k and cd it
lies between the two (ratios ~2 and 4-5, where log-quadratic gives 1 and p-quadratic 4 and 16).

What decides the trajectories is still the MLD cost's non-smoothness (plateaus where line searches fail), not the
transform. Only one direction is identifiable at this truth (eigenvalue 28, mostly c_k), so cd and α are recovered
only by the runs that happen to get close. The log controls of `controls.py` stay; a linear option is not needed.
Five twin jobs first died at start-up because argparse read the forwarded `--mode` as an abbreviation of the driver's
own `--model-budget`: a driver that forwards unknown options to another parser needs `allow_abbrev=False`.

### 2026-10-17 (sea-ice adjoint, farc) — the ice volume cost: the cuts that were free for the drift flip its sign

The terminal NH ice volume J = Σ w m_ice (2 Jan 2013 start, `grad --ice-cost vol`) with the year candidate (θ 0.95,
κ0 1, fct_flux + strength_conc, thin mass 100, guard 1e3, frozen mixing/GM slope/ocean FCT limiter). The reverse
traces are flat in every run below; the errors are biases, not instabilities. The FD is converged in h (10 d P*
−0.0334/−0.0297/−0.0306 at h 0.01/0.03/0.1; C_d −0.0225/−0.0199 at h 0.01/0.03; noise between two identical
forwards 3e-5 at 10 d, 8e-4 at 90 d).

| window | setting | P* AD/FD | C_d AD/FD |
|---|---|---|---|
| 90 d | candidate | 1.15 | −0.41 (sign) |
| 10 d | candidate | 2.04 | −0.77 (sign) |
| 10 d | fct_flux alone / fct_limiter + strength_conc / fct_limiter | 2.07 / 1.70 / 2.05 | −0.81 / 1.67 / 1.13 |
| 10 d | fct_limiter, θ 0.9 / ocean FCT limiter live / thin mass 0 (cand.) | 1.98 / 2.05 / 2.08 | 1.13 / 1.14 / −0.74 |
| 10 d | fct_limiter + TKE/GM live (ml6 masks) | 1.29 | 1.82 |
| 1 d | fct_limiter, frozen mixing | AD −0.00138, FD +0.00018 | AD −0.00005, FD +0.00114 |
| 1 d | fct_limiter, ocean adjoint exact (or ml6) | AD −0.00020 | AD −0.00106 |
| 1 d | everything exact except the frozen sweep (θ 0.95, κ0 1) | AD −0.00001 | AD +0.00115 (1.01) |

* **Two cuts carry the whole error, and both are needed for stability.** Frozen mixing removes the path P* →
  internal ice stress → less ice–ocean stress → less TKE entrainment → more growth (90 % of the 1 d P* error); the
  ice FCT limiter cut costs −0.0022 in the 1 d C_d. With both derivatives live the 1 d gradient matches the FD
  (C_d 1.01, P* within the θ < 1 shortfall), but the full ice FCT tangent bursts on day 3.25 (the ten coastal Gulf
  of Anadyr nodes, ×4e4 in m_ice) and the unmasked TKE adjoint spikes ×70 within a day. Without the raised α in the
  frozen-sweep backward (κ0 1e12) the 1 d C_d is −0.0123.
* **The NH volume is a residual.** Over a day the volume north of 70N rises with P* (+0.0036) and the volume south of
  it falls by almost as much (−0.0034): the export across 70N cancels in the total, which keeps only the thermo
  growth response. The ≥70N volume is not better off: at 10 d its FD is P* +0.0099, and the AD gives −0.0275
  (candidate), −0.0177 (fct_limiter) and +0.0014 (ml6 + fct_limiter), because the growth error is common to both.
  The concentration is fine: the 1 d area gradient is 0.87 (P*) and 0.83 (C_d) of the FD.
* **A September terminal cost is a lottery on farc.** Two identical forwards agree to 2e-3 in the NH volume up to
  day 200 and then split in late July (the a_ice fingerprint from day 206–207, saturated by day 218): by 15 Sep the
  runs fall into two groups 0.25 (1e3 km³) apart, while the response to a 10 % change of P* is 0.016. One FD forward
  (P* +10 %) went NaN on day 230.25 (20 Aug).

Lesson: a derivative cut validated on one cost is validated for that cost only. The cuts that cost the drift 1–4 %
reverse the sign of the volume gradient, because the volume over a winter window is a small residual of growth
responses that run through exactly the cut paths (mixing, lead-scale advection). For each new cost, compare the
stabilised adjoint with the fully exact one over a window short enough for the exact one to survive (here 1 day)
before trusting longer windows.

### 2026-10-17 (sea-ice adjoint, farc) — the volume cost keeps the ice FCT limiter derivative except at ties and near the coast; atmospheric forcing controls

Follow-up of the entry above. The NH volume gradient needs both the live mixing (ml6 masks) and the ice FCT limiter
derivative, and the full limiter tangent bursts on day 3.25. Offline (`runs/ice/shard_diag/fct_jac2..6.py`, the
one-step m_ice tangent of `_fem_fct` at ten base365_k1 boundaries, day 3.25 to 200) the live map has σ_max 77–3956.

* **The amplifier is the bound term at ties.** In pplus = min(t/f, 1), t = hi − vals_l, cutting d f leaves σ_max
  unchanged and cutting d t brings it to 1.6–2.2. The large d t / f sits at open-water elements where t = 0 on all
  three vertices: the element factor ae = min over the vertices is a tie (0, −0, −0), JAX's min derivative averages
  over the tied entries, and one of them has a flux sum |f| ≈ 1e-11. The factor is zero whichever vertex wins, so
  its derivative there is an artefact of the tie. A second mode lives on the coast: the cluster extremes hi/lo of
  the ten Gulf of Anadyr coastal nodes (u_ice = 0 at the coast), 24-step growth 8e8.
* **What each cut does** (new `adjoint_cuts`, forward bitwise unchanged):

  | cut | offline | full model |
  |---|---|---|
  | `fct_pin` (t = 0 carries no tangent) | σ 5–10, Anadyr mode 8e8 left | 1 d = exact (C_d 1.00); 10 d bursts like no cut |
  | near-pin t < c f, c 0.03–0.3 / 1 | = pin / = `fct_bound` | not a separate option |
  | `fct_bound` (t constant) | σ 1.7, growth 0.8 | 1 d broken: trace ×4.2e3, C_d +0.0089 vs FD +0.00114 |
  | `fct_pin` + `fct_hilo` (hi/lo constant) | stable | 1 d C_d 0.82; 10 d P* 0.55, C_d 1.52 |
  | `fct_pin` + `fct_hilo_coast` (hi/lo constant on the 24022 of 638387 boundary nodes) | Anadyr 0.23, summer b19200 46 | see below |

* **pin + hilo_coast with ml6, NH volume from 2 Jan 2013** (FD ranges over h; the FD itself spreads 10–15 % in h at
  2 and 10 days):

  | window | P* AD/FD | C_d AD/FD | reverse trace |
  |---|---|---|---|
  | 1 d (ocean adjoint exact) | AD +0.000064, FD +0.00007/+0.00018 | 1.01 | — |
  | 1 d | AD +0.000106 | 0.95–0.98 | — |
  | 2 d | 1.21–1.58 | 0.70–1.20 | ocean adjoint exact: TKE bursts (1.8e12) |
  | 10 d | 0.70–0.79 | 1.20–1.36 | max 16, final 0.15 |
  | 30 d | 0.95 | 1.12 | max/first 1.7, final 0.11 |
  | 90 d | — | — | bursts from day ~50 (m_snow cotangent ×8 per 6 h), see below |

* **The 90 d failure and `fct_bound_coast`.** A rerun with dumps of the cotangent at every boundary placed 98–100 %
  of |cot m_snow|² on five nodes of a Baffin Island fjord (64.4–63.4°W, 64.8–65.2°N): three coastal nodes (u_ice = 0)
  and two in the first ring, a 0.87, m 0.82, m_snow 0.02–0.07, two snow values equal to four digits. Seeded with the
  dumped cotangent (`runs/ice/shard_diag/fct_jac8.py`, `fct_jac9.py`; a random seed does not see a five-node mode),
  pin + hilo_coast grows ×8.3 over 24 steps, the rate of the full run. Holding hi/lo constant leaves d t = −d X_l,
  and where t and f are both small the ratio d t / f is still large. Holding hi/lo on one ring of nodes beyond the
  coast stops the snow mode (0.89) but adds an m_ice mode at an Antarctic ring node (×94). The cut that works is
  `fct_bound_coast`: the whole bound t = hi − X_l (tmax/tmin) carries no tangent on the coastal nodes and their first
  ring (`ice_adv.coast_ring`, 48664 of 638387 nodes, 7.6 %), with `fct_pin` everywhere else. Offline, 24-step growth
  is 0.63 (snow, day 50), 0.96 (m_ice, day 51) and 0.24 (Anadyr, day 3.5). The summer state (day 200) still grows ×46
  from a random seed under every variant, so windows reaching into the melt season are not covered by this check.
  Forward bitwise unchanged; sharded (2 devices) equals dense.

  **pin + bound_coast with ml6, NH volume from 2 Jan 2013** (same FD as above; trace = max over the reverse sweep /
  first chunk):

  | window | P* AD/FD | C_d AD/FD | Tair | LW | u_air | trace |
  |---|---|---|---|---|---|---|
  | 1 d | AD −0.00041, FD +0.00007/+0.00018 | 1.24–1.28 | 1.013 | — | — | 1.00 |
  | 10 d | 0.87–0.98 | 1.21–1.37 | 0.998 | 0.996 | 0.85 | 1.9 |
  | 30 d | 1.09 | 1.10 | 0.995 | — | 1.85 | 1.00 |
  | 90 d | 1.15 | 1.04 | 0.986 | — | AD −0.00034, FD −0.0023 | 6.1 (TKE, day 12, decays to ~1) |

  The 90 d run is stable (m_snow cotangent ≤ 0.2 of the seed throughout), and C_d, which had the wrong sign at 90 d
  without the limiter derivative, is now within 4 %. The price is the response next to the coast: at 1 d C_d moves from
  0.95–0.98 (hilo_coast) to 1.24–1.28, and the zonal-wind gradient, a small residual of opposing contributions whose
  FD changes sign with the window, moves from 1.01/1.09 (10/30 d) to 0.85/1.85. Wind controls need their own FD check
  before they are used.

* **Atmospheric forcing controls** (`Params.forcing_adj`, `--controls tair,lw,sw,uair,vair,shum,snow,rain`):
  window-constant anomaly fields added to the step forcing ahead of the bulk formulae and the ice. Sharded, the
  global field is replicated and each lane cuts its nodes out with (gid, valid) constants; the transpose and the
  shard_map psum of a replicated input return the global gradient map. CORE2 4-step volume vs FD 6e-5 (Tair) and
  3.6e-4 (u_air); sharded vs dense Tair 1.3e-8, u_air 2.3e-3 (the dynamics path amplifies rounding as for P*).
  farc NH volume vs box-uniform FD over ≥70N: 10 d Tair 1.006, LW 1.004, u_air 1.010 (area 0.82–0.85); 30 d Tair
  1.007, u_air 1.09, where the u_air FD changes sign between 10 d (−0.0084) and 30 d (+0.0058) and the adjoint
  follows it.

Lesson: when a limiter's derivative explodes, find which input of which branch carries it before cutting the
limiter. Here the explosive part was the derivative of a factor that is zero either way (a tie at open water) plus
one coastal stencil; cutting exactly those keeps the limiter's real response to the state, which the volume needs
and which the broader cuts (`fct_limiter`, `fct_bound`) remove. A cut that is clean on the offline one-step map can
still break the full model (`fct_bound`: σ 1.7 offline, ×4e3 in a day), so every candidate goes through a 1-day
full-model check against the exact adjoint before any long window.
A long-window failure that a random-seed offline check does not reproduce is localised by dumping the cotangent
during the failing run and seeding the offline map with it: the day-50 snow mode lives on five nodes and is invisible
to power iteration from noise over 638387 nodes.

### 2026-10-20 (sea-ice adjoint, farc) — the 2012 spring volume adjoint: three separate errors, and a windowed FD that says where each one sits

The 2012 study: a 151 d window from 2 Jan 2012 (restart from the Fortran spin-up) to the NH ice volume on 1 Jun,
setting ml6 + `fct_pin+fct_bound_coast` (the 90 d-verified 2013 volume setting, entry above), controls ln P*,
ln C_d and the atmospheric forcing. Central FD over the whole window (h 0.1 / 0.1 / 1 K): ln P* −0.562,
ln C_d +0.267, Tair (≥70N) −0.322. The first full reverse sweep burst at day ~105; with that fixed, day 0 gave
P* 3.39 × FD, C_d 0.86, Tair 0.82. Three unrelated faults were behind it.

* **Day ~105, Shelikof Strait (ocean TKE at the floor).** Seven ice-free shelf nodes (80–170 m), the two interfaces
  above the bottom; the bottom layer switches between tke 1e-6 and 3e-4, and just above the floor clamp the tangent
  grows like turbulence onset. Attribution by resuming a clean pre-burst reverse leg with a different `--setting`
  (the leg's files are symlinked into a new tag; ~0.6 node-h each): `freeze_tke_state` clean, `tke.km_e` /
  `tke.ml_e` partial, `tke.shear` explodes (1e27; the shear derivative was damping). Fix
  **`AdjointConfig.tke_floor_cut`** (353efae): no derivative with respect to tke_old where tke_old < tke*,
  forward bitwise. 1e-5 is clean (trace back to 0.1), 2e-6 is not enough.
* **Day 68, Labrador Sea ice edge, and a round-off lottery.** A second TKE burst at the base of a 15–20 m cold cap
  under 7 cm ice over warm convecting water (node 350817, 55.8°W 62.6°N; tke 5e-4, so not the floor mechanism),
  m_ice cotangent first. Three reverse runs from the same stored leg (day 98) gave trace maxima 1.1, 6.2 and 380
  over days 98→74. Every mixing cut removes the burst (`freeze_mixing`, `freeze_tke_state`, `tke.n2`, `tke.km_e`),
  but to day 0 they disagree wildly: P* 1.87 / 2.25 / – / 2.72 × FD, C_d 0.05 / 3.2 / – / 4.5. The gradient is
  hypersensitive to the TKE-derivative treatment, so the trace alone cannot pick a cut. `freeze_mixing` was kept.
* **January, NW Svalbard (days 25→10).** Even with mixing frozen the cotangent grows ×10: w_e at the surface first,
  then a/m/u_ice, then S and T in the Atlantic layer (300–500 m), at the ice edge over the Atlantic Water inflow
  (Whalers Bay, 9–11.4°E 80.1–80.3°N). Forward: 1.2 m ice over water 0.4–0.6 K above freezing melts out or drifts
  off within a day or two. New diagnostic cuts `ocean_ts` (the surface T, S the ice thermodynamics sees) and
  `water_flux` (6b2fe76): `ocean_ts` or the ice `advect` cut keep the trace flat, `water_flux` does nothing,
  `freeze_advection` halves it ⇒ the loop is melt → ocean heat and salt → thermodynamics. Masked form
  **`IceConfig.adjoint_warm_ts`** (c11923f; the ocean_ts cut only where T − T_f(S) > ΔT): 0.2 K equals the full
  cut, 0.5 and 1.0 K leave the growth.

**Windowed FD.** With several faults in one window the day-0 ratio cannot say which fix worked (one variant's
1.41 × FD at day 0 turned out to be partly cancellation). The forward base stores the state at every chunk
boundary, so `ice_cbar.py fwd` can resume from boundary 24c with the control perturbed from day c/4 on. The
central difference of that forward, FD_c, is exactly what the reverse sweep has accumulated at leg c
(`runs/ice/farc/submit_wfd2012.sh`, `wfd_table.py`; restart check: unperturbed resume differs from the base by 2e-4
of the signal). ln P*:

| window (days back from 1 Jun) | FD increment | AD increment (old chained legs) |
|---|---|---|
| 0 → 42 (legs 604 → 437) | +0.063 | −0.154 |
| 42 → 53 | −0.001 | −0.030 |
| 53 → 88 | −0.158 | −0.339 |
| 88 → 123 | −0.280 | −0.278 |
| 123 → 151 | −0.186 | −0.207 (ocean_ts cut) |

The two wrong windows were the ones inherited from legs with bursts, but a fresh one-setting rerun of the last
42 days has a clean trace (max 0.13) and still the wrong sign (−0.199 at leg 411, FD +0.06). A clean trace screens
for bursts, not for a bias.

* **The late-May error is a steady spurious accrual of about −0.005 per day.** Short legs: FD +0.0003 / −0.0015 /
  −0.0036 at 1 / 6.25 / 14.75 d, AD −0.0012 / −0.037 / −0.068. At 8.25 d the FD is linear in h (0.01 / 0.03 / 0.1 /
  0.3: −0.0015 / −0.0035 / −0.0024 / −0.0019), so the adjoint (−0.047) is about 20× too large. 8.25 d variants
  (FD: P* −0.0024, C_d +0.0220):

  | extra cut | ln P* | ln C_d | Tair (map summed globally) |
  |---|---|---|---|
  | none (6.25 d) | −0.037 | +0.024 | −0.049 |
  | ice `fct` | +0.0006 | +0.0002 | −0.066 |
  | ice `advect` | +0.0002 | −0.0010 | −0.066 |
  | ice `ice2ocean` | −0.047 | +0.012 | −0.065 |
  | `fct_pin+fct_bound` | −0.134 | +0.012 | −0.060 |
  | `+fct_flux` (low-order tangent) | −0.112 | +0.0045 | −0.056 |
  | `strength_conc` | −0.054 | +0.026 | −0.066 |
  | θ 1.0, thin_mass 0 | blow up | | |

  The spurious P* runs u_ice → ice advection → thermodynamics. Cutting the advection tangent removes it but also
  the real C_d response, and cutting more of the FCT limiter makes it worse, so it is not the limiter derivative.
  The FCT cuts cannot leak volume: the limited fluxes are the element factor times fluxes that sum to zero per
  element. Nor is it the summer strength loop (A → P exp(−20(1 − A)) → stress → u_ice → advection → A): its cut
  `strength_conc`, part of the year-verified drift setting, leaves P* at −0.054. The error is open at this entry;
  next candidates are θ 0.9 and separating the two uses of u_ice (FCT transport, thermodynamics).
  The Tair column sums the gradient map over the globe; the FD direction is the ≥70N box (−0.017 to −0.022).

The farc adjoint (`--dist 4`) also runs on one Levante node with 4 × A100 80 GB at
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`: compile 323 s, 8 days of reverse sweep in 49 min.

Lesson: in a long window with more than one fault, measure the error per window, not at day 0. Resuming the stored
forward with the control switched on at a leg boundary gives the exact target for that leg's partial at the cost of
one forward over the remaining days, and the increments between legs show which window is wrong and whether it is a
burst or a steady bias. Before blaming the adjoint in a window, check that the FD there is linear in h. And a cut
that cured a loop for one cost is not the cure for the next by default: the summer strength cut that the drift year
needed does nothing for the May volume bias, although both run through u_ice and advection.

### 2026-11-10 (merge/adjoint_all) — the adjoint, calibration and coupled lines merged onto the published main

origin/main (ded5355) is four squash commits, so the old branches share no history with it and their
ahead/behind counts mean nothing. The pre-squash history behind it is `recom/port` (every published branch
is its ancestor; its tree is ded5355's apart from the suite fixes). Each line was merged onto `recom/port`,
where the conflicts are between close relatives, and the delta carried onto origin/main with
`cherry-pick -m1`, which applied without conflict. The coupled branches are built on origin/main and are
merged as they are.

- Lines merged: the calibration (ice-calib-dyn d526b73, with adjoint-calib, ice-calib-obs, fortran-restart,
  ice-calib, ice-calib-cuts), norm-ab, the farc sea-ice adjoint (ice-farc-forcing cd6e3df with the other
  ice-farc branches), adjoint-n2b, adjoint-yr-census, coupled/coupled_grad e39f2d4, coupled/dars,
  coupled/gm_impact, coupled/multinode_async. Where main already had a feature in a later form (forcing_adj,
  the fct_limiter/fct_flux, thin-mass, strength_conc and sweep-guard ice cuts, exchange_arrays, the lazy
  boundary store) main's form is kept.
- Two sharded CORE2 adjoint paths are kept on purpose: `core2_adj.build_model(devices=)`
  (`fesom_jax.adjoint_sharded`, the CORE2 fast adjoint and the Fram work) and `build_model(dist=)`
  (`integrate_sharded.sharded_chunk_program`, the farc ice work driven by `ice_cbar.py --dist`). Giving both
  raises. `integrate_sharded.localize_forcing_adj` calls the general `adjoint_sharded` one.
- The coupled line changes the traced program of the default ice step (standard EVP, and mEVP with the
  frozen-sweep adjoint): the jaxpr hashes of `test_ice_stanton` differ from ded5355's, while the calibration
  and farc commits trace ded5355's programs exactly. The CORE2 forward stays bitwise (core2_full, cold start,
  8 steps, serial and dist_4 on CPU). This is accepted; the hashes are re-pinned with the coupled line in.
- Gates: the forward above; the CORE2 January 2013 30-day Arctic drift gradient (ice exact + frozen_sweep
  θ 0.97, `long_window_combined()`, one A100): ln P* AD/FD 1.0065, ln C_d 1.0012, and the merge equals
  origin/main to 8e-5 / 3e-5 relative (jobs 28877099, 28878203).

Lesson: with squash-published history, compare by content and replay onto the pre-squash tip, not onto the
squash. And a CPU test job on a 128-core node needs its XLA pools sized to the cores it is given: two groups
run with 128 threads were time-cut at 3 h, about four times the suite's measured cost.

### 2026-11-17 (port/omip-fixes) — the OMIP-line fixes ported onto main; CI green again

Five commits of the OMIP line (`omip/core2`) were not on main: the cycle tooling (19ba94a), NaN below the
bottom in the mean output (506b9be), the split-explicit SSH volume fix in single precision (be86bc7), the
ice-2 freshwater balance on the steps without an ice update (c87ea1b), and the cycle start from a restart of
another dt (a1d633b). main is a squash history, so they were cherry-picked onto it, not merged.

- `run.py`: main already had `plan_chunks(restarted=)` (0020342, a restart never re-bootstraps AB2 at step 0),
  which does what the OMIP line's `continue_ab2` did; main's form is kept and a1d633b's dt check feeds it.
- `ssh_se.py`: main had gained an opt-in explicit transpose of the old divergence (`FESOM_SE_DIV_VJP`, for the
  fast adjoint) on the tables be86bc7 replaces. It was rebuilt for the edge-inflow form: the inflow is linear
  in U, so its transpose is an ordered sum over an inverse map of at most 6 entries per element.
  `test_se_div_vjp.py` checks it against JAX's transpose on the dense CORE2 tables and on the dist_4 shards.
- Tests (jobs 29047750, 29049186, 29049450): the split-explicit, ice-2, run-entry, output, precision and REcoM
  files, the dense fast adjoint (8 tests) and the sharded one (9 tests, 40 min). Two stale assertions on
  main itself were fixed on the way (`test_precision.py` after d94fd35, `test_recom_restart.py` after
  c8491cf).
- The double-precision lock (`test_dp_lock.py`) fails on main with exactly the hashes it gives after the port
  (jobs 29048992, 29047750): the port changes no DP program. The baseline is older than the 2026-11-10 merge,
  whose coupled line changed the default ice step's program (entry above); it is not re-pinned here.
- CI had failed since 2026-10-28: jax unpinned (0.12 broke the version-specific jaxpr pins) and a `ci` group
  smaller than `core2`. jax is pinned to 0.10.1, and the `unit` group was re-timed on the runner's shape (job
  29047299): 13 files at 30 s or less moved to `ci`. The `ci` group on 2 cores and 16 GB: 832 passed, 8
  skipped, 9 min 8 s (job 29049187).

`test_cycle_start`'s dt-change check had never tested anything. `run_from_config` takes an injected `sop` as
the SSH operator of `cfg.dt`, and the test passed the fixture's operator, built for 1800 s, to runs at 3600 s.
Those solved the SSH with the wrong dt and were NaN everywhere within 4 steps (job 29049110); the comparison
helper `_owned_worst` builds `max(worst, float(np.max(np.abs(A - B))))`, and Python's `max(0.0, nan)` is 0.0,
so two NaN states compared as bitwise equal. At 900 s on the same wrong operator the runs stay finite and reach
|SSH| ~ 3e6 m (job 29049368). On the operator of their own dt they are healthy, and the AB2 re-bootstrap moves
T by up to 0.096 K over 4 steps (job 29049450).

Lesson: a test that asserts something about two runs has to assert first that both are physically sane, and
finite is not sane enough. A NaN-blind equality helper and an operator that silently binds to the run's dt
together made a check pass on two blown-up states. Still open: `_owned_worst` itself is NaN-blind (its other
uses compare healthy runs at one dt), and `run_from_config` does not check that an injected `sop` was built
for `cfg.dt`. Second: when another branch changes a rule, re-read the tests that encode it. main's "a
restart never re-bootstraps AB2 at step 0" and the OMIP test's opposite expectation were each right on their
own branch.

## 2026-11-25/26 — partial bottom cells (FESOM2 `use_partial_cell`, issue #3)

Plan `docs/plans/completed/20261125-fesom-jax-partial-cells.md`. The issue asked for "fesom3's partial cells"; FESOM3
(`~/fesom3`) has the namelist flag and no implementation (every driver builds full cells), so the reference is
FESOM2's `oce_ale.F90` (`init_bottom_elem_thickness` / `init_bottom_node_thickness`), zstar and linfs.

- The change stays small because zstar stretches only the layers above `nlevels_nod2D_min-2` and the partial
  bottom always lies below them (`nlevels_nod2D_min ≤ nlevels_nod2D`). Only the static fill of the live geometry,
  the anchors of the element columns (`zbar_e_bot` instead of `zbar(nlevels)`), the bottom `hnode`/`helem`, the
  SSH stiffness depth and the IC's bottom layer change. The kernels already took per-node geometry through their
  `Z3d`/`zbar3`/`elem_geo` arguments for zstar, so linfs with partial cells passes the static partial-cell geometry
  through the same arguments.
- linfs needs another pressure gradient: FESOM2 refuses the full-cell PGF with partial cells, and its default
  `pressure_force_4_linfs_shchepetkin` is our zstar Shchepetkin kernel without the slope term off the bottom layer.
  A flag on the existing kernel, not a second kernel (the plan review's suggestion).
- The plan review caught two things that would have failed silently: the run driver builds the sharded mesh, the
  SSH operator and the cold state in `scripts/run_from_config.py` before `fesom_jax.run` is called, so a hook in
  `run.py` would have left them full-cell; and the cold start reads cached IC files, so the bottom-layer
  interpolation change would never have reached a run without a separate partial-cell IC cache (now with a marker
  the cold start checks).
- Geometry against a FESOM2 partial-cell run (`fesom.mesh.diag.nc`): 27 % of the element bottoms differed by
  exactly 1 ulp. My first explanation, the summation order of the three node depths, was wrong: the element node
  order is identical. The Intel build computes `sum(depth(elnodes))/3.0` as `sum * (1/3)`; recomputed that way,
  every element and node is bit-identical. Lesson: when a 1-ulp difference against Fortran persists after the
  obvious cause is ruled out, test the compiler's rewrite of a division by a constant directly. We keep `/3.0`, as
  the source says.
- Three of my own tests were wrong, not the model: two bitwise comparisons of a jitted value with a numpy or eager
  recomputation (XLA compiles the vertex mean's `/3` and the PGF sums differently, an ulp apart), and an "another
  threshold must give another signature" check whose threshold (7 m) changed nothing on pi. A test that asserts that a parameter changes
  something has to use a value that changes something on the test mesh.
- G2 against FESOM2 (`docs/PARTIAL_CELLS_VALIDATION.md`): for zstar and linfs, the response to partial cells
  (partial minus full cells) of the bottom temperature, the bottom speed and SSH agrees with FESOM2's at
  correlation ≥ 0.999 on day 1, in January and for the 1958 mean, and the JAX–Fortran difference is 1–2 % of
  the response over the first month, the same size as with full cells.
- The first G2 run gave the year-mean bottom speed a correlation of only 0.94, with a JAX–Fortran difference as
  large as the response, while January agreed to 2e-5 m/s. A jump of 200× in a month-to-year step, when the
  bottom temperature and SSH differences grew 5×, did not look like chaos, so I checked before writing it up as
  eddy divergence. The script averaged the speeds of the 12 JAX monthly means but took the speed of the
  year-mean Fortran velocity. A one-month case has one record per side, so only the year showed it. Lesson: when
  a derived quantity (speed, a product, a variance) is averaged over several output records, both sides must
  average the same primitive fields first; and a sudden change of an error's growth rate is a reason to look
  at the analysis code before the model.
 - The full suite (array 29281090) found that the full-cell programs on the branch did not lower to main's text:
   `test_dp_lock`'s three hashes differed from main's, with the same length and the same number of f64 types.
   The diff of the two StableHLO dumps (`DP_HASH_DUMP`) showed the only change: in `ale.live_geometry` I had
   moved `Zp = jnp.concatenate([mesh.Z, mesh.Z[-1:]])` and its `Zp[None, :]` above the `zbar_3d_n` where, so the
   same ops were traced in another order. A first fix moved `Zp` back but kept `Zp[None, :]` out of the `where`
   call, which still reordered one broadcast. With the full-cell lines written exactly as on main, all three
   programs (`fwd_core2_full`, `fwd_core2_gpu`, `adj_core2`) hash equal to main's (job 29327883). Lesson: "a
   `None` field traces the old program" holds only if the old lines are left as they were, op for op, including
   where an expression sits inside a call; check it by comparing the lowered text with the base commit, not by
   reading the diff. (`test_dp_lock` itself also fails on main, whose hashes no longer match the lock written at
   bdeb99e; that is not from this branch.)

### 2026-10-28 (branch recom-spectral, lane E) — a fork's physics is its FESOM2 base: three silent differences behind one 1e-3 gate miss

The spectral REcoM fork (`sveta-loza/fesom2`, merge base with upstream cda35117 of 2025-10-09) reproduces 692f804's
sources and sinks and sinking to 1e-13, yet the connected tracer loop missed by 1e-3..5e-2 rel — and the per-tracer
terms matched to 1e-16, so the miss was in the host model, not in REcoM. Staging the dumps (`tra_adv.del_ttf`,
`tra_redi`, `tra_tstar`, `tra_impl`) against the JAX pieces one at a time found three causes, none visible from the
REcoM code: (1) the fork's `namelist.tra` asks for `tra_adv_ph/pv = 1., 1.` while the JAX MFCT/QR4C kernels are the
`0., 1.` reconstruction (a `TracerConfig` validator, not a switch) — rerun the twin with `0., 1.`; (2) the fork's FCT
limiter normalizes its bounds without the layer thickness (FESOM2 added `/hnode` on 2025-10-29 and `/hnode_new` on
2026-03-03): 3.6e-4 rel on T, now `zalesak_limit(legacy_bounds=True)` / `step(legacy_fct_bounds=True)`; (3) the
fork's run read the element levels its own partitioner wrote (`elvls.out`), which differ from the repo's committed
file at three polar elements: 2.6e-5 rel at the eleven nodes around them, and the dumped `mesh.nlevels` says so
directly. Rules: (a) for a twin from another FESOM2 revision, diff the ADVECTION and LIMITER sources against the
revision the port follows (`git diff <ref> -- src/oce_adv_tra_*.F90` after normalizing `mesh%`/`partit%`), not only
the BGC; the fixes with a date (#944, 18346243, 9afdae7b, #1116) each want a `legacy_*` flag, default off;
(b) gate the host's own T first (`tra_tstar.tr1`): it has no BGC terms, so a miss there is the host's; (c) compare
the dumped `mesh.nlevels`/`nlevels_nod2D` with the JAX bundle before anything else — a level mismatch looks like an
advection bug at the bottom of a few columns; (d) a near-zero tracer (DetN at 1e-14 in the IC) has a meaningless
relative error; rank the misses by the error over the step's own change instead.

### 2026-10-28 (branch recom-spectral, lanes E/L) — a whole-array `any(...)` reset is physics too, and it fires on day 7

REcoM's ballasting ends with `if (any(scaling_density1_3D(:,:) <= tiny)) scaling_density1_3D(:,:) = 1.0_WP`
(recom_sinking.F90, upstream d5f9f8ac 2024-05-30, the fork K:858-861): one layer anywhere on the rank whose detritus is
lighter than the in-situ seawater (`rho_POC = rho_PON = 1033 kg m-3`, the deep ocean is denser) switches the density
scaling off for every node and layer of that rank for that tracer's call. The port had read it as a guard and left it
out (the docstring said "no positivity guard"); the gates at steps 1, 2, 3, 17 of a January start never trigger it, step
224 (day 7) does, with `scaling_density` off by a factor 8 everywhere. Lessons: (a) an `any`/`all` over a whole array
followed by a whole-array assignment is a global (rank-wide) branch, not a per-cell guard; port it as a reduction + a
`where`, and say which domain the reduction runs over (here the rank: owned + halo, including the stale entries below
the bottom, which is why the very first call of a run also resets); (b) gate at a step late enough for the slow
quantities (particle composition at depth) to have moved: steps 1-17 see the IC, day 7 sees the model.

### 2026-10-28 (branch recom-spectral, lane W) — the IC file a run reads is not the one its namelist names

The fork's cold start of DIC was off by 3 % against the twin while the five other file-initialised tracers matched to
1e-12: the fork's `oce_setup_step.F90` overrides `filelist(5)` (the DIC entry of FESOM's hard-wired `idlist` order)
with the GLODAP preindustrial file whenever REcoM's `DIC_PI` is on, and `DIC_PI` defaults to on. `namelist.tra`'s
`tco2_5deg.nc` is never opened. Upstream FESOM2 has dropped that override by e96a2b13 (the 692f804 reference), so the
port keys it on the fork flavour. Lessons: (a) gate the cold start against the twin's own `recom_in` at step 1 before
any step gate: it is one load, and it catches every "the model reads something else" surprise at once; (b) grep the
host model for every REcoM switch the port lists as "no effect" (`NO_EFFECT`): `DIC_PI` was there because REcoM's
own sources never read it, but FESOM's setup does.

### 2026-10-28 (branch recom-spectral, lane W) — a cached per-node IC is tied to the level structure it was built on

The first JAX spectral run went non-finite after 960 steps in T, S and velocity, not only in the BGC. The spectral
code was innocent: the same config on the packaged pi mesh is finite after 32 steps, and the 692f804 config on the
rebuilt fork bundle is not. The bundle has three polar elements with deeper levels than the repo's (the fork's own
`elvls.out`), and the packaged `T_ic.npy`/`S_ic.npy` cache has zeros in exactly those layers: three cells of 0 degC,
0 psu at 500 m. Rules: (a) a cached IC (`fesom_jax/data/ic_pi`, `$FESOM_IC_DIR`) belongs to one `nlevels` per node;
rebuild it (`phc_ic.build_and_cache_ic`) whenever the bundle's levels change, and check `S[wet] > 0` before a run;
(b) when a long run ends non-finite everywhere, bisect by configuration pairs with 32-step runs (A on mesh 1, A on
mesh 2, B on mesh 2) before reading any code: three jobs, ten minutes.

### 2026-10-29 (branch recom-spectral, lane W) — a twin's first three hours are not its physics: the host model's cold-start bugs are in the dumps too

The fork's full-step gate (G4b) first came out at a physics floor of 3.5e-3 on T after one step, 1000x worse than any
BGC gate, on a pair whose namelists matched as far as the fork's FESOM2 base allows. `scripts/recom/physics_floor.py`
(now with `--mesh`, `--legacy`, `--no-recom`) put it in one line: the twin's `recom_in.u_wind` differed from the JAX
wind by 70 % while shortwave and pressure agreed to 1e-14. On a rotated grid FESOM2 rotates the wind interpolation
coefficients only when it refreshes them, and the cold start never refreshes inside the first forcing window, so the
first three hours of every cold-started run of the fork's base push the ocean and the ice with winds in the
geographic frame (upstream fix 66658357, 2026-05-25, after the fork's base cda35117). fesom-jax rotates always.
Cherry-picking the fix into the twin's dump branch (63283bc9 there) brought the floor to 5.4e-5 (T), 1.6e-5 (S),
3.2e-4 (a_ice); every BGC tracer is below the T floor. The 692f804 pair sits at 4.1e-8 because its base has the
fix. Lessons: (a) before reading a single BGC number of a full-step gate, print the floor script's forcing rows:
a forcing field that disagrees at step 1 is a host-model bug or convention, never a port error, and it is the only
thing that can make every tracer miss by the same amount; (b) a twin built from an older host base reproduces that
base's cold-start bugs in its dumps; fixing them in the twin (a cherry-pick with `-x`, recorded in the run's
`seg_1.info` by its git SHA) is legitimate as long as the fix is upstream's and the plan says so; (c) when the
host base has no namelist keys for a parameterisation the port implements (the fork's `oce_dyn` has no
`scaling_GMzexp`, `scaling_ODM95`, `Redi_Ktaper`: its GM/Redi is the FESOM 1.4-style `init_Redi_GM`), switch it off
on both sides for the gate rather than approximate it; a G4b tests the BGC coupling through the transport, not GM.

### 2026-10-29 (branch recom-spectral, lane W) — a per-rank `any` is partition-dependent physics; a dead parameter is not a plumbing bug; `sqrt(0)` in a dark cell is the adjoint's nan

Three findings from the spectral fork's sharded and gradient gates, one afternoon.

1. **The whole-array ballast reset's domain.** The 4-device run equalled the dense run to 1e-14 in the physics and
   1e-13 in every non-sinking tracer, and differed by 2.6e-2 in DetC and 2.3e-2 in DetSi after two steps from a grown
   state. Not round-off: REcoM's `if (any(scaling_density <= tiny)) scaling_density = 1` runs over the rank's array,
   and the port mirrored it as a per-device `any`, so four devices reproduce a four-rank Fortran and one device a
   one-rank Fortran, which legitimately differ. The reset now reduces over the whole mesh through the step's global
   sum (`sinking.ballast(reduce_sum=)`, threaded from `full_bgc_step` through `recom_stage3` and the tracer loop):
   fesom-jax reproduces the one-rank twins every gate uses and is device-count independent, a stated deviation
   from Fortran's rank dependence. Lesson: any reduction over "the rank's array" in the host model is physics that
   changes with the partition; port it over the mesh and say so, never per device. My first reading, a `<= tiny`
   branch flip on round-off at the floor, was wrong: the differences were in cells far above the floor, which the
   per-tracer table with `max|dense|` showed at once. Print that column before explaining anything.
2. **Dead parameters.** The fork's 4-PFT build takes the photosynthesis maximum from its `Temp_*` functions
   (`exp(ord + expon * T)`), not `P_cm * arrFunc`, and the spectral growth uses the band absorption `alpha_I`, not
   `alfa`: `P_cm`, `P_cm_c`, `P_cm_d`, `alfa*` have exactly zero finite differences in that build. A zero adjoint
   next to a nan one is not a threading bug (a parameter that never enters gives a symbolic zero, a parameter that
   enters through a broken path gives nan); check the one-step finite differences of every parameter first, they
   cost one forward each. The fork's G6 gate differentiates `expon_phy`, `expon_cocco`, `graz_max`, `rho_N`,
   `deg_Chl`, `cdomcoeff`.
3. **`jnp.sqrt` of a product that is exactly zero.** The geometric-mean irradiance of the 3-stream solver,
   `sqrt(Etop * Ebot)`, is 0 in every dark cell (night, under ice, below the euphotic depth); its derivative is
   infinite there and the backward pass multiplies it by a zero cotangent: nan in every parameter whose path
   crosses the light, including `graz_max` and `rho_N` through the state. `jax_debug_nans` on a one-step cost,
   un-jitted, names the line (`spectral.py:494`). The fix is the forward-identical double `where`
   (`_safe_sqrt`), as `ice.py` does for the EVP delta; `jnp.maximum(x, tiny)` would have moved the light gate.

### 2026-11-01 (branch recom-spectral, lane W) — a diagnostic sum and a half-filled month can look like a model bias; an XLA CPU crash is not the merge

1. **Count the same groups before reading an NPP gap.** The Fortran spectral runs write `NPPn`, `NPPd`, `NPPp` and
   no `NPPc`; fesom-jax's `npp` is all four groups. The physics-matched CORE2 pair (kdind15wjp vs jaxphys) agreed to
   4-6 digits in Chl, pCO2, SST, ice and every inventory and differed by a steady +3.9 % in NPP from January: the
   coccolithophores, not the port. Chl matching while NPP does not is the tell. The cold comparison against kdind15
   was understated by the same share ("17 %" was ~20 % group for group, `docs/recom/FORTRAN_JAX_DIFFERENCES.md`).
2. **A month two segments split.** A 5840-step half year ends 1.5 days into July; each segment writes its own July
   mean (`n_samples` 48 and 944) and `link_monthly.sh` linked the first, so every July was a 1.5-day mean and showed
   as a one-month blip (CO2-flux pattern correlation 0.86 between months at 1.000). Check `n_samples` in a monthly
   store's attributes before reading one month; `link_monthly.sh` now merges split months (`merge_monthly.py`).
3. **`test_recom_sharded_fork.py` aborts intermittently in XLA's CPU fake-device all-gather** (a segfault in the
   merge suite, job 48627319_4; `rendezvous.h:355 Check failed: state.use_count() == num_threads` in 2 of 4 reruns
   on the unmerged branch, jobs 48635024/48635030; the merge branch passed 4 of 4, 48635023/27/29/31). Same env,
   same test, both branches: a jaxlib CPU collectives race, not a regression; every completed run agrees to 5e-15.
   Rerun before bisecting a merge on a crash in `integrate_sharded`.

### 2026-11-12 (branch recom-spectral, the CORE2 REcoM gradient) — memory on one GPU, an OOM that hangs, and the step's own remat

1. **The CORE2 REcoM gradient does not fit one A100 80GB even for one day.** XLA asks 187 GiB for a 1-day window
   (48971904), 104 GiB with `remat_blocks` (48972387), 89 GiB with the one-tracer BGC layout too (48972388); its floor
   for the program is 51-66 GiB, and a stored CORE2 state with 37 tracers is about 12 GiB. Sharded over four GPUs with the
   chunk boundaries on the host (`scripts/recom/core2_bgc_adj.py`: `adjoint_sharded` + `adjoint.chunked_grad_multi`) it
   fits with `remat_blocks`, `FESOM_BGC_LAYOUT=loop` and 2-step chunks: 64.7 / 45.9 GiB per GPU (49013169), FD ratios
   0.9999 / 0.9997 (49013205). The first GPU carries more than the others (the cost reduction and the replicated inputs).
2. **An OOM on one device of a sharded program can hang the job instead of ending it.** With 4-step chunks GPU 0 ran
   out of memory in the reverse (49013168, 14:19) and the other three ranks waited in XLA's collective rendezvous
   (`rendezvous.cc:116 ... Acquire clique`) until the job was cancelled an hour later; nothing reached the end of the
   log. A sharded gradient whose log stops after an allocator summary is dead: cancel it.
3. **The sharded adjoint split REcoM's per-step calendar scalars like node fields.** `daynew` and `ndpyr` are `[K]`,
   not `[K, nod]`; `adjoint_sharded.make_chunk_fn` built every forcing spec as `P(None, 'p')` and shard_map refused
   (49007970). The production fold (`integrate_sharded._fold_forcing_seq`) already replicates
   `surface_forcing.STEP_SCALARS`; the adjoint chunk now uses the same list (`_forcing_spec`).

### 2026-11-13 (branch recom-spectral, the CORE2 REcoM gradient) — a tracer at zero breaks the gradient; the guard must sit at the noise level

1. **Every CORE2 REcoM gradient failure found so far is a tracer at zero, not a process.** The bursts in the reverse
   field sit in second-class detritus, Zoo2 and Het at round-off in the gyres (January and July), and in DIN at
   -9e-4 to 2e-3 at 100 m in the Kuroshio, where it changes sign every few steps next to a front of 11 (July). Holding
   those cells out of the derivative (`FESOM_RECOM_GRAD_FREEZE_EXTINCT` / `FESOM_RECOM_GRAD_FREEZE_TRACERS`, entries
   `NAME:THR` for a per-tracer threshold) makes 10 days January and 5 days July pass (adjoint/FD 0.9996-1.0004; jobs
   49015526, 49015879). Find the tracer's VALUE at the trace's peak before blaming the term: the July peak looked like a
   transport problem in a healthy tracer until the column dump (49015775) showed DIN at zero.
2. **The threshold must be the tracer's noise level, not a "small" ecological value.** `DIN:1e-2` cured the growth
   but cut a real dependence (adjoint/FD 1.134 / 0.842, expon_phy and rho_N off by a factor of 2; 49015878);
   `DIN:1e-3` passed. Check a guard with the FD, not only with the size of the reverse field.
3. **Cutting the advection limiter's derivative is not a diagnostic for a transport-side burst.** With
   `AdjointConfig(freeze_fct_limiter=True)` or `freeze_advection=True` the reverse field grows x1e5 per 0.6 day in a
   new place (DetCalc, Gulf Stream; 49015771-72, adjoint/FD 1e26): the limited flux's derivative keeps the BGC
   adjoint stable, like the stabilising loops in `adjoint_stab`'s physics table. `core2_bgc_adj.py --adjoint-freeze`
   exposes the flags for such tests.

### 2026-11-13 (branch recom-spectral, the CORE2 REcoM gradient on Levante) — floor cells, and a host state put whole on GPU 0

1. **A phytoplankton type held on its clip floor breaks the gradient like a tracer at zero.** In the 30-day January
   window the reverse field grew to 1e8 at node 88529 (South Atlantic gyre), where the diatoms sit on their floors all
   month (DiaChl 1.0e-5 = tiny_chl, DiaN 2.4e-6 = tiny_N_d; column dump 28961588). Not negative, not in the near-zero
   list, and DIN there (3.5e-3) above its 1e-3 threshold. Freezing each type's N/C/Chl/Si together where its N is
   below 10 x its own floor, and any negative tracer (`FESOM_RECOM_GRAD_FREEZE_FLOOR=10`), gave adjoint/FD 1.0017 /
   0.9991 (28962889) against -491 / 15.4 (28956143). Scale a guard by the model's own floor, not by an absolute value.
2. **`jax.device_put(host_tree)` with no target commits the whole tree to device 0, and a sharded jit then reshards
   it.** The chunked adjoint put each host boundary, cotangent and span start back that way, so GPU 0 held three full
   copies of the about 6 GB folded CORE2 carry: 65.6 GiB against 48.0 on the other GPUs (28956141). Putting them with
   the carry's own shardings (`adjoint._placer`) balanced the peaks (48.7 / 48.3, 28972681; dJ/dlog p within 4e-7,
   the round-off of a different program) and freed the room for the fast `major` BGC layout: reverse 423 s against
   865 for a CORE2 day, peaks 57.4 GiB (28972957). Without block remat neither layout fits (65-70 GiB single
   allocations, 28972958-59). In a sharded loop, read every peak per device: an imbalance points at an unsharded put.

### 2026-11-24 (branch recom-spectral, the CORE2 REcoM gradient) — a forcing reader that clamps instead of failing: two weeks of gradient windows ran under one frozen record

1. **The JRA reader holds one year and clamps outside it.** `jra55._Field` shifts the file's time axis to the year
   the reader was opened for, and `_getcoeffld` returns the first or last record for a date before or after it
   ("no extrapolation", as the C). `run.py` rolls the reader with `reopen_year` at every year change. The REcoM
   gradient, horizon and column-dump drivers built the forcing for `--year` (the run's start year, 1998) and stepped
   restarts dated 2000, so every step of every window got the 31 December record: no diurnal cycle, no season, a
   southern midsummer noon over the Pacific sector for 60 days. Nothing failed. The costs were finite and stable, the
   1-day checks on a 1998 restart were right, and the adjoint agreed with finite differences of the same wrong forward.
2. **It showed only in the state, not in the gradient diagnostics.** The reverse traces gave sites; the column dumps
   were read for near-zero tracers and mask switches, tracer by tracer. T, S and ice were in every dump and nobody
   printed them. The July dump 29232468 did: the Ross Sea ice-free at 7.9 C in August, Hudson Strait freezing, the
   East Australian Current at 28.6 C. Read the physical state of a burst site before its tracers, and check that a
   forward driver written beside the run driver reproduces a few days of the run driver's state (a restart-to-restart
   comparison) before tuning anything on it.
3. **Fix at the trap, not at the callers.** `SurfaceForcing.step_forcing` now rolls the reader to the date's year
   (4abe9b0; a no-op for the run driver). A silent clamp on an out-of-range date is the hazard; a reader asked for
   another year should serve it or raise.
