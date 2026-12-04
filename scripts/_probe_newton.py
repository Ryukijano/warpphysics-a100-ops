import time
import inspect
import numpy as np
import warp as wp
import newton

wp.init()
print("Warp devices:", wp.get_devices())
print("SolverXPBD.__init__:", inspect.signature(newton.solvers.SolverXPBD.__init__))
print("SolverXPBD.step:", inspect.signature(newton.solvers.SolverXPBD.step))
print("SolverVBD.__init__:", inspect.signature(newton.solvers.SolverVBD.__init__))
print("SolverVBD.step:", inspect.signature(newton.solvers.SolverVBD.step))

for solver_name in ["XPBD", "VBD"]:
    try:
        t0 = time.perf_counter()
        builder = newton.ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(-0.5, 1.0, -0.5),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=31,
            dim_y=31,
            cell_x=1.0 / 31.0,
            cell_y=1.0 / 31.0,
            mass=0.25 / (32 * 32),
            fix_left=True,
            tri_ke=1e3,
            tri_ka=1e3,
            tri_kd=1e-1,
            edge_ke=1e-2,
            edge_kd=1e-3,
            add_springs=True,
            spring_ke=1e3,
            spring_kd=1e-1,
        )
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        if solver_name == "XPBD":
            solver = newton.solvers.SolverXPBD(model, iterations=4)
        else:
            solver = newton.solvers.SolverVBD(model, iterations=4)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        contacts = model.contacts()
        dt = 1.0 / 60.0
        substeps = 8
        sub_dt = dt / substeps
        # warmup
        for _ in range(substeps):
            model.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sub_dt)
            state_0, state_1 = state_1, state_0
        t_compile = time.perf_counter() - t0

        t1 = time.perf_counter()
        n_frames = 20
        for _ in range(n_frames):
            for _ in range(substeps):
                model.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, sub_dt)
                state_0, state_1 = state_1, state_0
        t_run = time.perf_counter() - t1
        q = state_0.particle_q.numpy()
        print(
            f"{solver_name}: N={q.shape[0]}, init+compile={t_compile:.2f}s, "
            f"{n_frames} frames in {t_run:.3f}s ({t_run/n_frames*1000:.2f} ms/frame), "
            f"y_range=[{q[:,1].min():.4f}, {q[:,1].max():.4f}]"
        )
    except Exception as e:
        print(f"{solver_name} FAILED: {type(e).__name__}: {e}")
