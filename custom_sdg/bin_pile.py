"""Physics bin piles for standalone_custom_sdg.py (--bin_piles True).

A static bin (box floor + four walls) at the world origin; per pile, N objects sampled across the assets are dropped
from random poses above the bin, PhysX settles them, then cameras above the bin capture several views.

Upstream patterns followed (Isaac Sim 5.1, files under ~/isaac-sim):
  - colliders / rigid bodies / physics material / collision walls:
      exts/isaacsim.replicator.behavior/.../utils/scene_utils.py (add_colliders, add_rigid_body_dynamics,
      create_physics_material, create_collision_walls) and behaviors/volume_stack_randomizer.py (drop + settle)
  - stepping PhysX without rendering, then capturing with the timeline paused:
      standalone_examples/replicator/infinigen/infinigen_sdg_utils.py run_simulation(render=False)
      (get_physx_simulation_interface().simulate() + fetch_results()) and infinigen_sdg.py
      (rep.orchestrator.step(delta_time=0.0) per view)
  - manual capture: standalone_examples/replicator/object_based_sdg/object_based_sdg.py
      (rep.orchestrator.set_capture_on_play(False), rep.utils.send_og_event for per-scene randomizers)
"""
import math
import random
import time

import carb
import numpy as np
import omni.physx
import omni.timeline
from pxr import Gf, PhysxSchema, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = "/World/BinPile"
BIN_VISUAL = ROOT + "/BinVisual"  # visual bins (one per look below); colliders live in BIN_COLLISION, invisible
BIN_COLLISION = ROOT + "/BinCollision"
BIN_LOOKS = ("Plastic", "Metal", "Textured")  # one visual copy per material family; one shown per pile
FENCE = ROOT + "/DropFence"  # invisible walls above the rim, enabled only while dropping
OBJECTS = ROOT + "/Objects"
CAMERA = ROOT + "/Camera"
LIGHT = ROOT + "/Light"  # bin light (cell lighting); the warehouse lights alone leave the bin almost black
PHYSICS_MATERIAL = ROOT + "/PhysicsMaterial"
WALL = 0.01  # bin wall/floor thickness (m)


def _set_pose(prim, translate=None, orient=None, scale=None):
    """Reset the prim's ops to translate / orient / scale (the order PhysX writes back)."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    if translate is not None:
        xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if orient is not None:
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(orient)
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))


def _random_quat():
    """Uniform random rotation (Shoemake)."""
    u1, u2, u3 = random.random(), random.random(), random.random()
    a, b = math.sqrt(1 - u1), math.sqrt(u1)
    return Gf.Quatd(b * math.cos(2 * math.pi * u3), a * math.sin(2 * math.pi * u2),
                    a * math.cos(2 * math.pi * u2), b * math.sin(2 * math.pi * u3))


def _static_box(stage, path, center, size, physics_material, visible=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    _set_pose(cube.GetPrim(), translate=center, scale=size)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
        physics_material, UsdShade.Tokens.strongerThanDescendants, "physics")
    if not visible:
        UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()
    return cube.GetPrim()


def _visual_box(stage, path, center, size):
    """Render-only box (no collider): the visible bin copies."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    _set_pose(cube.GetPrim(), translate=center, scale=size)
    return cube.GetPrim()


def _box_walls(inner, z0, height):
    """(name, center, size) for four walls of `height` starting at z0 around an inner x*y area."""
    x, y = inner[0], inner[1]
    zc = z0 + height / 2.0
    return [
        ("wall_xp", (x / 2 + WALL / 2, 0, zc), (WALL, y + 2 * WALL, height)),
        ("wall_xn", (-x / 2 - WALL / 2, 0, zc), (WALL, y + 2 * WALL, height)),
        ("wall_yp", (0, y / 2 + WALL / 2, zc), (x, WALL, height)),
        ("wall_yn", (0, -y / 2 - WALL / 2, zc), (x, WALL, height)),
    ]


def _asset_radius(asset_path):
    """Radius of a sphere about the asset origin that contains the asset (for overlap-free spawning)."""
    src = Usd.Stage.Open(asset_path.replace("file://", ""))
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        src.GetDefaultPrim()).ComputeAlignedRange()
    lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
    return float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))


class BinPile:
    def __init__(self, stage, simulation_app, opts, asset_urls, asset_classes, sample_scale, bind_visual_material):
        """opts: argparse namespace with the --bin_* / --pile_* options.
        sample_scale(): returns an (sx, sy, sz) object scale. bind_visual_material(prim): random render material or no-op.
        """
        self.stage, self.app, self.o = stage, simulation_app, opts
        self.assets = list(zip(asset_urls, asset_classes))
        self.sample_scale, self.bind_visual_material = sample_scale, bind_visual_material
        self.inner = opts.bin_size
        self.floor_z = WALL
        self.rim_z = WALL + self.inner[2]
        self.radius = [_asset_radius(u) for u in asset_urls]
        self.sim = omni.physx.get_physx_simulation_interface()
        self.physx = omni.physx.get_physx_interface()
        self.dt = 1.0 / opts.pile_physics_hz
        self.sim_time = 0.0
        self.bodies = []  # [(path, radius, spawn position)]
        self.active = []  # pool indices in the current pile
        self._live = set()  # bodies PhysX has simulated at least once (queryable)
        self._setup_physics_scene()
        self.material = self._physics_material()
        self._build_bin()
        self.camera = self._camera()
        self._create_pool()

    # ---------- static scene ----------

    def _setup_physics_scene(self):
        scene = next((p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)), None)
        if scene is None:
            scene = UsdPhysics.Scene.Define(self.stage, "/PhysicsScene").GetPrim()
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene)
        physx_scene.CreateTimeStepsPerSecondAttr().Set(int(self.o.pile_physics_hz))
        # Small fast bodies: CPU dynamics with swept CCD (GPU dynamics does not support CCD).
        physx_scene.CreateEnableCCDAttr().Set(True)
        physx_scene.CreateEnableGPUDynamicsAttr().Set(False)
        physx_scene.CreateBroadphaseTypeAttr().Set("SAP")

    def _physics_material(self):
        mat = UsdShade.Material.Define(self.stage, PHYSICS_MATERIAL)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr().Set(self.o.pile_friction)
        api.CreateDynamicFrictionAttr().Set(self.o.pile_friction * 0.8)
        api.CreateRestitutionAttr().Set(0.1)
        return mat

    def _build_bin(self):
        x, y, z = self.inner
        floor = ("floor", (0, 0, WALL / 2), (x + 2 * WALL, y + 2 * WALL, WALL))
        UsdGeom.Xform.Define(self.stage, BIN_COLLISION)  # physics only, invisible
        for name, c, s in [floor] + _box_walls(self.inner, WALL, z):
            _static_box(self.stage, f"{BIN_COLLISION}/{name}", c, s, self.material, visible=False)
        UsdGeom.Xform.Define(self.stage, BIN_VISUAL)
        for look in BIN_LOOKS:  # one render copy per material family; randomize_bin_look shows one
            UsdGeom.Xform.Define(self.stage, f"{BIN_VISUAL}/{look}")
            for name, c, s in [floor] + _box_walls(self.inner, WALL, z):
                _visual_box(self.stage, f"{BIN_VISUAL}/{look}/{name}", c, s)
        # Invisible fence from the rim up past the spawn height, so nothing bounces out while dropping.
        max_r = max(self.radius) * self._max_scale()
        fence_h = self.o.pile_drop_height + 2 * max_r + 0.1
        UsdGeom.Xform.Define(self.stage, FENCE)
        self.fence = [_static_box(self.stage, f"{FENCE}/{n}", c, s, self.material, visible=False)
                      for n, c, s in _box_walls(self.inner, self.rim_z, fence_h)]

    def _max_scale(self):
        return max(max(self.sample_scale()) for _ in range(32))

    def _camera(self):
        cam = UsdGeom.Camera.Define(self.stage, CAMERA)
        cam.CreateFocalLengthAttr(self.o.pile_focal_length)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        return cam.GetPrim()

    def randomize_bin_look(self, weights=(2, 1, 1)):
        """Show one bin copy per pile: coloured plastic (twice as likely), metal, or textured."""
        shown = random.choices(BIN_LOOKS, weights=weights)[0]
        for look in BIN_LOOKS:
            img = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"{BIN_VISUAL}/{look}"))
            img.MakeVisible() if look == shown else img.MakeInvisible()
        return shown

    def randomize_light(self):
        """Key light: sphere light 1-2 m above the bin at a random offset; intensity and white temperature random.

        Fill light (about half the piles): a second sphere light, lower and to the side (0.4-1.0 m above the rim,
        1-2 m out), weaker, so shadows and highlights change direction between piles.
        """
        light = UsdLux.SphereLight.Define(self.stage, LIGHT)
        light.CreateRadiusAttr(random.uniform(0.1, 0.5))
        light.CreateIntensityAttr(random.uniform(*self.o.pile_light_intensity))
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(random.uniform(3500.0, 6500.0))
        _set_pose(light.GetPrim(), translate=(random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6),
                                              self.rim_z + random.uniform(1.0, 2.0)))
        fill = UsdLux.SphereLight.Define(self.stage, LIGHT + "Fill")
        fill.CreateRadiusAttr(random.uniform(0.05, 0.3))
        on = random.random() < 0.5
        fill.CreateIntensityAttr(random.uniform(0.15, 0.6) * random.uniform(*self.o.pile_light_intensity) if on else 0.0)
        fill.CreateEnableColorTemperatureAttr(True)
        fill.CreateColorTemperatureAttr(random.uniform(3500.0, 6500.0))
        ang = random.uniform(0.0, 2.0 * math.pi)
        dist = random.uniform(1.0, 2.0)
        _set_pose(fill.GetPrim(), translate=(dist * math.cos(ang), dist * math.sin(ang),
                                             self.rim_z + random.uniform(0.4, 1.0)))

    def place_distractors(self, prims, pos_min, pos_max, rot_min, rot_max):
        """Random distractor poses as in the default mode, but outside a keep-out area around the bin
        (1 m: the unactuated robot arms fold over under gravity and would otherwise fall into the bin)."""
        keep_x = self.inner[0] / 2 + 1.0
        keep_y = self.inner[1] / 2 + 1.0
        for prim in prims:
            for _ in range(100):
                pos = [random.uniform(pos_min[i], pos_max[i]) for i in range(3)]
                if abs(pos[0]) > keep_x or abs(pos[1]) > keep_y:
                    break
            rot = [random.uniform(rot_min[i], rot_max[i]) for i in range(3)]
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(*pos))
                elif op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                    op.Set(Gf.Vec3d(*rot))
                elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    r = Gf.Rotation(Gf.Vec3d.ZAxis(), rot[2]) * Gf.Rotation(Gf.Vec3d.YAxis(), rot[1]) \
                        * Gf.Rotation(Gf.Vec3d.XAxis(), rot[0])
                    q = r.GetQuat()
                    if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
                        q = Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary()))
                    op.Set(q)

    # ---------- pile ----------

    def _set_fence(self, enabled):
        for p in self.fence:
            UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(enabled)

    def _step(self, n):
        for _ in range(n):
            self.sim.simulate(self.dt, self.sim_time)
            self.sim.fetch_results()
            self.sim_time += self.dt
        self._live.update(path for _, path, _ in self.pool)

    def _pose(self, path, fallback):
        if path not in self._live:
            return fallback
        t = self.physx.get_rigidbody_transformation(path)
        if not t or not t.get("ret_val"):
            return fallback
        return np.array(t["position"], dtype=float), np.array(t["rotation"], dtype=float)  # quat x,y,z,w

    def _create(self, path, asset_idx, scale):
        """One pool object: referenced asset with colliders, rigid body, density, class label, (visual material)."""
        url, cls = self.assets[asset_idx]
        prim = self.stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(url)
        _set_pose(prim, translate=(0, 0, 0), orient=Gf.Quatd(1), scale=scale)
        for d in Usd.PrimRange(prim):
            if not d.IsA(UsdGeom.Gprim):
                continue
            UsdPhysics.CollisionAPI.Apply(d).CreateCollisionEnabledAttr(True)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(d)
            pc.CreateContactOffsetAttr(0.002)
            pc.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(d).Bind(self.material, UsdShade.Tokens.strongerThanDescendants, "physics")
            if d.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(d).CreateApproximationAttr().Set(self.o.pile_collision_approx)
                if self.o.pile_collision_approx == "convexDecomposition":
                    PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(d).CreateShrinkWrapAttr().Set(True)
        rb_api = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb_api.CreateRigidBodyEnabledAttr(True)
        rb_api.CreateVelocityAttr(Gf.Vec3f(0))
        rb_api.CreateAngularVelocityAttr(Gf.Vec3f(0))
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateEnableCCDAttr().Set(True)
        rb.CreateSolverPositionIterationCountAttr().Set(16)
        rb.CreateAngularDampingAttr().Set(1.0)  # no rolling resistance in PhysX: let rolling cylinders come to rest
        rb.CreateDisableGravityAttr().Set(True)
        UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr().Set(self.o.pile_density)
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(cls)
        self.bind_visual_material(prim)
        return prim

    def _create_pool(self):
        """All pile objects exist from the start and are only moved: Replicator's instance-id -> prim mapping
        (instance segmentation, COCO masks, BasicWriter mappings) is not rebuilt for prims added after the first
        capture while the timeline is paused, so piles must not add or remove labelled prims."""
        per_asset = self.o.pile_pool_per_asset or max(2, math.ceil(2 * self.o.pile_objects / len(self.assets)))
        UsdGeom.Scope.Define(self.stage, OBJECTS)
        self.pool = []  # [(prim, path, radius)]
        for a in range(len(self.assets)):
            for k in range(per_asset):
                scale = self.sample_scale()
                prim = self._create(f"{OBJECTS}/asset{a:02d}_{k:02d}", a, scale)
                self.pool.append((prim, str(prim.GetPath()), self.radius[a] * max(scale)))
        for j in range(len(self.pool)):
            self._park(j)

    def _park(self, j):
        """Out of sight and out of the way: far below the warehouse, invisible, floating, at rest."""
        prim = self.pool[j][0]
        _set_pose(prim, translate=(200.0 + 0.5 * (j % 40), 200.0 + 0.5 * (j // 40), -50.0), orient=Gf.Quatd(1),
                  scale=prim.GetAttribute("xformOp:scale").Get())
        PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr().Set(True)
        UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Set(Gf.Vec3f(0))
        UsdPhysics.RigidBodyAPI(prim).GetAngularVelocityAttr().Set(Gf.Vec3f(0))
        UsdGeom.Imageable(prim).MakeInvisible()

    def _drop(self, j, pos, quat):
        prim = self.pool[j][0]
        _set_pose(prim, translate=pos, orient=quat, scale=prim.GetAttribute("xformOp:scale").Get())
        PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr().Set(False)
        UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Set(Gf.Vec3f(0))
        UsdPhysics.RigidBodyAPI(prim).GetAngularVelocityAttr().Set(Gf.Vec3f(0))
        UsdGeom.Imageable(prim).MakeVisible()

    def _settle(self, max_time, min_time=0.2, window=0.1):
        """Step until no body moves faster than the thresholds over a window (or max_time). Returns (time, settled)."""
        n = max(1, int(round(window / self.dt)))
        prev = {p: self._pose(p, None) for p, _, _ in self.bodies}
        t = 0.0
        while t < max_time:
            self._step(n)
            t += n * self.dt
            cur = {p: self._pose(p, None) for p, _, _ in self.bodies}
            v = w = 0.0
            for p in cur:
                if prev[p] is None or cur[p] is None:
                    v = float("inf")
                    continue
                v = max(v, np.linalg.norm(cur[p][0] - prev[p][0]) / (n * self.dt))
                dot = min(1.0, abs(float(np.dot(cur[p][1], prev[p][1]))))
                w = max(w, 2 * math.acos(dot) / (n * self.dt))
            prev = cur
            if t >= min_time and v < self.o.pile_settle_lin_vel and w < self.o.pile_settle_ang_vel:
                return t, True
        return t, False

    def build(self):
        """Park the previous pile, drop a new one (objects sampled from the pool) and let it settle."""
        t0 = time.perf_counter()
        for j in self.active:
            self._park(j)
        self.active, self.bodies = [], []
        self._set_fence(True)
        spawn_z = self.rim_z + self.o.pile_drop_height
        x, y, _ = self.inner
        drop_time = 0.0
        for j in random.sample(range(len(self.pool)), min(self.o.pile_objects, len(self.pool))):
            _prim, path, r = self.pool[j]
            hx, hy = max(0.0, x / 2 - r), max(0.0, y / 2 - r)
            pos = None
            for _wait in range(400):
                current = [(self._pose(p, (np.array(sp), None))[0], rr) for p, rr, sp in self.bodies]
                for _try in range(20):
                    cand = np.array([random.uniform(-hx, hx), random.uniform(-hy, hy), spawn_z + r])
                    if all(np.linalg.norm(cand - c) >= r + rr for c, rr in current):
                        pos = cand
                        break
                if pos is not None:
                    break
                self._step(3)  # wait until the spawn area clears
                drop_time += 3 * self.dt
            if pos is None:
                carb.log_warn(f"[SDG] Bin pile: no free spawn spot after {drop_time:.1f} s; "
                              f"pile has {len(self.active)} objects.")
                break
            self._drop(j, tuple(pos), _random_quat())
            self.active.append(j)
            self.bodies.append((path, r, tuple(pos)))
            self._step(1)  # PhysX takes over the teleport before the next spawn check reads poses
            drop_time += self.dt
        t_drop_settle, _ = self._settle(self.o.pile_settle_time)
        self._set_fence(False)  # anything resting on the fence above the rim now falls in or out, as in a real bin
        t_final, settled = self._settle(self.o.pile_settle_time)
        out = 0
        for p, _, _ in self.bodies:
            pos = self._pose(p, None)
            if pos is None:
                continue
            px, py, pz = pos[0]
            if pz < self.floor_z - 0.01 or abs(px) > x / 2 + 0.01 or abs(py) > y / 2 + 0.01:
                out += 1
        return {
            "objects": len(self.bodies), "outside_bin": out, "settled": bool(settled),
            "sim_time": round(drop_time + t_drop_settle + t_final, 2), "wall_s": round(time.perf_counter() - t0, 2),
        }

    # ---------- cameras ----------

    def random_view(self):
        """Camera above the bin floor at a random height, tilted up to the max tilt, random roll."""
        x, y, _ = self.inner
        target = np.array([random.uniform(-x / 4, x / 4), random.uniform(-y / 4, y / 4), self.floor_z])
        h = random.uniform(*self.o.pile_cam_height)
        tilt = math.radians(random.uniform(0.0, self.o.pile_cam_max_tilt))
        az = random.uniform(0, 2 * math.pi)
        d = h / math.cos(tilt)
        pos = target + d * np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        z = (pos - target) / np.linalg.norm(pos - target)  # USD camera looks along -Z
        roll = random.uniform(0, 2 * math.pi)
        up_hint = np.array([math.cos(roll), math.sin(roll), 0.0])
        xa = np.cross(up_hint, z)
        xa /= np.linalg.norm(xa)
        ya = np.cross(z, xa)
        m = Gf.Matrix4d(*xa, 0.0, *ya, 0.0, *z, 0.0, *pos, 1.0)  # row-vector form: rows are axes, then translation
        UsdGeom.Xformable(self.camera).MakeMatrixXform().Set(m)


def start_physics(simulation_app):
    """Play the timeline for a few updates so PhysX parses the stage, then pause it: from here PhysX is stepped
    manually (infinigen_sdg_utils.run_simulation pattern) and frames are captured with rep.orchestrator.step."""
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_start_time(0)
    timeline.set_end_time(1000000)
    timeline.set_looping(False)
    timeline.play()
    for _ in range(2):
        simulation_app.update()
    timeline.pause()
    simulation_app.update()
    carb.log_info("[SDG] Bin piles: physics started, timeline paused.")
