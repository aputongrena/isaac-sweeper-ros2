"""Process A: Isaac Sim 6.2 PhysX differential-drive sweeper + ROS2 bridge.

Publishes  /scan (sensor_msgs/LaserScan), /odom (nav_msgs/Odometry), /tf (odom->base_link)
Subscribes /cmd_vel (geometry_msgs/Twist)  -> left/right wheel angular velocity via PhysX joints
Captures   out/frames_main/*.png with HUD for the 30 fps video.
"""
import argparse, json, math, os, sys, time

# ----- ROS2 env (bundled humble runtime, no system ROS, no sudo) -----
CORE = os.environ.get("ISAACSIM_ROS2_CORE", "")  # <isaacsim>/exts/isaacsim.ros2.core
DISTRO = "humble"
os.environ["ROS_DISTRO"] = DISTRO
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = os.environ.get("ROS_DOMAIN_ID", "77")
os.environ["AMENT_PREFIX_PATH"] = f"{CORE}/{DISTRO}"
os.environ["LD_LIBRARY_PATH"] = f"{CORE}/{DISTRO}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("ISAACSIM_ASSET_REGION_PROFILE", "china")

p = argparse.ArgumentParser()
p.add_argument("--out", default="./out")
p.add_argument("--frames", type=int, default=900)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--width", type=int, default=1280)
p.add_argument("--height", type=int, default=720)
p.add_argument("--selftest_speed", type=float, default=0.0)   # >0: ignore /cmd_vel, drive at fixed v (smoke test only)
args, _ = p.parse_known_args()
sys.argv = [sys.argv[0]]

from isaacsim import SimulationApp  # noqa: E402
sim_app = SimulationApp({"headless": True, "renderer": "RaytracedLighting",
                         "width": args.width, "height": args.height})

# pre-load bundled ROS2 libs (LD_LIBRARY_PATH alone is not honoured for bare dlopen inside Kit)
sys.path.insert(0, os.environ.get("ROS2_PRELOAD_DIR", os.path.dirname(os.path.abspath(__file__))))
from ros2_preload import preload_bundled_ros2  # noqa: E402
preload_bundled_ros2("humble")
sys.path.insert(0, f"{CORE}/{DISTRO}/rclpy")

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

# ---- enable ROS2 bridge (must happen before rclpy import) ----
kit = omni.kit.app.get_app()
extmgr = kit.get_extension_manager()
carb.settings.get_settings().set_bool("/exts/isaacsim.ros2.bridge/internal_lib_fallback", True)
extmgr.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
for _ in range(30):
    kit.update()
print("[sim] ros2.bridge enabled:", extmgr.is_extension_enabled("isaacsim.ros2.bridge"), flush=True)

import rclpy  # noqa: E402
from builtin_interfaces.msg import Time as _Time  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry, OccupancyGrid, Path  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402


def sim_stamp(t: float) -> _Time:
    """生成基于仿真时间（帧号/fps）的 ROS2 消息时间戳，避免离屏渲染慢速失配。"""
    s = _Time()
    s.sec = int(t)
    s.nanosec = int((t - int(t)) * 1e9)
    return s


rclpy.init()
node = rclpy.create_node("sweeper_sim")
scan_pub = node.create_publisher(LaserScan, "/scan", 10)
odom_pub = node.create_publisher(Odometry, "/odom", 10)
tf_pub = node.create_publisher(TFMessage, "/tf", 10)

# ---- v3: subscribe what process B publishes (map view + A* path + nav status) ----
MAPS = {"grid": None, "cost": None, "plan": [], "status": {}}


def on_map(m):
    CNT["cb_seq"] += 1
    try:
        MAPS["grid"] = (np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width),
                        m.info.origin.position.x, m.info.origin.position.y, m.info.resolution)
    except Exception:
        pass


def on_cost(m):
    CNT["cb_seq"] += 1
    try:
        MAPS["cost"] = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
    except Exception:
        pass


def on_plan(m):
    CNT["cb_seq"] += 1
    MAPS["plan"] = [(p.pose.position.x, p.pose.position.y) for p in m.poses]


def on_nav_status(m):
    CNT["cb_seq"] += 1
    try:
        MAPS["status"] = json.loads(m.data)
    except Exception:
        pass


node.create_subscription(OccupancyGrid, "/map", on_map, 10)
node.create_subscription(OccupancyGrid, "/inflated", on_cost, 10)
node.create_subscription(Path, "/plan", on_plan, 10)
node.create_subscription(String, "/nav_status", on_nav_status, 1)

MAX_CMD_V = 0.80        # m/s，外部 /cmd_vel 线速度安全限幅
MAX_CMD_W = 1.50        # rad/s，外部 /cmd_vel 角速度安全限幅
MAX_SPIN_EVENTS = 64    # 单物理步有界排干回调上限，防止高频话题饿死 /cmd_vel

CMD = {"v": 0.0, "w": 0.0, "stamp": None}
CNT = {"cmd_recv": 0, "scan_pub": 0, "odom_pub": 0, "tf_pub": 0, "cb_seq": 0}


def sanitize_cmd_vel(
    v: float,
    w: float,
    max_v: float = MAX_CMD_V,
    max_w: float = MAX_CMD_W,
) -> tuple[float, float] | None:
    """校验线速度/角速度为有限数值并执行安全限幅；若含 NaN/Inf 则返回 None。"""
    vf = float(v)
    wf = float(w)
    if not (math.isfinite(vf) and math.isfinite(wf)):
        return None
    return (
        max(-max_v, min(max_v, vf)),
        max(-max_w, min(max_w, wf)),
    )


def drain_callbacks(spin_fn, get_seq, max_events: int = MAX_SPIN_EVENTS) -> int:
    """有界排干当前就绪的 ROS2 回调队列，若本次未触发新回调则立即退出。"""
    processed = 0
    for _ in range(max_events):
        before = get_seq()
        spin_fn()
        if get_seq() == before:
            break
        processed += 1
    return processed


def on_cmd(msg):
    CNT["cb_seq"] += 1
    sanitized = sanitize_cmd_vel(msg.linear.x, msg.angular.z)
    if sanitized is None:
        return
    CMD["v"], CMD["w"] = sanitized
    CMD["stamp"] = time.monotonic()
    CNT["cmd_recv"] += 1


node.create_subscription(Twist, "/cmd_vel", on_cmd, 10)

# ---------------------------------------------------------------- stage / materials
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def make_mat(path, color, rough=0.35, metal=0.0, emissive=None, opacity=None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emissive:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    if opacity is not None:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def box(path, center, size, mat=None):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    if mat:
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
    return cube.GetPrim()


def cyl(path, center, radius, height, mat=None, axis="Z"):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.GetRadiusAttr().Set(radius)
    c.GetHeightAttr().Set(height)
    c.GetAxisAttr().Set(axis)
    UsdGeom.Xformable(c.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*center))
    if mat:
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)
    return c.GetPrim()


def sphere(path, center, radius, mat=None):
    s = UsdGeom.Sphere.Define(stage, path)
    s.GetRadiusAttr().Set(radius)
    UsdGeom.Xformable(s.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*center))
    if mat:
        UsdShade.MaterialBindingAPI(s.GetPrim()).Bind(mat)
    return s.GetPrim()


def phys_material(prim, static=0.9, dynamic=0.8):
    m = UsdPhysics.MaterialAPI.Apply(prim)
    m.CreateStaticFrictionAttr(static)
    m.CreateDynamicFrictionAttr(dynamic)


mat_floor_a = make_mat("/World/Looks/FloorA", (0.42, 0.31, 0.20), rough=0.42)
mat_floor_b = make_mat("/World/Looks/FloorB", (0.39, 0.29, 0.19), rough=0.45)
mat_grout = make_mat("/World/Looks/Grout", (0.16, 0.13, 0.10), rough=0.8)
mat_wall = make_mat("/World/Looks/Wall", (0.86, 0.84, 0.80), rough=0.7)
mat_sofa = make_mat("/World/Looks/Sofa", (0.22, 0.28, 0.36), rough=0.85)
mat_wood = make_mat("/World/Looks/Wood", (0.35, 0.24, 0.15), rough=0.45)
mat_metal = make_mat("/World/Looks/Metal", (0.55, 0.56, 0.58), rough=0.3, metal=0.9)
mat_black = make_mat("/World/Looks/Black", (0.05, 0.05, 0.06), rough=0.4)
mat_green = make_mat("/World/Looks/Plant", (0.13, 0.38, 0.16), rough=0.8)
mat_pot = make_mat("/World/Looks/Pot", (0.72, 0.35, 0.20), rough=0.6)
mat_screen = make_mat("/World/Looks/Screen", (0.02, 0.02, 0.03), rough=0.15, emissive=(0.05, 0.10, 0.16))
mat_robot = make_mat("/World/Looks/RobotBody", (0.90, 0.91, 0.93), rough=0.35)
mat_robot_dark = make_mat("/World/Looks/RobotDark", (0.14, 0.15, 0.17), rough=0.5)
mat_led = make_mat("/World/Looks/Led", (0.1, 0.9, 0.6), rough=0.2, emissive=(0.1, 1.0, 0.6))
mat_fabric = make_mat("/World/Looks/Fabric", (0.50, 0.53, 0.57), rough=0.9)
mat_trail = make_mat("/World/Looks/Trail", (0.10, 0.95, 0.85), rough=0.25,
                     emissive=(0.05, 0.95, 0.80), opacity=0.70)

# ---------------------------------------------------------------- room (same as v1/v2)
ROOM, HALF = 8.0, 4.0
UsdGeom.Xform.Define(stage, "/World")
# physics scene prim: without it PhysX never simulates the stage (verified by probe_physx_min.py)
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
box("/World/Floor/Base", (0, 0, -0.030), (ROOM, ROOM, 0.030), mat_grout)
plank = 0.42
for iy in range(int(ROOM / plank)):
    box(f"/World/Floor/Plank{iy}", (0, -HALF + plank * (iy + 0.5), -0.0075),
        (ROOM, plank * 0.985, 0.018), mat_floor_a if iy % 2 == 0 else mat_floor_b)

wt = 0.12
for name, c, s in (("N", (0, HALF + wt / 2, 1.3), (ROOM + 2 * wt, wt, 2.6)),
                   ("S", (0, -HALF - wt / 2, 1.3), (ROOM + 2 * wt, wt, 2.6)),
                   ("E", (HALF + wt / 2, 0, 1.3), (wt, ROOM, 2.6)),
                   ("W", (-HALF - wt / 2, 0, 1.3), (wt, ROOM, 2.6))):
    prim = box(f"/World/Walls/{name}", c, s, mat_wall)
    UsdPhysics.CollisionAPI.Apply(prim)

# static colliders: dedicated ground plane whose top face is exactly z = 0
ground = box("/World/Floor/GroundPhys", (0, 0, -0.050), (ROOM, ROOM, 0.100), None)
UsdPhysics.CollisionAPI.Apply(ground)
phys_material(ground, 0.95, 0.85)

# ---- furniture (visual + collider) ----
FURN = []
OBST = []   # (xmin, xmax, ymin, ymax) for the analytic 2D raycast fallback


def furn(path, c, s, mat):
    prim = box(path, c, s, mat)
    UsdPhysics.CollisionAPI.Apply(prim)
    phys_material(prim, 0.8, 0.7)
    FURN.append(prim)
    OBST.append((c[0] - s[0] / 2, c[0] + s[0] / 2, c[1] - s[1] / 2, c[1] + s[1] / 2))
    return prim


furn("/World/Furn/SofaBase", (0.0, 3.30, 0.22), (2.30, 0.90, 0.44), mat_sofa)
furn("/World/Furn/SofaBack", (0.0, 3.68, 0.60), (2.30, 0.16, 0.76), mat_sofa)
box("/World/Furn/SofaC1", (-0.58, 3.28, 0.47), (1.02, 0.80, 0.10), mat_fabric)
box("/World/Furn/SofaC2", (0.58, 3.28, 0.47), (1.02, 0.80, 0.10), mat_fabric)
furn("/World/Furn/TableTop", (0.0, 1.30, 0.42), (1.60, 0.85, 0.06), mat_wood)
for i, (dx, dy) in enumerate([(-0.72, -0.36), (0.72, -0.36), (-0.72, 0.36), (0.72, 0.36)]):
    box(f"/World/Furn/TableLeg{i}", (dx, 1.30 + dy, 0.20), (0.06, 0.06, 0.40), mat_metal)
for k, (cx, cy) in enumerate([(-2.30, 1.30), (2.30, 1.30)]):
    furn(f"/World/Furn/Chair{k}Seat", (cx, cy, 0.42), (0.62, 0.62, 0.08), mat_fabric)
    furn(f"/World/Furn/Chair{k}Back", (cx, cy + 0.28, 0.72), (0.62, 0.08, 0.62), mat_fabric)
    # four legs down to the floorboards (visual only, same idiom as the table legs)
    for j, (dx, dy) in enumerate([(-0.24, -0.24), (0.24, -0.24), (-0.24, 0.24), (0.24, 0.24)]):
        box(f"/World/Furn/Chair{k}Leg{j}", (cx + dx, cy + dy, 0.19), (0.06, 0.06, 0.38), mat_metal)
furn("/World/Furn/Pot", (3.10, -2.60, 0.24), (0.52, 0.52, 0.48), mat_pot)
furn("/World/Furn/TVCab", (-3.40, 0.0, 0.25), (0.55, 2.10, 0.50), mat_wood)
furn("/World/Furn/TVScreen", (-3.49, 0.0, 1.35), (0.02, 1.62, 0.88), mat_screen)
furn("/World/Furn/Shelf", (2.20, 3.35, 0.90), (1.40, 0.40, 1.80), mat_wood)

# ---------------------------------------------------------------- lighting
dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
dome.CreateIntensityAttr(700.0)
dome.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
key.CreateIntensityAttr(3.0)
key.CreateAngleAttr(8.0)
fill = UsdLux.RectLight.Define(stage, "/World/Lights/Fill")
fill.CreateIntensityAttr(1500.0)
fill.CreateWidthAttr(3.0)
fill.CreateHeightAttr(2.0)
UsdGeom.Xformable(fill.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.5, 3.9))
UsdGeom.Xformable(fill.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-90.0, 0.0, 0.0))

# ---------------------------------------------------------------- robot: PhysX articulation diff drive
BODY_R = 0.17
WHEEL_R = 0.032
TRACK = 0.155          # half wheel track (y offset)
# Measured on this build: the PhysX velocity drive settles at ~0.49 of the commanded joint speed
# (8.75 deg/frame vs 16.8 deg/frame commanded, wheels and ground contact clean -> no slip).
W_GAIN = 2.05
START = (-1.55, -1.20, 90.0)   # corridor entrance, facing +Y (into the living room)

rootp = UsdGeom.Xform.Define(stage, "/World/Sweeper").GetPrim()
UsdPhysics.ArticulationRootAPI.Apply(rootp)

base = UsdGeom.Xform.Define(stage, "/World/Sweeper/Base").GetPrim()
UsdGeom.Xformable(base).AddTranslateOp().Set(Gf.Vec3d(START[0], START[1], 0.0))
UsdGeom.Xformable(base).AddRotateZOp().Set(START[2])
UsdPhysics.RigidBodyAPI.Apply(base)
UsdPhysics.MassAPI.Apply(base).CreateMassAttr(1.10)
# body collider = the round base disc
body_col = cyl("/World/Sweeper/Base/BodyCol", (0, 0, 0.052), BODY_R, 0.075, mat_robot)
UsdPhysics.CollisionAPI.Apply(body_col)
phys_material(body_col, 0.4, 0.3)
# decorative shell (no collider)
cyl("/World/Sweeper/Base/Bumper", (0, 0, 0.022), BODY_R + 0.006, 0.032, mat_robot_dark)
cyl("/World/Sweeper/Base/TopPlate", (0, 0, 0.088), BODY_R - 0.012, 0.012, mat_robot)
cyl("/World/Sweeper/Base/LidarBase", (0, 0, 0.105), 0.048, 0.022, mat_robot_dark)
cyl("/World/Sweeper/Base/LidarSpin", (0, 0, 0.125), 0.052, 0.018, mat_black)
box("/World/Sweeper/Base/LidarEye", (0.050, 0, 0.125), (0.012, 0.026, 0.010), mat_led)
box("/World/Sweeper/Base/CamHousing", (0.138, 0, 0.098), (0.040, 0.070, 0.034), mat_robot_dark)
cyl("/World/Sweeper/Base/CamLens", (0.176, 0, 0.098), 0.014, 0.006, mat_black, axis="X")
cyl("/World/Sweeper/Base/Brush", (0.130, -0.090, 0.008), 0.045, 0.014, mat_robot_dark)
cyl("/World/Sweeper/Base/LedRing", (0, 0, 0.083), BODY_R - 0.004, 0.004, mat_led)
# front passive caster (part of base body, low friction)
caster = sphere("/World/Sweeper/Base/Caster", (0.120, 0, 0.014), 0.014, mat_robot_dark)
UsdPhysics.CollisionAPI.Apply(caster)
phys_material(caster, 0.05, 0.04)

WHEELS = []
JOINTS = []
for side, sgn in (("L", 1), ("R", -1)):
    wp = UsdGeom.Xform.Define(stage, f"/World/Sweeper/Wheel{side}").GetPrim()
    UsdGeom.Xformable(wp).AddTranslateOp().Set(Gf.Vec3d(0.0, sgn * TRACK, WHEEL_R))
    UsdPhysics.RigidBodyAPI.Apply(wp)
    UsdPhysics.MassAPI.Apply(wp).CreateMassAttr(0.09)
    wc = cyl(f"/World/Sweeper/Wheel{side}/Tire", (0, 0, 0), WHEEL_R, 0.026, mat_black, axis="Y")
    UsdPhysics.CollisionAPI.Apply(wc)
    phys_material(wc, 1.6, 1.3)

    j = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Sweeper/Joint{side}")
    j.CreateBody0Rel().SetTargets([Sdf.Path("/World/Sweeper/Base")])
    j.CreateBody1Rel().SetTargets([Sdf.Path(f"/World/Sweeper/Wheel{side}")])
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, sgn * TRACK, WHEEL_R))
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    j.CreateAxisAttr("Y")
    drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    drv.CreateTypeAttr("force")
    drv.CreateStiffnessAttr(0.0)
    drv.CreateDampingAttr(900.0)
    drv.CreateMaxForceAttr(60.0)
    drv.CreateTargetVelocityAttr(0.0)
    JOINTS.append(j)
    WHEELS.append(wp)

DRIVES = [UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/World/Sweeper/JointL"), "angular"),
          UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/World/Sweeper/JointR"), "angular")]

# ---------------------------------------------------------------- camera + trail
def camera(path, focal, h_aperture=20.955):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.GetFocalLengthAttr().Set(focal)
    cam.GetHorizontalApertureAttr().Set(h_aperture)
    cam.GetVerticalApertureAttr().Set(h_aperture * 9.0 / 16.0)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 1000.0))
    return cam.GetPrim()


cam_main = camera("/World/Cameras/Main", 18.0)
mt = UsdGeom.Xformable(cam_main).AddTranslateOp()
mr = UsdGeom.Xformable(cam_main).AddRotateXYZOp()

curve = UsdGeom.BasisCurves.Define(stage, "/World/Trail")
curve.GetTypeAttr().Set(UsdGeom.Tokens.linear)
TRAIL_Z, TRAIL_W = 0.008, 0.12
curve.CreateWidthsAttr([TRAIL_W, TRAIL_W])
curve.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
curve.CreateCurveVertexCountsAttr([2])
curve.CreatePointsAttr([Gf.Vec3f(0, 0, TRAIL_Z), Gf.Vec3f(0.01, 0, TRAIL_Z)])
UsdShade.MaterialBindingAPI(curve.GetPrim()).Bind(mat_trail)

rp_main = rep.create.render_product(cam_main.GetPath(), (args.width, args.height))
from omni.replicator.core import AnnotatorRegistry  # noqa: E402
anno = AnnotatorRegistry.get_annotator("rgb")
anno.attach(rp_main)

# ---------------------------------------------------------------- physics + sensor
try:
    from omni.physx import get_physx_scene_query_interface  # noqa: E402
except Exception:
    get_physx_scene_query_interface = None
carb.settings.get_settings().set("/physics/fixedTimeStep", 1.0 / args.fps)
cdt = carb.settings.get_settings().get("/physics/fixedTimeStep")
timeline = omni.timeline.get_timeline_interface()
timeline.play()

BASE_PATH = "/World/Sweeper/Base"
N_RAYS = 121
FOV = math.radians(270.0)
RANGE_MAX = 3.5
SENSE_OFF = 0.20


def pose():
    # fresh cache each call: a cache built before physics stepped returns the authored pose
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(BASE_PATH))
    t = m.ExtractTranslation()
    q = m.ExtractRotationQuat()
    yaw = math.atan2(2 * (q.GetReal() * q.GetImaginary()[2] + q.GetImaginary()[0] * q.GetImaginary()[1]),
                     1 - 2 * (q.GetImaginary()[1] ** 2 + q.GetImaginary()[2] ** 2))
    return float(t[0]), float(t[1]), yaw


def _ray_box(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    box: tuple[float, float, float, float],
) -> float | None:
    """计算 2D 射线与轴对齐包围盒 (AABB) 的最近交点距离，无交点返回 None。"""
    xmin, xmax, ymin, ymax = box
    tn, tf = 0.0, RANGE_MAX
    for o, d, lo, hi in ((ox, dx, xmin, xmax), (oy, dy, ymin, ymax)):
        if abs(d) < 1e-9:
            if o < lo or o > hi:
                return None
            continue
        t1, t2 = (lo - o) / d, (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tn, tf = max(tn, t1), min(tf, t2)
        if tn > tf:
            return None
    return tn


def laser_scan_analytic(x: float, y: float, yaw: float) -> list[float]:
    """基于房间边界与家具 AABB 进行解析式 2D 激光测距。"""
    out = []
    for k in range(N_RAYS):
        a = yaw - FOV / 2 + FOV * k / (N_RAYS - 1)
        dx, dy = math.cos(a), math.sin(a)
        inf = 9.9
        wx = ((HALF - x) / dx) if dx > 1e-6 else (((-HALF - x) / dx) if dx < -1e-6 else inf)
        wy = ((HALF - y) / dy) if dy > 1e-6 else (((-HALF - y) / dy) if dy < -1e-6 else inf)
        best = min(wx, wy)
        for b in OBST:
            t = _ray_box(x, y, dx, dy, b)
            if t is not None:
                best = min(best, t)
        out.append(min(RANGE_MAX, max(0.02, best)))
    return out


# PhysX scene query on this stage answers hit=False for every ray (verified twice), so /scan
# is produced by an exact 2D analytic ray cast against the room walls + furniture AABBs.
USE_PHYSX = {"v": False}


def laser_scan(x, y, yaw):
    if USE_PHYSX["v"] is False or get_physx_scene_query_interface is None:
        return laser_scan_analytic(x, y, yaw)
    try:
        rq = get_physx_scene_query_interface()
        out = []
        for k in range(N_RAYS):
            a = yaw - FOV / 2 + FOV * k / (N_RAYS - 1)
            dx, dy = math.cos(a), math.sin(a)
            o = Gf.Vec3d(x + dx * SENSE_OFF, y + dy * SENSE_OFF, 0.09)
            hit = rq.raycast_closest(o, Gf.Vec3d(dx, dy, 0.0), RANGE_MAX)
            if not hit or not hit.get("hit"):
                out.append(RANGE_MAX)
                continue
            d = float(hit["distance"]) + SENSE_OFF
            if "Sweeper" in str(hit.get("collision", "")):
                d = RANGE_MAX
            out.append(min(RANGE_MAX, max(0.02, d)))
        USE_PHYSX["v"] = True
        return out
    except Exception as e:
        print(f"[sim] physx raycast unavailable ({e!r}) -> analytic 2D raycast", flush=True)
        USE_PHYSX["v"] = False
        return laser_scan_analytic(x, y, yaw)


def publish_stuff(x, y, yaw, v, w, ranges, sim_t):
    stamp = sim_stamp(sim_t)
    if ranges:
        s = LaserScan()
        s.header.stamp = stamp
        s.header.frame_id = "base_link"
        s.angle_min = -FOV / 2
        s.angle_max = FOV / 2
        s.angle_increment = FOV / (N_RAYS - 1)
        s.range_min, s.range_max = 0.02, RANGE_MAX
        s.ranges = ranges
        scan_pub.publish(s)
        CNT["scan_pub"] += 1

    o = Odometry()
    o.header.stamp = stamp
    o.header.frame_id = "odom"
    o.child_frame_id = "base_link"
    o.pose.pose.position.x = float(x)
    o.pose.pose.position.y = float(y)
    o.pose.pose.orientation.z = math.sin(yaw / 2)
    o.pose.pose.orientation.w = math.cos(yaw / 2)
    o.twist.twist.linear.x = float(v)
    o.twist.twist.angular.z = float(w)
    odom_pub.publish(o)
    CNT["odom_pub"] += 1

    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id = "odom"
    t.child_frame_id = "base_link"
    t.transform.translation.x = float(x)
    t.transform.translation.y = float(y)
    t.transform.rotation.z = math.sin(yaw / 2)
    t.transform.rotation.w = math.cos(yaw / 2)
    msg = TFMessage()
    msg.transforms = [t]
    tf_pub.publish(msg)
    CNT["tf_pub"] += 1


# ---------------------------------------------------------------- HUD
FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
FONT_S = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)


def map_overlay(d, im, x, y, yaw):
    """RViz-like panel: draws the occupancy grid / inflation / A* path published by process B."""
    st = MAPS["status"] or {}
    PW = 332
    left = im.width - PW - 34
    top = 26
    d.rectangle([left - 10, top - 8, left + PW + 10, top + PW + 50],
                fill=(6, 22, 20, 228), outline=(0, 235, 190, 255), width=2)
    d.text((left, top - 2), "2D OCCUPANCY GRID  +  A* PLAN", font=FONT_S, fill=(0, 235, 190, 255))
    g = MAPS["grid"]
    if g is not None:
        data, ox, oy, res = g
        rgb = np.zeros((data.shape[0], data.shape[1], 4), np.uint8)
        rgb[..., 0] = 108
        rgb[..., 1] = 112
        rgb[..., 2] = 112
        rgb[..., 3] = 255
        free = data == 0
        rgb[free] = (236, 238, 234, 255)
        occ = data >= 60
        rgb[occ] = (24, 24, 24, 255)
        c = MAPS["cost"]
        if c is not None and c.shape == data.shape:
            band = (c > 0) & (c < 100) & (~occ)
            rgb[band] = (252, 156, 150, 205)
        img = Image.fromarray(np.flipud(rgb), "RGBA").resize((PW, PW), Image.NEAREST)
        im.paste(img, (left, top + 16), img)
        hh, ww = data.shape

        def to_px(wx, wy):
            return (left + (wx - ox) / (res * ww) * PW,
                    top + 16 + (1.0 - (wy - oy) / (res * hh)) * PW)

        pl = MAPS["plan"]
        if len(pl) > 1:
            d.line([to_px(px_, py_) for (px_, py_) in pl], fill=(0, 255, 110, 255), width=3, joint="curve")
        names = st.get("names") or [f"G{k + 1}" for k in range(len(st.get("goals") or []))]
        for k, gxy in enumerate(st.get("goals") or []):
            gpx, gpy = to_px(gxy[0], gxy[1])
            cur = (k + 1) == st.get("goal")
            d.ellipse([gpx - 6, gpy - 6, gpx + 6, gpy + 6],
                      outline=(255, 60, 50, 255) if cur else (200, 90, 80, 200), width=3 if cur else 2)
            d.text((gpx + 8, gpy - 8), names[k] if k < len(names) else f"G{k + 1}", font=FONT_S,
                   fill=(255, 130, 110, 255) if cur else (190, 120, 110, 220))
        rpx, rpy = to_px(x, y)
        d.polygon([(rpx + 11 * math.cos(yaw), rpy - 11 * math.sin(yaw)),
                   (rpx + 7 * math.cos(yaw + 2.4), rpy - 7 * math.sin(yaw + 2.4)),
                   (rpx + 7 * math.cos(yaw - 2.4), rpy - 7 * math.sin(yaw - 2.4))],
                  fill=(0, 235, 190, 255))
        d.text((left, top + PW + 22),
               f"cov {st.get('coverage', 0):.0f}%   replans {st.get('replans', 0)}   A* {st.get('plan_ms', 0):.1f} ms",
               font=FONT_S, fill=(0, 235, 190, 255))
    else:
        d.text((left + 20, top + PW // 2), "waiting for /map ...", font=FONT_B, fill=(0, 235, 190, 255))


def hud(img, lines, footer, x, y, yaw, v, w, dist_total):
    im = Image.fromarray(img[:, :, :3])
    d = ImageDraw.Draw(im, "RGBA")
    st = MAPS["status"] or {}
    # top-left: raw topic echo
    d.rectangle([16, 16, 452, 16 + 26 * len(lines) + 12], fill=(6, 22, 20, 200),
                outline=(0, 235, 190, 200), width=2)
    for i, s in enumerate(lines):
        d.text((28, 24 + i * 26), s, font=FONT_B, fill=(235, 255, 250, 255))
    # bottom-left: navigation HUD
    nav_lines = [f"GOAL {st.get('goal', 1)}/{st.get('n', 4)}  {st.get('name', 'G1')}   dist {st.get('dist', 0):.2f} m",
                 f"state {st.get('state', 'IDLE')}   A* {st.get('plan_ms', 0):.1f} ms   replans {st.get('replans', 0)}",
                 f"/cmd_vel  v {v:+.2f} m/s   w {w:+.2f} rad/s",
                 f"/odom  x {x:+.2f}  y {y:+.2f}  mileage {dist_total:.2f} m"]
    bh = 26 * len(nav_lines) + 14
    d.rectangle([16, im.height - 48 - bh, 470, im.height - 48], fill=(6, 22, 20, 215),
                outline=(0, 235, 190, 255), width=2)
    for i, s in enumerate(nav_lines):
        d.text((28, im.height - 48 - bh + 8 + i * 26), s, font=FONT_B, fill=(235, 255, 250, 255))
    d.rectangle([0, im.height - 40, im.width, im.height], fill=(6, 22, 20, 190))
    d.text((18, im.height - 31), footer, font=FONT_S, fill=(0, 235, 190, 255))
    map_overlay(d, im, x, y, yaw)
    return np.asarray(im)


os.makedirs(os.path.join(args.out, "frames_main"), exist_ok=True)
trail = []
mode = "PHYSX_DIFF_DRIVE"
dist_total = 0.0
prev = pose()
min_port = [RANGE_MAX] * 3
cam_pos, cam_look = None, None

print(f"[sim] RUNNING pid={os.getpid()} frames={args.frames} out={args.out}", flush=True)
t_start = time.time()
records = []
reach_check_frame = 0
travelled = 0.0

for i in range(args.frames):
    drain_callbacks(
        lambda: rclpy.spin_once(node, timeout_sec=0.0),
        lambda: CNT["cb_seq"],
    )
    v_cmd, w_cmd = CMD["v"], CMD["w"]
    if args.selftest_speed:
        v_cmd, w_cmd = args.selftest_speed, 0.0
    elif CMD["stamp"] is None or (time.monotonic() - CMD["stamp"]) > 2.0:      # watchdog: no cmd -> stop
        v_cmd, w_cmd = 0.0, 0.0

    # diff drive inverse kinematics -> wheel angular velocity
    vl = v_cmd - w_cmd * TRACK
    vr = v_cmd + w_cmd * TRACK
    if mode == "PHYSX_DIFF_DRIVE":
        for drv, vv in zip(DRIVES, (vl, vr)):
            drv.GetTargetVelocityAttr().Set(math.degrees(vv / WHEEL_R * W_GAIN))
        try:
            rep.orchestrator.step(rt_subframes=1)
        except TypeError:
            rep.orchestrator.step()
    else:  # kinematic fallback: integrate from cmd (keeps the 20 s loop alive)
        x, y, yaw = prev
        x += v_cmd * math.cos(yaw) * cdt
        y += v_cmd * math.sin(yaw) * cdt
        yaw += w_cmd * cdt
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(BASE_PATH))
        ops = xf.GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(x, y, 0.0))
        rot = ops[1]
        if rot.GetOpType() == UsdGeom.XformOp.TypeOrient:      # quat op, NOT a float op
            rot.Set(Gf.Quatf(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
        else:
            rot.Set(math.degrees(yaw))
        try:
            rep.orchestrator.step(rt_subframes=1)
        except TypeError:
            rep.orchestrator.step()

    x, y, yaw = pose()
    if os.environ.get("SWEEPER_DEBUG") and i in (2, 12, 24, 40):
        XD = UsdGeom.XformCache(Usd.TimeCode.Default())
        wl = XD.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Sweeper/WheelL")).ExtractTranslation()
        wq = XD.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Sweeper/WheelL")).ExtractRotationQuat()
        wa = math.degrees(2 * math.atan2(wq.GetImaginary()[1], wq.GetReal()))
        bl = XD.GetLocalToWorldTransform(stage.GetPrimAtPath(BASE_PATH)).ExtractTranslation()
        print(f"[dbg] i={i} base={tuple(round(v,3) for v in bl)} wheelL={tuple(round(v,3) for v in wl)} "
              f"wheel_rot_deg={wa:.1f} drive_tv={DRIVES[0].GetTargetVelocityAttr().Get():.1f} "
              f"t_tl={omni.timeline.get_timeline_interface().get_current_time():.3f}",
              flush=True)
    step_d = math.hypot(x - prev[0], y - prev[1])
    travelled += step_d
    dist_total += step_d
    prev = (x, y, yaw)

    # fallback detection: physics produced no motion at all (relaxed trigger so a slow
    # startup burst of zero-cmd frames cannot fire it)
    reach_check_frame += 1
    if mode == "PHYSX_DIFF_DRIVE" and reach_check_frame > int(3.2 * args.fps) and travelled < 0.05:
        mode = "KINEMATIC_FALLBACK"
        print("[sim] WARN physics drive produced no motion -> switching to kinematic fallback", flush=True)
        UsdPhysics.RigidBodyAPI.Get(stage, BASE_PATH).CreateKinematicEnabledAttr(True)

    ranges = laser_scan(x, y, yaw)
    publish_stuff(x, y, yaw, v_cmd, w_cmd, ranges, i / args.fps)
    if ranges:
        min_port = [min(ranges[: N_RAYS // 2 - 20]), min(ranges[N_RAYS // 2 - 20: N_RAYS // 2 + 20]),
                    min(ranges[N_RAYS // 2 + 20:])]

    # trail
    trail.append(Gf.Vec3f(x, y, TRAIL_Z))
    if len(trail) > 1:
        curve.GetPointsAttr().Set(trail)
        curve.GetWidthsAttr().Set([TRAIL_W] * len(trail))
        curve.GetCurveVertexCountsAttr().Set([len(trail)])

    # camera: fixed world-azimuth aerial gimbal, EMA smoothed (no yaw following, no cut-aways)
    CAM_Z, CAM_DY, CAM_ALPHA = 2.85, -2.6, 0.06
    tgt = Gf.Vec3d(max(-2.8, min(2.8, x)), max(-3.4, min(1.5, y + CAM_DY)), CAM_Z)
    look = Gf.Vec3d(x, y, 0.15)
    if cam_pos is None:
        cam_pos = [tgt[0], tgt[1], tgt[2]]
        cam_look = [look[0], look[1], look[2]]
    else:
        for k in range(3):
            cam_pos[k] += CAM_ALPHA * (tgt[k] - cam_pos[k])
            cam_look[k] += CAM_ALPHA * (look[k] - cam_look[k])
    tgt = Gf.Vec3d(cam_pos[0], cam_pos[1], cam_pos[2])
    look = Gf.Vec3d(cam_look[0], cam_look[1], cam_look[2])
    f = look - tgt
    fl = np.linalg.norm([f[0], f[1], f[2]]) + 1e-9
    pitch = math.degrees(math.acos(max(-1.0, min(1.0, -f[2] / fl))))
    yawc = math.degrees(math.atan2(-f[0] / fl, f[1] / fl))
    mt.Set(tgt)
    mr.Set(Gf.Vec3f(pitch, 0.0, yawc))

    frame = anno.get_data()
    lines = [f"/scan  front {min_port[1]:.2f} m  L {min_port[0]:.2f}  R {min_port[2]:.2f}",
             f"/odom  x {x:+.2f}  y {y:+.2f}  yaw {math.degrees(yaw):+.0f} deg",
             f"mode {mode}   frames {i+1}/{args.frames}"]
    footer = ("ROS2 nav loop  |  /scan /odom -> occupancy map -> A* /plan -> /cmd_vel -> PhysX diff drive  |  "
              f"ROS_DOMAIN_ID 77  |  t {i/args.fps:.2f}s")
    out = hud(frame, lines, footer, x, y, yaw, v_cmd, w_cmd, dist_total)
    Image.fromarray(out).save(os.path.join(args.out, "frames_main", f"{i:06d}.png"))

    records.append({"i": i, "x": round(x, 3), "y": round(y, 3), "yaw": round(math.degrees(yaw), 2),
                    "v_cmd": round(v_cmd, 3), "w_cmd": round(w_cmd, 3), "min_front": round(min_port[1], 3),
                    "cmd_recv": CNT["cmd_recv"],
                    "goal": (MAPS["status"] or {}).get("goal"), "state": (MAPS["status"] or {}).get("state")})
    if i % 30 == 0:
        print(f"[sim] {i}/{args.frames} x={x:.2f} y={y:.2f} yaw={math.degrees(yaw):.0f} "
              f"v={v_cmd:.2f} cmd_rx={CNT['cmd_recv']} front={min_port[1]:.2f}", flush=True)

# ---------------------------------------------------------------- stats
stats = {"frames": args.frames, "fps": args.fps, "mode": mode,
         "sim_wall_s": round(time.time() - t_start, 2),
         "distance_m": round(dist_total, 3),
         "cmd_recv": CNT["cmd_recv"], "scan_pub": CNT["scan_pub"],
         "odom_pub": CNT["odom_pub"], "tf_pub": CNT["tf_pub"],
         "scan_hz": round(CNT["scan_pub"] / max(1e-6, (time.time() - t_start)), 2),
         "odom_hz": round(CNT["odom_pub"] / max(1e-6, (time.time() - t_start)), 2),
         "cmd_hz": round(CNT["cmd_recv"] / max(1e-6, (time.time() - t_start)), 2),
         "final_pose": records[-1] if records else None}
with open(os.path.join(args.out, "sim_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)
print("[sim] STATS " + json.dumps(stats), flush=True)
node.destroy_node()
rclpy.shutdown()
print("[sim] done", flush=True)
sim_app.close()
