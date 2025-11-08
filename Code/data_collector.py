# -- coding: utf-8 --
# Final/Data_Weather/data_collector_strong.py — CARLA 0.10.0 (UE5.5)
# Mine_01 + Mining Truck + Only mining NPCs + Save RGB
# Depth-aware + Mask-aware Weather via OpenCV
# Adds:
#  ❄ Snow accumulation (ground + vehicles + cargo)
#  💦 Rain wheel splashes + body wet sheen + vehicle streaks + screen rain
#  🌪 Depth-aware Dust + dust accumulation on vehicles
#  🧍 Optional pedestrians
#  📦 Synthetic cargo (dirt/rubble) in dump bed with weather interactions
#  ☀ Shadow suppression for non-sunny classes

import carla, cv2, numpy as np, time, os, random, math, json

# ================== General Settings ==================
CLASS_NAME         = "DustyDry"     # SunnyDry / SunnyWet / RainyWet / SnowyIcy / DustyDry
MAP_NAME           = "Mine_01"
CAPTURE_FPS        = 8
MAX_IMAGES         = 300
SHOW_PREVIEW       = True
SAVE_ONLY_MOVED    = True
DIFF_THR           = 3.5
NUM_NPC_MINERS     = 8
MAX_SPAWN_TRIES    = 40

USE_SEG_MASK       = True           # Segmentation mask (sky/road/vehicle)
USE_DEPTH          = True           # Depth (for fog/dust/snow)
MAX_DEPTH_M        = 110.0
RAIN_WIND_DEG      = -22
SNOW_WIND_DEG      = -12
LENS_DROPS         = True           # Light Lens Drops (in addition to screen_rain)
LIGHTNING_FLASH    = False

# Output
OUTPUT_FORMAT      = "png"
JPEG_QUALITY       = 95

# Segmentation IDs
SKY_ID             = 13
ROAD_IDS           = {6, 7, 8, 14}
VEHICLE_ID         = 10

# =============== Tuned Intensities ===============
WET_INTENSITY_BASE     = 0.80
PUDDLE_STRENGTH_BASE   = 0.42
PUDDLE_STREAK_BASE     = 24

RAIN_STREAKS_BASE      = 1300
RAIN_LENGTH_BASE       = (16, 34)
RAIN_THICK_BASE        = (1, 2)
RAIN_ALPHA_BASE        = 0.34
RAIN_FOG_T90_BASE      = 0.66
RAIN_DESAT             = 0.90
RAIN_V_GAIN            = 0.96

SNOW_FLAKES_BASE       = 2000
SNOW_SIZE_BASE         = (2, 6)
SNOW_FOG_T90_BASE      = 0.58
SNOW_DESAT             = 0.85
SNOW_V_GAIN            = 0.96
SNOW_ACC_ALPHA         = 0.28     # Ground
SNOW_ACC_ALPHA_BODY    = 0.22     # Vehicle Body
SNOW_ACC_ALPHA_CARGO   = 0.25     # On Cargo

DUST_T90_BASE          = 0.50
DUST_WARMTH_BASE       = 0.26
DUST_BLUE_DROP_BASE    = 0.22
DUST_DESAT             = 0.80
DUST_V_GAIN            = 0.90
DUST_HAZE_ALPHA_BASE   = 0.30
DUST_GRAINS_ALPHA      = 0.02
DUST_ACC_ALPHA_BODY    = 0.18     # Dust settling on vehicle body

# =============== Relative jitter ===============
JITTER = {
    "wet_intensity": 0.10,
    "puddle_strength": 0.12,
    "puddle_streak": 0.12,
    "rain_streaks": 0.12,
    "rain_alpha": 0.10,
    "fog_t90": 0.08,
    "snow_flakes": 0.12,
    "dust_haze": 0.12,
    "dust_warmth": 0.10,
    "dust_blue": 0.10,
}

# =============== Camera/Lighting Variation ===============
FOV_BASE          = 95
FOV_JITTER_DEG    = 4
CAM_JITTER_POS    = (0.25, 0.25, 0.25)
CAM_JITTER_PYR    = (1.5, 0.0, 1.5)
GAMMA_RANGE       = (0.95, 1.08)
VIGNETTE_STRENGTH = (0.0, 0.12)

# =============== On-screen/on-lens effect ===============
SCREEN_RAIN_DENSITY = 380     # Number of streaks/drops (global, before mask limiting)
SCREEN_RAIN_ALPHA   = 0.10    # Blend Intensity
SCREEN_SNOW_DENSITY = 300     # Snow Spots on Lens
SCREEN_SNOW_ALPHA   = 0.10
SCREEN_COVER_MAX    = 0.10    # Maximum coverage 10% so view isn’t blocked

# =============== Pedestrians ===============
SPAWN_PEDESTRIANS   = True
NUM_PEDESTRIANS     = 6
PEDESTRIAN_SEED     = 1337

# =============== Synthetic cargo inside dump bed ===============
ENABLE_CARGO        = True     # To make scene more realistic
CARGO_TONE          = (110, 120, 130)  # Base BGR of dirt/rubble
CARGO_VARIANCE      = 35
CARGO_ALPHA         = 0.55     # Cargo visibility
CARGO_WET_GAIN      = 0.92     # Rain → slightly darker
CARGO_GLOSS_ALPHA   = 0.08     # Soft gloss in rain
CARGO_PUDDLE_ALPHA  = 0.10     # Small bright puddles on cargo
CARGO_SNOW_ALPHA    = SNOW_ACC_ALPHA_CARGO

# =============== Seed and save path ===============
seed = int(time.time()) % 1_000_000
random.seed(seed); np.random.seed(seed)

HERE = os.path.dirname(os.path.abspath(__file__))
SAVE_ROOT = os.path.join(HERE, CLASS_NAME)
os.makedirs(SAVE_ROOT, exist_ok=True)

with open(os.path.join(SAVE_ROOT, "run_config.json"), "w", encoding="utf-8") as f:
    json.dump({
        "seed": seed,
        "class": CLASS_NAME,
        "map": MAP_NAME,
        "jitter": JITTER,
        "camera_jitter": {
            "fov_base": FOV_BASE, "fov_jitter": FOV_JITTER_DEG,
            "pos": CAM_JITTER_POS, "pyr": CAM_JITTER_PYR
        },
        "screen_cover_max": SCREEN_COVER_MAX,
        "cargo_enabled": ENABLE_CARGO,
        "pedestrians": {"enabled": SPAWN_PEDESTRIANS, "num": NUM_PEDESTRIANS}
    }, f, ensure_ascii=False, indent=2)

# ================== Connect to CARLA ==================
client = carla.Client("127.0.0.1", 2000); client.set_timeout(10.0)
try:
    world = client.load_world(MAP_NAME)
except RuntimeError:
    world = client.get_world()
time.sleep(0.3)

s = world.get_settings()
if not s.synchronous_mode:
    s.synchronous_mode   = True
    s.fixed_delta_seconds = 1.0/20.0
    world.apply_settings(s)

def safe_destroy(a):
    try:
        if a: a.destroy()
    except: pass

for sen in world.get_actors().filter("sensor"): safe_destroy(sen)

actors_to_clean = []
bp = world.get_blueprint_library()

# ================== EGO: Dump truck==================
EGO_BP = "vehicle.miningtruck.miningtruck"
ego_bp = bp.find(EGO_BP)
spawns = world.get_map().get_spawn_points()
random.shuffle(spawns)

ego = None
for _ in range(MAX_SPAWN_TRIES):
    tf = random.choice(spawns) if spawns else carla.Transform()
    ego = world.try_spawn_actor(ego_bp, tf)
    if ego: break
if not ego: raise RuntimeError("Cannot spawn EGO mining truck.")
actors_to_clean.append(ego)

tm = client.get_trafficmanager(8000)
tm.set_synchronous_mode(True)
ego.set_autopilot(True, tm.get_port())

# ================== Mining NPCs==================
npc_list = []
while len(npc_list) < NUM_NPC_MINERS:
    a = world.try_spawn_actor(ego_bp, random.choice(spawns))
    if a and a.id != ego.id:
        npc_list.append(a); actors_to_clean.append(a)
        a.set_autopilot(True, tm.get_port())

# ================== Pedestrians (optional) ==================
walker_list = []
if SPAWN_PEDESTRIANS:
    try:
        random.seed(PEDESTRIAN_SEED)
        walker_bps = [x for x in bp.filter('walker.pedestrian.*')]
        ctrl_bp = bp.find('controller.ai.walker')
        for _ in range(NUM_PEDESTRIANS):
            wp = random.choice(spawns).location
            tf = carla.Transform(carla.Location(wp.x, wp.y, wp.z+1.0), carla.Rotation())
            wb = random.choice(walker_bps)
            walker = world.try_spawn_actor(wb, tf)
            if walker:
                controller = world.spawn_actor(ctrl_bp, carla.Transform(), walker)
                controller.start()
                controller.go_to_location(world.get_random_location_from_navigation())
                controller.set_max_speed(np.random.uniform(0.8, 1.5))
                walker_list += [walker, controller]
        actors_to_clean += walker_list
    except Exception:
        # If unavailable/failed, skip
        pass

print(f"[INFO] EGO + {len(npc_list)} mining NPCs ready. Pedestrians: {len(walker_list)//2}")

# ================== Camera Sensors ==================
W, H = 1920, 1080
FOV = FOV_BASE + np.random.uniform(-FOV_JITTER_DEG, FOV_JITTER_DEG)

base_cam_loc = carla.Location(x=5.0, y=0.0, z=4.9)
base_cam_rot = carla.Rotation(pitch=-6.0, yaw=0.0, roll=0.0)
def jitter_cam_tf():
    jx = np.random.uniform(-CAM_JITTER_POS[0], CAM_JITTER_POS[0])
    jy = np.random.uniform(-CAM_JITTER_POS[1], CAM_JITTER_POS[1])
    jz = np.random.uniform(-CAM_JITTER_POS[2], CAM_JITTER_POS[2])
    jp = base_cam_rot.pitch + np.random.uniform(-CAM_JITTER_PYR[0], CAM_JITTER_PYR[0])
    jyaw = base_cam_rot.yaw + np.random.uniform(-CAM_JITTER_PYR[1], CAM_JITTER_PYR[1])
    jr = base_cam_rot.roll + np.random.uniform(-CAM_JITTER_PYR[2], CAM_JITTER_PYR[2])
    return carla.Transform(
        carla.Location(x=base_cam_loc.x + jx, y=base_cam_loc.y + jy, z=base_cam_loc.z + jz),
        carla.Rotation(pitch=jp, yaw=jyaw, roll=jr)
    )

cam_tf = jitter_cam_tf()

# RGB
cam_bp = bp.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", str(W))
cam_bp.set_attribute("image_size_y", str(H))
cam_bp.set_attribute("fov", str(FOV))
cam_bp.set_attribute("sensor_tick", str(1.0/CAPTURE_FPS))
camera = world.spawn_actor(cam_bp, cam_tf, attach_to=ego)
actors_to_clean.append(camera)

# SEG
seg_mask = None
seg_channel_index = None
if USE_SEG_MASK:
    seg_bp = bp.find("sensor.camera.semantic_segmentation")
    seg_bp.set_attribute("image_size_x", str(W))
    seg_bp.set_attribute("image_size_y", str(H))
    seg_bp.set_attribute("fov", str(FOV))
    seg_bp.set_attribute("sensor_tick", str(1.0/CAPTURE_FPS))
    seg_cam = world.spawn_actor(seg_bp, cam_tf, attach_to=ego)
    actors_to_clean.append(seg_cam)

# DEPTH
depth_m = None
if USE_DEPTH:
    depth_bp = bp.find("sensor.camera.depth")
    depth_bp.set_attribute("image_size_x", str(W))
    depth_bp.set_attribute("image_size_y", str(H))
    depth_bp.set_attribute("fov", str(FOV))
    depth_bp.set_attribute("sensor_tick", str(1.0/CAPTURE_FPS))
    depth_cam = world.spawn_actor(depth_bp, cam_tf, attach_to=ego)
    actors_to_clean.append(depth_cam)

# ================== Callbacks ==================
def carla_image_to_bgr(image: carla.Image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    return arr[:, :, :3].copy()

def seg_to_ids(image: carla.Image):
    global seg_channel_index
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    if seg_channel_index is None:
        r = arr[:,:,2]; b = arr[:,:,0]
        ur = np.unique(r)[:64].size; ub = np.unique(b)[:64].size
        seg_channel_index = 2 if ur >= ub else 0
        print(f"[SEG] using channel index {seg_channel_index} (R=2, B=0)")
    return arr[:,:,seg_channel_index].copy()

def depth_raw_to_m(image: carla.Image, max_depth_m=MAX_DEPTH_M):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    r = arr[:,:,2].astype(np.float32)
    g = arr[:,:,1].astype(np.float32)
    b = arr[:,:,0].astype(np.float32)
    normalized = (r + g*256.0 + b*(256.0*2)) / ((256.0*3) - 1.0)
    depth = normalized * max_depth_m
    return np.clip(depth, 0, max_depth_m)

if USE_SEG_MASK:
    def on_seg(image):
        global seg_mask
        seg_mask = seg_to_ids(image)
    seg_cam.listen(on_seg)

if USE_DEPTH:
    def on_depth(image):
        global depth_m
        depth_m = depth_raw_to_m(image)
    depth_cam.listen(on_depth)

# ================== Tools and Effects ==================
def rand_jitter(base, key, min_val=None, max_val=None):
    scale = JITTER.get(key, 0.0)
    val = base * (1.0 + np.random.uniform(-scale, scale))
    if min_val is not None: val = max(min_val, val)
    if max_val is not None: val = min(max_val, val)
    return val

def variance_of_laplacian(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def exp_fog_blend_adaptive(img, depth, target_T90=0.6, fog_color=(235,235,240)):
    if depth is None: return img
    d = depth.astype(np.float32)
    p90 = np.percentile(d, 90)
    if p90 < 1e-3: return img
    beta = float(-np.log(max(1e-3, min(0.99, target_T90))) / p90)
    T = np.exp(-beta * d).astype(np.float32)
    fog = np.full_like(img, fog_color, dtype=np.float32)
    out = img.astype(np.float32) * T[...,None] + fog * (1.0 - T[...,None])
    return np.clip(out, 0, 255).astype(np.uint8)

def perlin_noise(h, w, scale=80):
    rnd = np.random.RandomState(np.random.randint(1, 1_000_000))
    g1 = cv2.GaussianBlur(rnd.rand(h, w).astype(np.float32), (0,0), scale/6)
    g2 = cv2.GaussianBlur(rnd.rand(h, w).astype(np.float32), (0,0), scale/4)
    g3 = cv2.GaussianBlur(rnd.rand(h, w).astype(np.float32), (0,0), scale/3)
    n = (g1 + 0.6*g2 + 0.3*g3)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    return n

def vignette(img, strength):
    if strength <= 0: return img
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    cy, cx = h/2, w/2
    ry, rx = h/2, w/2
    mask = ((x-cx)**2/(rx**2) + (y-cy)**2/(ry**2))
    mask = cv2.normalize(mask, None, 0, 1, cv2.NORM_MINMAX)
    mask = (1 - strength*mask).clip(0, 1)
    return (img.astype(np.float32) * mask[...,None]).clip(0,255).astype(np.uint8)

def gamma_jitter(img, gmin, gmax):
    g = np.random.uniform(gmin, gmax)
    if abs(g-1.0) < 1e-3: return img
    inv = 1.0/g
    lut = (np.linspace(0,1,256)**inv * 255).astype(np.uint8)
    return cv2.LUT(img, lut)

def motion_blur(img, max_k=5, p=0.12):
    if np.random.rand() > p: return img
    k = (np.random.randint(3, max_k+1) | 1)
    angle = np.random.uniform(-20, 20)
    kernel = np.zeros((k, k), np.float32)
    kernel[k//2, :] = 1.0/k
    M = cv2.getRotationMatrix2D((k/2, k/2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    return cv2.filter2D(img, -1, kernel)

def sensor_noise(img, sigma=5, p=0.10):
    if np.random.rand() > p: return img
    noise = np.random.randn(*img.shape).astype(np.float32) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

# -------- Helper masks --------
def get_masks(seg_ids):
    sky = road = veh = None
    if seg_ids is not None:
        sky  = (seg_ids == SKY_ID).astype(np.uint8)*255
        road = np.zeros_like(seg_ids, np.uint8)
        for r in ROAD_IDS: road |= (seg_ids == r).astype(np.uint8)*255
        veh  = (seg_ids == VEHICLE_ID).astype(np.uint8)*255
    return sky, road, veh

def vehicle_mask(seg_ids):
    if seg_ids is None: return None
    return (seg_ids == VEHICLE_ID).astype(np.uint8)*255

# -------- Rain effects on ground/body/screen --------
def wet_road(img, road_mask, intensity=0.6):
    out = img.copy()
    if road_mask is None:
        road_mask = np.ones(img.shape[:2], np.uint8)*255
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.addWeighted(l, 1.0, (255-l), 0.08*intensity, 0)
    lab = cv2.merge([l,a,b]); out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    sharp = cv2.addWeighted(out, 1.25, cv2.GaussianBlur(out,(0,0), 3), -0.25, 0)
    mask3 = cv2.cvtColor(road_mask, cv2.COLOR_GRAY2BGR)/255.0
    out = (out*(1-mask3) + sharp*mask3).astype(np.uint8)
    return out

def wet_specular_puddles(img, road_mask, dir_deg=0, puddle_strength=0.35, streak_len=18):
    if road_mask is None: return img
    out = img.copy().astype(np.float32)
    h, w = out.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)/255.0
    base = cv2.normalize(gray, None, 0.0, 1.0, cv2.NORM_MINMAX)
    n = perlin_noise(h, w, scale=110)
    puddles = (n > 0.62).astype(np.float32) * base
    kx = int(max(3, streak_len*np.cos(np.deg2rad(dir_deg))))
    ky = int(max(1, streak_len*abs(np.sin(np.deg2rad(dir_deg)))))
    kx = kx if kx%2==1 else kx+1
    ky = ky if ky%2==1 else ky+1
    streak = cv2.GaussianBlur(puddles, (max(1,kx), max(1,ky)), 0)
    streak = cv2.normalize(streak, None, 0.0, 1.0, cv2.NORM_MINMAX)
    spec = (0.25*base + 0.75*streak) * puddle_strength
    spec_bgr = np.dstack([spec, spec, spec])
    m3 = (cv2.cvtColor(road_mask, cv2.COLOR_GRAY2BGR)/255.0)
    out = out*(1.0 - m3*spec_bgr) + (out + 255.0*spec_bgr)*m3*0.55
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

def add_rain(img, sky_mask=None, streaks=900, length=(12,28), thickness=(1,2), angle=RAIN_WIND_DEG, alpha=0.32, blur=7):
    h, w = img.shape[:2]
    rain = np.zeros_like(img)
    density_boost = 1.7 if sky_mask is not None else 1.0
    N = int(streaks * density_boost)
    for _ in range(N):
        x = np.random.randint(0, w); y = np.random.randint(0, h)
        if sky_mask is not None and sky_mask[y, x] == 0 and np.random.rand() < 0.5:
            continue
        l = np.random.randint(length[0], length[1])
        t = np.random.randint(thickness[0], thickness[1])
        x2 = int(x + l*np.cos(np.deg2rad(angle)))
        y2 = int(y + l*np.sin(np.deg2rad(angle)))
        cv2.line(rain, (x, y), (x2, y2), (255, 255, 255), t)
    rain = cv2.blur(rain, (blur, blur))
    out = cv2.addWeighted(img, 1.0, rain, alpha, 0)
    return cv2.convertScaleAbs(out, alpha=0.95, beta=-10)

def lens_raindrops(img, count=80):
    h, w = img.shape[:2]
    overlay = img.copy()
    for _ in range(count):
        x = np.random.randint(0, w); y = np.random.randint(0,  h)
        r = np.random.randint(6,18)
        cv2.circle(overlay, (x,y), r, (255,255,255), 1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (x,y), int(r*0.7), (255,255,255), 1, lineType=cv2.LINE_AA)
    return cv2.addWeighted(img, 1.0, cv2.GaussianBlur(overlay,(0,0), 1.2), 0.10, 0)

def screen_rain(img, density=SCREEN_RAIN_DENSITY, alpha=SCREEN_RAIN_ALPHA, angle=RAIN_WIND_DEG, cover_max=SCREEN_COVER_MAX):
    """ Streaks/drops on lens with coverage cap """
    h, w = img.shape[:2]
    overlay = np.zeros_like(img)
    mask = np.zeros((h,w), np.uint8)
    N = density
    for _ in range(N):
        x = np.random.randint(0, w); y = np.random.randint(0, h)
        l = np.random.randint(10, 28)
        t = np.random.randint(1, 2)
        x2 = int(x + l*np.cos(np.deg2rad(angle + np.random.uniform(-5,5))))
        y2 = int(y + l*np.sin(np.deg2rad(angle + np.random.uniform(-5,5))))
        cv2.line(overlay, (x,y), (x2,y2), (255,255,255), t, lineType=cv2.LINE_AA)
        cv2.line(mask,    (x,y), (x2,y2), 255,              t, lineType=cv2.LINE_AA)
    # Limit coverage
    cover = (mask>0).mean()
    if cover > cover_max:
        scale = cover_max / max(cover,1e-6)
        alpha *= scale
    overlay = cv2.GaussianBlur(overlay, (0,0), 1.2)
    out = cv2.addWeighted(img, 1.0, overlay, alpha, 0)
    return out

def screen_snow(img, density=SCREEN_SNOW_DENSITY, alpha=SCREEN_SNOW_ALPHA, cover_max=SCREEN_COVER_MAX):
    h, w = img.shape[:2]
    overlay = np.zeros_like(img)
    mask = np.zeros((h,w), np.uint8)
    for _ in range(density):
        x = np.random.randint(0, w); y = np.random.randint(0, h)
        r = np.random.randint(2,5)
        cv2.circle(overlay, (x,y), r, (255,255,255), -1, lineType=cv2.LINE_AA)
        cv2.circle(mask, (x,y), r, 255, -1)
    cover = (mask>0).mean()
    if cover > cover_max:
        alpha *= (cover_max / max(cover,1e-6))
    overlay = cv2.GaussianBlur(overlay, (0,0), 1.2)
    out = cv2.addWeighted(img, 1.0, overlay, alpha, 0)
    return out

# --- Wheel water spray ---
def rain_wheel_splats(img, seg_ids, density=140, max_r=8):
    if seg_ids is None: return img
    veh = (seg_ids == VEHICLE_ID).astype(np.uint8)
    road = np.zeros_like(seg_ids, np.uint8)
    for r in ROAD_IDS: road |= (seg_ids == r).astype(np.uint8)
    near = cv2.dilate(veh, np.ones((9,9), np.uint8), iterations=1)
    near_road = cv2.bitwise_and(near, road)
    ys, xs = np.where(near_road > 0)
    if len(xs) == 0: return img
    overlay = img.copy().astype(np.float32)
    for _ in range(density):
        i = np.random.randint(0, len(xs))
        x, y = int(xs[i]), int(ys[i] + np.random.randint(-12, 12))
        r = np.random.randint(3, max_r)
        cv2.circle(overlay, (x,y), r, (255,255,255), -1, lineType=cv2.LINE_AA)
    mask = cv2.cvtColor(cv2.GaussianBlur(near_road, (0,0), 3), cv2.COLOR_GRAY2BGR).astype(np.float32)/255.0
    out = np.clip(img.astype(np.float32)*(1-mask*0.12) + overlay*mask*0.12, 0, 255).astype(np.uint8)
    return out

def rain_wheel_spray(img, seg_ids, angle=RAIN_WIND_DEG, strength=0.28):
    if seg_ids is None: return img
    veh = (seg_ids == VEHICLE_ID).astype(np.uint8)
    if cv2.countNonZero(veh) == 0: return img
    kernel = np.ones((15,15), np.uint8)
    halo = cv2.dilate(veh, kernel, iterations=1)
    halo = cv2.GaussianBlur(halo.astype(np.float32), (0,0), 7)
    dx = int(12*np.cos(np.deg2rad(angle))); dy = int(6*np.sin(np.deg2rad(angle)))
    halo = cv2.warpAffine(halo, np.float32([[1,0,dx],[0,1,dy]]), (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    halo = cv2.normalize(halo, None, 0.0, 1.0, cv2.NORM_MINMAX)
    fog = np.full_like(img, (235,235,235), dtype=np.float32)
    return np.clip(img.astype(np.float32) * (1 - halo[...,None]*strength) + fog * (halo[...,None]*strength), 0, 255).astype(np.uint8)       # Taghir


# --- Rain effect on vehicle body ---
def body_wet_sheen(img, seg_ids, strength=0.20):
    if seg_ids is None or strength <= 0: return img
    veh = vehicle_mask(seg_ids)
    if cv2.countNonZero(veh) == 0: return img
    blur = cv2.GaussianBlur(img, (0,0), 2.0)
    glossy = cv2.addWeighted(img, 1.0 + 0.8*strength, blur, -0.8*strength, 0)
    mask3 = cv2.cvtColor(cv2.GaussianBlur(veh,(0,0),1.5), cv2.COLOR_GRAY2BGR)/255.0
    out = np.clip(img*(1-mask3*strength) + glossy*(mask3*strength), 0,255).astype(np.uint8)
    return out

def body_rain_streaks(img, seg_ids, angle=RAIN_WIND_DEG, density=420, length=(8,22), thickness=(1,2), alpha=0.12):
    if seg_ids is None or alpha <= 0: return img
    veh = vehicle_mask(seg_ids)
    if cv2.countNonZero(veh) == 0: return img
    h,w = img.shape[:2]
    overlay = np.zeros_like(img)
    ys, xs = np.where(veh>0)
    if len(xs)==0: return img
    N = min(density, len(xs))
    for _ in range(N):
        i = np.random.randint(0, len(xs))
        x0, y0 = int(xs[i]), int(ys[i])
        l = np.random.randint(length[0], length[1])
        t = np.random.randint(thickness[0], thickness[1])
        x1 = int(x0 + l*np.cos(np.deg2rad(angle)))
        y1 = int(y0 + l*np.sin(np.deg2rad(angle)))
        cv2.line(overlay, (x0,y0), (x1,y1), (255,255,255), t, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (0,0), 1.2)
    mask3 = cv2.cvtColor(veh, cv2.COLOR_GRAY2BGR)/255.0
    out = cv2.addWeighted(img, 1.0, (overlay*mask3).astype(np.uint8), alpha, 0)
    return out

def body_edge_wet_highlights(img, seg_ids, alpha=0.08):
    if seg_ids is None or alpha <= 0: return img
    veh = vehicle_mask(seg_ids)
    if cv2.countNonZero(veh) == 0: return img
    edges = cv2.Canny(veh, 50, 150)
    edges = cv2.dilate(edges, np.ones((3,3),np.uint8), iterations=1)
    edges = cv2.GaussianBlur(edges, (0,0), 1.0)
    edges3 = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)/255.0
    highlight = (np.ones_like(img)*255).astype(np.float32)
    out = np.clip(img.astype(np.float32)*(1-edges3*alpha) + highlight*edges3*alpha, 0,255).astype(np.uint8)
    return out

# ---------------- Snow: falling + accumulation on ground/body/cargo ----------------
def add_snow(img, depth=None, flakes=1400, size=(2,5), blur=3, dir_deg=SNOW_WIND_DEG):
    h, w = img.shape[:2]
    snow = np.zeros_like(img)
    for _ in range(flakes):
        x = np.random.randint(0, w); y = np.random.randint(0, h)
        r = np.random.randint(size[0], size[1])
        x2 = int(x + r*np.cos(np.deg2rad(dir_deg))); y2 = int(y + r*np.sin(np.deg2rad(dir_deg)))
        cv2.circle(snow, (x2, y2), r, (255,255,255), -1)
    snow = cv2.GaussianBlur(snow, (blur|1, blur|1), 0)
    out = cv2.addWeighted(img, 0.88, snow, 0.12, 0)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[...,1] *= SNOW_DESAT
    hsv[...,2] *= SNOW_V_GAIN
    out = cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if depth is not None:
        out = exp_fog_blend_adaptive(out, depth, target_T90=SNOW_FOG_T90_BASE, fog_color=(240,240,245))
    return out

def snow_accumulate_ground(img, seg_ids, alpha=SNOW_ACC_ALPHA):
    if seg_ids is None or alpha <= 0: return img
    road = np.zeros_like(seg_ids, np.uint8)
    for r in ROAD_IDS: road |= (seg_ids == r).astype(np.uint8)
    mask = cv2.GaussianBlur(road.astype(np.float32), (0,0), 2)
    mask = cv2.normalize(mask, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
    snow_col = np.array([245,245,250], np.float32)
    return np.clip(img.astype(np.float32)*(1-alpha*mask) + snow_col*(alpha*mask), 0,255).astype(np.uint8)

def snow_accumulate_on_vehicles(img, seg_ids, alpha=SNOW_ACC_ALPHA_BODY):
    if seg_ids is None or alpha <= 0: return img
    veh = vehicle_mask(seg_ids)
    if cv2.countNonZero(veh) == 0: return img
    h, w = veh.shape
    y_idx = np.arange(h).astype(np.float32)[:,None]
    top_bias = 1.0 - (y_idx / max(1,h-1))
    top_bias = cv2.GaussianBlur(top_bias, (0,0), 3.0)
    base = cv2.GaussianBlur(veh.astype(np.float32)/255.0, (0,0), 1.8)
    mask = cv2.normalize(base*top_bias, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
    snow_col = np.array([240,240,248], np.float32)
    return np.clip(img.astype(np.float32)*(1-alpha*mask) + snow_col*(alpha*mask), 0,255).astype(np.uint8)

def snow_on_cargo(img, cargo_mask, alpha=CARGO_SNOW_ALPHA):
    if cargo_mask is None or alpha <= 0: return img
    m = cv2.GaussianBlur(cargo_mask.astype(np.float32)/255.0, (0,0), 1.2)[...,None]
    snow_col = np.array([242,242,250], np.float32)
    return np.clip(img.astype(np.float32) * (1 - alpha*m) + snow_col * (alpha*m), 0, 255).astype(np.uint8)


# ---------------- Depth-aware dust + on-body dust ----------------
def add_dust_depth_strong(img, depth=None, seg_ids=None,
                          target_T90=0.55, warmth=0.22, dir_deg=-12,
                          desat=0.83, contrast_gain=0.90, blue_drop=0.18,
                          haze_alpha=0.26, grains_alpha=0.03):
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if depth is not None:
        d = depth.astype(np.float32)
        p90 = np.percentile(d, 90)
        beta = float(-np.log(max(1e-3, min(0.99, target_T90))) / max(p90,1e-3))
        T = np.exp(-beta * d).astype(np.float32)
        fog_color = np.array([210, 205, 190], np.float32)
        out = out * T[..., None] + fog_color * (1.0 - T[..., None])
    b, g, r = cv2.split(out)
    r = r * (1.0 + warmth); g = g * (1.0 + 0.06); b = b * (1.0 - blue_drop)
    out = np.clip(cv2.merge([b, g, r]), 0, 255).astype(np.float32)
    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= desat; hsv[..., 2] *= contrast_gain
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    base = perlin_noise(h, w, scale=160)
    dx = int(7*np.cos(np.deg2rad(dir_deg))); dy = int(3*np.sin(np.deg2rad(dir_deg)))
    base = cv2.warpAffine(base, np.float32([[1,0,dx],[0,1,dy]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    sky_w = (seg_ids==SKY_ID).astype(np.float32) if seg_ids is not None else np.zeros((h,w),np.float32)
    depth_w = np.clip((depth.astype(np.float32)/MAX_DEPTH_M) if depth is not None else 0, 0, 1)
    depth_w = cv2.GaussianBlur(depth_w, (0,0), 3.0) if isinstance(depth_w, np.ndarray) else 0
    weight  = np.clip(0.60*sky_w + 0.80*depth_w, 0, 1)
    haze_w  = cv2.normalize(base*weight, None, 0.0, 1.0, cv2.NORM_MINMAX)
    haze_color = np.array([210, 205, 190], np.float32)
    out = np.clip(out*(1.0 - haze_alpha*haze_w[..., None]) + haze_color*haze_w[..., None]*haze_alpha, 0, 255)
    if grains_alpha > 0.0:
        grains = np.zeros((h, w, 3), np.float32)
        N = int(900 * (w*h/ (1280*720)))
        sky_mask = (seg_ids == SKY_ID).astype(np.uint8) if seg_ids is not None else None
        for _ in range(N):
            x = np.random.randint(0, w); y = np.random.randint(0, h)
            if sky_mask is not None and sky_mask[y, x] == 0 and np.random.rand() < 0.55: continue
            r = np.random.randint(1, 2)
            color = (np.random.randint(90,120), np.random.randint(130,165), np.random.randint(165,200))
            cv2.circle(grains, (x, y), r, color, -1, lineType=cv2.LINE_AA)
        grains = cv2.GaussianBlur(grains, (0,0), 1.2)
        m = cv2.normalize(0.6*sky_w + 0.5*depth_w, None, 0.0, 1.0, cv2.NORM_MINMAX)
        out = np.clip(out*(1.0 - grains_alpha*m[...,None]) + grains*grains_alpha*m[...,None], 0, 255)
    return out.astype(np.uint8)

def dust_accumulate_on_vehicles(img, seg_ids, alpha=DUST_ACC_ALPHA_BODY):
    """ Light brown dust settling on top surfaces of vehicle """
    if seg_ids is None or alpha <= 0: return img
    veh = vehicle_mask(seg_ids)
    if cv2.countNonZero(veh) == 0: return img
    h, w = veh.shape
    y_idx = np.arange(h).astype(np.float32)[:,None]
    top_bias = 1.0 - (y_idx / max(1,h-1))
    top_bias = cv2.GaussianBlur(top_bias, (0,0), 2.0)
    base = cv2.GaussianBlur(veh.astype(np.float32)/255.0, (0,0), 1.8)
    mask = cv2.normalize(base*top_bias, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
    dust_col = np.array([190,180,165], np.float32)  # Warm/dusty
    return np.clip(img.astype(np.float32) * (1 - alpha*mask) + dust_col * (alpha*mask), 0, 255).astype(np.uint8)


# ---------------- Synthetic cargo inside dump ----------------
def estimate_cargo_mask(veh_mask):
    """ Approximate cargo bed mask: upper-rear part of vehicle area (heuristic) """
    if veh_mask is None or cv2.countNonZero(veh_mask)==0: return None
    m = veh_mask.copy()
    h,w = m.shape
    # Bounding box: horizontal center + upper half vertically
    x0, x1 = int(0.22*w), int(0.78*w)
    y0, y1 = int(0.18*h), int(0.58*h)
    roi = np.zeros_like(m); roi[y0:y1, x0:x1] = 255
    cargo = cv2.bitwise_and(m, roi)
    cargo = cv2.erode(cargo, np.ones((9,9), np.uint8), iterations=1)
    cargo = cv2.GaussianBlur(cargo, (0,0), 1.2)
    return cargo

def render_cargo_texture(shape, tone=CARGO_TONE, var=CARGO_VARIANCE):
    h,w = shape[:2]
    base = np.zeros((h,w,3), np.uint8)
    n = perlin_noise(h, w, scale=140)
    for c in range(3):
        val = np.clip(tone[c] + (n-0.5)*2*var, 0,255).astype(np.uint8)
        base[...,c] = val
    # Rubble streaks
    for _ in range(280):
        x = np.random.randint(0,w); y = np.random.randint(0,h)
        l = np.random.randint(10,40)
        th= np.random.randint(1,2)
        ang = np.random.uniform(-20,20)
        x2 = int(x + l*np.cos(np.deg2rad(ang))); y2 = int(y + l*np.sin(np.deg2rad(ang)))
        cv2.line(base, (x,y), (x2,y2), (tone[0]+20, tone[1]+20, tone[2]+20), th, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(base, (0,0), 0.8)

def apply_cargo(img, seg_ids, weather_cls):
    if not ENABLE_CARGO: return img, None
    veh = vehicle_mask(seg_ids) if seg_ids is not None else None
    cargo_mask = estimate_cargo_mask(veh)
    if cargo_mask is None or cv2.countNonZero(cargo_mask)==0:
        return img, None
    cargo_tex = render_cargo_texture(img.shape, tone=CARGO_TONE, var=CARGO_VARIANCE)
    m = cv2.GaussianBlur(cargo_mask.astype(np.float32)/255.0, (0,0), 1.2)[...,None]
    out = np.clip(img.astype(np.float32)(1-CARGO_ALPHA*m) + cargo_tex.astype(np.float32)(CARGO_ALPHA*m), 0,255).astype(np.uint8)

    # Weather interaction
    if weather_cls == "RainyWet":
        # Darker + mild gloss + small water spots on cargo
        out = cv2.convertScaleAbs(out, alpha=CARGO_WET_GAIN, beta=0)
        blur = cv2.GaussianBlur(out, (0,0), 1.2)
        out = cv2.addWeighted(out, 1.0, blur, CARGO_GLOSS_ALPHA, 0)
        pudd = np.zeros_like(out)
        ys, xs = np.where(cargo_mask>0)
        for _ in range(180):
            if len(xs)==0: break
            i = np.random.randint(0, len(xs)); x, y = xs[i], ys[i]
            r = np.random.randint(2,5)
            cv2.circle(pudd, (int(x),int(y)), r, (255,255,255), -1, lineType=cv2.LINE_AA)
        pudd = cv2.GaussianBlur(pudd, (0,0), 1.0)
        out = cv2.addWeighted(out, 1.0, pudd, CARGO_PUDDLE_ALPHA, 0)

    elif weather_cls == "SnowyIcy":
        out = snow_on_cargo(out, cargo_mask, alpha=CARGO_SNOW_ALPHA)

    return out, cargo_mask

# ---------------- Remove sun shadows ----------------
def suppress_sun_shadows(img, seg_ids, alpha=0.35, ratio_thr=0.82, gray_thr=180):
    if seg_ids is None or alpha <= 0: return img
    sky, road, veh = get_masks(seg_ids)
    target = road.copy()
    if veh is not None:
        veh_d = cv2.dilate(veh, np.ones((31,31), np.uint8), iterations=1)
        target = cv2.bitwise_or(target, veh_d)
    if cv2.countNonZero(target) == 0: return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    base = cv2.GaussianBlur(gray, (0,0), 21)
    ratio = gray / (base + 1e-3)
    shadow = ((ratio < ratio_thr) & (gray < gray_thr)).astype(np.uint8) * 255
    shadow = cv2.bitwise_and(shadow, target)
    shadow = cv2.GaussianBlur(shadow, (0,0), 5)
    m = (shadow.astype(np.float32)/255.0)[...,None]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[...,2] = np.clip(hsv[...,2]*(1 + alpha*m[...,0]), 0, 255)
    hsv[...,1] = np.clip(hsv[...,1]*(1 - 0.18*m[...,0]), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out

def maybe_lightning(img, p=0.02):
    if not LIGHTNING_FLASH: return img
    if np.random.rand() < p: return cv2.convertScaleAbs(img, alpha=1.18, beta=40)
    return img

# ================== Apply weather==================
def apply_weather_visual(img_bgr, cls, seg_ids=None, depth=None):
    sky_mask, road_mask, veh_mask = get_masks(seg_ids) if seg_ids is not None else (None, None, None)
    out = img_bgr

    # gamma/vignette jitter
    if cls == "SunnyDry":
        out = gamma_jitter(out, 0.98, 1.05)
    else:
        out = gamma_jitter(out, *GAMMA_RANGE)
        v_str = np.random.uniform(*VIGNETTE_STRENGTH)
        out = vignette(out, v_str)

    # Shadow suppression
    if cls == "RainyWet":
        out = suppress_sun_shadows(out, seg_ids, alpha=0.40, ratio_thr=0.83, gray_thr=185)
    elif cls == "SnowyIcy":
        out = suppress_sun_shadows(out, seg_ids, alpha=0.32, ratio_thr=0.84, gray_thr=190)
    elif cls == "DustyDry":
        out = suppress_sun_shadows(out, seg_ids, alpha=0.28, ratio_thr=0.83, gray_thr=185)
    elif cls == "SunnyWet":
        out = suppress_sun_shadows(out, seg_ids, alpha=0.18, ratio_thr=0.82, gray_thr=180)

    # SUNNY DRY
    if cls == "SunnyDry":
        return out

    # SUNNY WET
    if cls == "SunnyWet":
        wi  = rand_jitter(WET_INTENSITY_BASE, "wet_intensity", 0.50, 0.95)
        ps  = rand_jitter(PUDDLE_STRENGTH_BASE, "puddle_strength", 0.20, 0.55)
        psl = int(rand_jitter(PUDDLE_STREAK_BASE, "puddle_streak", 12, 36))
        out = wet_road(out, road_mask, intensity=wi)
        out = wet_specular_puddles(out, road_mask, dir_deg=0, puddle_strength=ps, streak_len=psl)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[...,1] *= 0.98; hsv[...,2] *= 1.03
        out = cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        out = sensor_noise(out, sigma=4, p=0.06)
        out = motion_blur(out, max_k=5, p=0.06)
        return out

    # RAINY WET
    if cls == "RainyWet":
        # Cargo inside dump is applied before rain on body
        out, cargo_mask = apply_cargo(out, seg_ids, weather_cls="RainyWet")

        t90 = rand_jitter(RAIN_FOG_T90_BASE, "fog_t90", 0.50, 0.80)
        if depth is not None:
            out = exp_fog_blend_adaptive(out, depth, target_T90=t90, fog_color=(235,235,235))
        streaks = int(rand_jitter(RAIN_STREAKS_BASE, "rain_streaks", 800, 1600))
        alpha   = rand_jitter(RAIN_ALPHA_BASE, "rain_alpha", 0.22, 0.42)
        out = add_rain(out, sky_mask=sky_mask, streaks=streaks, length=RAIN_LENGTH_BASE,
                       thickness=RAIN_THICK_BASE, angle=RAIN_WIND_DEG, alpha=alpha, blur=7)
        wi  = rand_jitter(WET_INTENSITY_BASE, "wet_intensity", 0.55, 0.97)
        out = wet_road(out, road_mask, intensity=wi)

        # On road
        out = rain_wheel_splats(out, seg_ids, density=140, max_r=8)
        out = rain_wheel_spray(out, seg_ids, angle=RAIN_WIND_DEG, strength=0.28)

        # On body
        out = body_wet_sheen(out, seg_ids, strength=0.22)
        out = body_rain_streaks(out, seg_ids, angle=RAIN_WIND_DEG, density=420, length=(8,22), thickness=(1,2), alpha=0.12)
        out = body_edge_wet_highlights(out, seg_ids, alpha=0.08)

        # On screen (lens)
        out = screen_rain(out, density=SCREEN_RAIN_DENSITY, alpha=SCREEN_RAIN_ALPHA, angle=RAIN_WIND_DEG, cover_max=SCREEN_COVER_MAX)
        if LENS_DROPS:
            out = lens_raindrops(out, count=90)

        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[...,1] *= RAIN_DESAT; hsv[...,2] *= RAIN_V_GAIN
        out = cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        out = motion_blur(out, max_k=6, p=0.12)
        out = maybe_lightning(out)
        return out

    # SNOWY ICY
    if cls == "SnowyIcy":
        out, cargo_mask = apply_cargo(out, seg_ids, weather_cls="SnowyIcy")

        out = add_snow(out, depth=depth, flakes=int(rand_jitter(SNOW_FLAKES_BASE, "snow_flakes", 900, 2600)),
                       size=SNOW_SIZE_BASE, blur=3, dir_deg=SNOW_WIND_DEG)

        # Snow accumulation on ground/body/cargo
        out = snow_accumulate_ground(out, seg_ids, alpha=SNOW_ACC_ALPHA)
        out = snow_accumulate_on_vehicles(out, seg_ids, alpha=SNOW_ACC_ALPHA_BODY)
        if cargo_mask is not None:
            out = snow_on_cargo(out, cargo_mask, alpha=CARGO_SNOW_ALPHA)

        # Light road icing
        out = wet_road(out, road_mask, intensity=0.42)

        # Snow on lens
        out = screen_snow(out, density=SCREEN_SNOW_DENSITY, alpha=SCREEN_SNOW_ALPHA, cover_max=SCREEN_COVER_MAX)

        out = motion_blur(out, max_k=5, p=0.05)
        return out

    # DUSTY DRY
    if cls == "DustyDry":
        out = add_dust_depth_strong(out, depth=depth, seg_ids=seg_ids,
                                    target_T90=rand_jitter(DUST_T90_BASE, "fog_t90", 0.45, 0.65),
                                    warmth=rand_jitter(DUST_WARMTH_BASE, "dust_warmth", 0.15, 0.34),
                                    dir_deg=-12, desat=DUST_DESAT, contrast_gain=DUST_V_GAIN,
                                    blue_drop=rand_jitter(DUST_BLUE_DROP_BASE, "dust_blue", 0.12, 0.28),
                                    haze_alpha=rand_jitter(DUST_HAZE_ALPHA_BASE, "dust_haze", 0.18, 0.36),
                                    grains_alpha=DUST_GRAINS_ALPHA)
        out = dust_accumulate_on_vehicles(out, seg_ids, alpha=DUST_ACC_ALPHA_BODY)

        # (Optional) Dry cargo is also realistic, keep enabled if desired
        out, _ = apply_cargo(out, seg_ids, weather_cls="DustyDry")

        out = sensor_noise(out, sigma=4, p=0.10)
        return out

    return out

# ================== Save frame ==================
counter = 0
last_small = None
last_seg_ids = None
last_depth = None
frame_since_last_camj = 0

def save_image(image: carla.Image):
    global counter, last_small, last_seg_ids, last_depth, seg_mask, depth_m, frame_since_last_camj, camera, seg_cam, depth_cam

    frame = carla_image_to_bgr(image)

    # Discard very blurry/shaky frames
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = variance_of_laplacian(gray_full)
    if sharp < 45:
        return

    # Discard very similar frames
    if SAVE_ONLY_MOVED:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if last_small is not None and float(cv2.absdiff(gray, last_small).mean()) < DIFF_THR:
            return
        last_small = gray

    last_seg_ids = seg_mask if USE_SEG_MASK and seg_mask is not None else None
    last_depth   = depth_m if USE_DEPTH and depth_m is not None else None

    # Slightly change FOV/pose every few frames
    frame_since_last_camj += 1
    if frame_since_last_camj >= 30:
        frame_since_last_camj = 0
        try:
            new_fov = FOV_BASE + np.random.uniform(-FOV_JITTER_DEG, FOV_JITTER_DEG)
            camera.set_attribute("fov", str(new_fov))
            new_tf = jitter_cam_tf()
            camera.set_transform(new_tf)
            if USE_SEG_MASK:
                seg_cam.set_attribute("fov", str(new_fov)); seg_cam.set_transform(new_tf)
            if USE_DEPTH:
                depth_cam.set_attribute("fov", str(new_fov)); depth_cam.set_transform(new_tf)
        except: pass

    out = apply_weather_visual(frame, CLASS_NAME, seg_ids=last_seg_ids, depth=last_depth)

    ts = int(time.time())
    fname_base = f"{CLASS_NAME}{MAP_NAME}{ts}_{counter:06d}"
    if OUTPUT_FORMAT.lower() == "png":
        cv2.imwrite(os.path.join(SAVE_ROOT, fname_base + ".png"), out)
    else:
        cv2.imwrite(os.path.join(SAVE_ROOT, fname_base + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    counter += 1

    if SHOW_PREVIEW:
        cv2.imshow("Preview", out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            raise KeyboardInterrupt

# Initial sensor sync
if USE_SEG_MASK or USE_DEPTH:
    for _ in range(3): world.tick()

camera.listen(save_image)

print(f"[INFO] Collecting -> {SAVE_ROOT}  Class={CLASS_NAME}")
print("[INFO] Press 'q' to stop.")

# ================== Main loop ==================
try:
    for _ in range(5): world.tick()
    while counter < MAX_IMAGES:
        world.tick()
    print(f"[INFO] Done. Saved {counter} images.")
except KeyboardInterrupt:
    print("[INFO] Stopped by user.")
finally:
    try: camera.stop()
    except: pass
    if USE_SEG_MASK:
        try: seg_cam.stop()
        except: pass
    if USE_DEPTH:
        try: depth_cam.stop()
        except: pass
    try:
        s = world.get_settings()
        s.synchronous_mode = False; s.fixed_delta_seconds = None
        world.apply_settings(s)
    except: pass
    for a in actors_to_clean: safe_destroy(a)
    cv2.destroyAllWindows()