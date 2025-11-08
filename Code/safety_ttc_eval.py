# -*- coding: utf-8 -*-
# safety_ttc_eval_ultra_pro_omega_plus_plus.py — CARLA 0.10.0 (UE5.5)
# 'Ultra-Pro Ω++' version — single-file
# Features:
#  • Distance fusion: Depth-raw + Cal + GroundPlane + IPM_y/h + IPM2D + y-aware guards
#  • Ego speed: flow + Δloc/Δt + debiasing + fusion
#  • KF(d,v,a) + adaptive Q + RTS(lag=2) + R via innovation EMA
#  • Two-band horizontal danger zone (yellow/red) with dynamic split
#  • HUD + sparkline + live charts window (g)
#  • Record video of annotated frames (v)
#  • Record per-chart videos (z) + save final screenshot of each chart
#  • Save 4-click ROI in JSON and TXT
#  • Rich CSV, missing values filled with "NA"
#  • Box label mode toggle (t): Best / Compact / Full
#
# Python 3.9+, NumPy 1.26+, OpenCV 4.8+

from weather_runtime import WeatherRuntime

import os, time, json, random, csv, math, sys
from collections import deque, defaultdict
import numpy as np, cv2

try:
    import torch
    TORCH_OK = True
except Exception:
    TORCH_OK = False

import subprocess

try:
    import pandas as pd
    PD_OK = True
except Exception:
    PD_OK = False




np.seterr(invalid='ignore', over='ignore', divide='ignore')

try:
    import winsound; BEEP=True
except Exception:
    BEEP=False

import carla

# ================== SETTINGS ==================
MAP_NAME    = "Mine_01"
CLASS_NAME  = "DustyDry"     # SunnyDry / SunnyWet / RainyWet / SnowyIcy / DustyDry
CAPTURE_FPS = 12
W, H        = 1920, 1080
FOV         = 95
DEPTH_FAR_M = 1000.0

USE_CURVEFIT_H = True   # ← New distance method from box-height polynomial

STRICT_TRUCK_ONLY = False
SHOW_ARROW_ALWAYS = True

USE_GT_IN_KF     = False
USE_GT_IN_VFLOW  = False

# Box labels: 0=Best | 1=Compact | 2=Full
LABEL_MODE = 0

# Outputs
HERE     = os.path.dirname(os.path.abspath(__file__))
OUT_BASE = os.path.join(HERE, "out_speed"); os.makedirs(OUT_BASE, exist_ok=True)
RUN_TAG  = time.strftime("%Y%m%d_%H%M%S")
SAVE_DIR = os.path.join(OUT_BASE, RUN_TAG); os.makedirs(SAVE_DIR, exist_ok=True)
CSV_PATH = os.path.join(SAVE_DIR, "risk_log.csv")


# ---- Offline IPM (JSON) ----
OFFLINE_IPM = None

def _find_offline_json():
    here = HERE
    cand_names = ["ipm_offline_coeffs.json", "ipm2d_coeffs.json"]
    for nm in cand_names:
        p = os.path.join(here, nm)
        if os.path.exists(p):
            return p
    for nm in os.listdir(here):
        if nm.lower().endswith(".json"):
            try:
                jj = json.load(open(os.path.join(here, nm), "r", encoding="utf-8"))
                if isinstance(jj, dict) and jj.get("type","") == "ipm2d_mixture_offline":
                    return os.path.join(here, nm)
            except:
                pass
    return None

def _load_offline_ipm():
    path = _find_offline_json()
    if not path:
        print("[IPM-OFF] json not found -> using online IPM as before.")
        return None
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
        coef = data.get("coeffs", {})
        thr  = data.get("thresholds", {})
        meta = data.get("meta", {}).get("feature_ranges", {})
        model = {
            "y_thr": float(thr.get("y_thr", 0.97)),
            "h_thr": float(thr.get("h_thr", 0.55)),
            "normal": coef.get("normal"),
            "trunc":  coef.get("trunc"),
            "ranges": {
                "ybn_min": float(meta.get("ybn_min", 0.10)),
                "ybn_max": float(meta.get("ybn_max", 1.00)),
                "hn_min":  float(meta.get("hn_min",  0.01)),
                "hn_max":  float(meta.get("hn_max",  1.00)),
            }
        }
        print(f"[IPM-OFF] loaded: y_thr={model['y_thr']:.3f} h_thr={model['h_thr']:.3f}")
        return model
    except Exception as e:
        print("[IPM-OFF] load error:", e)
        return None

def _ipm_offline_predict(y_bottom, h_pix, H_img):
    """Returns: (distance_m, confidence 0..1) or (None,None)"""
    if OFFLINE_IPM is None or y_bottom is None or h_pix is None:
        return None, None
    ybn = float(y_bottom)/float(H_img)
    hn  = float(h_pix)/float(H_img)
    y_thr = OFFLINE_IPM["y_thr"]; h_thr = OFFLINE_IPM["h_thr"]
    trunc = (ybn >= y_thr) or (hn >= h_thr)

    invd = None
    if trunc and OFFLINE_IPM.get("trunc"):
        a = OFFLINE_IPM["trunc"].get("a", 0.0)
        c = OFFLINE_IPM["trunc"].get("c", 0.0)
        invd = a*ybn + c
        src_conf_base = 0.80
    elif OFFLINE_IPM.get("normal"):
        m = OFFLINE_IPM["normal"]
        if set(m.keys()) == {"a","b","c","d","e"}:
            invd = m["a"]*ybn + m["b"]*hn + m["c"]*(ybn*hn) + m["d"]*(hn*hn) + m["e"]
        else:
            invd = m.get("a",0.0)*ybn + m.get("b",0.0)*hn + m.get("c",0.0)
        src_conf_base = 0.85

    if invd is None or invd <= 1e-6:
        return None, None

    d = float(1.0/max(invd,1e-6))
    d = float(np.clip(d, 0.5, 400.0))

    rr = OFFLINE_IPM["ranges"]
    def _out_of_range(z, lo, hi):
        if z < lo: return (lo - z)/(hi - lo + 1e-6)
        if z > hi: return (z - hi)/(hi - lo + 1e-6)
        return 0.0
    dz = np.hypot(_out_of_range(ybn, rr["ybn_min"], rr["ybn_max"]),
                  _out_of_range(hn,  rr["hn_min"],  rr["hn_max"]))
    conf = src_conf_base * float(np.exp(-3.0*dz))
    if trunc: conf *= 0.95
    return d, float(np.clip(conf, 0.05, 0.95))





# Timestamps of entering the red zone (seconds)
danger_hits = []
prev_any_red = False  # ← add this line here

# Weather outputs
WX_XLSX_PATH   = os.path.join(SAVE_DIR, "weather_log.xlsx")
WX_CSV_PERFRAME = os.path.join(SAVE_DIR, "weather_per_frame.csv")
WX_CSV_PERSEC   = os.path.join(SAVE_DIR, "weather_per_second.csv")
WX_CSV_SUMMARY  = os.path.join(SAVE_DIR, "weather_summary.csv")
WX_ROWS = []  # per-frame dicts

RZ_CAL_JSON = os.path.join(OUT_BASE, "riskzone4_clicks.json")
RZ_CAL_TXT  = os.path.join(OUT_BASE, "riskzone4_clicks.txt")

# Annotated-frame video
VIDEO_PATH    = os.path.join(SAVE_DIR, "out_annotated.mp4")
VIDEO_REC_ON  = False
_video_writer = None

# Chart recording
CHARTS_DIR     = os.path.join(SAVE_DIR, "charts"); os.makedirs(CHARTS_DIR, exist_ok=True)
CHARTS_REC_ON  = True

OUTPUT_FORMAT, JPEG_QUALITY = "png", 95
ALPHA_Y, ALPHA_R = 0.18, 0.20

VEHICLE_IDS = {14,15,16,17,18,19}
TRUCK_ID    = 15
SKY_ID      = 11
ROAD_IDS    = {1, 24, 25}

WX_CLASSES = ('SunnyDry','DustyDry','SnowyIcy','RainyWet')
device_wx = 'cuda' if (TORCH_OK and torch.cuda.is_available()) else 'cpu'
weather = WeatherRuntime(
    class_order=WX_CLASSES,
    weights_path=r"C:\Users\Carla_Maleki\latest Carla\Carla-0.10.0-Win64-Shipping\PythonAPI\examples\Final\Data_Weather\best.pt",
    device=device_wx,
    sky_id=SKY_ID, road_ids=ROAD_IDS,
    enable_visual=True,
    predict_every_n=1,              # good for AUTO=1..2
    ema_alpha=0.3,                 # slightly heavier EMA
    conf_thr=0.60, hysteresis=0.10, cooldown_s=0.8,   # more stability
    use_tta=True, temp=1.8,
    roi_bottom_frac=0.66,           # focus lower image/road
    manual_lock_s=5.0,              # when AUTO and you press 1..4
    mode="sim",
    preproc="rgb",
    tta_gamma=(0.8, 1.2),
    fx_gain=1.0,
    model_class_order=('DustyDry','RainyWet','SnowyIcy','SunnyDry')
)

print("[WX] init | model_loaded:", weather.has_model, "| device:", device_wx, "| classes:", WX_CLASSES, "| auto_on:", weather._auto_on)

weather.set_class(CLASS_NAME)



FRICTION = {"SunnyDry":0.80, "RainyWet":0.35, "SnowyIcy":0.12, "DustyDry":0.45}
WX_BIAS = {"SunnyDry":0.85, "RainyWet":1.50, "SnowyIcy":1.80, "DustyDry":1.20}


CLAMP_TTC_MAX = 12.0       # Max clamp for TTC display/compute
VREL_EPS      = 0.60       # m/s | minimum closing speed to compute TTC/THW
TTC_SAFE_SEC  = 10.0       # above this, treat as safe/unbounded
ANG_CAM_OFFSET_DEG = 0.0

# ----- y-aware bias / guards -----
CAL_BIAS_BASE = 0.30          # milder y-aware bias → less mid-range error
CAL_BIAS_MAX  = 2.80
NEAR_Y_FRACTION = 0.88
NEAR_H_FRACTION = 0.28

# --- Ground-plane
H_CAM_M       = 4.9
PITCH_DEG     = -6.0
GP_VALID_MIN_TAN = math.tan(math.radians(1.2))

# --- Calibration ratio guard
CAL_RATIO_LO  = 0.85
CAL_RATIO_HI  = 1.25
MID_DIST_MIN, MID_DIST_MAX = 20.0, 60.0

# --- IPM
USE_IPM_Y = True
USE_IPM_H = True
IPM_WARMUP_Y = 12
IPM_WARMUP_H = 18

# --- MERGE
MERGE_BY_ACTOR   = False
MERGE_IOU_MIN    = 0.05
MERGE_GROWTH_MAX = 2.5

# --- CSV missing token
CSV_MISSING = "NA"

APPLY_EGO_SPEED_OFFSET = True  # set False if you don't want it in simulator
EGO_SPEED_OFFSET       = 2.7   # m/s  (from analysis)



TTC_MIN_DIST_M = 2.0
TTC_MIN_VCLOSE = 0.60





# ================== CARLA INIT ==================
client = carla.Client("127.0.0.1", 2000); client.set_timeout(10.0)
try:    world = client.load_world(MAP_NAME)
except: world = client.get_world(); pass
time.sleep(0.3)

s = world.get_settings()
if not s.synchronous_mode:
    s.synchronous_mode = True
    s.fixed_delta_seconds = 1.0/20.0
    world.apply_settings(s)

bp = world.get_blueprint_library()
actors_to_clean=[]
def safe_destroy(a):
    try:
        if a: a.destroy()
    except: pass
for sen in world.get_actors().filter("sensor*"): safe_destroy(sen)

EGO_BP = "vehicle.miningtruck.miningtruck"
ego=None
for _ in range(40):
    ego = world.try_spawn_actor(bp.find(EGO_BP), random.choice(world.get_map().get_spawn_points()))
    if ego: break
if not ego: raise RuntimeError("Cannot spawn EGO.")
actors_to_clean.append(ego)

tm = client.get_trafficmanager(8000); tm.set_synchronous_mode(True)
ego.set_autopilot(True, tm.get_port())
npc=[]
while len(npc)<6:
    a = world.try_spawn_actor(bp.find(EGO_BP), random.choice(world.get_map().get_spawn_points()))
    if a and a.id!=ego.id:
        a.set_autopilot(True, tm.get_port()); npc.append(a); actors_to_clean.append(a)
print(f"[INFO] EGO + {len(npc)} NPCs ready.")

# Sensors
def _mk_cam(id_):
    c=bp.find(id_); c.set_attribute("image_size_x",str(W)); c.set_attribute("image_size_y",str(H))
    c.set_attribute("fov",str(FOV)); c.set_attribute("sensor_tick",str(1.0/CAPTURE_FPS)); return c
cam_rel = carla.Transform(carla.Location(x=5.0,y=0.0,z=4.9), carla.Rotation(pitch=-6.0))
rgb_cam   = world.spawn_actor(_mk_cam("sensor.camera.rgb"), cam_rel, attach_to=ego)
seg_cam   = world.spawn_actor(_mk_cam("sensor.camera.semantic_segmentation"), cam_rel, attach_to=ego)
depth_cam = world.spawn_actor(_mk_cam("sensor.camera.depth"), cam_rel, attach_to=ego)
actors_to_clean += [rgb_cam, seg_cam, depth_cam]

latest_rgb=None; latest_frame_id=-1
latest_seg=None
latest_depth=None
prev_gray=None

def img_to_bgr(im):
    return np.frombuffer(im.raw_data, np.uint8).reshape((im.height,im.width,4))[:,:,:3].copy()
def on_rgb(im):
    global latest_rgb, latest_frame_id
    latest_rgb=img_to_bgr(im); latest_frame_id=im.frame
def on_seg(im):
    global latest_seg
    im.convert(carla.ColorConverter.Raw)
    a=np.frombuffer(im.raw_data,np.uint8).reshape((im.height,im.width,4))
    latest_seg=a[:,:,2].copy()
def on_depth(im):
    global latest_depth
    a=np.frombuffer(im.raw_data,np.uint8).reshape((im.height,im.width,4))
    r,g,b=a[:,:,2].astype(np.float32),a[:,:,1].astype(np.float32),a[:,:,0].astype(np.float32)
    norm=(r + g*256.0 + b*(256.0**2)) / (256.0**3 - 1.0)
    latest_depth=np.clip(norm*DEPTH_FAR_M, 0, DEPTH_FAR_M)

rgb_cam.listen(on_rgb); seg_cam.listen(on_seg); depth_cam.listen(on_depth)

# ================== CSV ==================
csv_f=open(CSV_PATH,"w",newline="",encoding="utf-8")
csv_w=csv.writer(csv_f)
csv_w.writerow([
    "ts","class","mode",
    "v_mps","mu","s_stop_m","s0_m","s_ratio",
    "t_split","t_split_rel","t_split_eff","use_gt_in_kf",
    "bbox_x","bbox_y","bbox_w","bbox_h",
    "dist_m","dist_geom","dist_gp","dist_meas",
    "level","ttc_s","thw_s","ttc_star","pred_class",
    "v_target_mps","v_rel_los","angle_deg","angle_cam_deg","angle_hat_deg",
    "dist_gt","v_target_est","v_mps_est","v_mps_est_corr","v_mps_flow","v_mps_fused",
    "dist_m_calib","cal_a","cal_b","cal_mode",
    "actor_id","match_px","dist_kf","v_rel_est","dist_kf_smooth",
    "dist_ipm_y","dist_ipm_h","split_mode",
    "meas_src","meas_conf",
    "iqr_band","n_flow_pts","kf_z_src","R_used","Q_scale",
    "ttc_true","ttc_star_err","dist_err_meas","dist_err_kf","dist_err_raw","v_rel_err","v_flow_err",
    "graph_leader_id","yaw_ego_deg","yaw_tgt_deg","yaw_rel_deg",
    "dist_ipm2d_off","ipm2d_off_conf","dist_poly_h", "ttc_true_lt3s"
])

csv_f.flush()

# ================== RZ helpers ==================
MANUAL=True
CAL=False
rz_clicks=[]; rz_pts=None

def _save_rz(pts):
    try:
        json.dump({"pts":pts}, open(RZ_CAL_JSON,"w",encoding="utf-8"), indent=2)
    except Exception as e:
        print("[RZ] save json err:",e)
    try:
        with open(RZ_CAL_TXT,"w",encoding="utf-8") as f:
            for x,y in pts:
                f.write(f"{int(x)},{int(y)}\n")
    except Exception as e:
        print("[RZ] save txt err:",e)

def _load_rz():
    global rz_pts
    if os.path.exists(RZ_CAL_JSON):
        try:
            d=json.load(open(RZ_CAL_JSON,"r",encoding="utf-8"))
            if "pts" in d and len(d["pts"])==4: rz_pts=d["pts"]; print("[RZ] loaded:",rz_pts)
        except: pass
_load_rz()

def _order_quad_clockwise(pts):
    pts=np.array(pts,np.float32); c=pts.mean(0); ang=np.arctan2(pts[:,1]-c[1], pts[:,0]-c[0])
    pts=pts[np.argsort(ang)]
    tl=np.argmin(pts[:,0]+pts[:,1]); pts=np.roll(pts,-tl,0)
    if np.cross(pts[1]-pts[0], pts[2]-pts[0])<0: pts=np.array([pts[0],pts[3],pts[2],pts[1]],np.float32)
    return pts.tolist()

def base_quad_auto(w,h):
    TL=(int(0.42*w), int(0.44*h)); TR=(int(0.58*w), int(0.44*h))
    BR=(int(0.66*w), int(0.70*h)); BL=(int(0.34*w), int(0.70*h))
    return [TL,TR,BR,BL]

def road_mask(seg):
    if seg is None: return None
    m=np.zeros_like(seg,np.uint8)
    for r in ROAD_IDS: m |= (seg==r).astype(np.uint8)
    return m

def road_edges_at(seg, y, x_center=None):
    if seg is None or y<0 or y>=seg.shape[0]: return None
    m=road_mask(seg)
    if m is None: return None
    row=m[y,:]; idx=np.where(row>0)[0]
    if idx.size==0: return None
    if x_center is None: x_center=W//2
    left  = idx[idx<=x_center]; right = idx[idx>=x_center]
    if left.size==0 or right.size==0: return None
    return int(left.min()), int(right.max())

# ========== stopping scale ==========
def stopping_scale(v_mps, weather):
    mu=FRICTION.get(weather,0.70); g=9.81; tr=1.0
    s=v_mps*tr + (v_mps**2)/(2*max(mu,0.05)*g)
    v0=30/3.6; mu0=0.75; s0=v0*tr+(v0**2)/(2*mu0*g)
    r=np.clip(s/max(s0,1e-3),0.4,3.5)
    t = 0.35 + 0.70*((r-0.4)/(3.5-0.4))
    t*=WX_BIAS.get(weather,1.0)
    return float(np.clip(t,0.30,0.98)), mu, s, s0

def stopping_scale_rel(v_rel, weather):
    mu=FRICTION.get(weather,0.70); g=9.81; tr=1.0
    s=v_rel*tr + (v_rel**2)/(2*max(mu,0.05)*g)
    v0=30/3.6; mu0=0.75; s0=v0*tr+(v0**2)/(2*mu0*g)
    r=np.clip(s/max(s0,1e-3),0.4,3.5)
    t=0.28 + 0.67*((r-0.4)/(3.5-0.4))
    t*=WX_BIAS.get(weather,1.0)
    return float(np.clip(t,0.20,0.95))

def x_at_y(y, x_top, y_top, x_bot, y_bot):
    if abs(y_bot - y_top) < 1e-6: return int(round(x_top))
    t = (y - y_top) / float(y_bot - y_top)
    return int(round(x_top + t * (x_bot - x_top)))

def build_polys_horizontal(seg, base_quad, t):
    TL,TR,BR,BL = base_quad
    y_top = int(round((TL[1] + TR[1]) * 0.5))
    y_bot = H - 2
    edges_top = road_edges_at(seg, y_top)
    edges_bot = road_edges_at(seg, y_bot)
    if edges_top: xL_top, xR_top = edges_top
    else:         xL_top, xR_top = TL[0], TR[0]
    if edges_bot: xL_bot, xR_bot = edges_bot
    else:         xL_bot, xR_bot = BL[0], BR[0]
    y_split = int(round(y_top + t * (y_bot - y_top)))
    xL_split = x_at_y(y_split, xL_top, y_top, xL_bot, y_bot)
    xR_split = x_at_y(y_split, xR_top, y_top, xR_bot, y_bot)
    py = np.array([[xL_top,y_top], [xR_top,y_top], [xR_split,y_split], [xL_split,y_split]], np.int32)
    pr = np.array([[xL_split,y_split], [xR_split,y_split], [xR_bot,y_bot], [xL_bot,y_bot]], np.int32)
    edges = {"y_top": y_top, "y_split": y_split, "y_bot": y_bot,
             "xL_top": xL_top, "xR_top": xR_top, "xL_bot": xL_bot, "xR_bot": xR_bot}
    return py, pr, edges

def draw_polys(img, py, pr):
    if py is not None:
        ov=img.copy(); cv2.fillPoly(ov,[py],(0,255,255)); cv2.addWeighted(ov,ALPHA_Y,img,1-ALPHA_Y,0,img)
        cv2.polylines(img,[py],True,(0,220,220),2,cv2.LINE_AA)
    if pr is not None:
        ov=img.copy(); cv2.fillPoly(ov,[pr],(0,0,255));   cv2.addWeighted(ov,ALPHA_R,img,1-ALPHA_R,0,img)
        cv2.polylines(img,[pr],True,(0,0,230),2,cv2.LINE_AA)

# ================== VEHICLE BOXES ==================
CLASS_NAMES = {14:"car", 15:"truck", 16:"bus", 17:"train", 18:"motorcycle", 19:"bicycle"}

def vehicle_boxes(seg, min_area=200):
    if seg is None: return []
    m = np.isin(seg, list(VEHICLE_IDS)).astype(np.uint8)*255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if w*h<min_area or w<8 or h<8: continue
        out.append((int(x),int(y),int(w),int(h)))
    return out

def split_by_valley(seg, box, veh_ids=VEHICLE_IDS, min_gap_frac=0.18):
    x,y,w,h = box
    if w < 40: return [box]
    y1 = y + int(0.60*h); y2 = y + h - 2
    if y2 <= y1: return [box]
    roi = np.isin(seg[y1:y2, x:x+w], list(veh_ids)).astype(np.uint8)
    if roi.size == 0: return [box]
    col = roi.sum(axis=0)
    thresh = (y2 - y1) * min_gap_frac
    valleys = np.where(col <= thresh)[0]
    mid_lo, mid_hi = int(0.2*w), int(0.8*w)
    gaps = valleys[(valleys > mid_lo) & (valleys < mid_hi)]
    if gaps.size == 0: return [box]
    k = int(np.median(gaps))
    left_w  = max(12, k)
    right_w = max(12, w - k - 1)
    return [(x, y, left_w, h), (x + k + 1, y, right_w, h)]

def split_by_cc(seg, box, veh_ids=VEHICLE_IDS, min_w=12, min_h=12):
    x,y,w,h=box
    roi = seg[y:y+h, x:x+w]
    if roi.size==0: return [box]
    m = np.isin(roi, list(veh_ids)).astype(np.uint8)
    nlab, labs = cv2.connectedComponents(m)
    if nlab<=2: return [box]
    boxes=[]
    for lab in range(1, nlab):
        ys, xs = np.where(labs==lab)
        if xs.size<5: continue
        xx,yy,ww,hh = int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)
        if ww<min_w or hh<min_h: continue
        boxes.append((x+xx, y+yy, ww, hh))
    return boxes if boxes else [box]

def dominant_vehicle_class(seg, box):
    x,y,w,h = box
    y1,y2 = max(0,y), min(seg.shape[0], y+h)
    x1,x2 = max(0,x), min(seg.shape[1], x+w)
    roi = seg[y1:y2, x1:x2]
    if roi.size == 0: return None
    vals, counts = np.unique(roi, return_counts=True)
    mask = np.isin(vals, list(VEHICLE_IDS))
    if not mask.any(): return None
    vals, counts = vals[mask], counts[mask]
    return int(vals[np.argmax(counts)])

def clip_box(x,y,w,h, W,H):
    x=max(0,x); y=max(0,y); w=max(1,min(w, W-x)); h=max(1,min(h, H-y))
    return x,y,w,h

def iou(a,b):
    ax,ay,aw,ah=a; bx,by,bw,bh=b
    ax2,ay2=ax+aw, ay+ah; bx2,by2=bx+bw, by+bh
    ix=max(0, min(ax2,bx2)-max(ax,bx))
    iy=max(0, min(ay2,by2)-max(ay,by))
    inter=ix*iy
    if inter<=0: return 0.0
    union=aw*ah + bw*bh - inter
    return inter/union

def nms(boxes, iou_thr=0.35):
    if not boxes: return []
    boxes=sorted(boxes, key=lambda b: b[2]*b[3], reverse=True)
    kept=[]
    for b in boxes:
        if all(iou(b,k)<iou_thr for k in kept): kept.append(b)
    return kept

def veh_ratio_in_box(seg, box, veh_ids):
    x,y,w,h=box
    roi = seg[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
    if roi.size==0: return 0.0
    return float(np.count_nonzero(np.isin(roi, list(veh_ids))))/roi.size

def on_road_gate(seg, box, road_ids, y_bias=0.10):
    x,y,w,h=box; cx=x+w//2; cy=y+h-2
    if cy < int(H*y_bias): return False
    if seg is None: return True
    sid = seg[min(H-1, max(0,cy)), min(W-1, max(0,cx))]
    return sid in road_ids or sid==0

def depth_ok(depth, box, dmin=0.4, dmax=400.0, iqr_max=80.0):
    if depth is None: return True
    x,y,w,h=box
    roi = depth[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
    if roi.size==0: return False
    dmed = float(np.median(roi))
    if not (dmin <= dmed <= dmax): return False
    q1, q3 = np.percentile(roi, [25,75])
    if (q3-q1) > iqr_max: return False
    return True

def refine_boxes(seg, depth, boxes, veh_ids, road_ids):
    refined=[]
    for (x,y,w,h) in boxes:
        x,y,w,h = clip_box(x,y,w,h, W,H)
        area = w*h
        near = (y+h > int(NEAR_Y_FRACTION*H)) or (h > int(NEAR_H_FRACTION*H))
        if area < (120 if near else 180):    continue
        ar = w/max(1,h)
        if not ((0.35 if near else 0.5) <= ar <= 5.0):        continue
        if veh_ratio_in_box(seg, (x,y,w,h), veh_ids) < (0.35 if near else 0.55):   continue
        if not on_road_gate(seg, (x,y,w,h), road_ids):        continue
        if not depth_ok(depth, (x,y,w,h), dmin=0.4, dmax=400.0, iqr_max=(140.0 if near else 80.0)): continue
        refined.append((x,y,w,h))
    refined = nms(refined, iou_thr=0.35)
    return refined

_prev_boxes = []
def smooth_boxes(curr, alpha=0.35):
    global _prev_boxes
    smoothed=[]
    used=set()
    for b in curr:
        best_i=-1; best_iou=0
        for i, pb in enumerate(_prev_boxes):
            if i in used: continue
            ii = iou(b,pb)
            if ii>best_iou:
                best_iou, best_i = ii, i
        if best_iou>0.2:
            x,y,w,h = b; px,py,pw,ph = _prev_boxes[best_i]
            sx = int(alpha*x + (1-alpha)*px)
            sy = int(alpha*y + (1-alpha)*py)
            sw = int(alpha*w + (1-alpha)*pw)
            sh = int(alpha*h + (1-alpha)*ph)
            smoothed.append((sx,sy,sw,sh)); used.add(best_i)
        else:
            smoothed.append(b)
    _prev_boxes = smoothed
    return smoothed

# ========== Camera intrinsics + projections ==========
def cam_intrinsics(w,h,fov_deg):
    fx = w/(2.0*np.tan(np.deg2rad(fov_deg)/2.0)); fy = fx
    cx = w/2.0; cy = h/2.0
    return fx,fy,cx,cy

def world_to_cam_uv(pt_world, cam_actor):
    fx,fy,cx,cy = cam_intrinsics(W,H,FOV)
    T_inv = np.array(cam_actor.get_transform().get_inverse_matrix(), dtype=np.float32)
    p = np.array([pt_world.x, pt_world.y, pt_world.z, 1.0], np.float32)
    pc = T_inv @ p
    Xc, Yc, Zc = pc[0], pc[1], pc[2]
    if Zc <= 1e-3: return None, None, None
    u = fx * (Xc / Zc) + cx
    v = fy * (-Yc / Zc) + cy
    return float(u), float(v), float(Zc)

def pixel_to_world(u,v,depth_m, cam_actor):
    fx,fy,cx,cy = cam_intrinsics(W,H,FOV)
    X = (u - cx) * depth_m / fx
    Y = -(v - cy) * depth_m / fy
    Z = depth_m
    pt_cam = carla.Location(x=X, y=Y, z=Z)
    tf_cam = cam_actor.get_transform()
    pt_world = tf_cam.transform(pt_cam)
    return pt_world

def actor_bbox_corners_world(actor):
    bb = actor.bounding_box
    ex,ey,ez = bb.extent.x, bb.extent.y, bb.extent.z
    corners = [carla.Location( sx*ex, sy*ey, sz*ez ) for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]
    T = actor.get_transform()
    return [ T.transform(bb.location + c) for c in corners ]

def nearest_actor_to_point(world, pt_w, ego_id, max_dist=120.0):
    vehs = world.get_actors().filter('vehicle.*')
    best=None; bestd=max_dist
    for a in vehs:
        if a.id == ego_id: continue
        d = a.get_location().distance(pt_w)
        if d < bestd:
            bestd = d; best = a
    if best is None: return None
    cam_loc = rgb_cam.get_transform().location
    dcam = cam_loc.distance(best.get_transform().location)
    return (best, 0.0, dcam)

def actor_match_strong(world, box, cam_actor, depth_val, ego_id, used_ids):
    x,y,w,h = box
    cx = x + 0.5*w; cy = y + 0.5*h
    px_tol = 30.0 + 0.5*max(w,h)
    rel_depth_tol = 0.35
    abs_depth_tol = 25.0
    best=None; best_cost=1e9
    for a in world.get_actors().filter('vehicle.*'):
        if a.id == ego_id: continue
        corners = actor_bbox_corners_world(a)
        any_ok=False; best_dpx=1e9; best_Z=None
        for ptw in corners:
            u,v,Zc = world_to_cam_uv(ptw, cam_actor)
            if u is None: continue
            dpx = math.hypot(u-cx, v-cy)
            inside = (x-8 <= u <= x+w+8) and (y-8 <= v <= y+h+8)
            if inside or dpx <= px_tol:
                any_ok=True
                if dpx < best_dpx:
                    best_dpx, best_Z = dpx, Zc
        if not any_ok: continue
        if depth_val is not None and depth_val>0:
            if abs(best_Z - depth_val) > max(abs_depth_tol, rel_depth_tol*max(depth_val,1.0)):
                continue
        cost = 0.6*best_dpx + 0.4*(abs((best_Z if best_Z is not None else depth_val) - (depth_val if depth_val is not None else best_Z)))
        if cost < best_cost:
            best_cost = cost; best = (a, best_dpx, best_Z)
    if best is not None:
        a, match_px, z = best
        if a.id in used_ids and match_px>12.0: return None
        used_ids.add(a.id)
        return best
    if depth_val is not None and depth_val>0:
        ptw = pixel_to_world(cx, cy, depth_val, cam_actor)
        return nearest_actor_to_point(world, ptw, ego_id)
    return None

# ====== Box-in-zone ======
def bbox_bottom_points(box):
    x,y,w,h = box
    xL = x; xC = x + w*0.5; xR = x + w
    yB = y + h
    return (int(xL),int(yB)), (int(xC),int(yB)), (int(xR),int(yB))

def x_bounds_at_y(y, edges):
    xL = x_at_y(y, edges["xL_top"], edges["y_top"], edges["xL_bot"], edges["y_bot"])
    xR = x_at_y(y, edges["xR_top"], edges["y_top"], edges["xR_bot"], edges["y_bot"])
    if xL > xR: xL,xR = xR,xL
    return xL, xR

def hazard_level_bbox_horizontal(box, edges):
    y_top   = edges["y_top"]; y_split = edges["y_split"]; y_bot = edges["y_bot"]
    pts = bbox_bottom_points(box)
    def in_band(px,py, y0,y1):
        if not (y0 <= py <= y1): return False
        xL, xR = x_bounds_at_y(py, edges)
        return (xL <= px <= xR)
    for (px,py) in pts:
        if in_band(px,py, y_split, y_bot): return "red"
    for (px,py) in pts:
        if in_band(px,py, y_top, y_split): return "yellow"
    return "green"

# ====== Depth calibration ======
class SegmentedDepthCalibrator:
    def __init__(self, edges=(0.0,25.0,60.0,140.0,1e6), ema=0.15, min_samples=22):
        self.edges = list(edges)
        self.buf = [deque(maxlen=500) for _ in range(len(self.edges)-1)]
        self.ab = [(1.0,0.0) for _ in range(len(self.edges)-1)]
        self._ab = [(1.0,0.0) for _ in range(len(self.edges)-1)]
        self.ema = float(ema)
        self.min_samples = int(min_samples)
        self.mode = "seg-linear"
        self.ready = True
        self._mid_slope_guard = deque(maxlen=8)
    def _seg_id(self, d_est):
        for i in range(len(self.edges)-1):
            if self.edges[i] <= d_est < self.edges[i+1]:
                return i
        return len(self.edges)-2
    def add(self, d_est, d_gt):
        if (d_est is None) or (d_gt is None): return
        if not (0.3 <= d_est <= 400.0): return
        if not (0.3 <= d_gt  <= 400.0): return
        i = self._seg_id(float(d_est))
        self.buf[i].append((float(d_est), float(d_gt)))
        if MID_DIST_MIN <= d_est <= MID_DIST_MAX:
            self._mid_slope_guard.append(d_gt - d_est)
        if sum(len(b)>=self.min_samples for b in self.buf):
            self.fit()
    def fit(self):
        for i,b in enumerate(self.buf):
            if len(b)<max(10,self.min_samples//2): continue
            xs = np.array([e for e,_ in b], np.float32)
            ys = np.array([g for _,g in b], np.float32)
            a,b_ = np.polyfit(xs, ys, 1)
            resid = ys - (a*xs + b_)
            mad = np.median(np.abs(resid)) + 1e-6
            mask = np.abs(resid) <= 3.5*mad
            if mask.sum() >= 8:
                a,b_ = np.polyfit(xs[mask], ys[mask], 1)
            if 0.3 <= a <= 1.8:
                if len(self._mid_slope_guard)>=4 and (MID_DIST_MIN<=np.median(xs)<=MID_DIST_MAX):
                    sgn = np.sign(np.median(self._mid_slope_guard))
                    a = float(np.clip(a, 0.3, 1.8)) + 0.02*sgn
                a_s = self.ema*a + (1-self.ema)*self._ab[i][0]
                b_s = self.ema*b_+ (1-self.ema)*self._ab[i][1]
                self._ab[i] = (a_s, b_s)
                self.ab[i]  = (float(a_s), float(b_s))
    def apply(self, d_est):
        if d_est is None: return None
        i = self._seg_id(float(d_est))
        a,b = self.ab[i]
        return float(a*float(d_est) + b)

depth_cal = SegmentedDepthCalibrator()

def guard_calibrated(dist_raw, dist_cal, y_bottom):
    if dist_cal is None: return None
    if dist_raw is None: return dist_cal
    ratio = dist_cal / max(1e-3, dist_raw)
    rel_gp = np.clip((y_bottom - 0.55*H) / (0.45*H), 0.0, 1.0)
    lo = CAL_RATIO_LO - 0.06*rel_gp
    hi = CAL_RATIO_HI + 0.05*rel_gp
    ratio = float(np.clip(ratio, lo, hi))
    return ratio * dist_raw

def cal_bias_yaware(y_bottom):
    rel_gp = np.clip((y_bottom - 0.55*H) / (0.45*H), 0.0, 1.0)
    return float(CAL_BIAS_BASE + (CAL_BIAS_MAX - CAL_BIAS_BASE)*(rel_gp**2))

# ====== Ground-plane and IPM ======
def ground_plane_distance_from_foot(y_pix, fy, cy, pitch_deg=PITCH_DEG, h_cam=H_CAM_M):
    phi = math.atan2((y_pix - cy), fy)
    pitch_down = -math.radians(pitch_deg)
    phi_eff = phi + pitch_down
    tanv = math.tan(phi_eff)
    if tanv < GP_VALID_MIN_TAN:
        return None
    d = h_cam / tanv
    if not np.isfinite(d): return None
    return float(np.clip(d, 0.5, 400.0))


def curvefit_height_distance(h_pix, H_img):
    """
    Distance in meters from "box height" (normalized to image height).
    height = h_pix / H_img
    distance_m = 2.493 * ( 37.5960 - 360.0588*h + 1528.6452*h^2 - 3144.1884*h^3 + 3060.1623*h^4 - 1125.4166*h^5 )
    Output guard: [0.5..400] m
    """
    if (h_pix is None) or (H_img is None) or (H_img <= 0) or (h_pix <= 0):
        return None
    h = float(h_pix) / float(H_img)
    p = (37.5960
         - 360.0588*(h)
         + 1528.6452*(h**2)
         - 3144.1884*(h**3)
         + 3060.1623*(h**4)
         - 1125.4166*(h**5))
    d = 2.493 * p
    if not np.isfinite(d):
        return None
    return float(np.clip(d, 0.5, 400.0))




class IPM2D:
    def __init__(self, maxlen=1200, ridge=1e-4, warmup=20):
        self.buf = deque(maxlen=maxlen)  # (yb_norm, h_norm, 1/dist_gt)
        self.a, self.b, self.c = 0.0, 0.0, 0.0
        self.ready=False
        self.ridge=float(ridge)
        self.warmup=int(warmup)
        self.res_rms = 8.0
    def add(self, yb, h, d_gt):
        if (yb is None) or (h is None) or (d_gt is None) or d_gt<=0: return
        if (0 < yb < H) and (h>4):
            yb_n = float(yb)/float(H)
            h_n  = float(h)/float(H)
            self.buf.append((yb_n, h_n, 1.0/float(d_gt)))
        if len(self.buf)>=self.warmup: self.fit()
    def fit(self):
        if len(self.buf)<self.warmup: return
        ys = np.array([y for y,_,_ in self.buf], np.float32)
        hs = np.array([h for _,h,_ in self.buf], np.float32)
        invd = np.array([v for *_,v in self.buf], np.float32)
        A = np.stack([ys, hs, np.ones_like(ys)], axis=1)
        w = np.ones_like(invd)
        for _ in range(4):
            W = np.diag(w)
            AtWA = A.T @ W @ A + self.ridge*np.eye(3, dtype=np.float32)
            AtWb = A.T @ W @ invd
            try:
                sol = np.linalg.solve(AtWA, AtWb)
            except np.linalg.LinAlgError:
                sol, *_ = np.linalg.lstsq(AtWA, AtWb, rcond=None)
            pred = A @ sol
            res = invd - pred
            w = 1.0/np.clip(np.abs(res), 1e-3, 10.0)
        self.a, self.b, self.c = float(sol[0]), float(sol[1]), float(sol[2])
        self.res_rms = float(np.sqrt(np.mean(res**2)))*H*0.002 + 4.0
        self.ready=True
    def predict(self, yb, h):
        if not self.ready or (yb is None) or (h is None): return None
        yb_n = float(yb)/float(H); h_n = float(h)/float(H)
        denom = self.a*yb_n + self.b*h_n + self.c
        if denom<=1e-6: return None
        return float(1.0/denom)

yipm = IPM2D(warmup= max(IPM_WARMUP_Y, IPM_WARMUP_H))
OFFLINE_IPM = _load_offline_ipm()


# ---------- Angle & Offline-Conf calibrators ----------
class AngleBias:
    def __init__(self, ema=0.20, min_samples=40):
        from collections import deque
        self.a, self.b = 1.0, 0.0     # initial fixed bias removed
        self.ema = float(ema)
        self.buf = deque(maxlen=600)
        self.min = int(min_samples)
        self.ready = False

    def add(self, ang_cam, ang_gt):
        if ang_cam is None or ang_gt is None: return
        self.buf.append((float(ang_cam), float(ang_gt)))
        if len(self.buf) >= self.min: self.fit()

    def fit(self):
        xs = np.array([x for x,_ in self.buf], np.float32)
        ys = np.array([y for _,y in self.buf], np.float32)
        a,b = np.polyfit(xs, ys, 1)
        # robust mask
        resid = ys - (a*xs + b)
        mad = np.median(np.abs(resid)) + 1e-6
        mask = np.abs(resid) <= 3.5*mad
        if mask.sum() >= max(12, int(0.4*len(xs))):
            a,b = np.polyfit(xs[mask], ys[mask], 1)
        # EMA
        self.a = self.ema*a + (1-self.ema)*self.a
        self.b = self.ema*b + (1-self.ema)*self.b
        self.ready = True

    def apply(self, ang_cam):
        if ang_cam is None: return None
        raw = self.a*float(ang_cam) + self.b
        # prevent over-correction
        corr = np.clip(raw - float(ang_cam), -6.0, 6.0)
        out = float(ang_cam) + float(corr)
        return float(np.clip(out, -90.0, 90.0))


# class OffConfEMA:
#     def __init__(self, alpha=0.15, init_rms=6.0):
#         self.alpha=float(alpha)
#         self.rms=float(init_rms)
#         self.ready=False
#     def update(self, d_pred, d_ref):
#         if d_pred is None or d_ref is None or not np.isfinite(d_pred) or not np.isfinite(d_ref): return
#         err = abs(float(d_pred)-float(d_ref))
#         self.rms = 0.85*self.rms + 0.15*max(1.0, err)
#         self.ready=True
#     def calibrate(self, base_conf, d_pred, d_ref):
#         c = float(base_conf if base_conf is not None else 0.7)
#         if self.ready and d_pred is not None and d_ref is not None and np.isfinite(d_ref):
#             e = abs(float(d_pred)-float(d_ref))
#             c = c * math.exp(-e/max(1.5, self.rms))
#         return float(np.clip(c, 0.05, 0.98))

ang_bias    = AngleBias(ema=0.20, min_samples=40)
# off_conf_ema = OffConfEMA(alpha=0.15, init_rms=6.0)




# ====== Visual EGO speed via optical flow ======
class FlowSpeedCalib:
    def __init__(self, maxlen=300, min_samples=20):
        self.buf = deque(maxlen=maxlen)
        self.min_samples = min_samples
        self.ready=False
        self.a, self.b = 0.0, 0.0
        self.ema=None
        self.last_good=None
    def add(self, flow_mag, v_gt):
        if flow_mag is None or v_gt is None or flow_mag<=0: return
        self.buf.append((float(flow_mag), float(v_gt)))
        if len(self.buf) >= self.min_samples: self.fit()
    def fit(self):
        xs = np.array([f for f,_ in self.buf], np.float32)
        ys = np.array([v for _,v in self.buf], np.float32)
        a,b = np.polyfit(xs, ys, 1)
        resid = ys - (a*xs + b)
        mad = np.median(np.abs(resid)) + 1e-6
        mask = np.abs(resid) <= 3.5*mad
        if mask.sum() >= 8: a,b = np.polyfit(xs[mask], ys[mask], 1)
        if a<0: a=0.0
        self.a, self.b, self.ready = float(a), float(b), True
    def predict(self, flow_mag, v_est_corr=None, v_gt=None):
        out=None
        if flow_mag is not None and flow_mag>0:
            v = self.a*float(flow_mag) + self.b
            if self.ema is None: self.ema = v
            self.ema = 0.5*v + 0.5*self.ema
            out = float(self.ema)
            self.last_good = out
        else:
            if self.last_good is not None:
                out = float(self.last_good)
            elif v_est_corr is not None:
                out = float(v_est_corr)
            elif USE_GT_IN_VFLOW and (v_gt is not None):
                out = float(v_gt)
        return out



flow_cal = FlowSpeedCalib()



class EgoOffsetEstimator:
    def __init__(self, alpha=0.02, warmup=60, clamp=3.0):
        self.alpha=float(alpha); self.warmup=int(warmup)
        self.clamp=float(clamp); self._ema=0.0; self._n=0
    def update(self, v_gt, v_fused):
        if v_gt is None or v_fused is None: return
        e = float(v_gt) - float(v_fused)
        self._n += 1
        if self._n == 1: self._ema = e
        else: self._ema = (1.0-self.alpha)*self._ema + self.alpha*e
    @property
    def ready(self): return self._n >= self.warmup
    def value(self):
        return float(np.clip(self._ema, -self.clamp, self.clamp))

ego_off = EgoOffsetEstimator(alpha=0.02, warmup=60, clamp=3.0)










def visual_ego_speed(gray_now, seg):
    global prev_gray
    if gray_now is None or prev_gray is None: return None, 0
    m = road_mask(seg)
    if m is None:
        roi_mask = np.zeros_like(gray_now); roi_mask[int(H*0.55):,:]=255
    else:
        roi_mask = (m*255).astype(np.uint8); roi_mask[:int(H*0.5),:] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=900, qualityLevel=0.01, minDistance=5, mask=roi_mask)
    if pts is None or len(pts)<24: return None, 0
    pts_next, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray_now, pts, None,
                                                winSize=(21,21), maxLevel=3,
                                                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    if pts_next is None: return None, 0
    good = (st.squeeze()==1)
    p0 = pts.squeeze()[good]
    p1 = pts_next.squeeze()[good]
    if p0.ndim!=2 or p1.ndim!=2 or len(p0)<20: return None, 0
    flow = p1 - p0
    mag = np.sqrt((flow**2).sum(1))
    if len(mag)<20: return None, 0
    mag.sort(); k=int(0.2*len(mag))
    mag = mag[k:len(mag)-k] if len(mag)-2*k>=1 else mag
    med_mag = float(np.median(mag))
    return med_mag, len(p0)

# ====== Online bias correction for v_mps_est ======
class VelBias:
    def __init__(self):
        self.a, self.b = 1.0, 0.0
        self.ready=False
        self.buf=deque(maxlen=300)
    def add(self, vest, vgt):
        if vest is None or vgt is None: return
        if not np.isfinite(vest) or not np.isfinite(vgt): return
        self.buf.append((float(vest), float(vgt)))
        if len(self.buf)>=60:
            xs = np.array([v for v,_ in self.buf], np.float32)
            ys = np.array([g for _,g in self.buf], np.float32)
            a,b = np.polyfit(xs, ys, 1)
            self.a, self.b, self.ready = float(a), float(b), True
    def apply(self, vest):
        return (self.a*vest + self.b) if (vest is not None and self.ready) else vest

vel_bias = VelBias()

# ====== σ helpers ======
def bottom_band_stats(depth, seg, box, band_frac=0.12):
    if depth is None or seg is None: return None
    x,y,w,h = box
    y2 = min(H-2, y+h-2)
    y1 = max(0, y2 - max(8, int(band_frac*h)))
    xs = np.linspace(x+2, x+w-3, num=max(5, int(max(3, w/6)))).astype(int)
    vals=[]
    for xi in xs:
        col_seg = seg[y1:y2, xi:xi+1]
        col_dep = depth[y1:y2, xi:xi+1]
        m = np.isin(col_seg, list(VEHICLE_IDS))
        if m.any():
            vv = col_dep[m].astype(np.float32)
            if vv.size>0: vals.append(np.median(vv))
    if len(vals)<5: return None
    arr = np.array(vals, np.float32)
    q1, q3 = np.percentile(arr, [25, 75]); iqr = q3 - q1
    return dict(med=float(np.median(arr)), iqr=float(iqr), n=len(vals), arr=arr.tolist())


def bottom_weighted_cx(seg, box):
    x,y,w,h = box
    y2 = min(H-2, y+h-2)
    y1 = max(0, y2 - max(8, int(0.12*h)))
    if seg is None: 
        return x + 0.5*w
    roi = seg[y1:y2, x:x+w]
    if roi.size == 0:
        return x + 0.5*w
    m = np.isin(roi, list(VEHICLE_IDS)).astype(np.float32)
    if m.sum() < 10:
        return x + 0.5*w
    xs = np.arange(w, dtype=np.float32)
    col = m.sum(axis=0) + 1e-6
    cx_local = float((xs * col).sum() / col.sum())
    return x + cx_local










def sigma_raw_from_stats(stats):
    if not stats: return 18.0
    iqr = stats.get("iqr", 40.0)
    n   = max(1, int(stats.get("n", 6)))
    return float(np.clip(0.7*iqr/np.sqrt(n) + 4.0, 6.0, 40.0))

# ====== per-track band temporal filter ======
class BandHistory:
    def __init__(self, maxlen=6):
        self.q = deque(maxlen=maxlen)
    def add(self, med):
        if med is not None and np.isfinite(med): self.q.append(float(med))
    def robust(self):
        if not self.q: return None
        arr = np.array(self.q, np.float32)
        arr.sort()
        k = max(0, int(0.15*len(arr)))
        arr = arr[k:len(arr)-k] if len(arr)-2*k>=1 else arr
        return float(np.median(arr))

band_hist = defaultdict(BandHistory)

# ====== Fusion ======
def fuse_distance(d_raw, d_cal, d_gp, d_ipm_y, d_ipm_h, d_ipm2d, d_poly_h, y_bottom, h_box,
                  stats=None, angle_cam_deg=0.0, near_bonus=True, conf_ipm2d=None, meas_conf_hint=None):

    """
    Range-aware:
      - Near (<=20m): IPM_y/h high weight; ipm2d only if high conf and d<35
      - Mid (20..45m): ipm2d (off or on) dominates if conf is good
      - Far (>45m): cal/kf/gp get more weight
    """
    # 1) Proxy distance to determine range
    proxy = None
    for v in (d_cal, d_raw, d_ipm_y, d_ipm_h, d_gp, d_ipm2d):
        if v is not None and np.isfinite(v):
            proxy = float(v); break
    if proxy is None:
        return None, None, None
    is_near = proxy <= 20.0
    is_mid  = 20.0 < proxy <= 45.0
    is_far  = proxy > 45.0

    cand=[]; sig=[]; src=[]; conf=[]

    # 2) CANDIDATES + SIGMA
    def _push(val, s, tag, c=0.7):
        if val is None or not np.isfinite(val): return
        cand.append(float(val)); sig.append(float(s)); src.append(tag); conf.append(float(np.clip(c,0.05,0.999)))

    # RAW / CAL
    if d_raw is not None:
        _push(d_raw,  sigma_raw_from_stats(stats), "raw", 0.70)
    if d_cal is not None:
        # y-aware bias + ratio guard
        dcal = d_cal + cal_bias_yaware(y_bottom)
        if is_mid:
            dcal = 0.7*dcal + 0.3*float(d_cal)   # mid-range: milder bias effect
        if d_raw is not None: dcal = guard_calibrated(d_raw, dcal, y_bottom)
        _push(dcal, 0.8*sigma_raw_from_stats(stats)+1.3, "cal", 0.86)

    # GP
    if d_gp is not None:
        rel_gp = np.clip((y_bottom - 0.55*H) / (0.45*H), 0.0, 1.0)
        _push(d_gp, 24.0 - 15.0*(rel_gp**2) + 6.0, "gp", 0.60 + 0.32*rel_gp)


    # IPM_y/h  (strong for near range)
    if d_ipm_y is not None:
        _push(d_ipm_y,  3.5 + 0.05*max(0.0, d_ipm_y-10.0), "ipm_y", 0.90 if is_near else 0.80)
    if d_ipm_h is not None:
        _push(d_ipm_h,  3.4 + 0.05*max(0.0, d_ipm_h-10.0), "ipm_h", 0.92 if is_near else 0.82)

    # CurveFit based on box height — strong near, mild mid, low trust/off in far
    if d_poly_h is not None:
        if is_near:
            _push(d_poly_h, 3.6 + 0.06*max(0.0, d_poly_h-10.0), "poly_h", 0.90)
        elif is_mid and d_poly_h <= 35.0:
            _push(d_poly_h, 6.8 + 0.08*max(0.0, d_poly_h-15.0), "poly_h", 0.70)
        # for far we intentionally skip (this method isn't that good)



    # --- IPM2D (off/on)
    if d_ipm2d is not None:
        c2d = max(1e-3, 0.60 + 0.40*(conf_ipm2d if conf_ipm2d is not None else 0.7))
        allow_near = (is_near and c2d >= 0.85 and d_ipm2d <= 30.0)
        allow_mid  = (is_mid  and c2d >= 0.70)
        allow_far  = (is_far  and c2d >= 0.66)   # ← previously 0.72
        if allow_near or allow_mid or allow_far:
            # range-aware sigma (far smaller → more weight)
            if is_near:
                s2d = 5.0 + (1.0/c2d)*3.0
            elif is_mid:
                s2d = 4.0 + (1.0/c2d)*3.2
            else:  # far
                s2d = 5.2 - 1.6*c2d   # ~ [3.6..5.2]
            _push(d_ipm2d, s2d, "ipm2d", min(0.97, c2d))




    if not cand:
        return None, None, None

    # 3) Trim using MAD
    m = np.median(cand); mad = np.median(np.abs(np.array(cand)-m))+1e-6
    keep = [abs(v-m)<=2.6*mad+1.0 for v in cand]
    cand = [v for v,k in zip(cand,keep) if k]
    sig  = [s for s,k in zip(sig, keep) if k]
    src  = [s for s,k in zip(src, keep) if k]
    conf = [c for c,k in zip(conf,keep) if k]
    if not cand:
        return float(m), "trim", 0.30

    
    # 4) Weighting
    ang = float(abs(angle_cam_deg))
    angle_factor = 1.0/(1.0 + (ang/36.0)**2)
    angle_factor = max(0.65, angle_factor)
    weights=[]
    for s,cf,tag in zip(sig, conf, src):
        w = 1.0/max(1e-6, s*s)
        w *= (max(1e-3, cf)**1.50)
        w *= angle_factor
        if tag in ("raw","cal") and near_bonus:
            near = np.clip((y_bottom - 0.60*H) / (0.40*H), 0.0, 1.0)
            w *= (1.0 + 0.30*near)
        if is_mid and tag=="ipm2d":
            w *= 1.45
        if is_near and tag.startswith("ipm_"):
            w *= 1.80
        if is_far and tag == "ipm2d":
            w *= 1.60
        if is_far and tag in ("cal","gp"):
            w *= 0.88
        weights.append(float(w))

    # ---- Shape/quality guards for weights
    cand_arr = np.array(cand, np.float64)
    w_arr    = np.array(weights, np.float64)

    
    # If lengths mismatch for any reason or weights are empty/bad, use a safe mean/median
    if cand_arr.size == 0:
        return None, None, None
    if w_arr.size != cand_arr.size or not np.isfinite(w_arr).any():
        d = float(np.median(cand_arr))  # or np.nanmean(cand_arr); median is more robust
        conf_eff = 0.30
        best_tag = src[int(np.argmin([abs(v-d) for v in cand]))] if src else "raw"
        return d, best_tag, conf_eff
  
    # Clip very small weights to keep numeric division stable
    w_arr = np.clip(w_arr, 1e-12, np.inf)

    d = float(np.average(cand_arr, weights=w_arr))
    conf_eff = float(w_arr.sum() / (w_arr.sum() + len(w_arr)))


    # Nearest candidate to d (for source reporting)
    best_tag = src[int(np.argmin([abs(v-d) for v in cand]))]
    return d, best_tag, conf_eff


# ====== Residual EMA (R) ======
class ResidualEMAs:
    def __init__(self, alpha=0.2):
        self.alpha=float(alpha)
        self.e2 = defaultdict(float)
        self.ready=defaultdict(bool)
    def update(self, key, innov2):
        a=self.alpha
        if not self.ready[key]:
            self.e2[key]=float(innov2)
            self.ready[key]=True
        else:
            self.e2[key]= (1-a)*self.e2[key] + a*float(innov2)
    def get(self, key, default=9.0):
        return float(self.e2[key] if self.ready[key] else default)

res_ema = ResidualEMAs(alpha=0.2)




# ====== Savitzky–Golay (window=5, poly=2) for derivative ======
# First-derivative coefficients for a 5-sample uniformly spaced window:
_SG5_D_COEF = np.array([-2, -1, 0, 1, 2], np.float32) / 10.0

class SGDeriv:
    def __init__(self, maxlen=5):
        self.t = deque(maxlen=maxlen)
        self.z = deque(maxlen=maxlen)
    def add(self, z, t):
        if (z is None) or (t is None) or (not np.isfinite(z)): return None
        self.z.append(float(z)); self.t.append(float(t))
        if len(self.z) < 5: return None
        # Uniform re-sample over the last 5 points
        dt = (self.t[-1] - self.t[0]) / 4.0
        if dt <= 1e-6: return None
        # Approximate uniform spacing assumption (roughly constant CAPTURE_FPS)
        z = np.array(self.z, np.float32)
        dz_dt = float(np.dot(_SG5_D_COEF, z) / dt)
        return dz_dt   # d(z)/dt




class OfflineIPM2DConfEMA:
    def __init__(self, alpha=0.2):
        self.alpha = float(alpha)
        self.mae = 6.0  # Initial estimate of absolute error (meters)
        self.ready = False
    def update(self, d_off, ref):
        if (d_off is None) or (ref is None): return
        err = abs(float(d_off) - float(ref))
        if not self.ready:
            self.mae = float(err)
            self.ready = True
        else:
            self.mae = (1.0 - self.alpha)*self.mae + self.alpha*err
    def calibrate(self, conf_off, d_off, ref):
        if conf_off is None: conf_off = 0.80
        if (d_off is None) or (ref is None) or (not self.ready):
            return float(np.clip(conf_off, 0.05, 0.98))
        err = abs(float(d_off) - float(ref))
        s = math.exp(- err / max(1.0, 2.5*self.mae))  # Slightly sharper than before
        conf_cal = 0.45 + 0.55*conf_off*s
        return float(np.clip(conf_cal, 0.05, 0.98))




off_conf_ema = OfflineIPM2DConfEMA(alpha=0.18)



# ====== KF 3-state (d, v, a) + RTS ======
class KF_CA:
    def __init__(self):
        self.x = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.P = np.eye(3, dtype=np.float32)*1e4
        self.t = None
        self.inited=False
        self.hist=deque(maxlen=3)
        self.nu_ema=0.0
    def step(self, z, tnow, R=9.0, q_a=0.6, innovation_gate=3.0, reject_outlier=True, z_src="", v_meas=None, Rv=None):
        if self.t is None:
            self.t = float(tnow)
            if z is not None:
                self.x[:] = [float(z), 0.0, 0.0]
                self.P = np.diag([25.0, 16.0, 9.0]).astype(np.float32)
                self.inited=True
            self.hist.clear()
            self.hist.append((self.x.copy(), self.P.copy(), self.t))
            return self.x.copy(), self.x.copy(), 1.0

        dt = max(1e-3, float(tnow) - self.t)
        self.t = float(tnow)
        A = np.array([[1.0, dt, 0.5*dt*dt],
                      [0.0, 1.0, dt],
                      [0.0, 0.0, 1.0]], np.float32)
        G = np.array([[0.5*dt*dt],[dt],[1.0]], np.float32)
        Q = (q_a**2) * (G @ G.T)

        xpred = A @ self.x
        Ppred = A @ self.P @ A.T + Q

        if z is None:
            self.x, self.P = xpred, Ppred
            self.hist.append((self.x.copy(), self.P.copy(), self.t))
            return self.x.copy(), self.x.copy(), 1.0

        H = np.array([[1.0, 0.0, 0.0]], np.float32)
        S = float(np.squeeze(H @ Ppred @ H.T + R))
        innov = float(z) - float(np.squeeze(H @ xpred))
        sigma = float(max(1e-6, math.sqrt(S)))

        if reject_outlier and (abs(innov) > innovation_gate * sigma):
            self.x, self.P = xpred, Ppred
            self.hist.append((self.x.copy(), self.P.copy(), self.t))
            return self.x.copy(), self.x.copy(), 1.0

        self.nu_ema = 0.85*self.nu_ema + 0.15*(innov*innov)
        adapt = float(np.clip(self.nu_ema / max(1e-3, S), 0.4, 8.0))
        Ppred = A @ self.P @ A.T + adapt*Q

        S = float(np.squeeze(H @ Ppred @ H.T + R))
        K = (Ppred @ H.T) / S
        self.x = xpred + K.flatten()*innov
        self.P = (np.eye(3, dtype=np.float32) - K @ H) @ Ppred

        # ---- Optional velocity pseudo-update (from distance derivative)
        if v_meas is not None and np.isfinite(v_meas):
            Hv = np.array([[0.0, 1.0, 0.0]], np.float32)
            Sv = float(np.squeeze(Hv @ self.P @ Hv.T + (Rv if (Rv is not None) else max(6.0, 0.5*R))))
            invv = float(v_meas) - float(np.squeeze(Hv @ self.x))
            Kv = (self.P @ Hv.T) / Sv
            self.x = self.x + Kv.flatten()*invv
            self.P = (np.eye(3, dtype=np.float32) - Kv @ Hv) @ self.P

        res_ema.update(f"Rsrc:{z_src}", innov*innov)

        self.hist.append((self.x.copy(), self.P.copy(), self.t))
        if len(self.hist)>=3:
            x2,P2,t2 = self.hist[-1]
            x1,P1,t1 = self.hist[-2]
            x0,P0,t0 = self.hist[-3]
            dt10 = max(1e-3, t1-t0)
            A10 = np.array([[1.0, dt10, 0.5*dt10*dt10],
                            [0.0, 1.0, dt10],
                            [0.0, 0.0, 1.0]], np.float32)
            Q10 = (adapt*(q_a**2)) * (np.array([[0.5*dt10*dt10],[dt10],[1.0]]) @ np.array([[0.5*dt10*dt10, dt10, 1.0]], np.float32))
            Ppred0 = A10 @ P0 @ A10.T + Q10
            C = P0 @ A10.T @ np.linalg.inv(Ppred0 + 1e-6*np.eye(3, dtype=np.float32))
            x0s = x0 + C @ (x1 - A10 @ x0)
            self.hist[-2] = (x0s.copy(), P1.copy(), t1)
            x_smooth = x0s.copy()
        else:
            x_smooth = self.x.copy()

        return self.x.copy(), x_smooth.copy(), adapt

track_kf = defaultdict(KF_CA)

prev_ego_state = None
_prev_meas_for_v = defaultdict(lambda: (None, None))  # key -> (z_prev, t_prev)
# Savitzky–Golay: smooth derivative of distance → relative speed
sg_deriv = defaultdict(SGDeriv)

def kf_R_from_all(stats, source_tag, meas_conf=0.5, angle_cam_deg=0.0, y_bottom=None):
    base = 9.0
    if stats and np.isfinite(stats.get("iqr",np.nan)):
        base = 3.0 + 0.32*(stats["iqr"])       # ← نرم‌تر از 0.38
    mul_src = {"gp":1.9,"raw":1.0,"cal":0.90,"ipm_y":0.98,"ipm_h":0.95,"ipm2d":0.85,"poly_h":0.95}.get(source_tag,1.0)
    base *= mul_src
    conf = float(np.clip(meas_conf, 0.05, 0.999))
    base /= (0.35 + 0.65*conf)
    ang = float(abs(angle_cam_deg))
    # Lower sensitivity to angle + floor
    ang_term = (1.0 + (ang/32.0)**2)
    ang_term = max(0.90, ang_term)
    base *= ang_term
    if y_bottom is not None:
        rel_gp = np.clip((y_bottom - 0.55*H) / (0.45*H), 0.0, 1.0)
        base *= (1.05 - 0.08*rel_gp)
    r_ema = res_ema.get(f"Rsrc:{source_tag}", default=base)
    base = 0.35*base + 0.65*float(np.clip(r_ema, 3.0, 64.0))
    return float(np.clip(base, 3.0, 42.0))



def _clamp_plot_val(v, lo, hi):
    if v is None: return None
    try:
        if not np.isfinite(v): return None
    except Exception:
        return None
    return float(np.clip(float(v), lo, hi))





# ================== GRAPHS ==================
class MetricSeries:
    def __init__(self, maxlen=420):
        self.pred=deque(maxlen=maxlen)
        self.meas=deque(maxlen=maxlen)
        self.fused=deque(maxlen=maxlen)
    def push(self, p=None, m=None, f=None):
        self.pred.append(np.nan if p is None else float(p))
        self.meas.append(np.nan if m is None else float(m))
        self.fused.append(np.nan if f is None else float(f))
    def rmse(self):
        a = np.array(self.pred, np.float32); b = np.array(self.meas, np.float32)
        mask = np.isfinite(a) & np.isfinite(b)
        if not mask.any(): return np.nan
        d = (a[mask] - b[mask]).astype(np.float32)
        if d.size >= 10:
            lo, hi = np.percentile(d, [1.0, 99.0])
            d = np.clip(d, lo, hi)
        return float(np.sqrt(np.mean(d*d)))


class Charts:
    def __init__(self, w=1100):
        self.series = {
            "distance_m":    MetricSeries(),
            "ego_speed_mps": MetricSeries(),
            "truck_speed_mps": MetricSeries(),
            "rel_speed_mps": MetricSeries(),
            "rel_angle_deg": MetricSeries(),
            "yaw_ego_deg":   MetricSeries(),
            "yaw_tgt_deg":   MetricSeries(),
            "yaw_rel_deg":   MetricSeries(),
        }
        self.big_w=w
        self.show=False
        self._win_created=False

        self.rec_on = CHARTS_REC_ON
        self.writers = {}
        self.last_panes = {}
        self.panel_size = (520, 160)
        self.yaw_size   = (self.big_w-28, 140)
        self._last_leader_rec = None  # added



        from collections import deque as _dq  # just in case
        self.methods_distance = {k: _dq(maxlen=420) for k in ["raw","cal","gp","ipm_y","ipm_h","poly_h","ipm2d","ipm2d_off","kf"]}
        self._palette = [(80,255,120),(180,220,255),(0,200,255),(255,180,80),(160,130,255),
                        (80,160,255),  # poly_h
                        (255,120,180),(60,220,220),(200,200,200)]
        self._labels  = ["raw","cal","gp","ipm_y","ipm_h","poly_h","ipm2d","ipm2d_off","kf"]




    def _ensure_writer(self, key, size):
        if key in self.writers: return self.writers[key]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        path = os.path.join(CHARTS_DIR, f"{key}.mp4")
        self.writers[key] = cv2.VideoWriter(path, fourcc, CAPTURE_FPS, size)
        return self.writers[key]

    def _draw_line_series(self, pane, arr, color, thickness, h=None):
        if h is None: h = pane.shape[0]
        w = pane.shape[1]
        if len(arr)<2: return
        xs = np.linspace(0, w-1, num=len(arr)).astype(int)
        arr = np.array(arr, np.float32)
        valid = np.isfinite(arr)
        if valid.sum() < 2: return
        v = arr[valid]
        vmin, vmax = np.percentile(v, [5, 95])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin + 1.0
        last_pt = None
        for i in range(len(arr)):
            if not np.isfinite(arr[i]):
                last_pt=None
                continue
            ny = (arr[i] - vmin) / (vmax - vmin)
            ny = float(np.clip(ny, 0.0, 1.0))
            yi = int(round(h - 1 - ny * (h - 1)))
            pt = (int(xs[i]), int(yi))
            if last_pt is not None:
                cv2.line(pane, last_pt, pt, color, thickness, cv2.LINE_AA)
            last_pt = pt

    def _almost_same(self, a, b):
        a = np.array(a, np.float32); b = np.array(b, np.float32)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 8: return False
        mae = float(np.mean(np.abs(a[m]-b[m])))
        rng = float(np.nanmax(a[m]) - np.nanmin(a[m]) + 1e-6)
        return mae < 0.02*max(1.0, rng)

    def _draw_panel(self, title, s:MetricSeries, w, h, show_fused=True):
        pane = np.zeros((h,w,3), np.uint8); pane[:] = (30,30,30)
        # If fused is almost the same as pred, don't show it so green (pred) is visible
        show_fused = show_fused and (not self._almost_same(s.fused, s.pred))

        # 1) fused first (in the back)
        if show_fused: self._draw_line_series(pane, s.fused, (255,180,80), 2, h=h)
        # 2) then meas
        self._draw_line_series(pane, s.meas,  (180,220,255), 2, h=h)
        # 3) finally pred (on top)
        self._draw_line_series(pane, s.pred,  (80,255,120),  2, h=h)

        cv2.rectangle(pane, (0,0), (w-1,h-1), (70,70,70), 1)
        rm = s.rmse()
        t = f"{title} | RMSE={rm:.2f}" if np.isfinite(rm) else title
        cv2.putText(pane,t,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
        cv2.putText(pane,"meas(GT)",(w-280,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.6,(180,220,255),2,cv2.LINE_AA)
        cv2.putText(pane,"pred(est)",(w-188,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,255,120),2,cv2.LINE_AA)
        if show_fused: cv2.putText(pane,"fused(KF)",(w-101,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,180,80),2,cv2.LINE_AA)
        return pane
    

    
    def push_dist_methods(self, raw=None, cal=None, gp=None, ipm_y=None, ipm_h=None, poly_h=None, ipm2d=None, kf=None, ipm2d_off=None):
        vals = [raw, cal, gp, ipm_y, ipm_h, poly_h, ipm2d, ipm2d_off, kf]
        for key, v in zip(self._labels, vals):
            self.methods_distance[key].append(np.nan if v is None else float(v))


    def _draw_panel_multi(self, title, series_dict, w, h):
        pane = np.zeros((h,w,3), np.uint8); pane[:] = (30,30,30)
        # y-range from 5..95 percentile
        allv=[]
        for arr in series_dict.values():
            a = np.array(arr, np.float32)
            allv += list(a[np.isfinite(a)])
        if len(allv)<2:
            cv2.putText(pane, title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
            return pane
        vmin, vmax = np.percentile(allv, [5,95])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax<=vmin:
            vmax = vmin + 1.0
        wpx, hpx = w, h
        for i, key in enumerate(self._labels):
            a = np.array(series_dict[key], np.float32)
            valid = np.isfinite(a)
            if valid.sum()<2: continue
            xs = np.linspace(0, wpx-1, num=len(a)).astype(int)
            last=None
            for j in range(len(a)):
                if not np.isfinite(a[j]): last=None; continue
                ny = (a[j]-vmin)/(vmax-vmin); ny=float(np.clip(ny,0,1))
                yi = int(round(hpx-1 - ny*(hpx-1)))
                pt = (int(xs[j]), yi)
                if last is not None:
                    cv2.line(pane, last, pt, self._palette[i%len(self._palette)], 1, cv2.LINE_AA)
                last = pt
        cv2.rectangle(pane,(0,0),(wpx-1,hpx-1),(70,70,70),1)
        cv2.putText(pane, title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
        # legend
        x0, y0 = 8, hpx-10
        for i, key in enumerate(self._labels):
            cv2.putText(pane, key,(x0, y0),cv2.FONT_HERSHEY_SIMPLEX,0.45,self._palette[i%len(self._palette)],1,cv2.LINE_AA)
            x0 += 58
        return pane


    def _draw_panel_series(self, title, arr, w, h):
        pane = np.zeros((h,w,3), np.uint8); pane[:] = (30,30,30)
        a = np.array(list(arr), np.float32)
        valid = np.isfinite(a)
        if valid.sum() >= 2:
            v = a[valid]
            vmin, vmax = np.percentile(v, [5,95])
            if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax<=vmin:
                vmax = vmin + 1.0
            xs = np.linspace(0, w-1, num=len(a)).astype(int)
            last=None
            for i in range(len(a)):
                if not np.isfinite(a[i]): last=None; continue
                ny = (a[i]-vmin)/(vmax-vmin); ny=float(np.clip(ny,0,1))
                yi = int(round(h-1 - ny*(h-1)))
                pt=(int(xs[i]), yi)
                if last is not None:
                    cv2.line(pane, last, pt, (60,220,220), 2, cv2.LINE_AA)
                last=pt
        cv2.rectangle(pane,(0,0),(w-1,h-1),(70,70,70),1)
        cv2.putText(pane, title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
        return pane





    def draw_and_record(self):
        if not self.show and not self.rec_on:
            return
        margin = 14; gap=14; small_h=160
        cols=2; nsmall=5
        small_w = int((self.big_w - (cols+1)*gap) / cols)
        yaw_h  = 140
        Hc = margin + int(math.ceil(nsmall/cols))*(small_h + gap) + yaw_h + margin
        Wc = self.big_w
        grid = np.zeros((Hc, Wc, 3), np.uint8); grid[:] = (10,10,10)

        panels = [
            ("Distance (m)",        "distance_m"),
            ("Rel Speed (m/s)",    "rel_speed_mps"),
            ("Truck Speed (m/s)",  "truck_speed_mps"),
            ("Ego Speed (m/s)",    "ego_speed_mps"),
            ("Rel Angle (deg)",    "rel_angle_deg"),
        ]
        # draw small panels
        for i,(title,key) in enumerate(panels):
            r = i // cols; c = i % cols
            xi = gap + c*(small_w + gap)
            yi = margin + r*(small_h + gap)
            pane = self._draw_panel(title, self.series[key], small_w, small_h, show_fused=True)
            grid[yi:yi+small_h, xi:xi+small_w] = pane
            self.last_panes[key] = cv2.resize(pane, self.panel_size)

        # Place the multi-method distance panel in the empty slot of row 3 / column 2
        paneM = self._draw_panel_multi("Distance - methods", self.methods_distance, small_w, small_h)
        r = 2; c = 1  # third row, second column (empty slot when nsmall=5)
        xi = gap + c*(small_w + gap)
        yi = margin + r*(small_h + gap)
        grid[yi:yi+small_h, xi:xi+small_w] = paneM
        self.last_panes["distance_methods"] = cv2.resize(paneM, self.panel_size)
        # Dedicated IPM2D Offline panel
        pane_off = self._draw_panel_series("IPM2D Offline (m)", self.methods_distance["ipm2d_off"], small_w, small_h)
        self.last_panes["ipm2d_off"] = cv2.resize(pane_off, self.panel_size)


        # yaw panel
        yi = margin + int(math.ceil(nsmall/cols))*(small_h + gap)
        xi = gap; ww = Wc - 2*gap; hh = yaw_h
        yawpane = np.zeros((hh, ww, 3), np.uint8); yawpane[:] = (30,30,30)
        for name,key,col in [("yaw_ego","yaw_ego_deg",(180,220,255)),
                             ("yaw_tgt","yaw_tgt_deg",(80,255,120)),
                             ("yaw_rel","yaw_rel_deg",(255,180,80))]:
            ys = list(self.series[key].meas)
            self._draw_line_series(yawpane, ys, col, 2, h=hh)
        cv2.putText(yawpane,"Yaw (deg): ego(blue) / tgt(green) / rel(orange)",
                    (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
        cv2.rectangle(yawpane,(0,0),(ww-1,hh-1),(70,70,70),1)
        grid[yi:yi+hh, xi:xi+ww] = yawpane
        self.last_panes["yaw"] = cv2.resize(yawpane, self.yaw_size)

        if self.show:
            if not self._win_created:
                cv2.namedWindow("Graphs", cv2.WINDOW_NORMAL); self._win_created=True
            try: cv2.imshow("Graphs", grid)
            except: pass

        if self.rec_on:
            for key,img in self.last_panes.items():
                size = (img.shape[1], img.shape[0])
                vw = self._ensure_writer(key, size)
                vw.write(img)

    def save_final_images(self):
        for key,img in self.last_panes.items():
            cv2.imwrite(os.path.join(CHARTS_DIR, f"{key}_final.png"), img)

    def save_long_images(self, px_per_sample=2, h=200):
        """At the end of the run, saves a tall image of the full history for each series + yaw_long."""
        panels = [
            ("distance_m",   "Distance (m)"),
            ("rel_speed_mps","Rel Speed (m/s)"),
            ("truck_speed_mps","Truck Speed (m/s)"),
            ("ego_speed_mps","Ego Speed (m/s)"),
            ("rel_angle_deg","Rel Angle (deg)"),
        ]
        long_imgs = []
        for key,title in panels:
            s = self.series[key]
            n = max(len(s.meas), len(s.pred), len(s.fused))
            w = max(600, n * px_per_sample)
            pane = self._draw_panel(title, s, w, h, show_fused=True)
            outp = os.path.join(CHARTS_DIR, f"{key}_long.png")
            cv2.imwrite(outp, pane)
            long_imgs.append(pane)

        # --- yaw long (three series in one wide panel)
        # Set size based on number of samples
        n_yaw = max(len(self.series["yaw_ego_deg"].meas),
                    len(self.series["yaw_tgt_deg"].meas),
                    len(self.series["yaw_rel_deg"].meas))
        w_yaw = max(600, n_yaw * px_per_sample)
        hh = 160
        yawpane = np.zeros((hh, w_yaw, 3), np.uint8); yawpane[:] = (30,30,30)

        def _draw_series_line(arr, color):
            if len(arr)<2: return
            xs = np.linspace(0, w_yaw-1, num=len(arr)).astype(int)
            a = np.array(arr, np.float32)
            valid = np.isfinite(a)
            if valid.sum()<2: return
            v = a[valid]; vmin, vmax = np.percentile(v, [5,95])
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax<=vmin:
                vmax = vmin + 1.0
            last=None
            for i in range(len(a)):
                if not np.isfinite(a[i]): last=None; continue
                ny = (a[i]-vmin)/(vmax-vmin); ny = float(np.clip(ny,0,1))
                yi = int(round(hh-1 - ny*(hh-1)))
                pt=(int(xs[i]), yi)
                if last is not None:
                    cv2.line(yawpane, last, pt, color, 2, cv2.LINE_AA)
                last=pt

        _draw_series_line(list(self.series["yaw_ego_deg"].meas), (180,220,255))
        _draw_series_line(list(self.series["yaw_tgt_deg"].meas), (80,255,120))
        _draw_series_line(list(self.series["yaw_rel_deg"].meas), (255,180,80))
        cv2.putText(yawpane,"Yaw (deg): ego(blue) / tgt(green) / rel(orange)",
                    (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
        cv2.rectangle(yawpane,(0,0),(w_yaw-1,hh-1),(70,70,70),1)
        cv2.imwrite(os.path.join(CHARTS_DIR, "yaw_long.png"), yawpane)
        long_imgs.append(yawpane)
        # --- distance methods long ---
        n_dm = max(len(v) for v in self.methods_distance.values()) if self.methods_distance else 0
        w_dm = max(600, n_dm * px_per_sample)
        paneM_long = self._draw_panel_multi("Distance - methods", self.methods_distance, w_dm, h)
        cv2.imwrite(os.path.join(CHARTS_DIR, "distance_methods_long.png"), paneM_long)
        long_imgs.append(paneM_long)

        # --- ipm2d_off long (single series) ---
        n_off = len(self.methods_distance["ipm2d_off"])
        w_off = max(600, n_off * px_per_sample)
        pane_off_long = self._draw_panel_series("IPM2D Offline (m)", self.methods_distance["ipm2d_off"], w_off, h)
        cv2.imwrite(os.path.join(CHARTS_DIR, "ipm2d_off_long.png"), pane_off_long)
        long_imgs.append(pane_off_long)


        # Vertical collage of all
        gap = 8
        W = max(img.shape[1] for img in long_imgs)
        H = sum(img.shape[0] for img in long_imgs) + gap*(len(long_imgs)+1)
        collage = np.zeros((H, W, 3), np.uint8); collage[:] = (12,12,12)
        y = gap
        for img in long_imgs:
            collage[y:y+img.shape[0], 0:img.shape[1]] = img
            y += img.shape[0] + gap
        cv2.imwrite(os.path.join(CHARTS_DIR, "charts_all_long.png"), collage)


    def release(self):
        for k,vw in self.writers.items():
            try: vw.release()
            except: pass
        self.writers.clear()

    def small_sparklines(self, frame, x=16, y=170, w=280, h=64, vgap=6):
        keys = [("Dist(m)","distance_m"), ("RelV","rel_speed_mps"),
                ("TgtV","truck_speed_mps"), ("EgoV","ego_speed_mps")]
        for i,(title,key) in enumerate(keys):
            yy = y + i*(h+vgap)
            if yy+h > frame.shape[0] or x+w > frame.shape[1]: break
            pane = self._draw_panel(title, self.series[key], w, h, show_fused=False)
            frame[yy:yy+h, x:x+w] = pane


charts = Charts(w=1100)

# ================== HUD/Text helpers ==================
def draw_hud(frame, lines, x=16, y=16, pad=10, lh=28, alpha=0.35):
    maxw=0
    for txt in lines:
        (tw,_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        maxw = max(maxw, tw)
    htot = lh*len(lines) + pad
    wtot = maxw + 2*pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (x,y), (x+wtot, y+htot), (0,0,0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    yy = y + pad
    for txt in lines:
        cv2.putText(frame, txt, (x+pad, yy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245,245,245), 2, cv2.LINE_AA)
        yy += lh

def draw_label_multiline(img, x, y, text_parts, color=(0,0,0), bg=(255,255,255), max_w=None, line_gap=2, scale=0.6):
    # text_parts: list of segments. We used ' | ' as a separator; here we wrap to multiple lines to keep within the box.
    if max_w is None: max_w = img.shape[1] - x - 8
    lines=[]
    curr=""
    for seg in text_parts:
        candidate = seg if curr=="" else (curr + " | " + seg)
        (tw,th),_ = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        if tw <= max_w:
            curr = candidate
        else:
            if curr: lines.append(curr)
            curr = seg
    if curr: lines.append(curr)
    # Background size
    w_max=0; h_tot=0
    sizes=[]
    for ln in lines:
        (tw,th),_ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        sizes.append((tw,th)); w_max=max(w_max,tw); h_tot += th + line_gap + 6
    bx = max(1, min(x, img.shape[1]-w_max-10))
    by = max(1, y - (h_tot+6))
    cv2.rectangle(img, (bx-4, by), (bx+w_max+8, by+h_tot+6), bg, -1, cv2.LINE_AA)
    yy=by+6
    for ln,(tw,th) in zip(lines,sizes):
        cv2.putText(img, ln, (bx+4, yy+th), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        yy += th + line_gap + 6

# ================== Mouse & Windows ==================
cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
def on_mouse(ev,x,y,flags,param):
    global CAL, rz_clicks, rz_pts
    if not CAL: return
    if ev==cv2.EVENT_LBUTTONDOWN:
        rz_clicks.append((x,y)); print(f"[RZ] click {len(rz_clicks)}:",(x,y))
        if len(rz_clicks)==4:
            rz_pts=_order_quad_clockwise(rz_clicks); rz_clicks=[]; _save_rz(rz_pts); CAL=False; print("[RZ] calibration finished.")
cv2.setMouseCallback("Preview", on_mouse)

# ================== Helpers ==================
def safe(v):
    return CSV_MISSING if (v is None or v=="" or (isinstance(v,float) and not np.isfinite(v))) else v

def _video_toggle(start: bool):
    global _video_writer, VIDEO_REC_ON
    if start and not VIDEO_REC_ON:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        _video_writer = cv2.VideoWriter(VIDEO_PATH, fourcc, CAPTURE_FPS, (W, H))
        VIDEO_REC_ON = True
        print("[VIDEO] recording -> ON:", VIDEO_PATH)
    elif (not start) and VIDEO_REC_ON:
        try:
            if _video_writer is not None:
                _video_writer.release()
        except:
            pass
        _video_writer = None
        VIDEO_REC_ON = False
        print("[VIDEO] recording -> OFF")


def _yaw_deg(rot):
    y = float(rot.yaw)
    while y>180: y-=360
    while y<-180: y+=360
    return y

# ================== MAIN LOOP ==================
quit_flag=False
processed_id=-1
frame_counter=0
ttc_disp_ema=None
t_last = time.time()
fps_ema=None

try:
    for _ in range(5): world.tick()
    # ---- Start video recording automatically from the very beginning
    if not VIDEO_REC_ON:
        _video_toggle(True)


    while not quit_flag:
        world.tick()
        if latest_rgb is None or latest_frame_id==processed_id:
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                quit_flag = True
            elif k in (ord('1'), ord('2'), ord('3'), ord('4')):
                weather.keypress(k)  # internally calls set_class and _sim_start
            continue


        frame=latest_rgb.copy()
        # Auto-Weather (if best.pt exists)
        _, _newc = weather.auto_update(frame, seg=latest_seg, depth=latest_depth)
        CLASS_NAME = weather.current  # always a single source of truth

        # Per-frame weather log
        probs_now = weather.probs()
        topc, topv = max(probs_now.items(), key=lambda kv: kv[1]) if probs_now else ("NA", 0.0)
        WX_ROWS.append({
            "frame_idx": frame_counter,
            "time_s": frame_counter / float(CAPTURE_FPS),
            "current": weather.current,
            "top": topc,
            "top_conf": float(topv),
            **{f"prob_{k}": float(v) for k,v in probs_now.items()}
        })



        # Visual effects on the display/save frame (depth/seg sensors are separate)
        frame = weather.apply_visuals(frame, seg=latest_seg, depth=latest_depth)

        gray_now = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        processed_id=latest_frame_id

        # FPS
        t_now = time.time()
        dt_disp = t_now - t_last
        t_last = t_now
        fps = 1.0/max(1e-6, dt_disp)
        fps_ema = fps if fps_ema is None else (0.85*fps_ema + 0.15*fps)

        # --- EGO speed (GT) + Δloc/Δt ---
        try:
            v=ego.get_velocity(); v_mps=float((v.x*v.x+v.y*v.y+v.z*v.z)**0.5)
        except: v_mps=0.0
        v_mps_est = None; v_mps_est_corr = None
        loc_e = ego.get_transform().location
        now_t = processed_id / float(CAPTURE_FPS)
        if prev_ego_state is not None:
            loc_prev, t_prev = prev_ego_state
            dt = max(1e-6, now_t - t_prev)
            d_move = loc_e.distance(loc_prev)
            v_mps_est = d_move / dt
            vel_bias.add(v_mps_est, v_mps)
            v_mps_est_corr = vel_bias.apply(v_mps_est)
        prev_ego_state = (loc_e, now_t)

        # --- Visual EGO speed via flow + fused ---
        flow_mag, ntracks = visual_ego_speed(gray_now, latest_seg)
        if flow_mag is not None:
            flow_cal.add(flow_mag, v_mps if USE_GT_IN_VFLOW else max(v_mps, 1e-6))
        v_mps_flow = flow_cal.predict(flow_mag, v_est_corr=v_mps_est_corr, v_gt=(v_mps if USE_GT_IN_VFLOW else None))
        # fused
        if (v_mps_flow is not None) and (v_mps_est_corr is not None):
            rel = min(1.0, max(0.0, (ntracks-30)/200.0))
            spd = min(1.0, v_mps/25.0)
            w_flow = 0.35 + 0.45*rel + 0.20*spd
            w_dr   = 1.0 - w_flow
            v_mps_fused = w_flow*v_mps_flow + w_dr*v_mps_est_corr
        elif v_mps_flow is not None:
            v_mps_fused = v_mps_flow
        else:
            v_mps_fused = v_mps_est_corr if v_mps_est_corr is not None else v_mps

        ego_off.update(v_mps, v_mps_fused)
        offset_dyn = ego_off.value() if ego_off.ready else (EGO_SPEED_OFFSET if APPLY_EGO_SPEED_OFFSET else 0.0)
        v_mps_fused_corr = max(0.0, (v_mps_fused if v_mps_fused is not None else 0.0) + offset_dyn)

            

        # RZ base quad
        base_quad = [tuple(map(int,p)) for p in (rz_pts or [])] if (MANUAL and rz_pts) else base_quad_auto(W,H)

        # stop-scale
        t_split, mu, s_stop, s0 = stopping_scale(v_mps_fused or v_mps or 0.0, CLASS_NAME)
        s_ratio = s_stop/max(s0,1e-6)

        # --- Boxes + Split + Smooth
        boxes=vehicle_boxes(latest_seg, min_area=220)
        boxes=refine_boxes(latest_seg, latest_depth, boxes, VEHICLE_IDS, ROAD_IDS)

        tmp=[]
        for b in boxes:
            for bb in split_by_valley(latest_seg, b): tmp.append(bb)
        boxes = tmp

        tmp=[]
        for b in boxes:
            x,y,w,h=b
            if w>80:
                for bb in split_by_cc(latest_seg, b):
                    tmp.append(bb)
            else:
                tmp.append(b)
        boxes = smooth_boxes(tmp, alpha=0.35)

        per_box=[]
        v_close_max = 0.0
        fx,fy,cxp,cyp = cam_intrinsics(W,H,FOV)
        used_actor_ids=set()

        # Leader for charts
        leader=None; leader_score=-1e9

        for box in boxes:
            pred = dominant_vehicle_class(latest_seg, box)
            if STRICT_TRUCK_ONLY and pred != TRUCK_ID: continue

            x,y,w,h = box
            cx = bottom_weighted_cx(latest_seg, box)        # ← instead of the simple center
            cy = int(y + h - 2)
            y_bottom = y + h

            # depth raw (band robust + temporal)
            dist_raw = None; band=None; iqr_band=None
            if latest_depth is not None:
                xx = np.linspace(x+2, x+w-3, num=max(5, int(max(3, w/6)))).astype(int)
                yy2 = max(0, min(H-2, y+h-2))
                yy1 = max(0, yy2 - max(8, int(0.12*h)))
                vals=[]
                for xi in xx:
                    col_seg = latest_seg[yy1:yy2, xi:xi+1]
                    col_dep = latest_depth[yy1:yy2, xi:xi+1]
                    m = np.isin(col_seg, list(VEHICLE_IDS))
                    if m.any():
                        vvv = col_dep[m].astype(np.float32)
                        if vvv.size>0: vals.append(np.median(vvv))
                if len(vals)>=5:
                    vals = np.sort(np.array(vals, np.float32))
                    k = int(0.2*len(vals)); vals = vals[k:len(vals)-k] if len(vals)-2*k>=1 else vals
                    raw_med = float(np.mean(vals))
                    band = bottom_band_stats(latest_depth, latest_seg, box)
                    iqr_band = band.get("iqr", np.nan) if band else np.nan
                    trk_id = f"box_{x}_{y}"
                    band_hist[trk_id].add(raw_med)
                    med_t = band_hist[trk_id].robust()
                    dist_raw = (0.6*raw_med + 0.4*(med_t if med_t is not None else raw_med))

            # ground-plane (GP)
            dist_gp = ground_plane_distance_from_foot(y_bottom, fy, cyp)

            # calibrated
            dist_cal = depth_cal.apply(dist_raw) if dist_raw is not None else None

            # IPM2D predictions: both online and offline
            d_ipm2d_on = yipm.predict(y_bottom, h) if (USE_IPM_Y or USE_IPM_H) else None
            d_ipm2d_off, conf_ipm2d = (None, None)
            if OFFLINE_IPM is not None:
                d_ipm2d_off, conf_ipm2d = _ipm_offline_predict(y_bottom, h, H)

            # pre-fusion conf calibration: use best available ref before GT (cal > gp)
            ref_for_conf_pre = dist_cal if dist_cal is not None else dist_gp
            if d_ipm2d_off is not None:
                conf_ipm2d = off_conf_ema.calibrate(conf_ipm2d, d_ipm2d_off, ref_for_conf_pre)
            




            # For fusion: prefer offline if available
            d_ipm2d = d_ipm2d_off if (d_ipm2d_off is not None) else d_ipm2d_on

            d_ipm_y = yipm.predict(y_bottom, max(h,1e-3)) if USE_IPM_Y else None
            d_ipm_h = yipm.predict(max(2,y_bottom), h)   if USE_IPM_H else None

            # NEW: polynomial distance from box height
            d_poly_h = curvefit_height_distance(h, H) if USE_CURVEFIT_H else None
            

            ang_cam = np.degrees(np.arctan((cx - cxp)/fx))  # arctan is sufficient
            # corrected angle
            ang_hat = ang_bias.apply(ang_cam)
            ang_eff = (ang_bias.apply(ang_cam) if ang_bias.ready else (ang_cam + ANG_CAM_OFFSET_DEG))



            # fusion
            dist_meas, meas_src, meas_conf = fuse_distance(dist_raw, dist_cal, dist_gp, d_ipm_y, d_ipm_h, d_ipm2d, d_poly_h,
                                                           y_bottom, h, stats=band, angle_cam_deg=ang_eff,
                                                           conf_ipm2d=conf_ipm2d, meas_conf_hint=None)

            # geom (fallback)
            dist_geom_val = None; dist_geom_str=""
            z_for_geom = dist_raw if dist_raw is not None else (dist_meas if dist_meas is not None else None)
            if z_for_geom is not None:
                ptw_for_geom = pixel_to_world(cx, cy, z_for_geom, rgb_cam)
                dist_geom_val = ego.get_transform().location.distance(ptw_for_geom)
                dist_geom_str = f"{dist_geom_val:.3f}"

            # match actor
            depth_for_match = dist_meas if dist_meas is not None else (dist_raw if dist_raw is not None else dist_gp)
            match = actor_match_strong(world, box, rgb_cam, depth_for_match, ego.id, used_actor_ids)


            tgt=None; match_px_str=""; actor_id_str=""
            d_gt_val=None; v_tgt=0.0; v_rel_los=0.0; ang=0.0
            if match is not None:
                tgt, match_px, d_cam = match
                actor_id_str = str(tgt.id)
                match_px_str = f"{match_px:.1f}"
                v_t = tgt.get_velocity()
                v_tgt = float(np.linalg.norm([v_t.x, v_t.y, v_t.z]))
                ve = ego.get_velocity()
                vrel = carla.Vector3D(v_t.x-ve.x, v_t.y-ve.y, v_t.z-ve.z)
                pe = ego.get_transform().location; pt = tgt.get_transform().location
                dx, dy = (pt.x - pe.x), (pt.y - pe.y)
                fwd = ego.get_transform().get_forward_vector()
                fxw, fyw = fwd.x, fwd.y
                dot = (dx*fxw + dy*fyw)
                norms = max(1e-6, (dx*dx + dy*dy)**0.5) * max(1e-6, (fxw*fxw + fyw*fyw)**0.5)
                ang = float(np.degrees(np.arccos(np.clip(dot / norms, -1.0, 1.0))))
                ang_bias.add(ang_cam, ang)
                n = np.array([pt.x-pe.x, pt.y-pe.y, pt.z-pe.z], np.float32)
                d_gt_val = float(np.linalg.norm(n))
                if d_gt_val > 1e-6:
                    n_hat = n / d_gt_val
                    vrel_vec = np.array([vrel.x, vrel.y, vrel.z], np.float32)
                    v_rel_los = -float(np.dot(vrel_vec, n_hat))





            # post-match: update EMA using best ref (GT preferred > cal > gp)
            if d_ipm2d_off is not None:
                ref_for_conf_post = d_gt_val if d_gt_val is not None else (dist_cal if dist_cal is not None else dist_gp)
                off_conf_ema.update(d_ipm2d_off, ref_for_conf_post)


            # fit updates
            if (dist_raw is not None) and (d_gt_val is not None):
                depth_cal.add(dist_raw, d_gt_val)
                yipm.add(y_bottom, h, d_gt_val)

            
            # KF
            source_tag = meas_src if meas_src is not None else "raw"
            if USE_GT_IN_KF and (d_gt_val is not None):
                meas_for_kf = d_gt_val; source_tag="gt"; meas_conf=0.99
            else:
                mlist = [dist_meas, dist_geom_val, dist_cal, dist_raw, dist_gp, d_ipm2d]
                meas_for_kf = next((m for m in mlist if m is not None), None)

            # build the filter key before use
            key_kf = (tgt.id if tgt is not None else f"box_{x}_{y}")

            # if the source changed, temporarily increase R to soften jumps
            _last_src = getattr(track_kf[key_kf], "_last_src", None)
            R_used = 9.0 if source_tag=="gt" else kf_R_from_all(
                band, source_tag,
                meas_conf=(meas_conf if meas_conf is not None else 0.5),
                angle_cam_deg=ang_cam, y_bottom=y_bottom
            )
            if (_last_src is not None) and (_last_src != source_tag) and source_tag != "gt":
                R_used *= 1.28   # قبلاً 1.20

            track_kf[key_kf]._last_src = source_tag

            # pseudo-velocity from distance derivative (robust)
            z_prev, t_prev = _prev_meas_for_v[key_kf]
            v_meas = None; Rv = None
            # use SG derivative instead of simple two-point difference
            sg = sg_deriv[key_kf]
            d_dot = None
            if meas_for_kf is not None:
                d_dot = sg.add(meas_for_kf, now_t)   # d(z)/dt
            if (d_dot is not None) and (abs(d_dot) <= 80.0) and (meas_for_kf is not None) and (2.0 <= meas_for_kf <= 200.0):
                v_meas = -d_dot
                base_rv = max(5.0, 0.35*R_used) + 0.015*abs(float(meas_for_kf))
                Rv = base_rv * (1.0 + 0.5*float(R_used>20.0))

            # update last measurement for compatibility with existing code
            _prev_meas_for_v[key_kf] = (meas_for_kf, now_t)

            # === dynamic q_a (immediately before step)
            _est_d = meas_for_kf if (meas_for_kf is not None) else (dist_cal if dist_cal is not None else dist_gp)
            _is_near = (_est_d is not None and _est_d <= 20.0)
            _is_mid  = (_est_d is not None and 20.0 < _est_d <= 45.0)

            # closing-source: first LOS if positive; otherwise if v_meas is positive
            _vclose_src = 0.0
            if (v_rel_los is not None) and (v_rel_los > 0.0):
                _vclose_src = float(v_rel_los)
            elif (v_meas is not None) and (v_meas > 0.0):
                _vclose_src = float(v_meas)

            q_a = 0.50 + (0.30 if _is_near else (0.18 if _is_mid else 0.10)) + 0.012*min(80.0, abs(_vclose_src)*3.6)
            q_a = float(np.clip(q_a, 0.45, 1.10))






            st, st_smooth, q_scale = track_kf[key_kf].step(
                meas_for_kf, now_t,
                R=R_used, q_a=q_a, innovation_gate=3.0, reject_outlier=True, z_src=source_tag,
                v_meas=v_meas, Rv=Rv)


            dist_kf, v_los_kf, a_kf = float(st[0]), float(st[1]), float(st[2])
            dist_kf_s = float(st_smooth[0])
            v_rel_est = -v_los_kf

            # closing speed
            v_close = v_rel_los if v_rel_los>VREL_EPS else (v_rel_est if v_rel_est>VREL_EPS else 0.0)
            v_close_max = max(v_close_max, v_close)




            # target speed estimate
            v_forward = 0.0
            try:
                fwd = ego.get_transform().get_forward_vector()
                v_forward = (v.x*fwd.x + v.y*fwd.y + v.z*fwd.z)
            except: pass
            v_target_est = max(0.0, v_forward - v_rel_est) if (v_rel_est is not None) else None

            # v_close for TTC
            v_close_for_ttc = v_rel_los if (v_rel_los is not None and v_rel_los > VREL_EPS) else \
                            (v_rel_est if (v_rel_est is not None and v_rel_est > VREL_EPS) else 0.0)

            ttc_val = None
            if (dist_kf_s is not None) and (dist_kf_s > TTC_MIN_DIST_M) and (v_close_for_ttc > VREL_EPS):
                ttc_val = min(dist_kf_s / v_close_for_ttc, CLAMP_TTC_MAX)

            # THW
            thw_val = None
            if (v_mps_fused_corr or 0.0) > VREL_EPS and (dist_kf_s is not None):
                thw_val = dist_kf_s / max(VREL_EPS, (v_mps_fused_corr or 0.0))

            # TTC_true (only when GT and v_rel_los are valid)
            ttc_true_val = None
            if (d_gt_val is not None) and (d_gt_val > TTC_MIN_DIST_M) and (v_rel_los is not None) and (v_rel_los > VREL_EPS):
                ttc_true_val = min(d_gt_val / v_rel_los, CLAMP_TTC_MAX)

            # TTC* (min)
            ttc_star_val = None
            if (ttc_val is not None) and (thw_val is not None):
                ttc_star_val = min(ttc_val, thw_val)
            elif thw_val is not None:
                ttc_star_val = thw_val

            # فلگ طبقه‌بندی (اگر GT داریم)
            ttc_true_lt3s_val = (1 if (ttc_true_val is not None and ttc_true_val < 3.0) else (CSV_MISSING))


            rec = dict(
                box=box, pred=pred,
                dist_ipm2d_on=d_ipm2d_on,
                dist_ipm2d_off=d_ipm2d_off,
                ipm2d_off_conf=(conf_ipm2d if conf_ipm2d is not None else 0.0),
                dist_raw=dist_raw, dist_geom_val=dist_geom_val, dist_geom_str=(f"{dist_geom_val:.3f}" if dist_geom_val is not None else ""),
                dist_gp=dist_gp, dist_cal=dist_cal, dist_meas=dist_meas,
                tgt=tgt, match_px_str=match_px_str, actor_id_str=actor_id_str,
                d_gt_val=d_gt_val, v_tgt=v_tgt, v_rel_los=v_rel_los, ang=ang, ang_cam=ang_cam, ang_hat=ang_hat, ang_eff=ang_eff,
                dist_kf=dist_kf, dist_kf_s=dist_kf_s, dist_poly_h=d_poly_h, v_rel_est=v_rel_est, ttc=ttc_val,
                thw=thw_val,
                ttc_true=ttc_true_val,
                ttc_star=ttc_star_val,
                ttc_true_lt3s=ttc_true_lt3s_val, v_close=v_close,
                dist_ipm_y=d_ipm_y, dist_ipm_h=d_ipm_h, v_target_est=v_target_est,
                meas_src=source_tag, meas_conf=meas_conf if meas_conf is not None else 0.0,
                iqr_band=iqr_band, R_used=R_used, Q_scale=q_scale
            )

            per_box.append(rec)

            # Leader
            score = 0.0
            if d_gt_val is not None: score += max(0, 120 - d_gt_val)
            score += 4.0*max(0, v_close)
            score += 8.0*(1.0 if rec["actor_id_str"] else 0.0)
            if score > leader_score:
                leader_score = score
                leader = rec
                charts._last_leader_rec = rec  # added

        # split threshold
        t_split_rel = stopping_scale_rel(v_close_max, CLASS_NAME) if v_close_max>VREL_EPS else t_split
        t_split_eff = max(t_split, t_split_rel)
        py, pr, edges = build_polys_horizontal(latest_seg, base_quad, t_split_eff)
        draw_polys(frame, py, pr)
        

        # Optional MERGE
        split_mode = "CC+Valley"
        if MERGE_BY_ACTOR and per_box:
            groups = defaultdict(list)
            for r in per_box:
                gid = r["actor_id_str"] if r["actor_id_str"] else f"box_{r['box'][0]}_{r['box'][1]}"
                groups[gid].append(r)
            per_box_merged=[]
            for gid, items in groups.items():
                if len(items)==1:
                    per_box_merged.append(items[0]); continue
                base_area = max([it["box"][2]*it["box"][3] for it in items])
                xs=[x for it in items for x in [it["box"][0], it["box"][0]+it["box"][2]]]
                ys=[y for it in items for y in [it["box"][1], it["box"][1]+it["box"][3]]]
                x1,y1,x2,y2 = min(xs),min(ys),max(xs),max(ys)
                merged_box = (x1,y1,x2-x1,y2-y1)
                if (merged_box[2]*merged_box[3]) > MERGE_GROWTH_MAX*base_area:
                    per_box_merged.append(max(items, key=lambda it: it["v_close"])); continue
                def med(field):
                    vals=[it[field] for it in items if it[field] is not None and np.isfinite(it[field])]
                    return float(np.median(vals)) if vals else None
                r0 = max(items, key=lambda it: it["v_close"])
                r0["box"]=merged_box
                for fld in ["dist_meas","dist_kf","dist_kf_s","dist_raw","dist_cal","dist_gp","d_gt_val","v_rel_est","v_rel_los","ttc","dist_ipm_y","dist_ipm_h","v_target_est","meas_conf","R_used","Q_scale","iqr_band"]:
                    if fld in r0:
                        mv = med(fld)
                        if mv is not None: r0[fld]=mv
                per_box_merged.append(r0)
            per_box = per_box_merged
            split_mode += "+MERGE"

        now_sec = frame_counter / float(CAPTURE_FPS)
        any_red = any(hazard_level_bbox_horizontal(r["box"], edges) == "red" for r in per_box)
        if any_red and not prev_any_red:
            danger_hits.append(now_sec)
        prev_any_red = any_red





        # If no boxes, write a CSV row filled with NA
        leader_id_for_csv = leader["actor_id_str"] if leader is not None else ""
        if not per_box:
            csv_w.writerow([
                int(time.time()), CLASS_NAME, "MANUAL" if (MANUAL and rz_pts) else "AUTO",
                f"{v_mps:.3f}", f"{mu:.2f}", f"{s_stop:.3f}", f"{s0:.3f}", f"{s_ratio:.3f}",
                f"{t_split:.3f}", f"{t_split_rel:.3f}", f"{t_split_eff:.3f}", int(USE_GT_IN_KF),
                CSV_MISSING,CSV_MISSING,CSV_MISSING,CSV_MISSING,
                CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING,
                "none", CSV_MISSING, CSV_MISSING, CSV_MISSING, "none",
                CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING,
                CSV_MISSING, CSV_MISSING,
                CSV_MISSING, f"{depth_cal.ab[0][0]:.4f}", f"{depth_cal.ab[0][1]:.4f}", depth_cal.mode,
                CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING,
                CSV_MISSING, CSV_MISSING, split_mode,
                CSV_MISSING, CSV_MISSING,
                CSV_MISSING, f"{ntracks}", CSV_MISSING, CSV_MISSING, CSV_MISSING,
                CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING, CSV_MISSING,
                (leader_id_for_csv if leader_id_for_csv else CSV_MISSING),
                CSV_MISSING, CSV_MISSING,            # yaw_ego_deg, yaw_tgt_deg
                CSV_MISSING,                         # yaw_rel_deg
                CSV_MISSING,                         # angle_hat_deg  ⟵ (NEW: positioned after angle_cam_deg)
                CSV_MISSING, CSV_MISSING,            # dist_ipm2d_off, ipm2d_off_conf
                CSV_MISSING                          # dist_poly_h  (NEW)
            ])
            csv_f.flush()


        # ===== Draw boxes + labels + CSV =====
        ego_yaw = _yaw_deg(ego.get_transform().rotation)
        tgt_yaw = None; rel_yaw=None
        if leader is not None and leader["tgt"] is not None:
            tgt_yaw = _yaw_deg(leader["tgt"].get_transform().rotation)
            if tgt_yaw is not None:
                rel_yaw = tgt_yaw - ego_yaw
                if rel_yaw>180: rel_yaw-=360
                if rel_yaw<-180: rel_yaw+=360

        for rec in per_box:
            x,y,w,h = rec["box"]; pred = rec["pred"]
            name = "truck" if pred == TRUCK_ID else ("vehicle" if pred is not None else "unknown")
            level = hazard_level_bbox_horizontal(rec["box"], edges)
            col=(0,255,0) if level=="green" else ((0,255,255) if level=="yellow" else (0,0,255))
            cv2.rectangle(frame,(x,y),(x+w,y+h),col,2,cv2.LINE_AA)

            # ---- TTC/THW from rec (no recomputation)
            thw      = rec["thw"]
            ttc      = rec["ttc"]
            ttc_true = rec["ttc_true"]
            ttc_star = rec["ttc_star"]

            # display/EMA only
            ttc_star_disp = None if ttc_star is None else min(ttc_star, CLAMP_TTC_MAX)
            if ttc_star_disp is not None and ttc_star_disp >= TTC_SAFE_SEC:
                ttc_star_disp = CLAMP_TTC_MAX
            if ttc_star_disp is not None:
                ttc_disp_ema = (0.6*(ttc_disp_ema if ttc_disp_ema is not None else ttc_star_disp) + 0.4*ttc_star_disp)




            # ===== Labels based on LABEL_MODE =====
            parts=[name]
            if LABEL_MODE==0:  # Best
                # best distance and GT
                best_d = rec['dist_kf_s'] if rec['dist_kf_s'] is not None else (rec['dist_meas'] if rec['dist_meas'] is not None else rec['dist_cal'])
                if best_d is not None: parts.append(f"d* {best_d:.1f}m")
                if rec['d_gt_val'] is not None: parts.append(f"GT {rec['d_gt_val']:.1f}m")
                if ttc_star_disp is not None: parts.append(f"TTC* {(ttc_disp_ema if ttc_disp_ema is not None else ttc_star_disp):.1f}s")
            elif LABEL_MODE==1:  # Compact
                if rec['dist_meas'] is not None: parts.append(f"d* {rec['dist_meas']:.1f}m")
                if ttc_star_disp is not None: parts.append(f"TTC {ttc_star_disp:.1f}s")

                parts.append(f"vr {rec['v_rel_los']:.1f}")
                parts.append(f"ang {rec['ang']:.1f}")
            else:  # Full
                if rec["dist_raw"] is not None:
                    if rec["dist_cal"] is not None: parts.append(f"raw {rec['dist_raw']:.1f}m -> cal {rec['dist_cal']:.1f}m")
                    else: parts.append(f"raw {rec['dist_raw']:.1f}m")
                if rec["dist_gp"] is not None: parts.append(f"GP {rec['dist_gp']:.1f}m")
                if USE_IPM_Y and (rec["dist_ipm_y"] is not None): parts.append(f"IPM_y {rec['dist_ipm_y']:.1f}m")
                if rec.get("dist_poly_h") is not None: parts.append(f"PolyH {rec['dist_poly_h']:.1f}m")                
                if USE_IPM_H and (rec["dist_ipm_h"] is not None): parts.append(f"IPM_h {rec['dist_ipm_h']:.1f}m")
                if rec["dist_kf_s"] is not None: parts.append(f"KF {rec['dist_kf_s']:.1f}m")
                parts.append(f"vr {rec['v_rel_los']:.1f} m/s  est {rec['v_rel_est']:.1f} m/s")
                parts.append(f"vtgt {rec['v_tgt']:.1f} m/s")
                parts.append(f"ang {rec['ang']:.1f} deg  cam_eff {rec.get('ang_eff', rec['ang_cam']):.1f} deg")
                if ttc is not None: parts.append(f"TTC {ttc:.1f} s")
                if ttc_star_disp is not None: parts.append(f"TTC* {(ttc_disp_ema if ttc_disp_ema is not None else ttc_star_disp):.1f} s")
                parts.append(f"src:{rec['meas_src']} c:{rec['meas_conf']:.2f}")

                if rec['meas_src']=="ipm2d":
                    parts.append("IPM(off)" if rec.get("dist_ipm2d_off") is not None else "IPM(on)")





            draw_label_multiline(frame, x, max(24,y-6), parts, color=(0,0,0), bg=col[::-1], max_w=min(W-x-10, 700))

            if level in ("yellow","red"):
                try:
                    if BEEP: winsound.Beep(1000 if level=="red" else 750, 120 if level=="red" else 100)
                except: pass

            # Error fields (for CSV)
            ttc_true = rec["ttc_true"]
            ttc_star_err = (ttc_star - ttc_true) if (ttc_star is not None and ttc_true is not None) else None
            dist_err_meas = (rec["dist_meas"] - rec["d_gt_val"]) if (rec["dist_meas"] and rec["d_gt_val"]) else None
            dist_err_kf   = (rec["dist_kf"] - rec["d_gt_val"]) if (rec["dist_kf"] and rec["d_gt_val"]) else None
            dist_err_raw  = (rec["dist_raw"] - rec["d_gt_val"]) if (rec["dist_raw"] and rec["d_gt_val"]) else None
            v_rel_err     = (rec["v_rel_est"] - rec["v_rel_los"]) if (rec["v_rel_est"] and rec["v_rel_los"]) else None
            v_flow_err    = (v_mps_flow - v_mps) if (v_mps_flow is not None) else None

            # CSV
            csv_w.writerow([
                int(time.time()), CLASS_NAME, "MANUAL" if (MANUAL and rz_pts) else "AUTO",
                f"{v_mps:.3f}", f"{mu:.2f}", f"{s_stop:.3f}", f"{s0:.3f}", f"{s_ratio:.3f}",
                f"{t_split:.3f}", f"{t_split_rel:.3f}", f"{t_split_eff:.3f}", int(USE_GT_IN_KF),
                x,y,w,h,
                safe(rec['dist_raw']),
                rec["dist_geom_str"] if rec["dist_geom_str"]!="" else CSV_MISSING,
                safe(rec['dist_gp']),
                safe(rec['dist_meas']),
                level,
                safe(rec['ttc']),
                safe(rec['thw']),
                safe(rec['ttc_star']),
                name,
                f"{rec['v_tgt']:.3f}", f"{rec['v_rel_los']:.3f}", f"{rec['ang']:.1f}", f"{rec['ang_cam']:.1f}",
                f"{rec['ang_hat']:.1f}" if rec.get('ang_hat') is not None else CSV_MISSING,
                f"{rec['d_gt_val']:.3f}" if rec['d_gt_val'] is not None else CSV_MISSING,
                f"{rec['v_target_est']:.3f}" if rec['v_target_est'] is not None else CSV_MISSING,
                f"{v_mps_est or CSV_MISSING}", f"{v_mps_est_corr or CSV_MISSING}", f"{v_mps_flow if v_mps_flow is not None else CSV_MISSING}", f"{v_mps_fused if v_mps_fused is not None else CSV_MISSING}",
                f"{rec['dist_cal']:.3f}" if rec['dist_cal'] is not None else CSV_MISSING,
                f"{depth_cal.ab[0][0]:.4f}", f"{depth_cal.ab[0][1]:.4f}", depth_cal.mode,
                rec["actor_id_str"] if rec["actor_id_str"] else CSV_MISSING, rec["match_px_str"] if rec["match_px_str"] else CSV_MISSING,
                f"{rec['dist_kf']:.3f}" if rec['dist_kf'] is not None else CSV_MISSING,
                f"{rec['v_rel_est']:.3f}" if rec['v_rel_est'] is not None else CSV_MISSING,
                f"{rec['dist_kf_s']:.3f}" if rec['dist_kf_s'] is not None else CSV_MISSING,
                f"{rec['dist_ipm_y']:.3f}" if rec['dist_ipm_y'] is not None else CSV_MISSING,
                f"{rec['dist_ipm_h']:.3f}" if rec['dist_ipm_h'] is not None else CSV_MISSING,
                split_mode,
                rec["meas_src"], f"{rec['meas_conf']:.3f}",
                f"{rec['iqr_band'] if rec['iqr_band'] is not None else CSV_MISSING}", f"{ntracks}", source_tag, f"{rec['R_used']:.2f}", f"{rec['Q_scale']:.2f}",
                safe(rec['ttc_true']), safe(ttc_star_err), safe(dist_err_meas), safe(dist_err_kf), safe(dist_err_raw), safe(v_rel_err), safe(v_flow_err),
                leader_id_for_csv if leader_id_for_csv else CSV_MISSING,
                f"{ego_yaw:.2f}", f"{(tgt_yaw if tgt_yaw is not None else CSV_MISSING)}", f"{(rel_yaw if rel_yaw is not None else CSV_MISSING)}"
                , 
                f"{(rec['dist_ipm2d_off']):.3f}" if rec.get('dist_ipm2d_off') is not None else CSV_MISSING,
                f"{(rec['ipm2d_off_conf']):.3f}" if rec.get('ipm2d_off_conf') is not None else CSV_MISSING,
                f"{(rec['dist_poly_h']):.3f}" if rec.get('dist_poly_h') is not None else CSV_MISSING,
                rec["ttc_true_lt3s"]                
            ])
        csv_f.flush()


        # Distance — methods (for leader or last valid leader)
        ref_leader = leader if (leader is not None) else charts._last_leader_rec
        if ref_leader is not None:
            charts.push_dist_methods(
                raw        = ref_leader.get("dist_raw"),
                cal        = ref_leader.get("dist_cal"),
                gp         = ref_leader.get("dist_gp"),
                ipm_y      = ref_leader.get("dist_ipm_y"),
                ipm_h      = ref_leader.get("dist_ipm_h"),
                poly_h     = ref_leader.get("dist_poly_h"),
                ipm2d      = ref_leader.get("dist_ipm2d_on"),
                kf         = ref_leader.get("dist_kf_s"),
                ipm2d_off  = ref_leader.get("dist_ipm2d_off")
            )



        # ===== Leader metrics → charts =====
        charts.series["distance_m"].push(
            p = leader["dist_meas"] if leader is not None else None,
            m = leader["d_gt_val"]  if leader is not None else None,
            f = leader["dist_kf_s"] if leader is not None else None
        )
        charts.series["ego_speed_mps"].push(
            p=(v_mps_flow if v_mps_flow is not None else v_mps_est_corr),
            m=v_mps,
            f=v_mps_fused_corr
        )

        charts.series["truck_speed_mps"].push(
            p = _clamp_plot_val((leader["v_target_est"] if leader is not None else None), 0.0, 80.0),
            m = _clamp_plot_val((leader["v_tgt"]        if leader is not None else None), 0.0, 80.0),
            f = _clamp_plot_val((leader["v_target_est"] if leader is not None else None), 0.0, 80.0)
        )
        charts.series["rel_speed_mps"].push(
            p = _clamp_plot_val((leader["v_rel_est"]  if leader is not None else None), -80.0, 80.0),
            m = _clamp_plot_val((leader["v_rel_los"]  if leader is not None else None), -80.0, 80.0),
            f = _clamp_plot_val((leader["v_close"]    if leader is not None else None),   0.0, 80.0)
        )
        charts.series["rel_angle_deg"].push(
            p = (leader["ang_hat"] if leader is not None else (leader["ang_cam"] if leader is not None else None)),
            m = (leader["ang"] if leader is not None else None),
            f = None
        )
        charts.series["yaw_ego_deg"].push(p=None, m=ego_yaw, f=None)
        charts.series["yaw_tgt_deg"].push(p=None, m=(tgt_yaw if tgt_yaw is not None else np.nan), f=None)
        charts.series["yaw_rel_deg"].push(p=None, m=(rel_yaw if rel_yaw is not None else np.nan), f=None)

        # ===== HUD =====
        hud1 = f"v={(v_mps_fused_corr or v_mps or 0.0)*3.6:4.1f} km/h | mu={mu:.2f} | s/s0={s_ratio:.2f} | t_eff={t_split_eff:.2f} | " \
            f"WX={topc}:{topv*100:4.1f}% (cur:{weather.current}, mode:{weather.mode_name()}) | FXx{weather.fx_gain:.2f} | FPS={fps_ema:4.1f}"
        hud2=f"RZ={'MANUAL-4click' if (MANUAL and rz_pts) else ('MANUAL(wait 4)' if MANUAL else 'AUTO')}  [a/c/r/1..4/w/m/i/g/z/v/t/q]"
        hud3=f"DepthCalib: {'ON' if depth_cal.ready else 'WARMUP'}  mode={depth_cal.mode}"
        hud4=f"EGO Speed: fused={(v_mps_fused or 0):.2f} m/s | flow={(v_mps_flow or 0):.2f} | dr={(v_mps_est_corr or 0):.2f} | n_flow={ntracks}"
        hud5=f"KF GT:{USE_GT_IN_KF} | TTCmax={CLAMP_TTC_MAX:.0f}s | MERGE={MERGE_BY_ACTOR} | IPM={USE_IPM_Y} | LabelMode={['Best','Compact','Full'][LABEL_MODE]}"
        draw_hud(frame, [hud1,hud2,hud3,hud4,hud5], x=16, y=16)

        # Sparklines
        charts.small_sparklines(frame, x=16, y=170, w=280, h=64, vgap=6)

        # REC indicator
        if VIDEO_REC_ON and (_video_writer is not None):
            cv2.circle(frame, (W-28, 28), 10, (0,0,255), -1, cv2.LINE_AA)
            cv2.putText(frame,"REC",(W-90,34),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2,cv2.LINE_AA)

        if CHARTS_REC_ON:
            cv2.putText(frame,"CHARTS REC",(W-240,62),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2,cv2.LINE_AA)
            # Weather model probabilities panel (under CHARTS REC)
            weather.draw_probs(frame, x_right=W-12, y_top=76, width=220, row_h=22)


        # Save/Show
        fname=os.path.join(SAVE_DIR, f"frame_{int(time.time())}_{frame_counter:06d}.{'png' if OUTPUT_FORMAT=='png' else 'jpg'}")
        if OUTPUT_FORMAT.lower()=="png":
            cv2.imwrite(fname, frame)
        else:
            cv2.imwrite(fname, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        frame_counter+=1

        # frame video
        if VIDEO_REC_ON:
            if _video_writer is None:
                _video_toggle(True)
            if _video_writer is not None: _video_writer.write(frame)

        # charts
        charts.show = charts.show  # no-op
        charts.rec_on = CHARTS_REC_ON
        charts.draw_and_record()

        # display
        cv2.imshow("Preview", frame)

        prev_gray = gray_now
        k=cv2.waitKey(1) & 0xFF
        if k==ord('q'):
            quit_flag=True
        elif k==ord('a'):
            MANUAL=not MANUAL
            print("[RZ] mode ->", "MANUAL-4click" if MANUAL else "AUTO")
        elif k==ord('c'):
            CAL=True; rz_clicks.clear()
            print("[RZ] start 4-click calibration (TL,TR,BR,BL)")
        elif k==ord('r'):
            rz_pts=None
            try: os.remove(RZ_CAL_JSON); os.remove(RZ_CAL_TXT)
            except: pass
            print("[RZ] cleared.")
        elif k in [ord('1'),ord('2'),ord('3'),ord('4')]:
            newc = weather.keypress(k)
            if newc:
                CLASS_NAME = newc
                print("[WX] class ->", CLASS_NAME)

        elif k == ord(']'):
            weather.fx_gain = min(3.0, weather.fx_gain + 0.25)
            print(f"[WX] FX gain -> {weather.fx_gain:.2f}")
        elif k == ord('['):
            weather.fx_gain = max(0.25, weather.fx_gain - 0.25)
            print(f"[WX] FX gain -> {weather.fx_gain:.2f}")

        elif k==ord('w'):
            name = weather.cycle_mode()
            print("[WX-MODE] ->", name.upper())

        elif k in (ord('h'), ord('H')):   # new key
            new_mode = weather.cycle_mode()
            print("[WX] MODE ->", new_mode)
        
        elif k==ord('m'):
            MERGE_BY_ACTOR = not MERGE_BY_ACTOR
            print("[MERGE] ->", MERGE_BY_ACTOR)
        elif k==ord('i'):
            USE_IPM_Y = not USE_IPM_Y; USE_IPM_H = USE_IPM_Y
            print("[IPM] ->", USE_IPM_Y)
        elif k==ord('g'):
            charts.show = not charts.show
            print("[Graphs window] ->", charts.show)
            if not charts.show:
                try: cv2.destroyWindow("Graphs")
                except: pass
        elif k==ord('z'):
            CHARTS_REC_ON = not CHARTS_REC_ON
            charts.rec_on = CHARTS_REC_ON
            print("[Charts recording] ->", CHARTS_REC_ON)
        elif k==ord('v'):
            _video_toggle(not VIDEO_REC_ON)
        elif k==ord('t'):
            LABEL_MODE = (LABEL_MODE + 1) % 3
            print("[Label mode] ->", ["Best","Compact","Full"][LABEL_MODE])

        if CAL and latest_rgb is not None:
            tmp=frame.copy()
            for p in rz_clicks: cv2.circle(tmp,p,6,(0,255,255),-1,cv2.LINE_AA)
            cv2.imshow("Preview", tmp)


finally:
    try:
        rgb_cam.stop(); seg_cam.stop(); depth_cam.stop()
    except: pass
    try:
        s=world.get_settings(); s.synchronous_mode=False; s.fixed_delta_seconds=None; world.apply_settings(s)
    except: pass
    for a in actors_to_clean: safe_destroy(a)
    try: csv_f.close()
    except: pass
    if _video_writer is not None:
        try: _video_writer.release()
        except: pass
    # Charts: save final screenshots and release
    try:
        charts.save_final_images()
        charts.save_long_images()
        charts.release()
    except: pass

    # Build beep track and mux into video
    try:
        if danger_hits and os.path.exists(VIDEO_PATH):
            def build_ffmpeg_filter(hits, dur=0.12):
                parts = []
                for i, t0 in enumerate(hits):
                    ms = int(round(t0 * 1000))
                    parts.append(f"[{i}:a]adelay={ms}|{ms}[d{i}]")
                mix_inputs = "".join([f"[d{i}]" for i, _ in enumerate(hits)])
                chain = ";".join(parts) + f";{mix_inputs}amix=inputs={len(hits)}[beepmix]"
                return chain

            # tone inputs per hit
            tone_inputs = []
            for _ in danger_hits:
                tone_inputs += ["-f","lavfi","-t","0.12","-i","sine=frequency=1000:sample_rate=48000"]

            fc = build_ffmpeg_filter(danger_hits)
            out_aac = os.path.join(SAVE_DIR, "beeps.aac")
            out_mux = os.path.join(SAVE_DIR, "out_annotated_with_beep.mp4")

            # build beep audio file
            cmd1 = ["ffmpeg","-y"] + tone_inputs + ["-filter_complex", fc, "-map","[beepmix]","-c:a","aac", out_aac]
            subprocess.run(cmd1, check=False)

            # attach audio to the annotated video
            cmd2 = ["ffmpeg","-y","-i", VIDEO_PATH, "-i", out_aac, "-map","0:v:0","-map","1:a:0","-c:v","copy","-shortest", out_mux]
            subprocess.run(cmd2, check=False)

            print("[AUDIO] muxed:", out_mux)
    except Exception as e:
        print("[AUDIO] mux error:", e)




    # --- Weather prediction Excel/CSV output
    try:
        if WX_ROWS:
            if PD_OK:
                engine = None
                try:
                    import openpyxl  # noqa
                    engine = "openpyxl"
                except Exception:
                    try:
                        import xlsxwriter  # noqa
                        engine = "xlsxwriter"
                    except Exception:
                        engine = None

                df = pd.DataFrame(WX_ROWS)
                if engine is not None:
                    with pd.ExcelWriter(WX_XLSX_PATH, engine=engine) as xlw:
                        df.to_excel(xlw, index=False, sheet_name="PerFrame")
                        dfg = df.copy()
                        dfg["sec"] = dfg["time_s"].astype(int)
                        prob_cols = [c for c in dfg.columns if c.startswith("prob_")]
                        per_sec = dfg.groupby("sec")[prob_cols].mean().reset_index()
                        per_sec["winner"] = [
                            max(prob_cols, key=lambda c: row[c]).replace("prob_","")
                            for _, row in per_sec.iterrows()
                        ]
                        overall = {c: float(df[c].mean()) for c in prob_cols if c in df.columns}
                        overall_best = max(overall, key=overall.get).replace("prob_","") if overall else "NA"
                        summary_df = pd.DataFrame([{**overall, "overall_winner": overall_best}])
                        per_sec.to_excel(xlw, index=False, sheet_name="PerSecond")
                        summary_df.to_excel(xlw, index=False, sheet_name="Summary")
                    print("[WX] Excel:", WX_XLSX_PATH)
                else:
                    # fallback to CSV
                    import csv as _csv
                    with open(WX_CSV_PERFRAME, "w", newline="", encoding="utf-8") as f:
                        w = _csv.DictWriter(f, fieldnames=sorted(WX_ROWS[0].keys()))
                        w.writeheader(); w.writerows(WX_ROWS)
                    prob_cols = [k for k in WX_ROWS[0].keys() if k.startswith("prob_")]
                    sec_map = {}
                    for r in WX_ROWS:
                        sec = int(r["time_s"])
                        sec_map.setdefault(sec, []).append(r)
                    per_sec_rows=[]
                    for sec, rows in sorted(sec_map.items()):
                        mean = {c: sum(rr[c] for rr in rows)/len(rows) for c in prob_cols}
                        winner = max(mean, key=mean.get).replace("prob_","")
                        per_sec_rows.append({"sec": sec, **mean, "winner": winner})
                    with open(WX_CSV_PERSEC, "w", newline="", encoding="utf-8") as f:
                        w = _csv.DictWriter(f, fieldnames=sorted(per_sec_rows[0].keys()))
                        w.writeheader(); w.writerows(per_sec_rows)
                    overall = {c: sum(r[c] for r in WX_ROWS)/len(WX_ROWS) for c in prob_cols}
                    overall_best = max(overall, key=overall.get).replace("prob_","") if overall else "NA"
                    with open(WX_CSV_SUMMARY, "w", newline="", encoding="utf-8") as f:
                        w = _csv.DictWriter(f, fieldnames=["overall_winner"] + sorted(prob_cols))
                        w.writeheader(); w.writerow({"overall_winner": overall_best, **overall})
                    print("[WX] CSV:", WX_CSV_PERFRAME, WX_CSV_PERSEC, WX_CSV_SUMMARY)
            else:
                # (same CSVs you already have)
                ...
    except Exception as e:
        print("[WX] export error:", e)



    cv2.destroyAllWindows()
    print(f"[INFO] Done. Frames={frame_counter}  CSV={CSV_PATH}  VIDEO={'(none)' if not os.path.exists(VIDEO_PATH) else VIDEO_PATH}")
    print(f"[INFO] Charts dir: {CHARTS_DIR} (mp4 + *_final.png)")
