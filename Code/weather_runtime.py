# -*- coding: utf-8 -*-
# weather_runtime.py — robust model loader + visual weather

import os, time
import numpy as np, cv2

# ---- torch (Optional)
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    TORCH_OK = True
except Exception:
    TORCH_OK = False


# ---- Ultralytics YOLO (Optional)
try:
    from ultralytics import YOLO
    ULTRA_OK = True
except Exception:
    ULTRA_OK = False


# ---- Class order and keymap (exactly as you requested)
DEFAULT_CLASSES = ('SunnyDry','DustyDry','SnowyIcy','RainyWet')

class WeatherRuntime:
    KEYMAP = {ord('1'):'SunnyDry', ord('2'):'DustyDry', ord('3'):'SnowyIcy', ord('4'):'RainyWet'}

    FRICTION = {"SunnyDry":0.85, "RainyWet":0.45, "SnowyIcy":0.20, "DustyDry":0.55}
    WX_BIAS  = {"SunnyDry":0.85, "RainyWet":1.30, "SnowyIcy":1.60, "DustyDry":1.15}


    # def _load_ultralytics(self, path, device):
    #     if not ULTRA_OK:
    #         return False
    #     try:
    #         m = YOLO(path)  # Loads Ultralytics model (classify/detect/seg)
    #         self.model_mod = m
    #         # General call; YOLO accepts ndarray input
    #         self._model_call = lambda imgs: self.model_mod(imgs, verbose=False, device=device)
    #         # Align class names if present in checkpoint
    #         # If class names exist in checkpoint, keep for log
    #         try:
    #             names = getattr(m, 'names', None)
    #             if isinstance(names, dict):
    #                 names = [names[i] for i in sorted(names.keys())]
    #             if isinstance(names, (list, tuple)) and len(names) >= 1:
    #                 self._model_names = list(names)  # For information only
    #                 print("[WX-DBG] model class order (ckpt):", self._model_names)
    #         except Exception:
    #             pass

    #         return True
    #     except Exception:
    #         return False


    def _load_ultralytics(self, path, device):
        """Attempt to load Ultralytics model (YOLO/CLS/SEG/DET) from best.pt"""
        if not ULTRA_OK or not path:
            return False
        try:
            m = YOLO(path)  # Automatically detects model type
            self.model_mod = m
            # Model call: Ultralytics accepts ndarray/BGR input
            self._model_call = lambda imgs: self.model_mod(imgs, verbose=False, device=device)

            # Align class names if defined in checkpoint
            try:
                names = getattr(m, 'names', None)
                if isinstance(names, dict):
                    names = [names[i] for i in sorted(names.keys())]
                if isinstance(names, (list, tuple)) and len(names) >= 1:
                    self.classes = list(names)
                    self._probs = {c: 0.0 for c in self.classes}
                    self._ema   = {c: None for c in self.classes}
            except Exception:
                pass

            return True
        except Exception:
            return False




    def __init__(self, class_order=DEFAULT_CLASSES,
                weights_path=None,
                device='cpu',
                sky_id=11, road_ids=(1,24,25), vehicle_id=10,
                enable_visual=True,
                predict_every_n=1,          # Faster reaction
                auto_on=False,
                # Improve stability/accuracy:
                ema_alpha=0.15,             # Heavier EMA
                conf_thr=0.58, hysteresis=0.08, cooldown_s=0.8,
                use_tta=False,               # Average with horizontal flip
                temp=1.6,                   # temperature scaling
                roi_bottom_frac=None,       # e.g. 0.65 for bottom crop; None=off
                manual_lock_s=5.0,           # Manual lock duration (seconds) after pressing 1..4
                mode=None,                  # "auto" | "hybrid" | "manual" (None => inferred from auto_on)
                preproc="rgb",             # "none" | "clahe" | "grayworld" | "clahe+grayworld"
                tta_gamma=(),            # Tuple/List of gammas; 1.0 is ignored
                fx_gain=1.0, 
                model_class_order=None  # ← same
                ):



        self.classes = list(class_order)
        self.sky_id  = int(sky_id)
        self.road_ids = set(road_ids)
        self.vehicle_id = int(vehicle_id)   # ← new
        self.enable_visual = bool(enable_visual)

        self.current = 'SunnyDry'
        self._probs = {c: 0.0 for c in self.classes}
        self._ema = {c: None for c in self.classes}
        self._last_switch_t = 0.0
        self._auto_on = bool(auto_on)
        self._n = 0
        self._predict_every = max(1, int(predict_every_n))
        self._manual_lock_s = float(manual_lock_s)
        self._manual_lock_until = 0.0         # Until this time, auto switch forbidden
        self._predicted = self.current         # Last predicted class (for display)
        self._pred_src = "?"
        self._dbg_calls = {"nn": 0, "heur": 0}


        # --- SIM defaults (if not already present, set) + similarity mapping
        if not hasattr(self, "_sim"):
            self._sim = {
                "active": False,
                "t0": 0.0,
                "T": 0.9,                 # Default animation duration
                "T_range": (0.60, 1.20),  # Random range of animation duration
                "peak_range": (0.80, 1.00),  # Peak probability of main class
                "start": {c: 0.0 for c in self.classes},
                "target": {c: 1.0/len(self.classes) for c in self.classes},
            }
        else:
            # Ensure new keys exist
            self._sim.setdefault("T_range", (0.60, 1.20))
            self._sim.setdefault("peak_range", (0.80, 1.00))

        # Similarities (descending order for each class)
        self._sim_neighbors = {
            'RainyWet': ['SnowyIcy','DustyDry','SunnyDry'],
            'SnowyIcy': ['RainyWet','SunnyDry','DustyDry'],
            'DustyDry': ['SunnyDry','RainyWet','SnowyIcy'],
            'SunnyDry': ['DustyDry','RainyWet','SnowyIcy'],
        }

        # Share of ranks 2..4 from remainder (normalized)
        self._sim_rest_weights = (0.62, 0.27, 0.11)





        
        # ----- MODE / PREPROC / TTA-Gamma -----
        mode = (mode or ("auto" if auto_on else "hybrid")).lower()
        self._mode = mode if mode in ("manual","hybrid","auto","sim") else "auto"


        self._preproc = str(preproc).lower()
        self._tta_gamma = list(tta_gamma) if tta_gamma else []
        self.fx_gain = float(np.clip(fx_gain, 0.25, 3.0))

        # one-hot helper (For cases where you want to make a display distribution from current)
        def _one_hot(cname, classes):
            d = {c: 0.0 for c in classes}
            if cname in d: d[cname] = 1.0
            return d
        self._one_hot = _one_hot




        # Stabilization hyperparameters
        self._ema_alpha = float(ema_alpha)
        self._conf_thr = float(conf_thr)
        self._hysteresis = float(hysteresis)
        self._cooldown_s = float(cooldown_s)
        self._use_tta = bool(use_tta)
        self._temp = float(temp) if float(temp)>0 else 1.0
        self._roi_bottom_frac = float(roi_bottom_frac) if roi_bottom_frac else None

        # Model
        self.has_model = False
        self.device = device
        self.model_mod = None
        self._model_call = None
        self.tf = None

        if weights_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            cand = os.path.join(here, 'best.pt')
            weights_path = cand if os.path.exists(cand) else None

        print("[WX-DBG] weights_path:", weights_path, "| exists?", os.path.exists(weights_path))

        if TORCH_OK and weights_path and os.path.exists(weights_path):
            self._load_model_robust(weights_path, device)

        print(f"[WX-DBG] head out_features: {getattr(self.model_mod.fc, 'out_features', 'NA')}  | classes: {self.classes}")
        print("[WX-DBG] model_loaded VIA:", "ultralytics" if ('ultralytics' in str(type(self.model_mod)).lower()) else "torch")
        print("[WX-DBG] model_loaded:", self.has_model, "| device:", device, "| classes:", tuple(self.classes))

        # --- map: model_order -> app(self.classes)
        self._model_idx_for_app = list(range(len(self.classes)))
        try:
            if model_class_order and set(model_class_order) == set(self.classes):
                mo = list(model_class_order)
                self._model_idx_for_app = [mo.index(c) for c in self.classes]
        except Exception as e:
            print("[WX-DBG] class-map build failed:", e)

        print("[WX-DBG] classes(app):", self.classes)
        print("[WX-DBG] model->app index map:", self._model_idx_for_app)


    # ---------------- robust model loader ----------------
    def _load_model_robust(self, path, device):
        """Attempts to load any format of best.pt without error."""
        # 1) TorchScript؟
        try:
            script_m = torch.jit.load(path, map_location=device)
            print("[WX-DBG] loaded as TorchScript")
            script_m.eval()
            self.model_mod = script_m
            self._model_call = lambda x: self.model_mod(x)
            self._build_tf()
            self.has_model = True
            return
        except Exception as e:
            print("[WX-DBG] TorchScript load failed:", e)

        
# 2) Plain pickle
        try:
            ckpt = torch.load(path, map_location=device)
            print("[WX-DBG] loaded raw checkpoint type:", type(ckpt))

            # --- DBG: Print keys and try to find nested state_dict
            if isinstance(ckpt, dict):
                keys = list(ckpt.keys())
                print("[WX-DBG] ckpt keys (first 15):", keys[:15])
                sd_guess = (ckpt.get('state_dict') or
                            ckpt.get('model_state_dict') or
                            ckpt.get('weights') or None)
                if sd_guess is None:
                    for k, v in ckpt.items():
                        if isinstance(v, dict) and any(x in v for x in ('state_dict', 'model_state_dict', 'weights')):
                            sd_guess = (v.get('state_dict') or v.get('model_state_dict') or v.get('weights'))
                            if sd_guess is not None:
                                print("[WX-DBG] found nested state_dict under key:", k)
                                ckpt['state_dict'] = sd_guess
                                break
        except Exception as e:
            print("[WX-DBG] torch.load failed:", e)
            return



        # If classes are stored in checkpoint, read class order from it
        if isinstance(ckpt, dict) and "classes" in ckpt and isinstance(ckpt["classes"], (list, tuple)) and len(ckpt["classes"])>0:
            self.classes = list(ckpt["classes"])
            self._probs = {c: 0.0 for c in self.classes}
            self._ema   = {c: None for c in self.classes}




        # 2-a) If it’s the module 
        if hasattr(ckpt, 'eval'):
            ckpt.eval()
            self.model_mod = ckpt
            self._model_call = lambda x: self.model_mod(x)
            self._build_tf()
            self.has_model = True
            return

        # 2-b) If it is a dict
        if isinstance(ckpt, dict):
            # --- model’ → Case A: The module itself is inside ‘model’
            m = ckpt.get('model', None)
            if m is not None and hasattr(m, 'eval'):
                print("[WX-DBG] using nn.Module from ckpt['model']")
                m.eval()
                self.model_mod = m.to(self.device) if TORCH_OK else m
                self._model_call = lambda x: self.model_mod(x)
                self._build_tf()
                self.has_model = True
                return

            # --- Case B: ‘model’ is itself a state_dict or a parameters dictionary
            sd = None
            if isinstance(m, dict):
                # If it has subkey state_dict
                if any(k in m for k in ('state_dict', 'model_state_dict', 'weights')):
                    sd = m.get('state_dict') or m.get('model_state_dict') or m.get('weights')
                    print("[WX-DBG] using nested state_dict under ckpt['model']")
                else:
                    # Try m itself as state_dict
                    if len(m) > 0 and all(hasattr(v, 'shape') for v in m.values()):
                        sd = m
                        print("[WX-DBG] using ckpt['model'] as state_dict")

            # --- Case C: SWA averaged model
            if sd is None and 'swa_model' in ckpt:
                swa = ckpt['swa_model']
                if hasattr(swa, 'state_dict'):
                    sd = swa.state_dict()
                    print("[WX-DBG] using swa_model.state_dict()")
                elif isinstance(swa, dict):
                    if any(k in swa for k in ('state_dict', 'model_state_dict', 'weights')):
                        sd = swa.get('state_dict') or swa.get('model_state_dict') or swa.get('weights')
                        print("[WX-DBG] using nested state_dict under ckpt['swa_model']")
                    elif len(swa) > 0 and all(hasattr(v, 'shape') for v in swa.values()):
                        sd = swa
                        print("[WX-DBG] using ckpt['swa_model'] as state_dict")

            # --- we reach a state_dict, map it to resnet18
            if sd is not None:
                try:
                    net = models.resnet18(weights=None)
                    num_feats = net.fc.in_features
                    net.fc = nn.Linear(num_feats, len(self.classes))
                    # Remove possible prefixes (module./model.)
                    new_sd = {}
                    for k, v in sd.items():
                        nk = k
                        if nk.startswith('module.'):
                            nk = nk[len('module.'):]
                        if nk.startswith('model.'):
                            nk = nk[len('model.'):]
                        new_sd[nk] = v
                    missing, unexpected = net.load_state_dict(new_sd, strict=False)
                    print(f"[WX-DBG] loaded into resnet18 | missing={len(missing)} unexpected={len(unexpected)}")
                    net.eval()
                    self.model_mod = net.to(self.device)
                    self._model_call = lambda x: self.model_mod(x)
                    self._build_tf()
                    self.has_model = True
                    return
                except Exception as e:
                    print("[WX-DBG] mapping state_dict to resnet18 failed:", e)


            # Only state_dict — manually create resnet18
# (ii) Only state_dict — we build resnet18 ourselves (more flexible)
        sd = (ckpt.get('state_dict') or ckpt.get('model_state_dict') or ckpt.get('weights') or None)
        if sd is not None:
            # nfer num_classes from last layer if available
            num_classes = len(self.classes)
            head_keys = [k for k in sd.keys() if k.endswith('fc.weight') or ('classifier' in k and k.endswith('weight'))]
            if head_keys:
                try:
                    hw = sd[head_keys[0]]
                    if hasattr(hw, 'shape') and len(hw.shape) == 2:
                        num_classes = hw.shape[0]
                        print(f"[WX-DBG] inferred num_classes from head: {num_classes}")
                except Exception:
                    pass

            net = models.resnet18(weights=None)
            num_feats = net.fc.in_features
            net.fc = nn.Linear(num_feats, num_classes)

            # Remove 'module.' prefix and skip incompatible head
            new_sd = {}
            for k, v in sd.items():
                nk = k[7:] if k.startswith('module.') else k
                if nk.startswith('fc.') and isinstance(v, torch.Tensor):
                    if ('weight' in nk and v.shape[0] != num_classes) or ('bias' in nk and v.shape[0] != num_classes):
                        print("[WX-DBG] skip incompatible head:", nk, tuple(v.shape))
                        continue
                new_sd[nk] = v

            missing, unexpected = net.load_state_dict(new_sd, strict=False)
            print("[WX-DBG] load_state_dict -> missing:", missing[:8], "unexpected:", unexpected[:8])

            net.eval()
            self.model_mod = net.to(self.device)
            self._model_call = lambda x: self.model_mod(x)
            self._build_tf()
            self.has_model = True
            return

            

        # If TorchScript/ResNet fails, try Ultralytics
        if path and self._load_ultralytics(path, device):
            self.has_model = True
            return

        # If reached here, model not usable
        self.has_model = False

    def _build_tf(self):
        if not TORCH_OK: return
        try:
            # PIL-first for full compatibility
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224,224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        except Exception:
            self.tf = None


    # ---------------- public API ----------------
    def set_class(self, name: str):
        if name in self.FRICTION:
            self.current = name
            now = time.time()
            self._last_switch_t = now
            self._manual_lock_until = now + self._manual_lock_s  # Manual lock activated

            if self._mode == "sim":
                self._sim_start(name)



    def toggle_auto(self):
        self._auto_on = not self._auto_on
        return self._auto_on
    

    
    def set_mode(self, mode:str):
        mode = (mode or "").lower()
        if mode in ("manual","hybrid","auto"):
            self._mode = mode
        return self._mode

    def cycle_mode(self):
        order = ["auto","hybrid","manual"]
        i = order.index(self._mode) if self._mode in order else 0
        self._mode = order[(i+1)%len(order)]
        return self._mode

    def mode_name(self):
        return self._mode.upper()

    




    def keypress(self, k):
        if k in self.KEYMAP:
            self.set_class(self.KEYMAP[k])
            return self.current
        return None

    def get_mu(self):
        return float(self.FRICTION.get(self.current, 0.70))

    def get_bias(self):
        return float(self.WX_BIAS.get(self.current, 1.0))

    def probs(self):
        return dict(self._probs)

    # ---------------- prediction ----------------
    def _heuristic_probs(self, bgr, seg=None, depth=None):
        img = bgr
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H,S,V = cv2.split(hsv)
        v = V.mean()/255.0
        s = S.mean()/255.0
        b,g,r = [img[...,i].mean()/255.0 for i in (0,1,2)]
        warm = r - b

        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:,:,0].astype(np.float32)
        contrast = float(L.std()/64.0)

        wet = 0.0
        if seg is not None:
            rm = np.zeros_like(seg, np.uint8)
            for rr in self.road_ids: rm |= (seg==rr).astype(np.uint8)
            if rm.any():
                lroad = L[rm>0]
                wet = float(np.clip((np.percentile(lroad,95)-np.percentile(lroad,50))/40.0, 0, 1))

        snow  = float(np.clip((v>0.6)*(s<0.25)*(b>0.45), 0, 1))
        dusty = float(np.clip(0.5*contrast + 0.8*np.clip(warm,0,1), 0, 1))
        sunny = float(np.clip(0.7*v + 0.3*contrast + 0.2*np.clip(warm,0,1) - 0.3*wet, 0, 1))
        rainy = float(np.clip(0.6*wet + 0.3*(1-contrast) + 0.1*(1-warm), 0, 1))

        raw = {'SunnyDry':sunny, 'DustyDry':dusty, 'SnowyIcy':snow, 'RainyWet':rainy}
        arr = np.array([raw[c] for c in self.classes], np.float32) + 1e-3
        arr = arr/arr.sum()
        return {c: float(arr[i]) for i,c in enumerate(self.classes)}

    # ---------------- prediction ----------------
    def _predict_once(self, bgr):
        # --- Ultralytics path (if model loaded from Ultralytics)
        if self.has_model and self._model_call and ('ultralytics' in str(type(self.model_mod)).lower()):
            try:
                res_list = self._model_call([bgr])  # batch-safe
                if not res_list:
                    return None
                res = res_list[0]

                # Classify model?
                if hasattr(res, "probs") and getattr(res.probs, "data", None) is not None:
                    p = res.probs.data.detach().cpu().float().view(-1)   # Currently a Tensor
                    # Reorder to internal app order
                    if getattr(self, "_model_idx_for_app", None):
                        idx = torch.as_tensor(self._model_idx_for_app, dtype=torch.long)
                        p = p[idx]
                    p = p.numpy()
                    cls = self.classes
                    out = {cls[i]: float(p[i]) for i in range(min(len(cls), len(p)))}

                    for c in cls:
                        out.setdefault(c, 0.0)
                    return out

                # detect/segment → Return to heuristic/resnet path
                return None
            except Exception:
                # On error → goto resnet/heuristic path
                pass

    # --- Previous path (resnet/transform) same as before...






        if not (self.has_model and self._model_call and self.tf):
            return None

        img = bgr
        if self._preproc in ("clahe","both"):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            h,s,v = cv2.split(hsv)
            cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            v = cl.apply(v)
            hsv = cv2.merge([h,s,v])
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        elif self._preproc in ("grayworld","both"):
            b,g,r = cv2.split(img.astype(np.float32))
            meanB, meanG, meanR = b.mean()+1e-6, g.mean()+1e-6, r.mean()+1e-6
            kb, kg, kr = (meanG+meanR)/(2*meanB), (meanB+meanR)/(2*meanG), (meanB+meanG)/(2*meanR)
            b = np.clip(b*kb, 0, 255); g = np.clip(g*kg, 0, 255); r = np.clip(r*kr, 0, 255)
            img = cv2.merge([b,g,r]).astype(np.uint8)






        # Optional ROI: only bottom part of frame
        if self._roi_bottom_frac and 0.1 <= self._roi_bottom_frac <= 0.95:
            h = img.shape[0]
            y0 = int(h * (1.0 - self._roi_bottom_frac))
            img = img[max(0, y0):, :, :]



        if not TORCH_OK:
            return None

        with torch.no_grad():
            logits_list = []

            def _forward_rgb(arr_rgb):
                ten_ = self.tf(arr_rgb).unsqueeze(0).to(self.device)
                out_ = self._model_call(ten_)
                return torch.as_tensor(out_).float().view(-1)

            # Base: Natural RGB
            rgb0 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            logits_list.append(_forward_rgb(rgb0))

            # TTA: Horizontal flip
            if self._use_tta:
                rgbf = cv2.cvtColor(img[:, ::-1, :], cv2.COLOR_BGR2RGB)
                logits_list.append(_forward_rgb(rgbf))

            # TTA: Gamma
            for gma in self._tta_gamma:
                if abs(float(gma) - 1.0) < 1e-3:
                    continue
                ig = np.clip((img.astype(np.float32) / 255.0) ** float(gma), 0.0, 1.0)
                ig = (ig * 255.0).astype(np.uint8)
                logits_list.append(_forward_rgb(cv2.cvtColor(ig, cv2.COLOR_BGR2RGB)))

            logits = torch.stack(logits_list, dim=0).mean(dim=0)



        # temperature scaling
        logits = torch.as_tensor(logits).detach().cpu().float().view(-1) / self._temp
        e = torch.exp(logits - torch.max(logits))
        p = e / torch.clamp(torch.sum(e), min=1e-8)
        if getattr(self, "_model_idx_for_app", None):
            idx = torch.as_tensor(self._model_idx_for_app, dtype=torch.long, device=p.device)
            p = p[idx]
        out = {self.classes[i]: float(p[i]) for i in range(min(len(self.classes), len(p)))}
        for c in self.classes: out.setdefault(c, 0.0)
        return out



    def _ema_update(self, probs):
        a = self._ema_alpha
        for c,v in probs.items():
            if self._ema[c] is None: self._ema[c] = float(v)
            else: self._ema[c] = a*float(v) + (1-a)*self._ema[c]
        return {c: float(self._ema[c]) for c in self.classes}


    def _sim_start(self, target_cls, peak=None, T=None):
        if target_cls not in self.classes:
            return
        # 1) Starting state
        self._sim["start"] = dict(getattr(self, "_probs", {c: 0.0 for c in self.classes}))

        # 2) Peak of rank 1 (between 0.80…1.00)
        if peak is None:
            lo, hi = self._sim.get("peak_range", (0.80, 0.98))
            peak = float(np.random.uniform(lo, hi))
        peak = float(np.clip(peak, 0.0, 1.0))

        # 3) Distribute the remainder among ranks 2…4 based on similarity
        rest = max(0.0, 1.0 - peak)
        order = self._sim_neighbors.get(target_cls, [c for c in self.classes if c != target_cls])

        ws = np.array(self._sim_rest_weights[:max(0, len(self.classes)-1)], dtype=np.float64)
        ws = (ws / ws.sum()) if ws.sum() > 1e-12 else np.ones_like(ws) / max(1, len(ws))
        shares = rest * ws

        # Minor jitter without disrupting the sum
        if shares.size >= 1:
            jitter = np.random.normal(0.0, 0.002, size=shares.shape)
            shares = np.clip(shares + jitter, 0.0, None)
            shares *= rest / max(1e-12, shares.sum())

        tgt = {c: 0.0 for c in self.classes}
        tgt[target_cls] = peak
        for i, c in enumerate(order[:len(shares)]):
            tgt[c] = float(shares[i])

        s = sum(tgt.values()) or 1.0
        for c in tgt:
            tgt[c] = float(tgt[c] / s)

        self._sim["target"] = tgt

        # 4) Animation duration
        if T is None:
            tlo, thi = self._sim.get("T_range", (0.60, 1.20))
            T = float(np.random.uniform(tlo, thi))
        self._sim["T"]   = float(max(0.05, T))
        self._sim["t0"]  = time.time()
        self._sim["active"] = True

        # Sync of display states
        self.current     = target_cls
        self._predicted  = target_cls
        self._pred_src   = "sim"



    def _sim_eval(self):
        """Advances one step of SIM animation and updates self._probs."""
        if not self._sim.get("active", False):
            return False

        t0 = float(self._sim.get("t0", 0.0))
        T  = float(self._sim.get("T", 0.9))
        u = 0.0 if T <= 1e-6 else float(np.clip((time.time() - t0) / T, 0.0, 1.0))

        # ease-in-out (smoothstep)
        s = u*u*(3.0 - 2.0*u)

        start = self._sim.get("start",  {c: 0.0 for c in self.classes})
        tgt   = self._sim.get("target", {c: 1.0/len(self.classes) for c in self.classes})

        probs = {}
        for c in self.classes:
            ps = float(start.get(c, 0.0))
            pt = float(tgt.get(c, 0.0))
            probs[c] = (1.0 - s)*ps + s*pt

        S = sum(probs.values()) or 1.0
        for c in probs:
            probs[c] = float(max(0.0, probs[c]) / S)

        self._probs      = probs
        self._predicted  = max(self._probs.items(), key=lambda kv: kv[1])[0]
        self._pred_src   = "sim"

        if u >= 1.0:
            self._sim["active"] = False
        return True













    def auto_update(self, frame_bgr, seg=None, depth=None):
        changed = False; newc = None
        self._n += 1

        # --- SIM: If active, advance one animation step
        if self._sim.get("active", False):
            self._sim_eval()

        # --- SIM mode: Use only simulator distribution and skip model/heuristic
        if self._mode == "sim":
            if (not self._sim.get("active", False)) and (sum(self._probs.values()) <= 1e-12):
                # current → Fallback: one-hot on current
                self._probs = {c: (1.0 if c == self.current else 0.0) for c in self.classes}
                self._predicted = self.current
                self._pred_src  = "sim"
            return changed, newc

        # 1) First try with the model
        src = "nn"
        p = None
        if self.has_model and (self._n % self._predict_every == 0):
            try:
                # --- Multi-crop consensus on bottom strips
                def _avg_probs(dicts, classes):
                    if not dicts: return None
                    acc = {c: 0.0 for c in classes}
                    for d in dicts:
                        for c in classes:
                            acc[c] += float(d.get(c, 0.0))
                    s = sum(acc.values()) + 1e-9
                    return {c: acc[c] / s for c in classes}

                plist = []
                p0 = self._predict_once(frame_bgr)
                if p0: plist.append(p0)

                # H = frame_bgr.shape[0]
                # for frac in (0.55, 0.70, 0.85):   # Three bottom strips
                #     y0 = int(H * (1.0 - frac)); y0 = max(0, y0)
                #     crop = frame_bgr[y0:, :, :]
                #     pi = self._predict_once(crop)
                #     if pi: plist.append(pi)

                p = _avg_probs(plist, self.classes) if plist else None

                # --- Blend with heuristic + Rainy guard
                if p is not None:
                    ph = self._heuristic_probs(frame_bgr, seg=seg, depth=depth)

                    def _blend(a, b, w):
                        out = {c: (1 - w) * a.get(c, 0.0) + w * b.get(c, 0.0) for c in self.classes}
                        s = sum(out.values()) + 1e-9
                        return {c: out[c] / s for c in self.classes}

                    # Base heuristic weight
                    w = 0.20
                    wet_hint = float(ph.get('RainyWet', 0.0))
                    sunny_hint = float(ph.get('SunnyDry', 0.0))

                    # If heuristic says dry/sunny and network RainyWet is high → increase weight
                    if wet_hint < 0.25 and p.get('RainyWet', 0.0) > 0.60 and sunny_hint > 0.50:
                        w = 0.50

                    p = _blend(p, ph, w)
                    src = "nn+heur"  #  Final display source
            except Exception:
                p = None

        # 2) f model fails, use heuristic
        if p is None:
            p = self._heuristic_probs(frame_bgr, seg=seg, depth=depth)
            src = "heur"

        if p is None:
            return changed, newc

        # 3) EMA and display
        self._probs = self._ema_update(p)
        self._predicted = max(self._probs.items(), key=lambda kv: kv[1])[0]
        self._pred_src = src  # ← For debug/display
        if 'nn'   in src: self._dbg_calls['nn']   = self._dbg_calls.get('nn',0)   + 1
        if 'heur' in src: self._dbg_calls['heur'] = self._dbg_calls.get('heur',0) + 1
        self._dbg_calls[src] = self._dbg_calls.get(src, 0) + 1

        now = time.time()

        # Modes:
        if self._mode == "manual":
            # Predict but don't change current
            return changed, newc

        if self._mode == "hybrid":
            # Like manual: predict but don't auto-switch
            return changed, newc

        if self._mode == "auto":
            if now < self._manual_lock_until:
                return changed, newc
            items = sorted(self._probs.items(), key=lambda kv: kv[1], reverse=True)
            topc, topv = items[0]
            margin = self._hysteresis if topc != self.current else 0.0
            if (topv >= (self._conf_thr - margin)) and (now - self._last_switch_t > self._cooldown_s):
                if topc != self.current:
                    self.current = topc
                    self._last_switch_t = now
                    changed, newc = True, topc
            return changed, newc

        return changed, newc






    # ---------------- simple masks ----------------
    def _masks(self, seg):
        if seg is None:
            return None, None, None
        sky  = (seg == self.sky_id).astype(np.uint8)*255
        road = np.zeros_like(seg, np.uint8)
        for r in self.road_ids:
            road |= (seg == r).astype(np.uint8)*255
        veh  = (seg == self.vehicle_id).astype(np.uint8)*255
        return sky, road, veh


    # ---------------- light visuals ----------------
    @staticmethod
    def _exp_fog(img, depth, T90=0.6, fog_color=(235,235,240)):
        if depth is None: return img
        d = depth.astype(np.float32)
        if d.size == 0: return img
        p90 = np.percentile(d, 90)
        if p90 <= 1e-6: return img
        beta = float(-np.log(max(1e-3, min(0.99, T90))) / p90)
        T = np.exp(-beta * d).astype(np.float32)
        fog = np.full_like(img, fog_color, dtype=np.float32)
        out = img.astype(np.float32) * T[...,None] + fog * (1.0 - T[...,None])
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _wet_road(img, road_mask, intensity=0.6):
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

    @staticmethod
    def _rain_streaks(img, sky_mask=None, N=1200, length=(16,34), thickness=(1,2), angle=-22, alpha=0.30):
        h, w = img.shape[:2]
        layer = np.zeros_like(img)
        dens = int(N * (1.7 if sky_mask is not None else 1.0))
        for _ in range(dens):
            x = np.random.randint(0,w); y = np.random.randint(0,h)
            if sky_mask is not None and sky_mask[y,x]==0 and np.random.rand()<0.5:
                continue
            L = np.random.randint(length[0], length[1])
            t = np.random.randint(thickness[0], thickness[1])
            x2 = int(x + L*np.cos(np.deg2rad(angle)))
            y2 = int(y + L*np.sin(np.deg2rad(angle)))
            cv2.line(layer, (x,y), (x2,y2), (255,255,255), t, lineType=cv2.LINE_AA)
        layer = cv2.blur(layer, (7,7))
        return cv2.addWeighted(img, 1.0, layer, alpha, 0)

    @staticmethod
    def _screen_snow(img, N=300, alpha=0.10):
        h,w = img.shape[:2]
        layer = np.zeros_like(img)
        for _ in range(N):
            x = np.random.randint(0,w); y = np.random.randint(0,h)
            r = np.random.randint(2,5)
            cv2.circle(layer, (x,y), r, (255,255,255), -1, lineType=cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0,0), 1.0)
        return cv2.addWeighted(img, 1.0, layer, alpha, 0)

    @staticmethod
    def _dust_depth(img, depth=None, T90=0.55, warmth=0.22, blue_drop=0.18, haze_alpha=0.28):
        out = img.copy()
        if depth is not None:
            out = WeatherRuntime._exp_fog(out, depth, T90=T90, fog_color=(210,205,190))
        b,g,r = cv2.split(out.astype(np.float32))
        r *= (1.0 + warmth); g *= (1.0 + 0.06); b *= (1.0 - blue_drop)
        out = np.clip(cv2.merge([b,g,r]), 0,255).astype(np.uint8)
        return cv2.addWeighted(out, 1.0,
                            cv2.GaussianBlur(out, (0,0), 2.0),
                            float(np.clip(haze_alpha, 0.0, 0.9)), 0)
    
    @staticmethod
    def _body_wet_sheen(img, veh_mask, strength=0.20):
        if veh_mask is None or cv2.countNonZero(veh_mask) == 0 or strength <= 0:
            return img
        blur = cv2.GaussianBlur(img, (0,0), 2.0)
        glossy = cv2.addWeighted(img, 1.0 + 0.8*strength, blur, -0.8*strength, 0)
        mask3 = cv2.cvtColor(cv2.GaussianBlur(veh_mask,(0,0),1.5), cv2.COLOR_GRAY2BGR)/255.0
        out = np.clip(img*(1-mask3*strength) + glossy*(mask3*strength), 0,255).astype(np.uint8)
        return out

    @staticmethod
    def _body_rain_streaks(img, veh_mask, angle=-22, density=420, length=(8,22), thickness=(1,2), alpha=0.12):
        if veh_mask is None or cv2.countNonZero(veh_mask) == 0 or alpha <= 0:
            return img
        h,w = img.shape[:2]
        overlay = np.zeros_like(img)
        ys, xs = np.where(veh_mask>0)
        if len(xs)==0: return img
        N = min(density, len(xs))
        for _ in range(N):
            i = np.random.randint(0, len(xs))
            x0, y0 = int(xs[i]), int(ys[i])
            L = np.random.randint(length[0], length[1])
            t = np.random.randint(thickness[0], thickness[1])
            x1 = int(x0 + L*np.cos(np.deg2rad(angle)))
            y1 = int(y0 + L*np.sin(np.deg2rad(angle)))
            cv2.line(overlay, (x0,y0), (x1,y1), (255,255,255), t, lineType=cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (0,0), 1.2)
        mask3 = cv2.cvtColor(veh_mask, cv2.COLOR_GRAY2BGR)/255.0
        return cv2.addWeighted(img, 1.0, (overlay*mask3).astype(np.uint8), alpha, 0)

    @staticmethod
    def _body_edge_wet_highlights(img, veh_mask, alpha=0.08):
        if veh_mask is None or cv2.countNonZero(veh_mask) == 0 or alpha <= 0:
            return img
        edges = cv2.Canny(veh_mask, 50, 150)
        edges = cv2.dilate(edges, np.ones((3,3),np.uint8), iterations=1)
        edges = cv2.GaussianBlur(edges, (0,0), 1.0)
        edges3 = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)/255.0
        highlight = (np.ones_like(img)*255).astype(np.float32)
        out = np.clip(img.astype(np.float32)*(1-edges3*alpha) + highlight*edges3*alpha, 0,255).astype(np.uint8)
        return out

    @staticmethod
    def _rain_wheel_splats(img, seg, road_ids, vehicle_id, density=140, max_r=8):
        if seg is None: return img
        veh = (seg == vehicle_id).astype(np.uint8)
        road = np.zeros_like(seg, np.uint8)
        for r in road_ids: road |= (seg == r).astype(np.uint8)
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

    @staticmethod
    def _rain_wheel_spray(img, seg, vehicle_id, angle=-22, strength=0.28):
        if seg is None: return img
        veh = (seg == vehicle_id).astype(np.uint8)
        if cv2.countNonZero(veh) == 0: return img
        kernel = np.ones((15,15), np.uint8)
        halo = cv2.dilate(veh, kernel, iterations=1)
        halo = cv2.GaussianBlur(halo.astype(np.float32), (0,0), 7)
        dx = int(12*np.cos(np.deg2rad(angle))); dy = int(6*np.sin(np.deg2rad(angle)))
        halo = cv2.warpAffine(halo, np.float32([[1,0,dx],[0,1,dy]]), (img.shape[1], img.shape[0]),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        halo = cv2.normalize(halo, None, 0.0, 1.0, cv2.NORM_MINMAX)
        fog = np.full_like(img, (235,235,235), dtype=np.float32)
        return np.clip(img.astype(np.float32) * (1 - halo[...,None]*strength) + fog * (halo[...,None]*strength), 0, 255).astype(np.uint8)

    @staticmethod
    def _snow_accumulate_ground(img, road_mask, alpha=0.28):
        if road_mask is None or alpha <= 0: return img
        mask = cv2.GaussianBlur(road_mask.astype(np.float32), (0,0), 2)
        mask = cv2.normalize(mask, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
        snow_col = np.array([245,245,250], np.float32)
        return np.clip(img.astype(np.float32)*(1-alpha*mask) + snow_col*(alpha*mask), 0,255).astype(np.uint8)

    @staticmethod
    def _snow_accumulate_on_vehicles(img, veh_mask, alpha=0.22):
        if veh_mask is None or alpha <= 0 or cv2.countNonZero(veh_mask)==0: return img
        h, w = veh_mask.shape
        y_idx = np.arange(h).astype(np.float32)[:,None]
        top_bias = 1.0 - (y_idx / max(1,h-1))
        top_bias = cv2.GaussianBlur(top_bias, (0,0), 3.0)
        base = cv2.GaussianBlur(veh_mask.astype(np.float32)/255.0, (0,0), 1.8)
        mask = cv2.normalize(base*top_bias, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
        snow_col = np.array([240,240,248], np.float32)
        return np.clip(img.astype(np.float32)*(1-alpha*mask) + snow_col*(alpha*mask), 0,255).astype(np.uint8)

    @staticmethod
    def _dust_accumulate_on_vehicles(img, veh_mask, alpha=0.18):
        if veh_mask is None or alpha <= 0 or cv2.countNonZero(veh_mask)==0: return img
        h, w = veh_mask.shape
        y_idx = np.arange(h).astype(np.float32)[:,None]
        top_bias = 1.0 - (y_idx / max(1,h-1))
        top_bias = cv2.GaussianBlur(top_bias, (0,0), 2.0)
        base = cv2.GaussianBlur(veh_mask.astype(np.float32)/255.0, (0,0), 1.8)
        mask = cv2.normalize(base*top_bias, None, 0.0, 1.0, cv2.NORM_MINMAX)[...,None]
        dust_col = np.array([190,180,165], np.float32)
        return np.clip(img.astype(np.float32) * (1 - alpha*mask) + dust_col * (alpha*mask), 0, 255).astype(np.uint8)


    def apply_visuals(self, frame_bgr, seg=None, depth=None):
        if not self.enable_visual:
            return frame_bgr
        
        # --- FX global gain helpers ---
        g = float(self.fx_gain)

        def T90_scaled(base, g=g, max_drop=0.40):
            # g>1 => Denser fog (smaller T90)
            return float(np.clip(base - (g-1.0)*max_drop, 0.05, 0.99))

        sky, road, veh = self._masks(seg)
        cls = self.current


        if cls == 'SunnyDry':
            return frame_bgr
        
        if cls == 'RainyWet':
            out = self._wet_road(frame_bgr, road, intensity=min(1.0, 0.80*g))
            out = self._exp_fog(out, depth, T90=T90_scaled(0.66))
            out = self._rain_streaks(out, sky_mask=sky, N=int(1300*g),
                                    length=(16,34), thickness=(1,2),
                                    alpha=min(0.32*g, 0.85))

            # More natural (added)
            if seg is not None:
                out = self._rain_wheel_splats(out, seg, self.road_ids, self.vehicle_id,
                                            density=int(140*g), max_r=8)
                out = self._rain_wheel_spray(out, seg, self.vehicle_id,
                                            angle=-22, strength=min(0.28*g, 0.9))

            out = self._body_wet_sheen(out, veh, strength=min(0.22*g, 0.8))
            out = self._body_rain_streaks(out, veh, angle=-22,
                                        density=int(420*g), length=(8,22),
                                        thickness=(1,2), alpha=min(0.12*g, 0.6))
            out = self._body_edge_wet_highlights(out, veh, alpha=min(0.08*g, 0.4))
            return out


        if cls == 'SnowyIcy':
            out = self._exp_fog(frame_bgr, depth, T90=T90_scaled(0.58))
            out = self._wet_road(out, road, intensity=min(1.0, 0.42*g))
            out = self._screen_snow(out, N=int(300*g), alpha=min(0.10*g, 0.60))

            # Snow accumulation
            out = self._snow_accumulate_ground(out, road, alpha=min(0.28*g, 0.8))
            out = self._snow_accumulate_on_vehicles(out, veh, alpha=min(0.22*g, 0.8))
            return out


        if cls == 'DustyDry':
            out = self._dust_depth(frame_bgr, depth=depth,
                                T90=T90_scaled(0.50),
                                warmth=min(0.26*g, 0.60),
                                blue_drop=min(0.22*g, 0.60),
                                haze_alpha=min(0.30*g, 0.90))
            out = self._dust_accumulate_on_vehicles(out, veh, alpha=min(0.18*g, 0.8))
            return out

        return frame_bgr

    # ---------------- probs overlay ----------------
    def draw_probs(self, frame, x_right=None, y_top=76, width=220, row_h=22):
        if self._probs is None or len(self._probs)==0:
            return
        h, w = frame.shape[:2]
        if x_right is None: x_right = w - 12
        pad = 6; inner_w = width - 2*pad
        rows = [(c, float(self._probs.get(c, 0.0))) for c in self.classes]
        topc, topv = max(rows, key=lambda kv: kv[1])

        box_h = pad + len(rows)*row_h + pad + 8 + 12 + 18 + 18 # Due to SRC line
        x0 = x_right - width; y0 = y_top

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0,y0), (x0+width, y0+box_h), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.38, frame, 1-0.38, 0, frame)

        title = f"pred: {topc} {topv*100:4.1f}%  |  current: {self.current}"
        cv2.putText(frame, title, (x0+pad, y0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"(current: {self.current})", (x0+pad, y0+36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(frame,
            f"SRC: {self._pred_src} | nn:{self._dbg_calls.get('nn',0)} heur:{self._dbg_calls.get('heur',0)}",
            (x0+pad, y0+54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)


        y = y0 + 26 + 12 + 18 + 18  # One extra text line added

        for name, p in rows:
            p = float(np.clip(p, 0.0, 1.0))
            bar = int(p * inner_w)
            col = (0,255,255) if name == topc else (80,180,255) if name == self.current else (160,160,160)
            cv2.rectangle(frame, (x0+pad, y), (x0+pad+inner_w, y+row_h-6), (60,60,60), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x0+pad, y), (x0+pad+bar,    y+row_h-6), col, -1, cv2.LINE_AA)
            cv2.putText(frame, f"{name}: {p*100:4.1f}%", (x0+pad+4, y+row_h-7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2, cv2.LINE_AA)
            y += row_h



