# -*- coding: utf-8 -*-

import os
import shutil
import json
import numpy as np
import matplotlib.pyplot as plt

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import *

# =========================================================
# CONFIGURATION
# =========================================================

BASE_SIM_PATH = os.path.abspath("IFA_2P4_RESULT")

TARGET_FREQ = 2.4e9
FREQ = np.linspace(1.5e9, 3e9, 101)

PCB_X = 60
PCB_Y = 40

SUB_H = 1.6
EPS_R = 4.3
LOSS_TAN = 0.02
SUB_KAPPA = LOSS_TAN * 2 * np.pi * TARGET_FREQ * EPS0 * EPS_R

NrTS = 8000
EndCriteria = 1e-3

params = {
    "arm_length": 22.0,
    "meander_height": 10.0,
    "track_width": 1.2,
    "spacing": 0.8,
    "feed_offset": 2.0
}

# =========================================================
# TOOLS
# =========================================================

def ensure(path):
    os.makedirs(path, exist_ok=True)

def add_segment(prop, p1, p2, z, w):
    x1, y1 = p1
    x2, y2 = p2

    if abs(y1 - y2) < 1e-9:
        start = [min(x1, x2), y1 - w / 2, z]
        stop = [max(x1, x2), y1 + w / 2, z]
    else:
        start = [x1 - w / 2, min(y1, y2), z]
        stop = [x1 + w / 2, max(y1, y2), z]

    prop.AddBox(priority=10, start=start, stop=stop)

def build_meander(length, height, w, s):
    pitch = w + s
    rows = max(2, int(height / pitch))
    y0 = height / 2

    points = []
    left = -length / 2
    right = length / 2

    for i in range(rows):
        y = y0 - i * pitch
        if i % 2 == 0:
            a = (left, y)
            b = (right, y)
        else:
            a = (right, y)
            b = (left, y)

        if i == 0:
            points.append(a)

        points.append(b)

        if i < rows - 1:
            points.append((b[0], y - pitch))

    return points

# =========================================================
# BUILD SIMULATION
# =========================================================

def build_simulation(par, sim_path):
    ensure(sim_path)

    arm = par["arm_length"]
    h = par["meander_height"]
    w = par["track_width"]
    s = par["spacing"]
    feed_offset = par["feed_offset"]

    points = build_meander(arm, h, w, s)

    x_left = -arm / 2
    feed_x = x_left + feed_offset

    FDTD = openEMS(NrTS=NrTS, EndCriteria=EndCriteria)
    FDTD.SetGaussExcite(2.4e9, 1e9)
    FDTD.SetBoundaryCond(['MUR'] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)

    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    mesh_res = 1.5

    box = np.array([80, 80, 50])

    mesh.AddLine('x', [-box[0] / 2, box[0] / 2])
    mesh.AddLine('y', [-box[1] / 2, box[1] / 2])
    mesh.AddLine('z', [-40, 0, SUB_H, 40])
    mesh.AddLine('z', np.linspace(0, SUB_H, 5))

    sub = CSX.AddMaterial('substrate', epsilon=EPS_R, kappa=SUB_KAPPA)
    sub.AddBox(
        priority=0,
        start=[-PCB_X / 2, -PCB_Y / 2, 0],
        stop=[PCB_X / 2, PCB_Y / 2, SUB_H]
    )

    gnd = CSX.AddMetal('gnd')
    gnd.AddBox(
        priority=10,
        start=[-PCB_X / 2, -PCB_Y / 2, 0],
        stop=[PCB_X / 2, PCB_Y / 2, 0]
    )

    ant = CSX.AddMetal('ifa')
    for i in range(len(points) - 1):
        add_segment(ant, points[i], points[i + 1], SUB_H, w)

    short = CSX.AddMetal('short')
    yfeed = points[0][1]
    short.AddBox(
        priority=12,
        start=[x_left - w / 2, yfeed - w / 2, 0],
        stop=[x_left + w / 2, yfeed + w / 2, SUB_H]
    )

    port = FDTD.AddLumpedPort(
        1,
        50,
        [feed_x - 0.6, yfeed - 0.6, 0],
        [feed_x + 0.6, yfeed + 0.6, SUB_H],
        'z',
        1.0
    )

    mesh.SmoothMeshLines('all', mesh_res, 1.4)

    return FDTD, port

# =========================================================
# RUN SIMULATION
# =========================================================

def run_simulation(par, sim_id):
    sim_path = os.path.abspath(f"{BASE_SIM_PATH}_{sim_id}")

    if os.path.exists(sim_path):
        shutil.rmtree(sim_path, ignore_errors=True)

    FDTD, port = build_simulation(par, sim_path)
    FDTD.Run(sim_path, verbose=3)
    port.CalcPort(sim_path, FREQ)

    s11 = port.uf_ref / port.uf_inc
    s11_db = 20 * np.log10(np.abs(s11))
    Zin = port.uf_tot / port.if_tot

    idx = np.argmin(s11_db)
    idx_24 = np.argmin(np.abs(FREQ - TARGET_FREQ))

    result = {
        "f_res": FREQ[idx],
        "s11_min": s11_db[idx],
        "s11_2p4": s11_db[idx_24],
        "Rin": np.real(Zin[idx_24]),
        "Xin": np.imag(Zin[idx_24]),
        "freq": FREQ,
        "s11": s11_db,
        "sim_path": sim_path
    }

    return result

# =========================================================
# OPTIMIZATION
# =========================================================

def score_result(result):
    freq_error = abs(result["f_res"] - TARGET_FREQ) / 1e9
    s11_penalty = max(0, result["s11_2p4"] + 10) / 10.0
    rin_penalty = abs(result["Rin"] - 50) / 50.0
    xin_penalty = abs(result["Xin"]) / 50.0

    score = 5.0 * freq_error + 2.0 * s11_penalty + 1.0 * rin_penalty + 0.5 * xin_penalty
    return score

def optimize():

    global params

    best = None
    best_score = None
    best_params = None

    for i in range(10):

        print("\n======================")
        print("ITERATION", i + 1)

        result = run_simulation(params, i + 1)
        score = score_result(result)

        print("fres =", result["f_res"] / 1e9, "GHz")
        print("S11_min =", result["s11_min"], "dB")
        print("S11_2p4 =", result["s11_2p4"], "dB")
        print("Rin =", result["Rin"])
        print("Xin =", result["Xin"])
        print("score =", score)

        if best is None or score < best_score:
            best = result
            best_score = score
            best_params = params.copy()

        ratio = result["f_res"] / TARGET_FREQ

        # 1) arm_length
        if ratio > 1:
            params["arm_length"] *= 1.03
        else:
            params["arm_length"] *= 0.97

        # 2) feed_offset
        if result["Rin"] < 45:
            params["feed_offset"] += 0.3
        elif result["Rin"] > 55:
            params["feed_offset"] -= 0.3

        # 3) meander_height
        if ratio > 1:
            params["meander_height"] += 0.1
        else:
            params["meander_height"] -= 0.1

        if params["meander_height"] < 8.0:
            params["meander_height"] = 8.0
        if params["meander_height"] > 12.0:
            params["meander_height"] = 12.0

        # 4) spacing
        if result["s11_2p4"] > -10:
            params["spacing"] -= 0.02
        else:
            params["spacing"] += 0.01

        if params["spacing"] < 0.5:
            params["spacing"] = 0.5
        if params["spacing"] > 1.5:
            params["spacing"] = 1.5

        # 5) track_width
        if result["Rin"] > 55:
            params["track_width"] += 0.02
        elif result["Rin"] < 45:
            params["track_width"] -= 0.02

        if params["track_width"] < 0.8:
            params["track_width"] = 0.8
        if params["track_width"] > 2.0:
            params["track_width"] = 2.0

        # feed limits
        if params["feed_offset"] < 1.0:
            params["feed_offset"] = 1.0
        if params["feed_offset"] > 8.0:
            params["feed_offset"] = 8.0

    return best, best_params

# =========================================================
# MAIN
# =========================================================

best, best_params = optimize()


print("FINAL RESULT")
print("Resonance =", best["f_res"] / 1e9, "GHz")
print("Best S11  =", best["s11_min"], "dB")

print("\nFINAL DIMENSIONS")
for k, v in best_params.items():
    print(k, "=", round(v, 3), "mm")

plt.figure(figsize=(8, 5))
plt.plot(best["freq"] / 1e9, best["s11"])
plt.grid()
plt.xlabel("Frequency (GHz)")
plt.ylabel("S11 (dB)")
plt.title("IFA Meander 2.4 GHz")
plt.show()

with open(os.path.join(best["sim_path"], "final_dimensions.json"), "w") as f:
    json.dump(best_params, f, indent=2)