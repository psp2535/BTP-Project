"""Comprehensive modal emission model (CMEM) as used in the pollution-routing
literature (Barth et al., 2005; Bektas and Laporte, 2011; Koc et al., 2014).

Fuel (litres) burnt by a vehicle of class h with total mass M (kg) that covers
d metres at constant speed v (m/s):

    F = lambda * ( k N V d / v  +  M gamma alpha d  +  beta gamma d v^2 )

    lambda = xi / (kappa psi)            gamma = 1 / (1000 n_tf eta)
    alpha  = a + g sin(theta) + g C_r cos(theta)        beta = 0.5 C_d rho A

The three terms are the engine, weight and speed modules.  Because d / v is the
travel time, a path made of constant-speed pieces needs only three sums:
travel time, distance and sum(d v^2).
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C


class VehicleClass:
    def __init__(self, name):
        p = dict(C.CMEM_COMMON)
        p.update(C.VEHICLE_CLASSES[name])
        self.name = name
        self.curb = p["curb_kg"]
        self.cap = p["cap_kg"]
        self.lam = p["xi"] / (p["kappa"] * p["psi"])
        self.gamma = 1.0 / (1000.0 * p["n_tf"] * p["eta"])
        self.alpha = p["accel"] + p["g"] * math.sin(p["grade"]) + p["g"] * p["c_r"] * math.cos(p["grade"])
        self.beta = 0.5 * p["c_d"] * p["rho"] * p["A"]
        self.knv = p["k"] * p["N"] * p["V"]
        # coefficients of  F = e_time * time + e_mass * mass * dist + e_drag * sum(d v^2)
        self.e_time = self.lam * self.knv
        self.e_mass = self.lam * self.gamma * self.alpha
        self.e_drag = self.lam * self.gamma * self.beta

    def fuel(self, time_s, dist_m, drag, payload_kg):
        """Fuel in litres for a leg described by its three sums."""
        return (self.e_time * time_s + self.e_mass * (self.curb + payload_kg) * dist_m
                + self.e_drag * drag)

    def fuel_per_100km(self, v_kmh, payload_kg=0.0):
        """Steady-speed fuel intensity (L/100 km)."""
        v = np.asarray(v_kmh, dtype=float) / 3.6
        per_m = self.lam * (self.knv / v + (self.curb + payload_kg) * self.gamma * self.alpha
                            + self.beta * self.gamma * v * v)
        return per_m * 1.0e5

    def optimal_speed_kmh(self):
        """Speed that minimises fuel per km: v* = (k N V / (2 beta gamma))^(1/3)."""
        return (self.knv / (2.0 * self.beta * self.gamma)) ** (1.0 / 3.0) * 3.6


CLASSES = [VehicleClass(n) for n in C.CLASS_ORDER]
E_TIME = np.array([c.e_time for c in CLASSES])
E_MASS = np.array([c.e_mass for c in CLASSES])
E_DRAG = np.array([c.e_drag for c in CLASSES])
CURB = np.array([c.curb for c in CLASSES])
CAP = np.array([c.cap for c in CLASSES])
FIXED = np.array([C.VEHICLE_CLASSES[n]["fixed"] for n in C.CLASS_ORDER])
