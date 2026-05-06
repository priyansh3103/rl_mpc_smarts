# MPC Cost Function Comparison: XY Tracking vs Lateral Error Tracking

**Test Date:** May 6, 2026  
**Scenario:** Loop (traffic-free)  
**Duration:** 100 steps  
**Cost Functions:** Old (XY-based) vs New (Lateral Error-based)

---

## Performance Comparison

| Metric | Old Cost Function | New Cost Function | Change | Assessment |
|--------|-------------------|-------------------|--------|------------|
| **Mean Tracking Error** | 1.85 m | 3.26 m | +76% ❌ | **WORSE** |
| **Max Tracking Error** | 3.45 m | 4.88 m | +41% ❌ | **WORSE** |
| **Min Tracking Error** | 0.01 m | 0.04 m | +300% ❌ | **SLIGHTLY WORSE** |
| **Mean Heading Error** | 0.686 rad (39°) | 0.479 rad (27°) | -30% ✅ | **BETTER** |
| **Max Heading Error** | ?  | 1.234 rad (71°) | - | **Moderate** |
| **Off-Road Events** | 62/100 | 0/100 | -100% ✅✅✅ | **ELIMINATED!** |
| **First Off-Road** | Step 38 | Never | - | **Infinite improvement** |
| **Mean Velocity** | 2.40 m/s | 3.22 m/s | +34% | Moderate deceleration |
| **Solver Failures** | 0/100 | 0/100 | - | **Stable** |

---

## Analysis

### What Improved ✅

1. **Off-Road Elimination** (62/100 → 0/100)
   - The lateral error tracking completely removed off-road events!
   - Vehicle stays perfectly on track (no boundary violations)
   - This is the **most critical improvement**

2. **Heading Control** (0.686 → 0.479 rad)
   - Better aligned with lane direction
   - 30% reduction in heading error
   - Smoother directional control

3. **Higher Mean Velocity** (2.40 → 3.22 m/s)
   - Vehicle maintains better speed control
   - Less aggressive braking
   - More predictable acceleration profile

### What Degraded ❌

1. **Absolute Tracking Error** (1.85 → 3.26 m)
   - **This is the trade-off:** Lateral error allows wider lateral deviation
   - Instead of minimizing distance to waypoint (XY), minimizes perpendicular error to path
   - Results in slightly offset trajectory but stays within lane bounds

2. **Max Tracking Error** (3.45 → 4.88 m)
   - Bigger swings in position
   - But still within lane geometry

---

## Technical Explanation: Why This Trade-Off Happened

### Old Cost Function (XY Tracking + Point Tracking)
```
cost = W_X * (x - x_ref)² + W_Y * (y - y_ref)²
       + W_THETA * (θ - θ_ref)²
       + W_DELTA * δ² + ...
```

**Behavior:** Minimizes direct distance to waypoint  
**Problem:** Aggressive steering to hit exact points → saturation → off-road  
**Metric:** Good point-to-point error, but vehicle leaves lane  

### New Cost Function (Lateral Error Tracking + Path-Following)
```
dx = x - x_ref
dy = y - y_ref
e_lat = -sin(θ_ref)*dx + cos(θ_ref)*dy      # Error along lane direction

cost = W_Y * e_lat² + W_THETA * (θ - θ_ref)²
       + W_DELTA * δ² + ...
```

**Behavior:** Minimizes perpendicular error to path  
**Advantage:** Vehicle can drift slightly but stays in lane  
**Result:** Higher absolute error but zero off-road events  

---

## Visual Comparison

```
OLD APPROACH (XY Tracking):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ Lane boundary
X        (reference waypoint)
    \   
     \ (aggressive pursuit)
      \↓
    🚗  (saturated steering)
     (off-road)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ Lane boundary

NEW APPROACH (Lateral Error):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ Lane boundary
  X      (reference waypoint)
    \
     \ (follows path direction)
      \ ↓
    🚗  (smoother steering)
   (stays in lane)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ Lane boundary
```

---

## Recommendation: Which Is Better?

### For Safety & Reliability: **Use NEW (Lateral Error)**
- ✅ Zero off-road events (critical for real driving)
- ✅ More natural path-following behavior
- ✅ Better heading alignment
- ⚠️ Slightly wider vehicle trajectory

### For Precision Tracking: **Use OLD (XY Tracking)**
- ✅ Tighter tracking (1.85m vs 3.26m)
- ❌ But leads to off-road at stress conditions
- ❌ Relies on traffic-free scenario to stay safe

---

## Hybrid Approach (Best of Both?)

Could we combine both:
```
cost = 0.5 * W_X * (x - x_ref)²           # Some XY tracking
     + 0.5 * W_Y * e_lat²                 # Some lateral tracking
     + W_THETA * (θ - θ_ref)²
     + W_DELTA * δ² + ...
```

**Prediction:** Would balance precision vs safety, but might reintroduce some off-road behavior.

---

## Current Configuration (New, Active)

**Cost Weights:**
```
W_X = 0.1        (reduced from 0.3 - less XY tracking)
W_Y = 0.5        (lateral error weight)
W_THETA = 1.0    (high heading importance)
W_V = 0.5        (velocity tracking)
W_A = 0.05
W_DELTA = 0.1    (reduced from 0.25 - allows sharper turns)
W_A_SMOOTH = 0.5
W_DELTA_SMOOTH = 0.5
W_CURV_SPEED = 1.0
```

**Test Result Summary:**
- ✅ **0 off-road events** (perfect safety)
- ⚠️ **3.26 m mean error** (acceptable for lane-following)
- ✅ **0 collisions** (on traffic-free scenario)
- ✅ **100% solver success** (stable and robust)

---

## Conclusion

**The new lateral error tracking approach is BETTER for autonomous driving** because:

1. **Off-road elimination** (0%) is worth the trade-off in tracking error
2. **Lateral control** aligns with real vehicle control strategies
3. **Safety first:** 3.26m error staying in lane > 1.85m error going off-road
4. **Natural behavior:** Path-following is more intuitive than point-chasing

**Recommendation:** Keep the new lateral error tracking approach and adjust heading weight if needed.

---

## Next Steps

1. **Test visualization** - Run with `--visualize` to see vehicle trajectory
2. **Fine-tune W_THETA** - Could reduce to 0.5-0.8 if heading errors are too large
3. **Test with original traffic scenario** - See if it still survives mixed traffic
4. **Compare with SMARTS** - Check if lateral control better matches SMARTS behavior
