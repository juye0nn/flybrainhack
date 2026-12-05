"""Draw motion arrows, LPLC2 activity and the giant-fiber / DANGER signal on a frame."""
import numpy as np
import cv2

RED, GREEN, YELLOW, WHITE, CYAN = (0, 0, 255), (0, 200, 0), (0, 220, 255), (255, 255, 255), (255, 200, 0)


def draw(frame, det, detector_name="fly", fps=None, latency_ms=None, action=None, scale=2):
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    dbg = det.debug or {}

    # --- fly circuit: motion arrows (T4/T5 after ego-motion removal) + LPLC2 units
    if "vx" in dbg:
        vx, vy = dbg["vx"], dbg["vy"]
        gw, gh = dbg["grid"]
        sx, sy = w / gw, h / gh
        step = 4
        for y in range(step // 2, gh, step):
            for x in range(step // 2, gw, step):
                u = vx[y - 1:y + 2, x - 1:x + 2].mean()
                v = vy[y - 1:y + 2, x - 1:x + 2].mean()
                mag = np.hypot(u, v)
                if mag < 0.02:
                    continue
                k = min(25.0, 60.0 * mag) / (mag + 1e-9)
                p0 = (int(x * sx), int(y * sy))
                p1 = (int(p0[0] + u * k), int(p0[1] + v * k))
                cv2.arrowedLine(img, p0, p1, CYAN, 1, tipLength=0.35)
        lp = dbg["lplc2"]
        mx = max(float(dbg.get("threshold", 0.02)) * 2, 1e-6)
        for (cx, cy), a in zip(dbg["lplc2_centers"], lp):
            r = int(6 + 18 * min(1.0, a / mx))
            col = RED if a > dbg.get("threshold", 0.02) else (80, 80, 200)
            cv2.circle(img, (int(cx * sx), int(cy * sy)), r, col, 2 if a > 0.3 * mx else 1)
        ego = dbg["ego"]
        cv2.putText(img, f"ego tx={ego['tx']:+.2f} ty={ego['ty']:+.2f} exp={ego['exp']:+.2f}",
                    (8, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)

    # --- framediff mask
    if "mask" in dbg:
        m = cv2.resize(dbg["mask"].astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        img[m > 0] = (0.5 * img[m > 0] + np.array([0, 0, 127])).astype(np.uint8)
    # --- mobilenet boxes
    if "boxes" in dbg:
        for i, b in enumerate(dbg["boxes"]):
            b = (b * scale).astype(int)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), YELLOW, 2)
            if "names" in dbg:
                cv2.putText(img, dbg["names"][i], (b[0], b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)

    # --- left/center/right guides
    for xx in (w // 3, 2 * w // 3):
        cv2.line(img, (xx, 0), (xx, 12), WHITE, 1)

    # --- giant fiber bar
    thr = dbg.get("threshold", None)
    bar_max = (thr * 3) if thr else max(1.0, det.score)
    frac = min(1.0, det.score / bar_max)
    cv2.rectangle(img, (w - 30, 40), (w - 10, h - 40), WHITE, 1)
    top = int((h - 40) - frac * (h - 80))
    cv2.rectangle(img, (w - 29, top), (w - 11, h - 41), RED if det.danger else GREEN, -1)
    if thr:
        ty = int((h - 40) - (thr / bar_max) * (h - 80))
        cv2.line(img, (w - 36, ty), (w - 4, ty), YELLOW, 2)
    cv2.putText(img, "GF", (w - 32, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

    # --- status text
    txt = f"[{detector_name}] score={det.score:.3f}"
    if fps:
        txt += f"  {fps:.0f} FPS"
    if latency_ms is not None:
        txt += f"  {latency_ms:.1f} ms"
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)
    if det.danger:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), RED, 6)
        msg = f"DANGER from {det.direction}" if det.direction else "DANGER!"
        cv2.putText(img, msg, (w // 2 - 160, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, RED, 3)
        arrow = {"left": (-1, 0), "right": (1, 0), "center": (0, 1)}.get(det.direction)
        if arrow:
            c = (w // 2, h // 2 + 40)
            cv2.arrowedLine(img, c, (c[0] + arrow[0] * 80, c[1] + arrow[1] * 50), RED, 4)
    if action:
        cv2.putText(img, f"robot: {action}", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)
    return img
