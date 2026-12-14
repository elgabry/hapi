#!/usr/bin/env python
"""Record a <2 min HOW-TO tour of the Hapi light dashboard (bilingual AR/EN).

Drives a real browser session with Playwright -- navigating between sections,
selecting a reservoir/region, changing the time range and hovering charts --
while a visible cursor + a bottom instruction bar (English + Arabic) guide the
viewer. Playwright records the session to webm; ffmpeg converts it to mp4.
"""
from __future__ import annotations
import os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "media" / "video"; (OUTDIR / "rec").mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / "hapi_light_howto.mp4"
BASE = "http://127.0.0.1:8099"
W, H = 1600, 900

SETUP = r"""
() => {
  if (window.__tut) return; window.__tut = true;
  const F='system-ui,"Segoe UI",Arial,sans-serif';
  const cur=document.createElement('div'); cur.id='tut-cursor';
  cur.innerHTML='<svg width="36" height="36" viewBox="0 0 24 24"><path d="M4 2 L4 20 L9 15 L12 22 L15 21 L12 14 L19 14 Z" fill="#ffffff" stroke="#0a1220" stroke-width="1.3"/></svg>';
  Object.assign(cur.style,{position:'fixed',left:'0',top:'0',zIndex:2147483647,pointerEvents:'none',transition:'transform .7s cubic-bezier(.22,.61,.36,1)',transform:'translate(800px,450px)',filter:'drop-shadow(0 3px 5px rgba(0,0,0,.6))'});
  document.body.appendChild(cur);
  const cap=document.createElement('div'); cap.id='tut-cap';
  Object.assign(cap.style,{position:'fixed',left:'0',right:'0',bottom:'0',zIndex:2147483646,pointerEvents:'none',background:'linear-gradient(180deg,rgba(6,10,18,0),rgba(6,10,18,.93) 55%)',padding:'46px 64px 30px',opacity:'0',transition:'opacity .45s',fontFamily:F});
  cap.innerHTML='<div id="tut-en" style="color:#eaf6ff;font-size:31px;font-weight:700"></div><div id="tut-ar" dir="rtl" style="color:#bfe0f5;font-size:31px;margin-top:9px;text-align:right"></div>';
  document.body.appendChild(cap);
  const ov=document.createElement('div'); ov.id='tut-ov';
  Object.assign(ov.style,{position:'fixed',inset:'0',zIndex:2147483645,background:'radial-gradient(1200px 600px at 50% 28%,#0d1830,#070b12)',display:'flex',flexDirection:'column',alignItems:'center',justifyContent:'center',gap:'12px',opacity:'0',transition:'opacity .5s',fontFamily:F,textAlign:'center',pointerEvents:'none'});
  document.body.appendChild(ov);
  window.tutCap=(en,ar)=>{document.getElementById('tut-en').textContent=en;document.getElementById('tut-ar').textContent=ar;cap.style.opacity='1';};
  window.tutCur=(x,y)=>{cur.style.transform='translate('+(x-4)+'px,'+(y-2)+'px)';};
  window.tutPulse=(x,y)=>{const r=document.createElement('div');Object.assign(r.style,{position:'fixed',left:(x-7)+'px',top:(y-7)+'px',width:'14px',height:'14px',border:'2px solid #22d3ee',borderRadius:'50%',zIndex:2147483647,pointerEvents:'none',transition:'all .55s ease-out'});document.body.appendChild(r);requestAnimationFrame(()=>{r.style.width='50px';r.style.height='50px';r.style.left=(x-25)+'px';r.style.top=(y-25)+'px';r.style.opacity='0';});setTimeout(()=>r.remove(),650);};
  window.tutOv=(t1,t2,s1,s2)=>{ov.innerHTML='<div style="color:#eaf6ff;font-size:54px;font-weight:800">'+t1+'</div><div dir="rtl" style="color:#22d3ee;font-size:46px;font-weight:700">'+t2+'</div><div style="color:#8ca5c8;font-size:27px;margin-top:12px">'+s1+'</div><div dir="rtl" style="color:#8ca5c8;font-size:29px">'+s2+'</div>';ov.style.opacity='1';};
  window.tutOvHide=()=>{ov.style.opacity='0';};
}
"""


def start_server():
    env = dict(os.environ, INWO_DB="data/inwo_observatory.sqlite")
    p = subprocess.Popen(["uvicorn", "core.api.app_light:app", "--host", "127.0.0.1",
                          "--port", "8099"], cwd=str(ROOT), env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            urllib.request.urlopen(BASE + "/api/v1/deployment", timeout=2); return p
        except Exception:
            time.sleep(0.5)
    p.terminate(); sys.exit("server did not start")


def run():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--force-color-profile=srgb"])
        ctx = b.new_context(viewport={"width": W, "height": H},
                            record_video_dir=str(OUTDIR / "rec"),
                            record_video_size={"width": W, "height": H})
        pg = ctx.new_page()

        def inject(): pg.evaluate(SETUP)
        def cap(en, ar): pg.evaluate("([e,a])=>window.tutCap(e,a)", [en, ar])
        def cur_xy(x, y): pg.evaluate("([x,y])=>window.tutCur(x,y)", [x, y])
        def hold(ms): pg.wait_for_timeout(ms)

        def point(sel, wait=1300):
            try:
                loc = pg.locator(sel).first
                loc.scroll_into_view_if_needed(timeout=3000)
                box = loc.bounding_box(timeout=3000)
                if box:
                    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                    cur_xy(x, y); hold(wait); return x, y
            except Exception as e:
                print("  point miss", sel, e)
            return None

        def click(sel):
            pt = point(sel)
            try:
                if pt:
                    pg.evaluate("([x,y])=>window.tutPulse(x,y)", list(pt))
                pg.locator(sel).first.click(timeout=4000)
            except Exception as e:
                print("  click miss", sel, e)

        def nav(href, en, ar):
            point(f'nav a[href="{href}"]')
            try:
                pg.locator(f'nav a[href="{href}"]').first.click(timeout=4000)
                pg.wait_for_load_state("networkidle", timeout=30000)
            except Exception as e:
                print("  nav miss", href, e)
            hold(900); inject(); cap(en, ar)

        # ---- intro ----
        pg.goto(BASE + "/", wait_until="networkidle", timeout=45000)
        hold(800); inject()
        pg.evaluate("()=>window.tutOv('How to use the Hapi Water Observatory','كيفية استخدام مرصد حابي للمياه','A quick guided tour of the dashboard','جولة إرشادية سريعة في اللوحة')")
        hold(5000)
        pg.evaluate("()=>window.tutOvHide()"); hold(800)

        # ---- Basin Kinematics ----
        cap("You start on Basin Kinematics — the whole basin as a flow network.",
            "تبدأ على حركية الحوض — الحوض كله كشبكة تدفق.")
        cur_xy(760, 360); hold(4600)
        cap("Each reservoir box shows its level, % filled and storage.",
            "كل صندوق خزان يعرض منسوبه ونسبة امتلائه وتخزينه.")
        cur_xy(1080, 300); hold(4200)
        cap("Use the top menu to move between sections.",
            "استخدم القائمة العلوية للتنقل بين الأقسام.")
        point('nav a[href="/quantity.html"]', 1600)

        # ---- Water Quantity ----
        nav("/quantity.html", "Water Quantity: choose a reservoir from this bar.",
            "كمية المياه: اختر خزانًا من هذا الشريط.")
        point("#sel", 3200)
        try:
            pg.locator('#sel >> text=Grand Ethiopian').first.click(timeout=3000)
        except Exception:
            click("#sel button")
        hold(2600)
        cap("Its level, % filled, volume and storage appear instantly.",
            "يظهر فورًا منسوبه ونسبة امتلائه وحجمه وتخزينه.")
        point("#cards", 4200)
        cap("Change the time range, and hover the chart for exact values.",
            "غيّر المدى الزمني، ومرّر المؤشر على الرسم لقراءة القيم بدقة.")
        click('[data-range="60"]'); hold(2200)
        try:
            box = pg.locator("#levelChart").first.bounding_box(timeout=4000)
            if box:
                hx, hy = box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5
                cur_xy(hx, hy); pg.mouse.move(hx, hy); hold(4200)
        except Exception as e:
            print("  hover miss", e)

        # ---- Water Quality ----
        nav("/quality.html", "Water Quality: chlorophyll, turbidity and algal-bloom.",
            "نوعية المياه: الكلوروفيل والعكارة وفحص الطحالب.")
        try:
            pg.locator('#sel >> text=Grand Ethiopian').first.click(timeout=3000)
        except Exception:
            click("#sel button, .sel button")
        hold(4200)

        # ---- Climate ----
        nav("/climate.html", "Climate: pick a region, then a variable.",
            "المناخ: اختر منطقة ثم متغيّرًا.")
        point("#regsel", 2400)
        try:
            pg.locator("#varsel").select_option(index=3, timeout=3000)
        except Exception as e:
            print("  varsel miss", e)
        point("#varsel", 1200); hold(3600)

        # ---- Alarms -> Map (click an alarm to jump to the anomaly's location) ----
        nav("/alarms.html", "Alarms by severity — click any alarm to see it on the map.",
            "الإنذارات حسب الخطورة — انقر أي إنذار لرؤية موقعه على الخريطة.")
        hold(3600)
        try:
            row = None
            for sel in ('.row[data-map*="hotspots"]', '.row[data-map]'):
                if pg.locator(sel).count():
                    row = pg.locator(sel).first; break
            if row:
                box = row.bounding_box(timeout=3000)
                if box:
                    x, y = box["x"] + 140, box["y"] + box["height"] / 2
                    cur_xy(x, y); hold(1200)
                    pg.evaluate("([x,y])=>window.tutPulse(x,y)", [x, y])
                row.click(timeout=4000)
                pg.wait_for_load_state("networkidle", timeout=30000)
        except Exception as e:
            print("  alarm-click miss", e)
        hold(1400); inject()
        cap("The map opens right at the anomaly — GRACE storage + alarm-coloured reservoirs.",
            "تفتح الخريطة عند موقع الشذوذ — تخزين GRACE والخزانات ملوّنة حسب الإنذار.")
        hold(5600)
        cap("Drag the slider to watch basin storage change month by month.",
            "حرّك الشريط لمتابعة تغيّر تخزين الحوض شهرًا بشهر.")
        try:
            point("#mSlider", 1300)
            pg.eval_on_selector("#mSlider",
                "el=>{el.value=Math.max(0, (+el.max)-48); el.dispatchEvent(new Event('input',{bubbles:true}));}")
        except Exception as e:
            print("  slider miss", e)
        hold(4400)

        # ---- outro ----
        pg.evaluate("()=>window.tutOv('Explore freely','تصفّح بحرية','Read-only · satellite-based · updated daily','للعرض فقط · بيانات فضائية · تُحدَّث يوميًا')")
        hold(5000)

        vid = pg.video.path()
        ctx.close(); b.close()
        return vid


srv = start_server()
try:
    webm = run()
finally:
    srv.terminate()
    try: srv.wait(timeout=5)
    except Exception: srv.kill()

print("raw recording:", webm)
cmd = ["ffmpeg", "-y", "-i", webm, "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
       f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT)]
r = subprocess.run(cmd, capture_output=True, text=True)
print("wrote " + str(OUT) if r.returncode == 0 else "FFMPEG ERROR:\n" + r.stderr[-1200:])
