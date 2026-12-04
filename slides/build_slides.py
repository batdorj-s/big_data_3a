"""Build the 12-slide defence deck (presentation.pptx) from generated figures and result tables."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"

NAVY, INK, MUTED = RGBColor(0x1E, 0x27, 0x61), RGBColor(0x1F, 0x29, 0x37), RGBColor(0x5B, 0x64, 0x72)
ORANGE, BLUE, GREEN, RED = RGBColor(0xEB, 0x68, 0x34), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x14, 0x8F, 0x63), RGBColor(0xC2, 0x41, 0x0C)
TINT, WHITE, ICE = RGBColor(0xF1, 0xF4, 0xF9), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xCA, 0xDC, 0xFC)
HEAD, BODY = "Cambria", "Calibri"
SOURCE = "Эх сурвалж: ҮСХ DataMart (data.1212.mn), 2010–2024"

reg = pd.read_csv(TAB / "t5_panel_regression.csv", encoding="utf-8-sig")
wf = pd.read_csv(TAB / "t6c_ml_walkforward_summary.csv", encoding="utf-8-sig").set_index("model")
fc = json.loads((TAB / "forecast_summary.json").read_text())
an = json.loads((TAB / "analysis_summary.json").read_text())


def coef(model, term="wage_rel"):
    r = reg[(reg.model.str.startswith(model)) & (reg.term.str.startswith(term))].iloc[0]
    return r.coef, r.p_value


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
count = 0


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, name=None):
    tb = s.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(space)
        runs = para if isinstance(para, list) else [para]
        for r in runs:
            t, o = (r, {}) if isinstance(r, str) else r
            run = p.add_run()
            run.text = t
            f = run.font
            f.name, f.size = o.get("font", font), Pt(o.get("size", size))
            f.bold, f.italic = o.get("bold", bold), o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def box(s, x, y, w, h, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = s.shapes.add_shape(shape, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.08
    return sh


def picture(s, path, x, y, max_w, max_h):
    im = Image.open(path)
    r = min(max_w / im.width, max_h / im.height)
    w, h = int(im.width * r), int(im.height * r)
    return s.shapes.add_picture(str(path), x + (max_w - w) // 2, y + (max_h - h) // 2, w, h)


def stat(s, x, y, w, number, label, color=NAVY, h=Inches(1.55), size=40):
    box(s, x, y, w, h)
    text(s, x + Inches(0.25), y + Inches(0.18), w - Inches(0.5), Inches(0.75), number, size, color, True, HEAD)
    text(s, x + Inches(0.25), y + h - Inches(0.62), w - Inches(0.5), Inches(0.5), label, 13, MUTED)


def content_slide(title, subtitle=None, notes=""):
    global count
    count += 1
    s = prs.slides.add_slide(BLANK)
    text(s, Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.75), title, 30, NAVY, True, HEAD, name="Title")
    if subtitle:
        text(s, Inches(0.6), Inches(1.12), Inches(12.1), Inches(0.45), subtitle, 15, MUTED)
    text(s, Inches(0.6), H - Inches(0.42), Inches(10), Inches(0.3), SOURCE, 10, MUTED)
    text(s, W - Inches(1.1), H - Inches(0.42), Inches(0.5), Inches(0.3), str(count), 10, MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def dark_slide(notes=""):
    global count
    count += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    s.notes_slide.notes_text_frame.text = notes
    return s


def badge(s, x, y, label, ok):
    box(s, x, y, Inches(1.9), Inches(0.42), GREEN if ok else RED)
    text(s, x, y, Inches(1.9), Inches(0.42), label, 13, WHITE, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# 1. Title ------------------------------------------------------------------------------------
s = dark_slide("Сайн байна уу. Миний судалгаа Монголын аймгуудын хүн амын шилжих хөдөлгөөнийг цалин, ажилгүйдэл "
               "хэрхэн тайлбарлаж байгааг ҮСХ-ны DataMart-ын бодит өгөгдлөөр шинжилсэн.")
text(s, Inches(0.8), Inches(1.3), Inches(7.6), Inches(0.4), "БИЕ ДААЛТ · BIG DATA · ҮСХ DATAMART", 14, ICE, True)
text(s, Inches(0.8), Inches(1.9), Inches(7.6), Inches(2.6),
     "Хүмүүс яагаад нийслэл рүү нүүж байна вэ? Цалин ба ажилгүйдлийн нөлөө", 38, WHITE, True, HEAD)
text(s, Inches(0.8), Inches(4.7), Inches(7.4), Inches(0.8),
     "21 аймаг + нийслэл · 2010–2024 · 4 хүснэгт · 330 ажиглалт", 17, ICE)
text(s, Inches(0.8), Inches(6.0), Inches(7.4), Inches(0.9),
     ["Оюутан: ____________________   Код: __________", "2026.12.10"], 14, WHITE)
box(s, Inches(8.9), Inches(1.3), Inches(3.7), Inches(4.9), RGBColor(0x2A, 0x35, 0x7A))
text(s, Inches(9.2), Inches(1.7), Inches(3.2), Inches(0.4), "Нийслэлийн эзлэх хувь", 15, ICE)
text(s, Inches(9.2), Inches(2.2), Inches(3.2), Inches(1.1), f"{an['ub_share_2010']:.1f}%", 50, ICE, True, HEAD)
text(s, Inches(9.2), Inches(3.25), Inches(3.2), Inches(0.4), "2010 он", 14, ICE)
text(s, Inches(9.2), Inches(3.95), Inches(3.2), Inches(1.1), f"{an['ub_share_2024']:.1f}%", 60, ORANGE, True, HEAD)
text(s, Inches(9.2), Inches(5.15), Inches(3.2), Inches(0.4), "2024 он — улсын хүн амын тал", 14, WHITE)

# 2. Executive summary --------------------------------------------------------------------------
b1, p1 = coef("M1")
s = content_slide("Гол дүгнэлт гурван тоогоор",
                  "Шилжилтийг цалин тайлбарлана, ажилгүйдэл тайлбарлахгүй",
                  "Эхлээд гол дүгнэлтээ хэлье. Нэгдүгээрт, цалин улсын дунджаас 10%-иар өндөр аймагт цэвэр шилжилт "
                  "1000 хүнд 3 орчмоор өндөр. Хоёрдугаарт, ажилгүйдэл шилжилттэй ямар ч хамааралгүй. Гуравдугаарт, "
                  "энэ хандлага хэвээр бол нийслэлийн хүн ам 2029 онд 1.95 сая болно.")
cards = [
    (f"+{b1 / 10:.1f}‰", "Харьцангуй цалин +0.1 → цэвэр шилжилт", f"p = {p1:.3f} · H1 батлагдсан", GREEN),
    (f"p = {coef('M1', 'unemployment')[1]:.2f}", "Ажилгүйдлийн нөлөө ач холбогдолгүй", "H2 батлагдаагүй", RED),
    (f"{fc['forecast'][-1]['Holt (damped)'] / 1000:.2f} сая", "Улаанбаатарын хүн ам, 2029 оны таамаг",
     "Holt загвар · MAPE 3.0%", NAVY),
]
for i, (num, lab, foot, col) in enumerate(cards):
    x = Inches(0.6) + i * Inches(4.1)
    box(s, x, Inches(1.9), Inches(3.8), Inches(3.9))
    text(s, x + Inches(0.35), Inches(2.25), Inches(3.2), Inches(1.2), num, 54, col, True, HEAD)
    text(s, x + Inches(0.35), Inches(3.6), Inches(3.2), Inches(1.0), lab, 18, INK, True)
    text(s, x + Inches(0.35), Inches(5.05), Inches(3.2), Inches(0.5), foot, 14, MUTED)
text(s, Inches(0.6), Inches(6.2), Inches(12.1), Inches(0.5),
     "Цалингийн нөлөө аймгуудын хоорондын урт хугацааны ялгаанд илэрдэг; нэг аймгийн жил хоорондын өөрчлөлтөд ач холбогдолгүй.",
     14, MUTED)

# 3. Question & hypotheses ----------------------------------------------------------------------
s = content_slide("Судалгааны асуулт ба хоёр таамаглал", None,
                  "Онолын үндэс нь Harris–Todaro загвар: хүмүүс хүлээгдэж буй орлогын зөрүүгээр нүүдэг. Тиймээс би "
                  "орлогыг цалингаар, ажил олох магадлалыг ажилгүйдлээр төлөөлүүлж хоёр таамаглал дэвшүүлсэн.")
box(s, Inches(0.6), Inches(1.45), Inches(12.1), Inches(1.55), NAVY)
text(s, Inches(0.95), Inches(1.6), Inches(11.4), Inches(1.3),
     [[("Гол асуулт", {"bold": True, "color": ORANGE})],
      "2010–2024 онд аймгийн харьцангуй цалин ба ажилгүйдлийн түвшин 1000 хүнд ногдох цэвэр шилжилтийн ялгааг хэр тайлбарлах вэ?"],
     19, WHITE, anchor=MSO_ANCHOR.MIDDLE)
for i, (h, body, ok, res) in enumerate([
    ("H1 · Цалин", "Цалин нь улсын дунджаас өндөр аймаг хүн ам татна — эерэг хамаарал.", True, "БАТЛАГДСАН"),
    ("H2 · Ажилгүйдэл", "Ажилгүйдэл өндөр аймгаас хүн ам их явна — сөрөг хамаарал.", False, "БАТЛАГДААГҮЙ"),
]):
    x = Inches(0.6) + i * Inches(6.2)
    box(s, x, Inches(3.35), Inches(5.9), Inches(2.6))
    text(s, x + Inches(0.35), Inches(3.6), Inches(3.3), Inches(0.5), h, 22, NAVY, True, HEAD)
    badge(s, x + Inches(3.7), Inches(3.62), res, ok)
    text(s, x + Inches(0.35), Inches(4.35), Inches(5.2), Inches(1.4), body, 17, INK)
text(s, Inches(0.6), Inches(6.25), Inches(12.1), Inches(0.5),
     "Онолын үндэс: Harris & Todaro (1970) — хүмүүс хүлээгдэж буй орлогын зөрүүд хариу үйлдэл үзүүлж нүүдэг.", 14, MUTED)

# 4. Data & pipeline ----------------------------------------------------------------------------
s = content_slide("Өгөгдөл: 2 салбарын 4 хүснэгт, 330 мөрийн панел",
                  "PXWeb API-аар автоматаар татсан (2026-11-27) · raw файлыг гараар засаагүй",
                  "Дөрвөн хүснэгтийг API-аар скриптээр татсан тул бүх ажил давтагдах боломжтой. Цэвэрлэх үед аймгийн "
                  "нэрийг стандартчилж, «..» тэмдэгтийг дутуу утга болгож, Улаанбаатарын давхардлыг шалгасан. "
                  "Нэгтгэхэд 330 мөр хэвээр, таараагүй түлхүүр тэг байсан.")
for i, st in enumerate(["Татах", "Цэвэрлэх", "Нэгтгэх", "Шинжлэх", "Загвар"]):
    x = Inches(0.6) + i * Inches(2.45)
    sh = s.shapes.add_shape(MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON, x, Inches(1.8), Inches(2.4), Inches(0.75))
    sh.fill.solid(); sh.fill.fore_color.rgb = NAVY if i < 3 else BLUE
    sh.line.fill.background(); sh.shadow.inherit = False
    text(s, x + Inches(0.3), Inches(1.8), Inches(1.9), Inches(0.75), f"{i + 1}. {st}", 16, WHITE, True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
tables = [("DT_NSO_0300_002V1", "Жилийн дундаж хүн ам", "Хүн ам"),
          ("DT_NSO_0300_040V1", "Шилжих хөдөлгөөн (ирсэн, явсан)", "Хүн ам"),
          ("DT_NSO_0400_020V2_10", "Ажилгүйдлийн түвшин", "Хөдөлмөр"),
          ("DT_NSO_0400_021V1", "Сарын дундаж нэрлэсэн цалин", "Хөдөлмөр")]
for i, (code, name, sec) in enumerate(tables):
    x, y = Inches(0.6) + (i % 2) * Inches(4.0), Inches(2.95) + (i // 2) * Inches(1.6)
    box(s, x, y, Inches(3.8), Inches(1.4))
    text(s, x + Inches(0.25), y + Inches(0.2), Inches(3.3), Inches(1.1),
         [[(name, {"bold": True, "size": 16})], [(f"{code} · {sec}", {"size": 12, "color": MUTED})]], 16)
for i, (num, lab) in enumerate([("330", "мөр = 22 нэгж × 15 он"), ("19", "тоон хувьсагч"), ("0", "таараагүй түлхүүр")]):
    y = Inches(2.95) + i * Inches(1.07)
    text(s, Inches(8.85), y, Inches(1.5), Inches(0.9), num, 40, ORANGE if i == 2 else NAVY, True, HEAD,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, Inches(10.4), y, Inches(2.3), Inches(0.9), lab, 15, INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, Inches(0.6), Inches(6.3), Inches(12.1), Inches(0.45),
     "Олдсон гажиг: 2017–2019 онд бүх аймгийн шилжилт ≈ 0 (бүртгэлийн өөрчлөлт) → онын тогтмол нөлөөгөөр хянаж, хассан хувилбараар шалгасан.",
     14, MUTED)

# 5. Trend --------------------------------------------------------------------------------------
s = content_slide("Нийслэлд төвлөрөл 2019 оноос хурдассан",
                  "Аймгуудын нийт алдагдал ≈ Улаанбаатарын өсөлт — шилжилт нэг чиглэлтэй",
                  "Зүүн талын график нийслэлийн хүн амын эзлэх хувь 44.6-аас 49.7 хувь болсныг харуулж байна. "
                  "Баруун талд аймгуудын нийт цэвэр шилжилт Улаанбаатарынхтай бараг толин тусгал. "
                  "2017–2018 онд тэгтэй ойр байгаа нь бүртгэлийн гажиг.")
picture(s, FIG / "fig1_trend_ub_share_migration.png", Inches(0.5), Inches(1.75), Inches(12.3), Inches(4.95))

# 6. Map ----------------------------------------------------------------------------------------
s = content_slide("Зөвхөн нийслэл ба Өмнөговь хүн ам татдаг",
                  "Жилийн дундаж цэвэр шилжилт, ‰ · Moran's I = 0.07 (p = 0.37): нийслэл, Өмнөговь бол алдаж буй хөршүүдийн дундах «арлууд»",
                  "Газрын зураг дээр цэнхэр нь хүн ам татдаг, улбар шар нь алддаг аймгууд. Завхан, Дундговь, Говь-Алтай "
                  "жил бүр 1000 хүн тутмаас 17 орчмыг алддаг. Moran's I-ээр цэвэр шилжилт орон зайн кластергүй: нийслэл ба Өмнөговь "
                  "хүн ам алдаж буй хөршүүдийн дунд тусгаарлагдсан арлууд. Харин ирэх шилжилт кластерлагдсан, I = 0.35, p = 0.004.")
picture(s, FIG / "fig17_map_net_migration.png", Inches(0.3), Inches(1.65), Inches(8.7), Inches(5.15))
mean_rate = pd.read_csv(ROOT / "data" / "processed" / "panel_aimag_year.csv", encoding="utf-8-sig") \
    .groupby("aimag")["net_mig_rate"].mean().sort_values()
for i, (head, items, col) in enumerate([
    ("Хүн ам татдаг", mean_rate[mean_rate > 0].sort_values(ascending=False), BLUE),
    ("Хамгийн их алддаг", mean_rate.head(3), RED),
]):
    y = Inches(1.9) + i * Inches(2.45)
    box(s, Inches(9.2), y, Inches(3.5), Inches(2.25))
    text(s, Inches(9.45), y + Inches(0.2), Inches(3.0), Inches(0.4), head, 17, col, True)
    for k, (a, v) in enumerate(items.items()):
        yy = y + Inches(0.7) + k * Inches(0.48)
        text(s, Inches(9.45), yy, Inches(1.9), Inches(0.4), a, 16, INK)
        text(s, Inches(11.2), yy, Inches(1.3), Inches(0.4), f"{v:+.1f}‰", 16, col, True, align=PP_ALIGN.RIGHT)

# 7. Relationship & robustness -------------------------------------------------------------------
s = content_slide("Цалин шилжилттэй холбоотой, ажилгүйдэл — үгүй",
                  "Панел регресс, онын тогтмол нөлөө, аймгаар кластерласан стандарт алдаа",
                  "Scatter график дээр цалин өсөх тусам шилжилт эерэг болж байна, ажилгүйдэлд хандлага алга. "
                  "Баруун талын хүснэгтэд үр дүн бат бөх эсэхийг шалгасан: өмнөх оны цалин, нийслэлгүй, 2017–2019-гүй "
                  "хувилбаруудад ч ач холбогдолтой. Харин аймгийн тогтмол нөлөө оруулахад алга болдог тул нөлөө нь "
                  "аймгуудын хоорондын ялгаа юм.")
picture(s, FIG / "fig3_scatter_wage_unemp_vs_migration.png", Inches(0.4), Inches(1.75), Inches(7.6), Inches(4.6))
rows = [("Загвар", "β цалин", "p")]
for m, lab in [("M1", "Үндсэн (онын FE)"), ("M2", "Өмнөх оны цалин"), ("M3", "Нийслэлгүй"),
               ("M5", "2017–2019-гүй"), ("M4", "Аймгийн FE")]:
    b, p = coef(m)
    rows.append((lab, f"{b:.1f}", f"{p:.3f}"))
tbl = s.shapes.add_table(len(rows), 3, Inches(8.3), Inches(1.9), Inches(4.4), Inches(0.5) * len(rows)).table
for j, wdt in enumerate([2.4, 1.0, 1.0]):
    tbl.columns[j].width = Inches(wdt)
for i, row in enumerate(rows):
    sig = i > 0 and float(row[2]) < 0.05
    for j, v in enumerate(row):
        c = tbl.cell(i, j)
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
        c.text_frame.paragraphs[0].text = v
        r = c.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.name = Pt(14), BODY
        r.font.bold = i == 0 or (j == 2 and sig)
        r.font.color.rgb = WHITE if i == 0 else (GREEN if j == 2 and sig else (RED if j == 2 else INK))
text(s, Inches(8.3), Inches(5.15), Inches(4.4), Inches(1.2),
     "Аймгийн FE-тэй үед ач холбогдолгүй → нөлөө нь аймгуудын хоорондын тогтвортой ялгаа.", 14, MUTED)

# 8. Decomposition (native chart) ----------------------------------------------------------------
b_in, p_in = coef("M6")
b_out, p_out = coef("M7")
s = content_slide("Өндөр цалин хүн татдаг ч нутгийнхаа хүмүүсийг барьдаггүй",
                  "Цэвэр шилжилтийг ирэх ба явах хэсэгт задалсан регресс (β харьц. цалин, онын FE)",
                  "Энэ бол нэмэлт олдвор. Цэвэр шилжилтийг ирэх, явах гэж задлахад цалингийн нөлөө бүхэлдээ ирэх "
                  "шилжилтээр дамждаг. Явах шилжилтэд ач холбогдолгүй. Өөрөөр хэлбэл өндөр цалин шинэ хүн татдаг ч "
                  "аймаг бүрээс хүмүүс бараг ижил түвшинд гарч явдаг.")
cd = CategoryChartData()
cd.categories = ["Ирэх шилжилт ‰", "Явах шилжилт ‰"]
cd.add_series("β харьцангуй цалин", (round(b_in, 1), round(b_out, 1)))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.8), Inches(7.0), Inches(4.8), cd).chart
ch.has_legend = False
ch.font.size, ch.font.name = Pt(14), BODY
ch.font.color.rgb = MUTED
pl = ch.plots[0]
pl.gap_width = 70
pl.has_data_labels = True
pl.data_labels.font.size, pl.data_labels.font.bold = Pt(18), True
pl.data_labels.font.color.rgb = INK
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = "0.0", False
for i, col in enumerate([BLUE, RGBColor(0xB8, 0xBE, 0xC8)]):
    pt = pl.series[0].points[i]
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = col
va = ch.value_axis
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
va.format.line.fill.background()
va.minimum_scale = 0
ch.category_axis.format.line.color.rgb = RGBColor(0xC9, 0xC8, 0xC2)
stat(s, Inches(8.1), Inches(1.9), Inches(4.6), "p < 0.001" if p_in < 0.001 else f"p = {p_in:.3f}",
     "ирэх шилжилт — хүчтэй, ач холбогдолтой", GREEN)
stat(s, Inches(8.1), Inches(3.65), Inches(4.6), f"p = {p_out:.2f}", "явах шилжилт — нөлөөгүй", RED)
text(s, Inches(8.1), Inches(5.45), Inches(4.6), Inches(1.0),
     "Бодлогын утга: цалин нэмэх нь ирэгсдийг татах боловч гарах урсгалыг зогсоохгүй — үйлчилгээ, амьдралын чанар чухал.",
     14, INK)

# 9. ML -----------------------------------------------------------------------------------------
nv, rd, rf = (wf.loc["Baseline: naive (өмнөх оны утга)"], wf.loc["Ridge regression"], wf.loc["Random Forest"])
s = content_slide("A. ML: загвар naive таамгаас найдвартай сайн",
                  "Walk-forward: 2018–2024 он бүрийг тест болгож, өмнөх бүх оноор сургасан",
                  "Цаг хугацааны өгөгдөл тул санамсаргүй биш, хугацаагаар хуваасан. Ганц хуваалт биш, долоон жил "
                  "дараалан тест хийсэн. Ridge дунджаар RMSE 6.7, naive 7.8; Wilcoxon тестээр ялгаа ач холбогдолтой. "
                  "2020 онд COVID-ийн шокоор бүх загвар алдсан. SHAP-аар өмнөх оны шилжилт ба цалингийн өсөлт хамгийн нөлөөтэй.")
picture(s, FIG / "fig8b_ml_walkforward.png", Inches(0.4), Inches(1.75), Inches(7.9), Inches(4.95))
stat(s, Inches(8.6), Inches(1.9), Inches(4.1), f"{rd.RMSE_mean:.2f}", f"Ridge · дундаж RMSE ‰ (naive {nv.RMSE_mean:.2f})", BLUE)
stat(s, Inches(8.6), Inches(3.6), Inches(4.1), f"p = {rd.wilcoxon_p_vs_naive:.3f}",
     f"Wilcoxon, Ridge < naive (RF: p = {rf.wilcoxon_p_vs_naive:.3f})", GREEN)
text(s, Inches(8.6), Inches(5.35), Inches(4.1), Inches(1.2),
     [[("SHAP: ", {"bold": True}), "өмнөх оны шилжилт, цалингийн өсөлт хамгийн нөлөөтэй; ажилгүйдэл сул."],
      [("Сценари: ", {"bold": True}), "цалин +10% → +0.2‰ (Ridge), +2.8‰ (панел)."]], 14)

# 10. Forecast ----------------------------------------------------------------------------------
best = next(m for m in fc["metrics"] if m["model"] == fc["best"])
naive = next(m for m in fc["metrics"] if m["model"] == "Naive")
s = content_slide("B. Нийслэлийн хүн ам 2029 онд ≈ 1.95 сая",
                  "Holdout 2020–2024 · naive, drift, MA, Holt, ARIMA-г харьцуулсан",
                  "Сүүлийн таван оныг нууж шалгахад Holt загвар 3 хувийн алдаатай, naive 9 хувь. "
                  "ҮСХ-ны 2025 оны урьдчилсан тоотой харьцуулахад зөрүү ердөө 0.7 хувь. "
                  "Хандлага хэвээр бол нийслэл 2027–2028 онд улсын хүн амын талаас давна.")
picture(s, FIG / "fig12_forecast_ub_population.png", Inches(0.4), Inches(1.75), Inches(8.6), Inches(4.95))
stat(s, Inches(9.3), Inches(1.9), Inches(3.4), f"{best['MAPE_%']:.1f}%", f"Holt MAPE (naive {naive['MAPE_%']:.1f}%)", BLUE)
stat(s, Inches(9.3), Inches(3.6), Inches(3.4), "0.7%", "2025 урьдчилсан бодит тоотой зөрүү", GREEN)
stat(s, Inches(9.3), Inches(5.3), Inches(3.4), "2027–28", "нийслэл улсын хүн амын 50%-иас давна", ORANGE,
     h=Inches(1.4), size=34)

# 11. Clusters ----------------------------------------------------------------------------------
s = content_slide("C. Аймгууд гурван бүлэгт хуваагдана",
                  "KMeans k = 3 (elbow + silhouette 0.38) · Ward-тай тохирол ARI = 0.84",
                  "Долоон үзүүлэлтийг стандартчилж KMeans хийсэн. Нэгдүгээр бүлэг нийслэл ба Баян-Өлгий — хүн ам өсдөг. "
                  "Хоёрдугаар бүлэг уул уурхайн аймгууд — цалин өндөр ч хүн ам алддаг. Гуравдугаар бүлэг 16 аймаг — "
                  "цалин хамгийн бага, хамгийн их алддаг.")
picture(s, FIG / "fig18_map_small_multiples.png", Inches(0.4), Inches(1.75), Inches(7.0), Inches(4.95))
for i, (title, mem, num, col) in enumerate([
    ("1 · Өсөлтийн төв", "Улаанбаатар, Баян-Өлгий", "+4.8‰", BLUE),
    ("2 · Уул уурхай", "Өмнөговь, Орхон, Говьсүмбэр, Дархан-Уул", "−5.2‰", ORANGE),
    ("3 · Алдаж буй хөдөө", "бусад 16 аймаг · цалин 0.78", "−15.6‰", GREEN),
]):
    y = Inches(1.9) + i * Inches(1.6)
    box(s, Inches(7.8), y, Inches(4.9), Inches(1.4))
    text(s, Inches(8.05), y + Inches(0.2), Inches(2.9), Inches(1.0),
         [[(title, {"bold": True, "size": 17, "color": col})], [(mem, {"size": 13, "color": MUTED})]], 17)
    text(s, Inches(10.9), y, Inches(1.6), Inches(1.4), num, 28, col, True, HEAD, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)

# 12. Conclusion --------------------------------------------------------------------------------
s = dark_slide("Дүгнэвэл: шилжилтийг цалингийн бүс нутгийн ялгаа тайлбарлаж, ажилгүйдэл тайлбарлахгүй. Цалин ирэгсдийг "
               "татдаг ч гарах урсгалыг зогсоодоггүй. Хязгаарлалт нь хамаарал шалтгааныг батлахгүй, бүртгэлийн өгөгдөл "
               "дутуу байж болзошгүй. Интерактив dashboard дээр бүх үзүүлэлтийг аймаг, оноор харж болно. Баярлалаа.")
text(s, Inches(0.8), Inches(0.6), Inches(11.5), Inches(0.8), "Дүгнэлт", 36, WHITE, True, HEAD)
for i, (num, body) in enumerate([
    ("01", "Цалингийн бүс нутгийн ялгаа шилжилтийг тайлбарлана (H1); ажилгүйдэл тайлбарлахгүй (H2)."),
    ("02", "Цалин ирэгсдийг татдаг ч гарах урсгалыг зогсоодоггүй — үйлчилгээний чанар чухал."),
    ("03", "Нийслэл 2027–2028 онд улсын хүн амын талаас давах төлөвтэй."),
]):
    y = Inches(1.65) + i * Inches(1.2)
    text(s, Inches(0.8), y, Inches(1.0), Inches(1.0), num, 34, ORANGE, True, HEAD)
    text(s, Inches(1.85), y + Inches(0.08), Inches(5.6), Inches(1.0), body, 17, WHITE)
text(s, Inches(0.8), Inches(5.4), Inches(6.6), Inches(1.4),
     [[("Хязгаарлалт: ", {"bold": True, "color": ICE}),
       "хамаарал ≠ шалтгаан · бүртгэлийн шилжилт, 2017–2019 гажиг · аймгийн ажилгүйдлийн түүврийн алдаа · 22 нэгж × 15 он"]],
     14, ICE)
dash = Image.open(ROOT / "dashboard" / "dashboard_screenshot.png")
crop = Path(__file__).resolve().parent / "_dashboard_top.png"
dash.save(crop)
picture(s, crop, Inches(7.7), Inches(1.5), Inches(5.0), Inches(4.8))
text(s, Inches(7.7), Inches(6.0), Inches(5.0), Inches(0.5),
     "D. «Шилжилт Analytics» апп · 6 хуудас · дарж харьцуулах · ▶ он тоглуулах", 13, ICE, align=PP_ALIGN.CENTER)

out = Path(__file__).resolve().parent / "presentation.pptx"
prs.save(out)
print("slides ->", out, "count =", len(prs.slides))
