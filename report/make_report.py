"""Teknik rapor taslağını (DOCX) CSV/JSON sonuçlarından üretir.

Çalıştırma (proje kökünde):  python report/make_report.py
Çıktı: report/Teknik_Rapor_Taslak.docx  (GitHub'a yüklenmez; veri seti görüntüsü içerir)
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "report" / "Teknik_Rapor_Taslak.docx"

sel = pd.read_csv(ROOT / "selected_frames.csv", dtype={"sequence": str})
exp = pd.read_csv(ROOT / "experiments.csv")
val = pd.read_csv(ROOT / "validation_results.csv")
test = pd.read_csv(ROOT / "test_results.csv")
summ = pd.read_csv(ROOT / "test_summary.csv")
temp = pd.read_csv(ROOT / "temporal_analysis.csv")
final = json.loads((ROOT / "final_pipeline.json").read_text())
vpf = pd.read_csv(ROOT / "results" / "validation_per_frame.csv")
epf = pd.read_csv(ROOT / "results" / "experiments_per_frame.csv")

E = exp.set_index("ExpID")
S = summ.set_index("Yontem")
B, F = S.loc["Baseline"], S.loc["Nihai pipeline"]
V = val.set_index("Pipeline")

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
for s in doc.sections:
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)


def H(t, lvl=1):
    doc.add_heading(t, level=lvl)


def P(t, bold_prefix=None):
    p = doc.add_paragraph()
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(t)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def BUL(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def TABLE(df, caption, font=8, widths=None):
    c = doc.add_paragraph()
    c.add_run(caption).bold = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for j, col in enumerate(df.columns):
        t.rows[0].cells[j].text = str(col)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(r):
            cells[j].text = (f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(font)
    doc.add_paragraph()


def FIG(path, caption, width=16):
    if Path(path).exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(f"[ŞEKİL EKSİK: {path}]")
    c = doc.add_paragraph(caption)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.runs[0].italic = True
    c.runs[0].font.size = Pt(9)


FP, FD = ROOT / "figures_public", ROOT / "figures"
APPX = []  # ekler: kaynakçadan sonra basılır


def FIG_A(path, caption, width=16):
    APPX.append(lambda: FIG(path, caption, width))
dev_frames = sel[sel.group == "development"].frame.tolist()
val_frames = sel[sel.group == "validation"].frame.tolist()
blocks = {b: g.frame.tolist() for b, g in sel[sel.group == "test"].groupby("block")}
dev_ref = epf[epf.ExpID == "E00"].ref.tolist()
val_ref = vpf.drop_duplicates("frame").ref.tolist()

# --------------------------------------------------------------------------- #
t = doc.add_heading("Klasik Görüntü İşleme Yöntemleriyle Mikroskobik Görüntülerde Hücre Segmentasyonu, Sayımı ve Zamansal Analizi", 0)
P("Görüntü İşleme – Yüksek Lisans Ara Sınav Projesi · Öğrenci No: 264309003 · Seed: 11029")
P("GitHub: [REPO BAĞLANTISI EKLENECEK]")

# 16.1
H("1. Giriş ve Problem Tanımı")
P("Floresan mikroskopi ile çekilen zaman serilerinde hücre sayısının kare kare belirlenmesi; hücre bölünmesi, "
  "göç ve ölüm gibi biyolojik süreçlerin nicel olarak izlenmesinin temelidir. Elle sayım yavaş ve öznel olduğundan "
  "otomatik yöntemlere ihtiyaç duyulur. Problem iki adımdan oluşur: (i) hücre çekirdeklerinin arka plandan ayrılması "
  "(segmentasyon) ve (ii) ayrılan bölgelerin ayrı hücreler olarak sayılması. İkinci adım, birbirine temas eden "
  "hücrelerin tek bölge oluşturması, gürültünün sahte küçük bölgeler üretmesi ve sönük hücrelerin eşik altında "
  "kalması nedeniyle segmentasyondan bağımsız bir hata kaynağıdır.")
P("Bu çalışmanın amacı, derin öğrenme kullanmadan, derste işlenen klasik yöntemlerle (yoğunluk dönüşümleri, "
  "uzamsal filtreleme, eşikleme, morfolojik işlemler, distance transform ve watershed, bağlı bileşen etiketleme) "
  "bir hücre sayma pipeline'ı geliştirmek; yöntem ve parametreleri kontrollü deneylerle karşılaştırmak; nihai "
  "yöntemi doğrulama verisiyle seçip kilitlemek ve bağımsız test karelerinde ölçmektir. Kapsam, kare bazında "
  "sayım ve sayımın zamansal tutarlılığıdır; bireysel hücre takibi ve piksel düzeyinde maske doğruluğu kapsam dışıdır.")

# 16.2
H("2. Veri Seti ve Deneysel Tasarım")
P("Cell Tracking Challenge Fluo-N2DH-GOWT1 eğitim arşivi kullanılmıştır (GFP-GOWT1 fare embriyonik kök hücre "
  "çekirdekleri). Arşivde 01 ve 02 olmak üzere iki sekans, her birinde 92 kare (t000–t091) bulunur. Görüntüler "
  "1024×1024, 8 bit (uint8) gri seviyelidir. Yoğunluk dağılımı çok çarpıktır: piksellerin medyanı 0, 99. yüzdelik "
  "≈ 64–70, pikselin yalnızca ≈ %3,5–4'ü 20'nin üzerindedir (dataset_stats.csv). Hücreler arasında parlaklık farkı "
  "büyüktür: bazı çekirdekler 150–230 düzeyindeyken sönük çekirdekler 15–30 düzeyindedir ve arka plan gürültüsüne "
  "yakındır. Çekirdeklerin içinde koyu nükleol bölgeleri vardır; bu durum basit eşiklemede çekirdeğin parçalanmasına "
  "yol açar. Görüntülerde odak dışı geniş, sönük yapılar (düzensiz arka plan), görüntü kenarında kesik hücreler ve "
  "zaman zaman birbirine temas eden çekirdekler gözlenmiştir.")
FIG_A(FP / "fig_dataset_histograms.png", "Ek Şekil A1. İki sekanstan örnek karelerin histogramları (log ölçek). Histogram düşük yoğunluklarda yığılmıştır.", 15)
P("Veri bölünmesi, algoritma geliştirilmeden önce numpy.random.default_rng(11029) ile yapılmıştır (seed = 09003 + 2026). "
  "Önce Sequence 01'den 5 doğrulama karesi, ardından doğrulama karelerine her iki yönde 5 kareden yakın olmayan "
  "(|d − v| > 5) karelerden 10 geliştirme karesi çekilmiştir. Sequence 02'de 3 başlangıç noktası çekilmiş; bloklar "
  "arasında en az 5 kare boşluk yoksa aynı RNG akışından yeniden çekim yapılmıştır (deterministik tekrar; test "
  f"seçimi {int(sel[sel.group=='test'].attempts.iloc[0])}. denemede, geliştirme/doğrulama seçimi "
  f"{int(sel[sel.group=='development'].attempts.iloc[0])}. denemede koşulları sağlamıştır).")
tab1 = pd.DataFrame([
    dict(Grup="Geliştirme (10)", Sekans="01", Kareler=", ".join(map(str, dev_frames)), Referans=", ".join(map(str, dev_ref))),
    dict(Grup="Doğrulama (5)", Sekans="01", Kareler=", ".join(map(str, val_frames)), Referans=", ".join(map(str, val_ref))),
] + [dict(Grup=f"Test {b} (5)", Sekans="02", Kareler=", ".join(map(str, f)), Referans="kilit sonrası (Tablo 4)")
     for b, f in blocks.items()])
TABLE(tab1, "Tablo 1. Rastgele seçilen kareler, veri grupları ve referans hücre sayıları (seed = 11029, selected_frames.csv)", 8)
P("Referans hücre sayısı, ilgili karenin XX_GT/TRA/man_trackTTT.tif takip etiket görüntüsünde sıfır dışındaki "
  "benzersiz etiketlerin sayısıdır. TRA anotasyonları seçilen tüm kareleri kapsamaktadır. TRA işaretçileri tam "
  "hücre maskesi değil, hücre içindeki işaretçi bölgeleridir; bu nedenle sayım için uygundur ancak piksel "
  "doğruluğu ölçmek için kullanılmamıştır. Geliştirme karelerinde referanslar görsel olarak kontrol edilmiş; görüntü "
  "kenarında yarısı kesik bazı çekirdeklerin ve çok sönük bazı yapıların TRA'da işaretlenmediği, buna karşılık "
  "arka plana çok yakın sönük bazı çekirdeklerin işaretlendiği görülmüştür (Şekil 6). Bu durum referansın kendisinde "
  "belirli bir belirsizlik olduğunu gösterir.")
P("Kullanım amacı: geliştirme kümesi tüm yöntem/parametre karşılaştırmaları için; doğrulama kümesi yalnızca aday "
  "pipeline'lar arasında seçim için; test kümesi yalnızca kilitlenmiş pipeline'ın ve baseline'ın son ölçümü için "
  "kullanılmıştır. Test referanslarını okuyan fonksiyon, final_pipeline.json ve test_predictions_locked.csv "
  "yoksa hata verecek şekilde yazılmıştır (src/references.py).")

# 16.3
H("3. Yöntem ve Pipeline Tasarımı")
P("Tüm pipeline'lar aynı aşama sırasını izler: yoğunluk dönüşümü → uzamsal filtre → segmentasyon → morfoloji → "
  "nesne ayırma → minimum alan filtresi → bağlı bileşen sayımı (8-komşuluk). Her aşamanın seçenekleri şunlardır:")
BUL([
    "Yoğunluk dönüşümleri (Lect02): dönüşümsüz; doğrusal kontrast germe (%1–%99,8 yüzdelik); güç (gamma) dönüşümü "
    "s = 255·(r/255)^0,5; log dönüşümü s = c·log(1+r); global histogram eşitleme (HE); CLAHE (clip = 2, 8×8 karo); "
    "histogram eşleme (referans: geliştirme kümesinin ilk karesi t008).",
    "Uzamsal filtreler (Lect04): filtresiz; Gaussian 3×3, 5×5, 9×9, 15×15; kutu (ortalama) 9×9; medyan 5×5, 9×9; "
    "unsharp masking g = f + k(f − f_blur) (k = 1); Laplacian keskinleştirme g = f − c∇²f (c = 0,5, önce Gaussian 9×9).",
    "Segmentasyon: sabit eşik (T = 50, 100, 150); Otsu; üçgen (triangle) yöntemi; Gaussian/ortalama ağırlıklı adaptif "
    "eşikleme (blok 101–401, C = 5–30); yoğunluk uzayında K-means (k = 3, en karanlık küme arka plan).",
    "Morfoloji (eliptik yapılandırma elemanı): erosion, dilation, opening, closing; 3×3, 5×5, 9×9 boyutları; "
    "opening→closing ve closing→opening sıraları; delik doldurma.",
    "Nesne ayırma: distance transform + marker tabanlı watershed; işaretçiler h-maxima (h = 2, 4, 8) veya yerel "
    "maksimumlar (min_distance = 20 px).",
    "Minimum nesne alanı: 100, 300, 600, 1000 piksel.",
])
P(f"Baseline: gri seviye görüntü → Otsu eşikleme → bağlı bileşen etiketleme → alanı {int(final['baseline']['min_area'])} "
  "pikselden küçük nesnelerin silinmesi → sayım. Minimum alan eşiği yalnızca geliştirme kümesinde "
  "{0, 10, 20, 50, 100, 200} ızgarasından seçilmiştir (eşiksiz Otsu gürültü nedeniyle karede ≈ 600–1000 nesne verir).")
P("Aday pipeline'lar (Bölüm 5) geliştirme deneylerinden deterministik bir kural ile türetilmiştir: A = aşamalı "
  "deneylerin en iyisi; B = A'nın segmentasyonunun segmentasyon grubundaki en iyi farklı yöntemle değiştirilmesi; "
  "C = A'ya en iyi watershed seçeneğinin eklenmesi; D = A'nın yoğunluk dönüşümünün ikinci en iyi dönüşümle "
  "değiştirilmesi. Nihai pipeline'ın akış diyagramı Şekil 1'de verilmiştir.")
FIG(FP / "fig1_flowchart.png", "Şekil 1. Nihai görüntü işleme pipeline'ının akış diyagramı (final_pipeline.json).", 6.5)

# 16.4
H("4. Deneysel Karşılaştırmalar ve Parametre Analizi")
P("Deneyler aşamalı, tek-faktörlü (one-factor-at-a-time) bir tasarımla yürütülmüştür. Başlangıç referansı R0: "
  "dönüşümsüz → Gaussian 9×9 → Otsu → opening 5×5 + delik doldurma → min alan 300 px. Her grupta R0'ın (veya bir "
  "önceki grubun kazananının) yalnızca bir aşaması değiştirilmiş, grubun kazananı geliştirme MAE'sine göre "
  "(eşitlikte RMSE, sonra daha basit seçenek) belirlenip bir sonraki grubun referansı olmuştur. Toplam 47 "
  "konfigürasyon (E00 baseline + E01–E46) değerlendirilmiştir; tüm sonuçlar experiments.csv dosyasındadır. "
  "Tablo 2 her gruptan temsilî deneyleri, Ek Tablo A1 tamamını, Ek Şekil A2 ise parametre etkilerini grafik olarak vermektedir.")
t2 = exp[["ExpID", "Grup", "Degisen", "MAE", "RMSE", "Bias", "Sure_s", "Secildi"]].copy()
t2.columns = ["ID", "Grup", "Değiştirilen aşama / parametre", "MAE", "RMSE", "Bias", "Süre (s)", "Seçim"]
t2["Seçim"] = t2["Seçim"].fillna("").str.replace(" kazananı", " ✓")
APPX.append(lambda: TABLE(t2, "Ek Tablo A1. 47 kontrollü deneyin tamamı: yöntem, parametre ve geliştirme kümesi performansı (n = 10 kare). "
          "Her satırda yalnızca 'Değiştirilen' sütunundaki aşama, o grubun referans konfigürasyonundan farklıdır.", 7))
t2s = exp[["ExpID", "Yogunluk", "Filtre", "Segmentasyon", "Morfoloji", "MinAlan", "MAE", "RMSE"]].copy()
keep = ["E00", "E01", "E02", "E05", "E06", "E08", "E09", "E12", "E14", "E16", "E19", "E21", "E22", "E25", "E27",
        "E28", "E30", "E32", "E33", "E36", "E37", "E42", "E43", "E45"]
t2s = t2s[t2s.ExpID.isin(keep)]
t2s.columns = ["Deney ID", "Yoğunluk", "Filtre", "Segment.", "Morfoloji", "Param. (min alan)", "Count MAE", "RMSE"]
TABLE(t2s, "Tablo 2. Temsilî kontrollü deneyler (47 deneyin tamamı Ek Tablo A1 ve experiments.csv'de). "
           "Geliştirme kümesi, n = 10 kare.", 7)
FIG_A(FP / "fig_parameter_effects.png", "Ek Şekil A2. Her deney grubunda yöntem/parametre seçiminin geliştirme MAE'sine etkisi (yeşil: grup kazananı, kesikli çizgi: baseline).", 16.5)

H("4.1 Yoğunluk dönüşümleri", 2)
P(f"Gaussian 9×9 + Otsu sabit tutulduğunda dönüşümsüz görüntü MAE = {E.loc['E01','MAE']:.1f} vermiştir; hata tamamen "
  f"eksik sayımdır (Bias = {E.loc['E01','Bias']:.1f}). Otsu, histogramdaki parlak hücre modu ile karanlık arka plan arasında "
  "yüksek bir eşik seçmekte ve sönük çekirdekleri arka plana atmaktadır. Doğrusal kontrast germe "
  f"(MAE = {E.loc['E02','MAE']:.1f}) ve histogram eşleme (MAE = {E.loc['E07','MAE']:.1f}) histogramın şeklini değiştirmediği "
  "veya parlak bir referansa uydurduğu için sönük hücre problemini çözmemiştir. CLAHE (MAE = "
  f"{E.loc['E06','MAE']:.1f}) yerel kontrastı artırsa da her karoda arka planı da yükseltmiş, Otsu eşiği yine sönük "
  f"çekirdeklerin üstünde kalmıştır. Karanlık bölgeyi genişleten dönüşümler belirgin iyileşme sağlamıştır: gamma 0,5 "
  f"MAE = {E.loc['E03','MAE']:.1f}, log MAE = {E.loc['E04','MAE']:.1f}, global histogram eşitleme MAE = {E.loc['E05','MAE']:.1f}. "
  "HE, piksellerin büyük çoğunluğunun 0–20 aralığında olması nedeniyle bu aralığı geniş bir çıkış aralığına "
  "yaymış ve sönük çekirdekleri Otsu eşiğinin üstüne taşımıştır (Şekil 2). HE'nin bedeli arka plan gürültüsünü "
  "de büyütmesidir; bu nedenle HE ancak ardından güçlü yumuşatma yapıldığında işe yaramaktadır (Bölüm 4.2).")
FIG(FD / "fig2_intensity_transforms.png", "Şekil 2. Aynı geliştirme karesinde (01/t020, kırpılmış) orijinal görüntü ve yoğunluk dönüşümleri; alt satır: ilgili histogramlar (log ölçek).", 17)

H("4.2 Yumuşatma ve keskinleştirme filtreleri", 2)
P(f"HE + Otsu ile filtresiz görüntü MAE = {E.loc['E08','MAE']:.1f} vermiştir. Gaussian çekirdek boyutu büyüdükçe hata "
  f"önce artmış (3×3: {E.loc['E09','MAE']:.1f}) sonra azalmıştır (5×5: {E.loc['E10','MAE']:.1f}, 9×9: {E.loc['E11','MAE']:.1f}, "
  f"15×15: {E.loc['E12','MAE']:.1f}). Küçük çekirdek HE ile güçlenen gürültüyü tamamen bastıramayıp eşik sonrası "
  "300 px'ten büyük gürültü kümeleri bırakmış, büyük çekirdek ise çekirdeklerin dokusunu (nükleol kaynaklı koyu "
  "lekeler) düzleştirerek her hücrenin tek parça segmentlenmesini sağlamıştır. Hücre çapı ≈ 40–70 px olduğundan "
  "15×15 çekirdek sınırları belirgin biçimde kaydırmamaktadır. Kutu filtresi (9×9) Gaussian 9×9'a benzer sonuç vermiştir "
  f"({E.loc['E13','MAE']:.1f}). Medyan filtre ise belirgin şekilde başarısız olmuştur (5×5: {E.loc['E14','MAE']:.1f}, "
  f"9×9: {E.loc['E15','MAE']:.1f}). HE sonrası medyan filtreden geçen görüntüde Otsu eşiği 0'a düşmüş (01/t020 için "
  "Gaussian 15×15 sonrası 143), yani sıfırdan farklı her piksel ön plan sayılmıştır. Medyan, arka planın büyük "
  "kısmını tam 0'a çekip kalan gürültüyü sıfır olmayan küçük düzlükler halinde bıraktığı için histogram iki modlu "
  "yapısını kaybetmiş ve arka planda çok sayıda sahte bölge oluşmuştur. Keskinleştirme (unsharp, Laplacian) sınırları "
  f"belirginleştirmiş ancak sayımı iyileştirmemiştir (her ikisi {E.loc['E16','MAE']:.1f}); keskinleştirmenin gürültüyü "
  "de yükseltmesi nedeniyle önceden yumuşatma olmadan kullanılması önerilmez. Gaussian 15×15 seçilmiştir.")
FIG_A(FD / "fig_filters.png", "Ek Şekil A3. Filtrelerin aynı bölge üzerindeki çıktıları (üst) ve aynı segmentasyon ile elde edilen ikili görüntüler (alt).", 17)

H("4.3 Segmentasyon yöntemleri", 2)
P(f"HE + Gaussian 15×15 sonrası Otsu MAE = {E.loc['E18','MAE']:.1f} ile en iyi sonucu vermiştir. Sabit eşikleme parametreye "
  f"çok duyarlıdır: T = 50 → {E.loc['E19','MAE']:.1f}, T = 100 → {E.loc['E20','MAE']:.1f}, T = 150 → {E.loc['E21','MAE']:.1f}. "
  "Düşük T, HE ile yükselen arka planı ön plana katıp geniş birleşik bölgeler ve parçalı gürültü üretmiş "
  "(Şekil 3, üst satır); T = 150 ise Otsu'nun bu karelerde bulduğu eşiğe yakın olduğundan iyi çalışmıştır. Ancak sabit "
  "eşik, histogramı kareden kareye değişen görüntülerde genellenmez; Otsu aynı işi her kare için otomatik yapar. "
  f"Üçgen yöntemi ({E.loc['E22','MAE']:.1f}) bir miktar fazla sayım yapmıştır. Adaptif eşiklemede C parametresi kritik "
  f"bulunmuştur: C = 5 ile HE sonrası arka plan dokusu yerel ortalamanın üstüne çıktığından yüzlerce sahte nesne oluşmuş "
  f"(MAE = {E.loc['E23','MAE']:.0f} ve {E.loc['E24','MAE']:.0f}); C = 30 ile MAE {E.loc['E25','MAE']:.1f}'e inmiştir. Blok "
  "boyutunun hücre çapından (≈ 50 px) belirgin büyük seçilmesi gerekir; aksi halde hücre içi de 'yerel arka plan' "
  f"sayılır. K-means (k = 3) yoğunluk kümelerini hücre/arka plan ayrımına değil HE sonrası gri seviye bantlarına göre "
  f"oluşturduğundan başarısız olmuştur ({E.loc['E27','MAE']:.1f}). Sonuç olarak global, histogram tabanlı ve parametresiz "
  "Otsu, doğru ön işleme ile en iyi ve en kararlı yöntem olmuştur.")
FIG(FD / "fig3_segmentation_morphology.png", "Şekil 3. Aynı geliştirme karesinde (01/t020) farklı segmentasyon ve morfolojik işlem çıktıları; yeşil: tespit edilen nesne sınırları, kırmızı nokta: TRA referans işaretçisi.", 17)

H("4.4 Morfolojik işlemler ve nesne ayırma", 2)
P(f"Morfolojik işlem olmadan MAE = {E.loc['E28','MAE']:.1f}'dir; büyük Gaussian zaten pürüzleri gidermiş olduğundan "
  f"morfolojinin etkisi ±0,3 aralığında kalmıştır. Erosion 5×5 ({E.loc['E29','MAE']:.1f}) ince köprülerle bağlanan "
  f"hücreleri ayırarak az da olsa iyileşme sağlamış, dilation 5×5 ({E.loc['E30','MAE']:.1f}, RMSE {E.loc['E30','RMSE']:.2f}) "
  "yakın hücreleri birleştirme riskini artırmıştır. Opening'de yapılandırma elemanı boyutunun etkisi açıkça görülmüştür: "
  f"3×3 ({E.loc['E31','MAE']:.1f}) küçük çıkıntıları temizlerken 9×9 ({E.loc['E32','MAE']:.1f}) küçük/sönük hücreleri "
  f"300 px eşiğinin altına düşürmüştür. Closing 9×9 ({E.loc['E33','MAE']:.1f}) ile en iyi sonuç alınmıştır: nükleol "
  "kaynaklı iç boşlukları ve sınır kopukluklarını kapatarak tek hücrenin birden fazla parçaya bölünmesini (fazla sayım) "
  "engellemiştir. İşlem sırası da önemlidir: opening→closing ("
  f"{E.loc['E36','MAE']:.1f}) closing→opening'den ({E.loc['E37','MAE']:.1f}) daha iyidir, çünkü önce kapatma yapılırsa "
  "birbirine yakın gürültü noktaları birleşip sonraki açmadan sağ çıkmaktadır.")
P(f"Distance transform + watershed ile temas eden hücrelerin ayrılması geliştirme kümesinde sayımı iyileştirmemiştir: "
  f"h-maxima işaretçileri (h = 2/4/8) uzun ve düzensiz çekirdeklerde birden fazla maksimum ürettiği için aşırı bölme "
  f"yapmıştır (MAE {E.loc['E39','MAE']:.1f}/{E.loc['E40','MAE']:.1f}/{E.loc['E41','MAE']:.1f}); yerel maksimumlar arasında "
  f"min_distance = 20 px kısıtı aşırı bölmeyi belirgin azaltmıştır ({E.loc['E42','MAE']:.1f}). Geliştirme karelerinde "
  "temas eden hücre sayısı az olduğu için ayırma burada yarardan çok zarar getirmiştir; ancak doğrulama "
  "kümesinde farklı sonuç vermiştir (Bölüm 5). Son olarak min alan 300 px, 100 px'e göre gürültü kalıntılarını, "
  "600–1000 px'e göre küçük/yeni bölünmüş hücreleri daha iyi dengelemiştir.")
FIG(FD / "fig4_pipeline_stages.png", "Şekil 4. Nihai pipeline'ın örnek bir geliştirme karesi (01/t020) üzerinde aşama aşama çıktıları.", 16)

# 16.5
H("5. Doğrulama ve Nihai Yöntemin Belirlenmesi")
t3 = val[["Pipeline", "Yogunluk", "Filtre", "Segmentasyon", "Morfoloji", "MinAlan", "Val_MAE", "Val_RMSE", "Val_Bias", "Ort_sure_s", "Secim"]].copy()
t3.columns = ["Pipeline", "Yoğunluk", "Filtre", "Segment.", "Morfoloji / ayırma", "Min alan", "Val MAE", "Val RMSE", "Bias", "Ort. süre (s)", "Seçim"]
t3["Seçim"] = t3["Seçim"].fillna("")
TABLE(t3, "Tablo 3. Aday pipeline'ların doğrulama kümesi (5 kare) performansları. Süre: tek iş parçacığı, 3 tekrarın medyanı.", 7)
pv = vpf.pivot(index="frame", columns="Pipeline", values="pred")
P(f"Doğrulama referansları {val_ref} iken A her karede 22 saymıştır ({pv['Pipeline A'].tolist()}); yani A bu kümede "
  f"24 hücreli karelerde sistematik eksik sayım yapmaktadır (Bias = {V.loc['Pipeline A','Val_Bias']:.1f}). Referans "
  "işaretçileriyle örtüşme analizi, A'nın doğrulama karelerinden t026, t035 ve t046'da ikişer temas eden çekirdek "
  "çiftini tek nesne saydığını, geliştirme karelerinde ise bu sayının en fazla bir olduğunu göstermiştir. "
  f"Watershed eklenen C, bu çiftleri ayırarak MAE = {V.loc['Pipeline C','Val_MAE']:.1f}, RMSE = {V.loc['Pipeline C','Val_RMSE']:.2f} "
  f"ile en düşük hatayı vermiştir. B (T = 150 sabit eşik) MAE = {V.loc['Pipeline B','Val_MAE']:.1f}, D (log dönüşümü) "
  f"MAE = {V.loc['Pipeline D','Val_MAE']:.1f} ile geride kalmıştır; D'nin negatif bias'ı log dönüşümünün sönük hücreleri "
  "HE kadar yükseltmediğini doğrulamaktadır. C'nin süresi (≈ "
  f"{V.loc['Pipeline C','Ort_sure_s']*1000:.0f} ms/görüntü) A'nın yaklaşık iki katıdır; ancak seçim kuralı öncelikle MAE "
  "olduğundan ve fark sayım doğruluğu açısından anlamlı olduğundan bu maliyet kabul edilmiştir.")
P(f"Baseline doğrulamada MAE = {V.loc['Baseline','Val_MAE']:.1f} gibi düşük bir değer almıştır. Kare bazında tahminler "
  f"({pv['Baseline'].tolist()}) incelendiğinde bunun iki zıt hatanın birbirini kısmen dengelemesinden kaynaklandığı "
  "görülmüştür: Otsu parlak ve dokulu çekirdekleri birkaç parçaya bölüp fazla sayarken sönük çekirdekleri hiç "
  "bulamamaktadır. Bu dengenin kareden kareye kararsız olduğu test sonuçlarında açıkça ortaya çıkmıştır (Bölüm 6).")
P(f"Nihai pipeline ({final['name']}): histogram eşitleme → Gaussian 15×15 (σ OpenCV tarafından çekirdekten otomatik, "
  "σ ≈ 2,6) → Otsu eşikleme → closing (eliptik 9×9) → distance transform (L2, 5×5 maske) + watershed, işaretçiler: "
  "yerel maksimumlar, min_distance = 20 px → alanı 300 px'ten küçük nesnelerin silinmesi → 8-komşulukla bağlı bileşen "
  "sayımı. Baseline: Otsu → CCL → min alan 50 px. Tüm parametreler final_pipeline.json dosyasında kilitlenmiştir "
  "(commit 'KİLİT', 38ef470).")
FIG_A(FP / "fig_validation.png", "Ek Şekil A4. Aday pipeline'ların doğrulama MAE/RMSE değerleri ve kare bazında tahminleri.", 15)

# 16.6
H("6. Bağımsız Test Sonuçları")
P("Nihai pipeline ve baseline 15 test karesine uygulanmış, tahminler test referansları okunmadan "
  "test_predictions_locked.csv dosyasına yazılmış ve ayrı bir git commit'i ile kaydedilmiştir. Referanslar yalnızca bu "
  f"commit'ten sonra okunmuştur. Kilitli dosyanın SHA-256 özeti test_summary.csv içinde saklanmıştır ({summ.locked_csv_sha256.iloc[0][:16]}…).")
t4 = test[["Kare", "block", "frame", "ref_count", "baseline_pred", "final_pred", "baseline_abs_err", "final_abs_err"]].copy()
t4.columns = ["Kare", "Blok", "t", "Gerçek sayı", "Baseline tahmini", "Nihai tahmin", "Baseline mutlak hata", "Nihai mutlak hata"]
TABLE(t4, "Tablo 4. On beş test karesine (Sequence 02) ait gerçek ve tahmin edilen hücre sayıları.", 8)
t5 = summ[["Yontem", "MAE", "RMSE", "Bias", "ExactAcc", "Ort_sure_s"]].copy()
t5.columns = ["Yöntem", "MAE", "RMSE", "Bias", "Exact-count Accuracy", "Ortalama süre (s)"]
TABLE(t5, "Tablo 5. Baseline ve nihai pipeline'ın test performans metrikleri (n = 15).", 9)
P(f"Nihai pipeline test kümesinde MAE = {F.MAE:.2f}, RMSE = {F.RMSE:.2f}, Bias = {F.Bias:.2f} ve tam doğru sayım oranı "
  f"%{100*F.ExactAcc:.0f} elde etmiştir. Baseline'ın MAE değeri {B.MAE:.2f}, RMSE değeri {B.RMSE:.2f}'dir ve hiçbir karede "
  f"doğru sayım yapamamıştır; yani nihai pipeline MAE'yi yaklaşık {B.MAE/F.MAE:.0f} kat azaltmıştır. Baseline'ın bias'ı "
  f"({B.Bias:.2f}) düşük görünse de bu, B1 bloğundaki büyük fazla sayım (+7…+18) ile B2/B3 bloklarındaki eksik "
  "sayımın (−5…−11) birbirini götürmesinin sonucudur; bias tek başına başarı ölçüsü olarak yanıltıcıdır. "
  f"Nihai pipeline'ın hataları −4 ile +1 arasındadır ve çoğunlukla eksik sayım yönündedir (Bias = {F.Bias:.2f}).")
P(f"Doğrulama ile karşılaştırma: nihai pipeline'ın MAE'si doğrulamada {V.loc['Pipeline C','Val_MAE']:.2f}, testte "
  f"{F.MAE:.2f}'dir. Test karelerindeki hücre sayısı (26–31) geliştirme/doğrulamadan (20–24) yüksek ve farklı bir "
  "sekanstan olmasına rağmen hatanın yalnızca ≈ 0,4 artması, yöntemin iyi genellendiğini göstermektedir. Baseline "
  f"ise doğrulamada {V.loc['Baseline','Val_MAE']:.1f} iken testte {B.MAE:.1f}'e çıkmıştır; bu da baseline'ın doğrulamadaki "
  "iyi sonucunun tesadüfi hata dengelenmesinden kaynaklandığını doğrulamaktadır.")
P("Hata ayrıştırması: her TRA işaretçisinin tespit edilen nesnelerle örtüşmesi incelenerek sayım hatası "
  "'kaçırılan', 'birleşik' (bir nesnede birden fazla işaretçi) ve 'fazla' (işaretçisiz nesne) bileşenlerine ayrılmıştır "
  "(src/error_analysis.py, error_analysis.csv). Bu analiz kilitlemeden sonra yapılmış ve tahminleri değiştirmemiştir.")
ea = pd.read_csv(ROOT / "error_analysis.csv")
eat = ea[ea.group == "test"].groupby("yontem")[["kacirilan", "birlesik", "fazla"]].sum().reset_index()
eat.columns = ["Yöntem", "Kaçırılan", "Birleşik", "Fazla"]
TABLE(eat, "Tablo 6. Test kümesinde (15 kare) toplam hata bileşenleri.", 9)
P("Baseline'ın hatası iki bileşenin toplamıdır: B1'de karede 12–24 fazla nesne (parlak, dokulu çekirdeklerin "
  "parçalanması) ve B2/B3'te karede 13–16 kaçırılan çekirdek (Otsu eşiğinin altındaki sönük hücreler). Nihai "
  "pipeline'da hiç birleşik çift kalmamış, fazla nesne karede 1–4'e inmiştir. Kalan baskın hata, karede 2–5 kaçırılan "
  "çekirdektir; bu çekirdeklerin işaretçi bölgesindeki ortalama ham yoğunluğu yalnızca ≈ 2–3 gri seviyedir, yani "
  "arka plan (ortalama ≈ 3,7) ile aynı düzeydedir. Bunlar muhtemelen odak düzleminin dışındaki ya da floresan "
  "sinyali çok zayıf hücrelerdir ve yoğunluk tabanlı hiçbir klasik yöntemle güvenilir biçimde ayrılamaz.")
P("Başarılı ve hatalı örnekler (Şekil 6): 02/t087'de nihai pipeline gerçek sayıyı (30) tam bulmuştur; ancak bu "
  "sonuç dengelenmiş hatalar içerir: 3 görünmez çekirdek kaçırılmış, buna karşılık watershed bir çekirdeği ikiye "
  "bölmüş ve 2 küçük parça sayılmıştır. En büyük hata 02/t079'dadır (27/31): 5 çekirdek kaçırılmış (ortalama ham "
  "yoğunluk ≈ 3), 1 fazla nesne sayılmıştır. Baseline'ın en kötü olduğu 02/t047'de (45/27) Otsu, parlak çekirdekleri "
  "nükleol ve doku nedeniyle 50 px'ten büyük çok sayıda parçaya bölmüştür (24 fazla nesne); nihai pipeline'da "
  "HE + Gaussian 15×15 + closing bu parçalanmayı ortadan kaldırmıştır (26/27).")

H("6.1 Zamansal analiz", 2)
FIG(FP / "fig5_temporal_counts.png", "Şekil 5. Üç test bloğu için gerçek, baseline ve nihai pipeline hücre sayılarının kare numarasına göre değişimi.", 17)
tt = temp[["Blok", "Seri", "Kareler", "Sayimlar", "Deltalar", "Ort_abs_delta", "Max_abs_delta"]].copy()
tt.columns = ["Blok", "Seri", "Kareler", "Sayımlar", "Ardışık Δ", "Ort |Δ|", "Maks |Δ|"]
TABLE(tt, "Tablo 7. Test bloklarında ardışık karelerdeki sayım değişimleri.", 8)
P("Üç blok ayrı zamansal segmentler olarak değerlendirilmiştir. Gerçek sayı her blokta çok yavaştır (ardışık "
  "karelerde en fazla ±2; birkaç dakikalık aralıkta hücre bölünmesi/kadrajdan çıkma nadirdir). Baseline B1'de "
  "gerçek sayı sabitken 34'ten 45'e monoton artmıştır; bu biyolojik değil yapay bir eğilimdir ve hücreler parladıkça/"
  "dokusu belirginleştikçe Otsu'nun çekirdekleri daha fazla parçaya bölmesinden kaynaklanır. B2 ve B3'te baseline "
  "sürekli 5–11 eksik saymaktadır. Nihai pipeline üç blokta da gerçek eğriyi yakından izlemiştir (blok MAE: "
  f"B1 {F.MAE_B1:.1f}, B2 {F.MAE_B2:.1f}, B3 {F.MAE_B3:.1f}). B2'deki 30→27'lik ani düşüş (t078→t079) gerçek sayıda "
  "yoktur; hata ayrıştırmasına göre t078'de 3 olan kaçırılan çekirdek sayısı t079'da 5'e çıkmış (sönük iki çekirdek "
  "eşik altına inmiş), fazla nesne sayısı da 2'den 1'e düşmüştür. Bu tür ±2–3'lük dalgalanmalar, kare bazında bağımsız sayımın doğal bir sınırlamasıdır; ardışık "
  "kareler arasında sayım yumuşatma (ör. medyan) veya takip bilgisi kullanmak bu dalgalanmayı azaltabilir.")

FIG(FD / "fig6_examples.png", "Şekil 6. Başarılı, hatalı ve zorlayıcı test örneklerinde baseline (sol) ve nihai pipeline (sağ) çıktıları; yeşil: tespit, kırmızı: TRA işaretçisi.", 14)

# 16.7
H("7. Tartışma ve Sonuç")
P("Başlıca bulgular (Bölüm 15 soruları):", None)
BUL([
    f"Yoğunluk dönüşümleri: en etkili adım olmuştur. Sönük hücreleri yükselten HE (MAE {E.loc['E01','MAE']:.1f} → "
    f"{E.loc['E05','MAE']:.1f}), log ve gamma iyileştirme sağlamış; kontrast germe, CLAHE ve histogram eşleme sağlamamıştır.",
    "Filtreleme: HE sonrası gürültüyü bastırmak için büyük Gaussian (15×15) gereklidir; 3×3 Gaussian hatayı artırmış, "
    "medyan filtre bu veri için uygun bulunmamış, keskinleştirme ölçülebilir iyileşme getirmemiştir.",
    "Segmentasyon: doğru ön işleme sonrası Otsu en iyi ve en kararlı yöntemdir. Sabit eşik ve adaptif eşik parametreye "
    "(T, C, blok boyutu) çok duyarlıdır; K-means başarısızdır.",
    "Morfoloji: closing 9×9 iç boşlukları kapatarak fazla sayımı azaltmış; büyük opening ve dilation zarar vermiştir; "
    "opening→closing sırası closing→opening'den iyidir.",
    "Ölçülebilir iyileşme sağlayan işlemler: HE, büyük Gaussian, closing, 300 px alan eşiği ve (doğrulama/testte) "
    "min_distance kısıtlı watershed.",
    f"Doğrulamada en iyi olan pipeline C testte de başarılı olmuş (MAE {V.loc['Pipeline C','Val_MAE']:.1f} → {F.MAE:.2f}), "
    f"baseline'dan açıkça iyi sonuç vermiştir (test MAE {B.MAE:.2f} → {F.MAE:.2f}).",
    "Hatalı sayımların nedenleri: (i) yoğunluğu arka planla aynı düzeyde olan, görüntüde neredeyse görünmeyen "
    "çekirdekler (testte 49 kaçırılan çekirdek; en baskın hata), (ii) watershed'in uzun/düzensiz çekirdekleri bölmesi "
    "ve küçük gürültü kalıntıları (testte 30 fazla nesne), (iii) watershed olmadan temas eden çekirdeklerin birleşmesi "
    "(pipeline A'da), (iv) referans anotasyonunun kenar ve sönük yapılar için belirsizliği.",
])
P("Sınırlamalar ve genellenebilirlik: HE global bir dönüşüm olduğundan, arka planı daha parlak veya yoğunluk dağılımı "
  "farklı (ör. 16 bit, yüksek arka plan, faz kontrast) mikroskopi görüntülerinde aynı etkiyi vermeyebilir. Gaussian "
  "çekirdek boyutu, closing elemanı, min_distance ve 300 px alan eşiği bu veri setindeki hücre boyutuna (≈ 40–70 px "
  "çap) göre seçilmiştir; farklı büyütmede bu parametrelerin piksel boyutuna göre ölçeklenmesi gerekir. Geliştirme "
  "kümesinin seçimde ağırlığı büyüktür ve geliştirme karelerinin zaman olarak kümelenmiş olması (t008–t020, t064–t090) "
  "deney sonuçlarının çeşitliliğini sınırlamıştır; bu, watershed'in geliştirmede zararlı, doğrulamada yararlı "
  "çıkmasının olası açıklamasıdır. Aşamalı tek-faktörlü arama etkileşimleri tam yakalayamaz (ör. HE yalnızca güçlü "
  "yumuşatmayla birlikte işe yarar).")
P("Geliştirilebilecek yönler: sönük hücreler için yerel/çok ölçekli (ör. LoG) tespit, işaretçilerin yalnızca alan veya "
  "dışbükeylik ölçütlerini aşan nesnelerde kullanıldığı koşullu watershed, kareler arası zamansal tutarlılık "
  "kısıtı ve parametrelerin geliştirme kümesinde ızgara araması ile birlikte (ortak) optimize edilmesi.")
P(f"Sonuç olarak, derste işlenen klasik yöntemlerin sistematik karşılaştırmasıyla seçilen HE + Gaussian + Otsu + "
  f"closing + watershed zinciri, bağımsız test kümesinde hücre sayımını ortalama {F.MAE:.1f} hücre hatayla (≈ %5) "
  f"gerçekleştirmiş ve baseline'a göre hatayı yaklaşık {B.MAE/F.MAE:.0f} kat azaltmıştır.")

H("8. Kaynakça")
for r in [
    "Cell Tracking Challenge, Fluo-N2DH-GOWT1 veri seti. https://celltrackingchallenge.net/2d-datasets/",
    "Maška, M., et al. (2023). The Cell Tracking Challenge: 10 years of objective benchmarking. Nature Methods, 20, 1010–1020.",
    "Ulman, V., et al. (2017). An objective comparison of cell-tracking algorithms. Nature Methods, 14, 1141–1152.",
    "Gonzalez, R. C., & Woods, R. E. (2018). Digital Image Processing (4th ed.). Pearson.",
    "Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Trans. SMC, 9(1), 62–66.",
    "Zack, G. W., Rogers, W. E., & Latt, S. A. (1977). Automatic measurement of sister chromatid exchange frequency. J. Histochem. Cytochem., 25(7), 741–753. (Triangle eşikleme)",
    "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, 474–485.",
    "Beucher, S., & Meyer, F. (1993). The morphological approach to segmentation: the watershed transformation. Mathematical Morphology in Image Processing, 433–481.",
    "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.",
    "van der Walt, S., et al. (2014). scikit-image: image processing in Python. PeerJ, 2, e453.",
    "Ders notları: Lect02 Intensity Transformation and Contrast Stretching; Lect04 Spatial Filtering Smoothing and Sharpening.",
]:
    doc.add_paragraph(r, style="List Number")

H("Ekler")
for f in APPX:
    f()

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print(OUT)
