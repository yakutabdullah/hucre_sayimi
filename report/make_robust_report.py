"""Ek değerlendirme raporunu (PDF) results/robust/*.csv dosyalarından üretir.

Çalıştırma (proje kökünde):
    python run_all.py robust robust_figs
    python report/make_robust_report.py
Çıktı: report/Ek_Rapor_Saglam_Degerlendirme.pdf (veri görüntüsü içerir; GitHub'a yüklenmez)
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                KeepTogether, PageBreak)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "robust"
OUT = ROOT / "report" / "Ek_Rapor_Saglam_Degerlendirme.pdf"

# --- yazı tipleri (Türkçe karakterler için DejaVu) --------------------------
_FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/Library/Fonts", str(Path.home() / "Library/Fonts"),
              "C:/Windows/Fonts"]


def _font(name, file):
    for d in _FONT_DIRS:
        p = Path(d) / file
        if p.exists():
            pdfmetrics.registerFont(TTFont(name, str(p)))
            return True
    return False


if _font("DV", "DejaVuSans.ttf") and _font("DVB", "DejaVuSans-Bold.ttf"):
    F, FB = "DV", "DVB"
else:  # yedek: Türkçe karakterler bozulabilir
    F, FB = "Helvetica", "Helvetica-Bold"

sty = {
    "title": ParagraphStyle("t", fontName=FB, fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName=F, fontSize=9.5, leading=12, alignment=TA_CENTER,
                          textColor=colors.HexColor("#555555"), spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName=FB, fontSize=12, leading=15, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=FB, fontSize=10.2, leading=13, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", fontName=F, fontSize=9.4, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5),
    "li": ParagraphStyle("li", fontName=F, fontSize=9.4, leading=12.4, leftIndent=12, bulletIndent=2,
                         spaceAfter=2, alignment=TA_JUSTIFY),
    "cap": ParagraphStyle("c", fontName=F, fontSize=8.3, leading=10.5, alignment=TA_JUSTIFY,
                          textColor=colors.HexColor("#333333"), spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName=F, fontSize=7.6, leading=9.2),
    "cellb": ParagraphStyle("cellb", fontName=FB, fontSize=7.6, leading=9.2),
    "box": ParagraphStyle("box", fontName=F, fontSize=9.2, leading=12.4, alignment=TA_JUSTIFY),
}


def n(x, d=2):
    """Türkçe ondalık virgül."""
    if pd.isna(x):
        return "–"
    return f"{x:.{d}f}".replace(".", ",")


def pv(p):
    if p < 0.001:
        return "< 0,001"
    return n(p, 3)


def P(t):
    return Paragraph(t, sty["p"])


def H1(t):
    return Paragraph(t, sty["h1"])


def H2(t):
    return Paragraph(t, sty["h2"])


def LI(items):
    return [Paragraph(t, sty["li"], bulletText="•") for t in items]


def CAP(t):
    return Paragraph(t, sty["cap"])


def TBL(rows, widths, head_rows=1, hl_rows=()):
    data = [[Paragraph(str(c), sty["cellb"] if i < head_rows else sty["cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=head_rows)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
          ("BACKGROUND", (0, 0), (-1, head_rows - 1), colors.HexColor("#e8eef7")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in hl_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f3f7fd")))
    t.setStyle(TableStyle(st))
    return t


def IMG(path, width_cm):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def BOX(flow):
    t = Table([[flow]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#257de0")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f7fd")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


# --- veriler ---------------------------------------------------------------
summ = pd.read_csv(R / "full_eval_summary.csv")
tests = pd.read_csv(R / "paired_tests.csv").set_index("Kume")
cv = pd.read_csv(R / "cross_validation.csv")
cvs = pd.read_csv(R / "cross_validation_summary.csv").set_index("Sema")
rob = pd.read_csv(R / "robustness_summary.csv")
rs = pd.read_csv(R / "resampled_test_sets_summary.csv").set_index("Yontem")
pf = pd.read_csv(R / "full_eval_per_frame.csv", dtype={"sequence": str})
final = json.loads((ROOT / "final_pipeline.json").read_text())


def S(kume, yontem):
    return summ[(summ.Kume == kume) & (summ.Yontem == yontem)].iloc[0]


UN = "Görülmemiş tüm kareler (169)"
fu, bu = S(UN, "Nihai pipeline"), S(UN, "Baseline")
fl, bl = S("Kilitli test (15 kare)", "Nihai pipeline"), S("Kilitli test (15 kare)", "Baseline")
tu = tests.loc[UN]
rn, rb = rs.loc["MAE_nihai"], rs.loc["MAE_baseline"]
blur1 = rob[(rob.tur == "blur") & (rob.seviye == 1)].iloc[0]
nz10 = rob[(rob.tur == "noise") & (rob.seviye == 10)].iloc[0]
nz20 = rob[(rob.tur == "noise") & (rob.seviye == 20)].iloc[0]
orig = rob[rob.tur == "none"].iloc[0]
un = pf[pf.group.isin(["unseen", "test"])]

C = ROOT / "results" / "course"
ab = pd.read_csv(C / "ablation_summary.csv")
geo = pd.read_csv(C / "geometric_summary.csv")
fx = pd.read_csv(C / "fix_check.csv")
L0 = ab.iloc[0]

story = []
story += [Paragraph("Hücre Sayımı Pipeline'ının Kapsamlı ve Sağlam Değerlendirmesi", sty["title"]),
          Paragraph("Ek deney raporu · Fluo-N2DH-GOWT1 · seed 11029 · kilitli nihai pipeline "
                    "(Pipeline C) değiştirilmeden değerlendirilmiştir · deneyler ders notlarıyla (Lect02, Lect03, Lect04) "
                    "ilişkilendirilmiştir", sty["sub"])]

# ---------------------------------------------------------------------------
story.append(BOX(Paragraph(
    f"<b>Kısa sonuç.</b> Ödevdeki 15 karelik kilitli testte nihai pipeline MAE = {n(fl.MAE)} bulmuştu. "
    f"Tek bir küçük test kümesine güvenmemek için yöntem, geliştirme ve doğrulamada hiç kullanılmamış "
    f"<b>169 karenin tamamında</b> yeniden ölçüldü: <b>MAE = {n(fu.MAE)} hücre</b> "
    f"(%95 güven aralığı {n(fu.MAE_GA_alt)}–{n(fu.MAE_GA_ust)}), ortalama yüzde hata %{n(fu.Yuzde_hata, 1)}, "
    f"hücre düzeyinde <b>F1 = {n(fu.F1)}</b>. Baseline aynı karelerde MAE = {n(bu.MAE)}, F1 = {n(bu.F1)}. "
    f"Fark istatistiksel olarak anlamlıdır (bağımsız blok düzeyinde Wilcoxon p {pv(tu.wilcoxon_blok_p)}). "
    f"Ödev kurallarıyla seçilebilecek 2000 farklı test kümesinin <b>hepsinde</b> nihai pipeline baseline'dan "
    f"iyidir; ancak bizim 1,4'lük sonucumuz biraz şanslıdır (tipik değer {n(rn.medyan)}, "
    f"%95 aralık {n(rn['p2.5'])}–{n(rn['p97.5'])}). Çapraz doğrulama, parametre seçme sürecinin "
    f"MAE ≈ {n(cvs.loc['Bloklu 5-kat', 'Test_MAE_cv_secilen_mean'])} düzeyinde genellediğini gösterdi. "
    f"Ders notlarındaki (Lect02–04) her yöntem 169 karede tek tek denendi: histogram eşitleme, büyük "
    f"yumuşatma maskesi ve Otsu seçimleri çok görüntüde de doğrulandı; 4/8-komşuluk ve uzaklık ölçüsü "
    f"(Öklid, D4, D8) sonucu anlamlı değiştirmedi. Yöntem gürültü, parlaklık ve kontrast değişimlerine "
    f"dayanıklıdır; ama <b>bulanıklık ve çift doğrusal/çift kübik ara değerlemeli geometrik dönüşümler "
    f"(Lect03) yöntemi bozar</b>, çünkü histogram eşitleme histogram şekline çok duyarlıdır (Lect02 s.39). "
    f"Log dönüşümü bu sorunu gideren bir öneri olarak sunulmuştur.",
    sty["box"])))
story.append(Spacer(1, 6))

# ---------------------------------------------------------------------------
story.append(H1("1. Neden ek bir deney?"))
story.append(P(
    "Ödevde nihai pipeline doğrulamadan sonra kilitlenmiş, ardından Sequence 02'den seçilen 3 × 5 = 15 test "
    "karesinde bir kez ölçülmüştür. Bu, test sızıntısını önleyen doğru bir yöntemdir; ancak tek başına "
    "<i>ne kadar güvenilir</i> olduğu sorusuna cevap vermez. 15 kare azdır ve aynı bloktaki 5 kare neredeyse "
    "aynı görüntüdür, yani gerçekte yalnızca 3 bağımsız gözlem vardır. Bu kadar küçük bir kümede MAE "
    "şans eseri iyi ya da kötü çıkabilir. Bu raporda aşağıdaki beş soruya cevap aranmıştır:"))
story += LI([
    "<b>D1 – Çok görüntüde test:</b> Yöntem veri setindeki bütün karelerde ne kadar hata yapıyor? "
    "Ortalama ± sapma ve güven aralığı nedir?",
    "<b>D2 – Hücre düzeyinde doğruluk:</b> Sayı tutuyorsa hücreler gerçekten doğru yerde mi bulunuyor? "
    "(Precision, Recall, F1)",
    "<b>D3 – Anlamlılık:</b> Nihai pipeline ile baseline arasındaki fark şans eseri olabilir mi? "
    "(eşleştirilmiş t-testi, Wilcoxon, bootstrap)",
    "<b>D4 – Çapraz doğrulama:</b> Parametreleri bir veri parçasında seçip başka bir parçada test edersek "
    "sonuç tutarlı mı? Seçim süreci genelleşiyor mu?",
    "<b>D5 – Sağlamlık:</b> Gürültü, parlaklık, kontrast ve bulanıklık değiştiğinde sonuç ne kadar bozuluyor?",
])
story.append(P(
    "<b>Önemli kural:</b> Ödevin 12. bölümüne uygun olarak kilitli nihai pipeline ve baseline "
    "<b>hiçbir şekilde değiştirilmemiştir</b> (final_pipeline.json aynıdır). Bu rapordaki deneyler, kilitli "
    "sonuçları yeniden yorumlamak için değil, onların ne kadar güvenilir olduğunu ölçmek için yapılmıştır. "
    "Çapraz doğrulamada (D4) seçilen parametreler yalnızca seçim sürecini sınamak içindir; nihai yöntemin "
    "yerine geçmez."))

# ---------------------------------------------------------------------------
story.append(H1("2. Deney tasarımı"))
story.append(H2("2.1 Veri ve referanslar"))
story.append(P(
    "Fluo-N2DH-GOWT1 eğitim arşivindeki iki sekansın 92'şer karesinin <b>hepsi</b> (184 kare, 1024 × 1024, "
    "uint8) kullanıldı. Her karenin referans hücre sayısı ödevdeki gibi <i>XX_GT/TRA/man_trackTTT.tif</i> "
    "içindeki sıfır dışı etiket sayısıdır. TRA dosyası her hücre için çekirdeğin içinde bir işaretçi bölgesi "
    "içerdiğinden hücrelerin <b>konumu</b> da bilinir; bu sayede hücre düzeyinde doğruluk ölçülebilir. "
    "Ayrıca 50 karede (Seq 01'de 30, Seq 02'de 20) bazı hücreler için piksel düzeyinde segmentasyon "
    "maskesi (SEG) vardır; bunlar ek bir ölçüt olarak kullanıldı. İnternetten başka bir veri seti "
    "eklenmedi: GOWT1'in tamamı zaten etiketlidir ve 169 karelik görülmemiş küme, 15 karelik testten "
    "yaklaşık 11 kat büyüktür."))
rows = [["Küme", "Kare", "Açıklama"],
        ["Geliştirme + doğrulama", "15", "Parametre seçiminde kullanıldı (Seq 01). Yalnızca karşılaştırma için raporlandı."],
        ["Kilitli test", "15", "Ödevdeki orijinal test (Seq 02, 3 blok × 5 kare)."],
        ["Görülmemiş – Seq 01", "77", "Seq 01'in geliştirme/doğrulamada kullanılmayan bütün kareleri."],
        ["Görülmemiş – Seq 02", "92", "Seq 02'nin tamamı (kilitli 15 test karesi dahil). Yöntem bu sekansı hiç görmedi."],
        ["<b>Görülmemiş toplam</b>", "<b>169</b>", "<b>Asıl genelleme ölçümü bu kümede yapılır.</b>"]]
story.append(TBL(rows, [4.0, 1.2, 11.4], hl_rows=(5,)))
story.append(CAP("Tablo 1. Değerlendirmede kullanılan kare grupları."))

story.append(H2("2.2 Ölçütler"))
story += LI([
    "<b>Sayım ölçütleri:</b> MAE (ortalama mutlak hata), mutlak hatanın standart sapması ve medyanı, RMSE, "
    "Bias (ortalama işaretli hata, tahmin − gerçek), yüzde hata (|hata| / gerçek × 100), tam doğru sayım "
    "oranı ve hatası en fazla 2 hücre olan karelerin oranı.",
    "<b>Hücre düzeyi (D2):</b> Her gerçek hücre, işaretçisiyle en çok örtüşen tahmin nesnesine atanır. "
    "Bir tahmin nesnesi en fazla bir hücreyle eşleşebilir. Eşleşen nesne = doğru pozitif (TP); hiçbir hücreye "
    "karşılık gelmeyen nesne = yanlış pozitif (FP); eşleşmeyen veya başka bir hücreyle birleşmiş hücre = "
    "yanlış negatif (FN). Precision = TP / tahmin, Recall = TP / gerçek, F1 = ikisinin harmonik ortalaması. "
    "Böylece iki hücreyi birleştirip bir parçayı ikiye bölen bir yöntem, sayısı doğru çıksa bile cezalandırılır.",
    "<b>SEG:</b> Cell Tracking Challenge'ın segmentasyon ölçütü. Her referans hücre için, piksellerinin "
    "yarısından fazlasını kaplayan tahmin nesnesiyle Jaccard (kesişim / birleşim) hesaplanır, yoksa 0 alınır.",
])
story.append(H2("2.3 Güven aralığı ve anlamlılık testleri"))
story.append(P(
    "Ardışık kareler birbirine çok benzediği için bağımsız sayılmazlar. Bu yüzden iki önlem alındı: "
    "(1) Güven aralıkları <b>blok bootstrap</b> ile hesaplandı: her sekans 10'ar karelik bloklara ayrıldı, "
    "bloklar yerine koyarak 5000 kez yeniden çekildi ve %2,5–%97,5 yüzdelikleri alındı. "
    "(2) Baseline ile nihai pipeline aynı karelerde karşılaştırıldığı için <b>eşleştirilmiş</b> testler "
    "kullanıldı: eşleştirilmiş t-testi ve onun dağılım varsaymayan karşılığı Wilcoxon işaretli sıralar testi. "
    "Testler hem kare düzeyinde hem de daha dürüst olan blok düzeyinde (her 10'luk bloğun ortalama hatası "
    "bir gözlem) yapıldı. Etki büyüklüğü olarak Cohen d<sub>z</sub> verildi (0,8 üzeri büyük etki)."))
story.append(H2("2.4 Çapraz doğrulama"))
story.append(P(
    f"Parametre seçiminin test verisine sızmadan yapılıp yapılmadığını ve sonucun tek bir bölmeye bağlı "
    f"olup olmadığını görmek için 1296 konfigürasyonluk bir ızgara tanımlandı: yoğunluk dönüşümü "
    f"{{yok, HE, CLAHE}} × Gaussian {{5, 9, 15}} × eşikleme {{Otsu, Triangle}} × morfoloji "
    f"{{yok, açma 5, kapama 9}} × ayırma {{yok, watershed min_distance 10/20/30}} × min alan "
    f"{{0, 50, 100, 200, 300, 500}}. Kilitli nihai pipeline bu ızgaranın bir elemanıdır. Her katmanda en "
    f"düşük <b>eğitim</b> MAE'sine sahip konfigürasyon seçildi (eşitlikte RMSE, ödevdeki kural) ve yalnızca "
    f"<b>test katmanında</b> ölçüldü. Baseline'ın tek parametresi olan min alan da aynı şekilde katman "
    f"içinde seçildi. İki şema kullanıldı:"))
story += LI([
    "<b>Sekans-dışarıda-bırak (2 katman):</b> Seq 01'de seç → Seq 02'de test et, ve tersi. En zor durum: "
    "yöntem farklı bir çekim serisine aktarılıyor.",
    f"<b>Bloklu 5-katlı CV:</b> Her sekans 5 ardışık parçaya bölündü; k. katmanın testi iki sekansın k. "
    f"parçasıdır. Test parçasının 5 kare öncesi ve sonrası eğitimden atıldı "
    f"(tampon bölge), çünkü komşu kareler neredeyse aynıdır ve sızıntıya yol açar.",
])
story.append(H2("2.5 Sağlamlık ve yeniden örnekleme"))
story.append(P(
    "Sağlamlık için görülmemiş karelerin her ikincisi (81 kare) yapay olarak bozuldu ve iki yöntem kilitli "
    "parametrelerle yeniden çalıştırıldı: Gauss gürültüsü (σ = 2, 5, 10, 20 gri seviye), parlaklık artışı "
    "(+5, +10, +20, +40), kontrast çarpanı (×0,5, ×0,75, ×1,5, ×2) ve Gauss bulanıklığı (σ = 1, 2, 4 piksel). "
    "Gürültü sabit seed ile üretildi. Ayrıca 15 karelik testin ne kadar şanslı olduğunu görmek için ödevin "
    "seçim kurallarıyla (Seq 02, 3 blok × 5 ardışık kare, bloklar arası ≥ 5 kare) 2000 farklı test kümesi "
    "çekildi ve her birinde MAE hesaplandı."))

# ---------------------------------------------------------------------------
story.append(H1("3. Sonuçlar"))
story.append(H2("3.1 Çok görüntüde test (D1)"))
order = ["Kilitli test (15 kare)", "Geliştirme+doğrulama (15)", "Görülmemiş - Seq 01 (77)",
         "Görülmemiş - Seq 02 (92)", UN]
rows = [["Küme", "Yöntem", "MAE [%95 GA]", "Std", "Med.", "Maks", "RMSE", "Bias", "% hata",
         "Tam doğru", "|hata| ≤ 2"]]
hl = []
for k in order:
    for y in ("Baseline", "Nihai pipeline"):
        s = S(k, y)
        rows.append([k.replace("Görülmemiş - ", "Görülmemiş ") if y == "Baseline" else "",
                     "Baseline" if y == "Baseline" else "<b>Nihai</b>",
                     f"{n(s.MAE)} [{n(s.MAE_GA_alt)}–{n(s.MAE_GA_ust)}]", n(s.Std_mutlak_hata),
                     n(s.Medyan_mutlak_hata, 0), n(s.Max_mutlak_hata, 0), n(s.RMSE), n(s.Bias),
                     n(s.Yuzde_hata, 1), f"%{n(100 * s.ExactAcc, 0)}", f"%{n(100 * s.Hata_le_2, 0)}"])
        if y != "Baseline":
            hl.append(len(rows) - 1)
story.append(TBL(rows, [2.6, 1.7, 2.6, 0.9, 1.1, 0.9, 1.0, 1.0, 1.1, 1.4, 1.5], hl_rows=hl))
story.append(CAP(
    "Tablo 2. Sayım hatası. GA: blok bootstrap ile %95 güven aralığı. Bias = ortalama(tahmin − gerçek); "
    "negatif değer eksik sayım demektir."))
story.append(P(
    f"169 görülmemiş karede nihai pipeline'ın MAE'si <b>{n(fu.MAE)}</b> hücredir (kare başına ortalama "
    f"yaklaşık {n(un.ref_count.mean(), 0)} hücre olduğu için ≈ %{n(fu.Yuzde_hata, 1)} hata). Bu değer kilitli "
    f"testteki {n(fl.MAE)}'dan biraz kötüdür ama aynı büyüklüktedir; en kötü karede bile hata "
    f"{n(fu.Max_mutlak_hata, 0)} hücreyi geçmemiştir ve karelerin %{n(100 * fu.Hata_le_2, 0)}'inde hata en "
    f"fazla 2'dir. Baseline'ın görülmemiş MAE'si {n(bu.MAE)}, yüzde hatası %{n(bu.Yuzde_hata, 1)}'dir. "
    f"Dikkat çeken bir bulgu: Bias iki sekansta ters işaretlidir. Seq 01'de nihai yöntem ortalama "
    f"{n(S('Görülmemiş - Seq 01 (77)', 'Nihai pipeline').Bias)} hücre <b>fazla</b>, Seq 02'de "
    f"{n(-S('Görülmemiş - Seq 02 (92)', 'Nihai pipeline').Bias)} hücre <b>eksik</b> sayar. Toplamda bias sıfıra "
    f"yakın çıksa da bu, hataların birbirini götürmesinden kaynaklanır; bu yüzden MAE, Bias'tan daha "
    f"güvenilir bir ölçüttür."))
story.append(IMG(ROOT / "figures_public" / "robust_fig1_counts_all_frames.png", 15.5))
story.append(CAP(
    "Şekil 1. İki sekansın 184 karesinin tamamında gerçek sayı (siyah), baseline (turuncu) ve nihai pipeline "
    "(mavi). Renkli şeritler ödevde kullanılan geliştirme, doğrulama ve kilitli test karelerini gösterir. "
    "Nihai pipeline gerçek eğriyi bütün kareler boyunca izlerken baseline Seq 01'in başında ve Seq 02'nin "
    "40–52. karelerinde büyük sapmalar yapar."))
story.append(P(
    f"Şekil 1, kilitli test bloklarının sekansın küçük bir kısmını temsil ettiğini gösterir. Örneğin Seq 02'nin "
    f"60–80. karelerinde gerçek sayı 30–31'e çıkarken nihai pipeline 26–28 bulur: yeni bölünen ve birbirine "
    f"değen hücreler tek nesne olarak kalır (watershed bunları ayıramaz). Nihai pipeline'ın en büyük "
    f"hataları ({n(fu.Max_mutlak_hata, 0)} hücre) bu bölgededir ve kilitli testin hiçbir bloğu bu bölgeye "
    f"denk gelmemiştir. Şekil 2'de hata dağılımı ve Bland–Altman grafiği verilmiştir: nihai pipeline'ın "
    f"hataları sıfır etrafında dar bir aralıkta toplanır (%95 uyum sınırları yaklaşık ±4 hücre), "
    f"baseline'ınki ise −16 ile +11 arasında yayılır."))
story.append(IMG(ROOT / "figures_public" / "robust_fig2_error_distribution.png", 15.5))
story.append(CAP(
    "Şekil 2. Sol: 169 görülmemiş karede işaretli hata histogramı. Sağ: nihai pipeline için Bland–Altman "
    "grafiği (yatay: tahmin ile gerçeğin ortalaması, dikey: fark; kesikli çizgiler ±1,96σ uyum sınırları). "
    "Noktalar üst üste binmesin diye çok az kaydırılmıştır."))

story.append(H2("3.2 15 karelik test şans eseri mi iyi çıktı?"))
rows = [["Yöntem", "Ortalama", "Std", "Medyan", "%95 aralık", "Bizim kilitli test", "Yüzdelik"],
        ["Baseline", n(rb.ortalama), n(rb["std"]), n(rb.medyan), f"{n(rb['p2.5'])}–{n(rb['p97.5'])}",
         n(rb.kilitli_test), f"%{n(rb.kilitli_test_yuzdelik, 0)}"],
        ["<b>Nihai</b>", n(rn.ortalama), n(rn["std"]), n(rn.medyan), f"{n(rn['p2.5'])}–{n(rn['p97.5'])}",
         n(rn.kilitli_test), f"%{n(rn.kilitli_test_yuzdelik, 0)}"]]
story.append(TBL(rows, [2.6, 1.8, 1.4, 1.6, 2.6, 3.0, 2.0], hl_rows=(2,)))
story.append(CAP(
    "Tablo 3. Ödevin seçim kurallarıyla çekilebilecek 2000 farklı 15 karelik test kümesinde MAE dağılımı. "
    "Yüzdelik: bizim test sonucumuzdan daha iyi (küçük) MAE veren kümelerin oranı."))
story.append(P(
    f"Bu, hocanın uyarısının neden yerinde olduğunu sayısal olarak gösterir. Aynı yöntem, sadece hangi "
    f"karelerin test için seçildiğine bağlı olarak MAE = {n(rn['p2.5'])} ile {n(rn['p97.5'])} arasında herhangi "
    f"bir değer alabilirdi. Bizim 1,4'lük sonucumuz dağılımın alt %{n(rn.kilitli_test_yuzdelik, 0)}'lık "
    f"kısmındadır, yani <b>biraz şanslı</b> bir bölmedir; gerçekçi beklenti ≈ {n(rn.medyan)}'dir. Baseline "
    f"için ise tersi geçerlidir: 9,7 kötü bir bölmedir (tipik değer {n(rb.medyan)}). Önemli olan nokta: "
    f"2000 kümenin <b>%{n(rn.nihai_daha_iyi_oran, 0)}'ünde</b> nihai pipeline baseline'dan daha iyidir ve iki "
    f"dağılım hiç örtüşmez. Yani \"nihai yöntem daha iyidir\" sonucu bölmeye bağlı değildir; yalnızca "
    f"farkın büyüklüğü (9,7 − 1,4 = 8,3) abartılıdır, gerçekçi fark ≈ {n(rb.medyan - rn.medyan, 1)} hücredir."))
story.append(IMG(ROOT / "figures_public" / "robust_fig3_resampled_test_sets.png", 15.5))
story.append(CAP("Şekil 3. 2000 farklı test kümesinde MAE dağılımı. Kesikli çizgiler bizim kilitli testimizdir."))

story.append(H2("3.3 Hücre düzeyinde doğruluk (D2)"))
rows = [["Küme", "Yöntem", "Precision", "Recall", "F1 [%95 GA]", "TP", "FP", "FN", "SEG (hücre)"]]
hl = []
for k in ["Kilitli test (15 kare)", "Görülmemiş - Seq 01 (77)", "Görülmemiş - Seq 02 (92)", UN]:
    for y, m in (("Baseline", "baseline"), ("Nihai pipeline", "final")):
        s = S(k, y)
        if k == UN:
            sub = un
        elif k.startswith("Kilitli"):
            sub = pf[pf.group == "test"]
        elif "Seq 01" in k:
            sub = pf[(pf.group == "unseen") & (pf.sequence == "01")]
        else:
            sub = un[un.sequence == "02"]
        rows.append([k.replace("Görülmemiş - ", "Görülmemiş ") if y == "Baseline" else "",
                     "Baseline" if y == "Baseline" else "<b>Nihai</b>",
                     n(s.Precision, 3), n(s.Recall, 3), f"{n(s.F1, 3)} [{n(s.F1_GA_alt, 3)}–{n(s.F1_GA_ust, 3)}]",
                     int(sub[f"{m}_tp"].sum()), int(sub[f"{m}_fp"].sum()), int(sub[f"{m}_fn"].sum()),
                     f"{n(s.SEG, 3)} ({int(s.SEG_hucre)})"])
        if y != "Baseline":
            hl.append(len(rows) - 1)
story.append(TBL(rows, [2.7, 1.7, 1.5, 1.4, 3.0, 1.2, 1.1, 1.1, 2.0], hl_rows=hl))
story.append(CAP(
    "Tablo 4. Hücre düzeyinde eşleme sonuçları (TRA işaretçileriyle bire bir eşleme). SEG sütununda "
    "parantez içi, SEG maskesi olan referans hücre sayısıdır (SEG maskeleri yalnızca bazı hücreler için vardır)."))
story.append(P(
    f"Bu tablo sayım hatasının göremediği bir şeyi ortaya çıkarır. Baseline'ın sayım hatası bazı karelerde "
    f"küçüktür, fakat hücre düzeyinde F1 = {n(bu.F1)}'tür: bulduğu nesnelerin yaklaşık üçte biri gerçek bir "
    f"hücreye karşılık gelmez (parçalanmış hücreler, gürültü), hücrelerin %{n(100 * (1 - bu.Recall), 0)}'i de "
    f"kaçırılır. Fazla ve eksik nesneler birbirini götürdüğü için sayı \"tesadüfen\" tutabilir. Nihai pipeline "
    f"ise hem precision ({n(fu.Precision)}) hem recall ({n(fu.Recall)}) açısından dengelidir; yani doğru "
    f"sayıya doğru hücreleri bularak ulaşır. Seq 02'de recall daha düşüktür ({n(S('Görülmemiş - Seq 02 (92)', 'Nihai pipeline').Recall)}): "
    f"burada FN sayısı FP'den fazladır ve bu, Bölüm 3.1'deki eksik sayım (birleşen hücreler, sönük hücreler) "
    f"ile tutarlıdır. Şekil 4'te kilitli testten bir kare üzerinde eşleme gösterilmiştir."))
story.append(IMG(ROOT / "figures" / "robust_fig6_detection_example.png", 15.5))
story.append(CAP(
    "Şekil 4. Seq 02 kare 43 (kilitli test). Sarı: tahmin nesnelerinin sınırları; yeşil nokta: doğru bulunan "
    "hücre (TP); kırmızı çarpı: kaçırılan hücre (FN); turuncu kare: hiçbir hücreye karşılık gelmeyen fazla "
    "nesne (FP). Baseline'ın 12 FP'si çoğunlukla bir hücrenin parçalara bölünmesinden kaynaklanır. Görüntü "
    "gösterim için histogram eşitlenmiştir."))

story.append(H2("3.4 Fark anlamlı mı? (D3)"))
rows = [["Küme", "MAE baseline", "MAE nihai", "Fark [%95 GA]", "Nihai daha iyi / eşit / kötü (kare)",
         "t-testi p (kare)", "Wilcoxon p (kare)", "Blok sayısı", "t-testi p (blok)", "Wilcoxon p (blok)",
         "Cohen dz (blok)"]]
for k in [UN, "Görülmemiş - Seq 01 (77)", "Görülmemiş - Seq 02 (92)"]:
    t = tests.loc[k]
    rows.append([k.replace("Görülmemiş - ", "Görülmemiş "), n(t.MAE_baseline), n(t.MAE_nihai),
                 f"{n(t.Fark_ort)} [{n(t.Fark_GA_alt)}–{n(t.Fark_GA_ust)}]",
                 f"{int(t.nihai_daha_iyi_kare)} / {int(t.esit_kare)} / {int(t.baseline_daha_iyi_kare)}",
                 pv(t.t_kare_p), pv(t.wilcoxon_kare_p), int(t.N_blok), pv(t.t_blok_p), pv(t.wilcoxon_blok_p),
                 n(t.Cohen_dz_blok)])
story.append(TBL(rows, [2.8, 1.3, 1.2, 2.1, 2.1, 1.2, 1.3, 1.0, 1.2, 1.3, 1.1]))
story.append(CAP("Tablo 5. Baseline ve nihai pipeline'ın aynı karelerdeki mutlak hatalarının eşleştirilmiş karşılaştırması."))
story.append(P(
    f"169 görülmemiş karenin {int(tu.nihai_daha_iyi_kare)}'ünde nihai pipeline daha az hata yapmıştır. "
    f"Ardışık karelerin bağımlılığını hesaba katan blok düzeyi testlerde bile p değerleri 0,001'in altındadır "
    f"ve etki büyüklüğü büyüktür (d<sub>z</sub> = {n(tu.Cohen_dz_blok)}). Ortalama iyileşme {n(tu.Fark_ort)} "
    f"hücre, %95 güven aralığı {n(tu.Fark_GA_alt)}–{n(tu.Fark_GA_ust)}'tür; aralık sıfırı içermediği için fark "
    f"şans eseri değildir. Dürüst olmak gerekirse Seq 01'de fark daha küçüktür ve yalnızca 10 blokla blok "
    f"düzeyi p değeri {pv(tests.loc['Görülmemiş - Seq 01 (77)'].wilcoxon_blok_p)} çıkmıştır: bu sekansın ikinci "
    f"yarısında baseline da makul sonuç verir (Şekil 1)."))

story.append(H2("3.5 Çapraz doğrulama (D4)"))
rows = [["Şema", "Katman", "Eğitim / test kare", "Katmanda seçilen konfigürasyon", "Eğitim MAE",
         "Test MAE (seçilen)", "Test F1 (seçilen)", "Test MAE (kilitli)", "Test MAE (baseline)", "Kilitli conf. eğitim sırası"]]
for r in cv.itertuples():
    rows.append(["Sekans-dışarıda" if r.Sema == "LOSO" else "Bloklu 5-kat", r.Kat.replace("Eğitim ", "").replace(" -> Test ", " → "),
                 f"{r.N_egitim} / {r.N_test}", r.Secilen_config.replace("/", " / "), n(r.Egitim_MAE),
                 n(r.Test_MAE_cv_secilen), n(r.Test_F1_cv_secilen, 3), n(r.Test_MAE_kilitli),
                 n(r.Test_MAE_baseline_cv), f"{r.Kilitli_configin_egitim_sirasi} / 1296"])
for sch, nm in (("LOSO", "Sekans-dışarıda ort. ± std"), ("Bloklu 5-kat", "Bloklu 5-kat ort. ± std")):
    c = cvs.loc[sch]
    rows.append([f"<b>{nm}</b>", "", "", "", "",
                 f"<b>{n(c.Test_MAE_cv_secilen_mean)} ± {n(c.Test_MAE_cv_secilen_std)}</b>",
                 f"{n(c.Test_F1_cv_secilen_mean, 3)} ± {n(c.Test_F1_cv_secilen_std, 3)}",
                 f"{n(c.Test_MAE_kilitli_mean)} ± {n(c.Test_MAE_kilitli_std)}",
                 f"{n(c.Test_MAE_baseline_cv_mean)} ± {n(c.Test_MAE_baseline_cv_std)}", ""])
story.append(TBL(rows, [1.9, 1.3, 1.4, 3.6, 1.1, 1.3, 1.3, 1.3, 1.4, 1.6], hl_rows=(len(rows) - 2, len(rows) - 1)))
story.append(CAP(
    "Tablo 6. Çapraz doğrulama. Konfigürasyon kısaltması: yoğunluk / Gaussian çekirdeği / eşikleme / morfoloji / "
    "ayırma (ws = watershed min_distance) / min alan. Son sütun: kilitli nihai pipeline'ın o katmanın eğitim "
    "verisinde 1296 konfigürasyon arasında kaçıncı sırada olduğu."))
story.append(P(
    f"Üç bulgu öne çıkar. <b>(1)</b> Parametreler test verisine hiç bakılmadan seçildiğinde bile bütün 7 "
    f"katmanda ayarlanan pipeline baseline'dan çok daha iyidir (MAE ≈ "
    f"{n(cvs.loc['Bloklu 5-kat', 'Test_MAE_cv_secilen_mean'])} – {n(cvs.loc['LOSO', 'Test_MAE_cv_secilen_mean'])} "
    f"karşı ≈ {n(cvs.loc['Bloklu 5-kat', 'Test_MAE_baseline_cv_mean'])}; F1 ≈ 0,93 karşı ≈ 0,62). Bu, "
    f"yöntemin başarısının tek bir şanslı parametre seçimine bağlı olmadığını gösterir. <b>(2)</b> Seçilen "
    f"konfigürasyonlar katmandan katmana değişir, ama hepsinde ortak öğeler vardır: histogram eşitleme, "
    f"Gaussian yumuşatma ve büyük bir min alan eşiği (≥ 200 piksel). Bunlar sonucu belirleyen asıl "
    f"bileşenlerdir; watershed, morfoloji ve eşikleme türü ikincil önemdedir. <b>(3)</b> İlginç biçimde, "
    f"katman içinde \"en iyi\" seçilen konfigürasyon test katmanında kilitli pipeline'dan biraz kötüdür "
    f"({n(cvs.loc['Bloklu 5-kat', 'Test_MAE_cv_secilen_mean'])} karşı {n(cvs.loc['Bloklu 5-kat', 'Test_MAE_kilitli_mean'])}). "
    f"Bunun nedeni <i>seçim yanlılığıdır</i>: 1296 seçenekten eğitimde en düşük hatayı vereni seçmek, "
    f"şans eseri iyi görünen konfigürasyonu da seçebilir (eğitim MAE'si 0,7–1,3, test MAE'si 1,6–2,6). Bu da "
    f"neden ayrı bir test kümesine ihtiyaç olduğunu gösterir. Kilitli pipeline'ın test sonucunun daha iyi "
    f"olması onun \"en iyi\" olduğunu kanıtlamaz; CV tahmini (≈ 2,1–2,2), <b>parametre seçme sürecinin</b> "
    f"yeni veride beklenen hatası için daha tarafsız bir tahmindir."))
story.append(IMG(ROOT / "figures_public" / "robust_fig4_cross_validation.png", 15.5))
story.append(CAP("Şekil 5. Her çapraz doğrulama katmanının test kısmında MAE."))

story.append(H2("3.6 Sağlamlık testleri (D5)"))
rows = [["Bozulma", "Seviye", "MAE baseline", "MAE nihai", "Bias nihai", "F1 baseline", "F1 nihai"]]
for r in rob.itertuples():
    lvl = {"none": "–", "noise": f"σ = {n(r.seviye, 0)}", "offset": f"+{n(r.seviye, 0)}",
           "gain": f"× {n(r.seviye)}", "blur": f"σ = {n(r.seviye, 0)} px"}[r.tur]
    rows.append([r.Bozulma, lvl, n(r.MAE_Baseline), n(r.MAE_Nihai), n(r.Bias_Nihai), n(r.F1_Baseline, 3),
                 n(r.F1_Nihai, 3)])
story.append(TBL(rows, [3.2, 2.0, 2.2, 2.2, 2.0, 2.2, 2.0]))
story.append(CAP(f"Tablo 7. Bozulmuş görüntülerde sonuçlar (görülmemiş karelerin her ikincisi, N = {int(orig.N)} kare)."))
story.append(P(
    f"<b>Parlaklık ve kontrast:</b> Nihai pipeline'ın sonucu hiç değişmemiştir. Bunun nedeni ilk adımın "
    f"histogram eşitleme olmasıdır: HE, gri seviyelerin sırasını koruyan her dönüşümden sonra (piksel "
    f"değerleri doymadığı sürece) aynı çıktıyı verir. <b>Gürültü:</b> σ = 10'a kadar nihai pipeline'ın MAE'si "
    f"{n(orig.MAE_Nihai)}'dan {n(nz10.MAE_Nihai)}'e çıkar, baseline'ınki ise {n(nz10.MAE_Baseline)}'a; σ = 20'de "
    f"baseline çöker (MAE {n(nz20.MAE_Baseline)}) ama nihai pipeline {n(nz20.MAE_Nihai)}'de kalır. Gaussian "
    f"filtre ve min alan eşiği gürültüyü büyük ölçüde temizler. <b>Bulanıklık (önemli zayıflık):</b> σ = 1 "
    f"piksellik hafif bir bulanıklık bile nihai pipeline'ı çökertmektedir (MAE {n(blur1.MAE_Nihai)}, F1 "
    f"{n(blur1.F1_Nihai)}). İnceleme sonucunda nedeni bulunmuştur: bu veri setinde arka plan piksellerinin "
    f"yaklaşık %59'u tam olarak 0'dır. Bulanıklık bu sıfırları 1–2 gibi küçük değerlere çevirir; histogram "
    f"eşitleme de bu çok kalabalık küçük değerleri gri skalanın ortasına (≈ 170) yayar. Sonuçta Otsu, arka "
    f"planın büyük bölümünü hücre sanar ve yüzlerce küçük parça oluşur. Yani yöntem, veri setinin \"arka "
    f"plan tam sıfır\" özelliğine örtük olarak dayanmaktadır. Bu, başka bir mikroskopta veya farklı ön "
    f"işlemeyle çekilmiş görüntülerde ciddi bir sınırlamadır; CLAHE ya da yüzdelik tabanlı kontrast germe "
    f"gibi daha yerel/sınırlı bir dönüşüm bu sorunu azaltabilir (gelecek çalışma)."))
story.append(IMG(ROOT / "figures_public" / "robust_fig5_robustness.png", 15.5))
story.append(CAP("Şekil 6. Bozulma seviyesine göre MAE (üst) ve hücre düzeyi F1 (alt). Seviye 0 = orijinal görüntü."))

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Ders notlarıyla ilişkili deneyler (Lect02 / Lect03 / Lect04)
# ---------------------------------------------------------------------------


def AB(sub):
    return ab[ab.Degisiklik.str.startswith(sub)].iloc[0]


def GE(kind, lvl, it):
    return geo[(geo.tur == kind) & (geo.seviye == lvl) & (geo.Aradeger == it)].iloc[0]


def FX(alt, t):
    return fx[(fx["alt"] == alt) & (fx["T"] == t)].iloc[0]


story.append(H1("4. Ders notlarıyla ilişkilendirilmiş deneyler"))
story.append(P(
    "Bu bölümde dersin üç notundaki (Lect02 Yoğunluk Dönüşümleri ve Kontrast Germe, Lect03 Geometrik "
    "Dönüşümler, Lect04 Uzamsal Filtreleme: Yumuşatma ve Keskinleştirme) yöntemlerin her biri, çok görüntü "
    "üzerinde ve aynı istatistik araçlarıyla sınanmıştır. Tablo 8, ders konularının deneylerde nerede "
    "kullanıldığını gösterir (s. = slayt numarası)."))
rows = [["Ders notu", "Konu (slayt)", "Bu çalışmada nerede?"],
        ["Lect02", "Uzamsal alan işlemi g(x,y) = T[f(x,y)], yoğunluk dönüşüm fonksiyonu s = T(r) (s.3-5)",
         "Pipeline'ın ilk aşaması; Tablo 9'daki bütün yoğunluk deneyleri"],
        ["Lect02", "Kontrast germe: min–maks (s.16) ve sigmoid (s.6); parçalı doğrusal (s.17)",
         "Tablo 9; sağlamlık testindeki kontrast çarpanı ve parlaklık kayması (Tablo 7)"],
        ["Lect02", "Log s = c·log(1+r) (s.11), gamma s = c·r<super>γ</super> (s.13)", "Tablo 9, Tablo 11"],
        ["Lect02", "Histogram eşitleme (s.29-38), \"HE her zaman iyi midir? Hayır\" (s.39), histogram eşleme (s.40), yerel histogram işleme (s.49)",
         "Kilitli pipeline'ın HE adımı; Tablo 9; bulanıklık ve ara değerleme başarısızlığının açıklaması (4.3)"],
        ["Lect02", "Eşikleme fonksiyonu (s.7)", "Sabit eşik T = 100 / 150 / 200 (Tablo 9)"],
        ["Lect03", "4- ve 8-komşuluk, bitişiklik, bağlı bileşen (s.3-11)",
         "Bağlı bileşen etiketleme (CCL) ve watershed taşması için 4/8-komşuluk karşılaştırması (Tablo 9)"],
        ["Lect03", "Öklid, şehir-blok D4 ve satranç tahtası D8 uzaklığı (s.17)",
         "Distance transform + watershed için üç uzaklık ölçüsü (Tablo 9)"],
        ["Lect03", "En yakın komşu, çift doğrusal, çift kübik ara değerleme (s.20-39); döndürme, ölçekleme, öteleme, kayma (s.40-47)",
         "Geometrik sağlamlık testi (Tablo 10, Şekil 8-9)"],
        ["Lect04", "Doğrusal filtreleme, korelasyon/konvolüsyon (s.2-7); ortalama ve Gaussian maskeler (s.10)",
         "Gaussian 5/9/15/25, kutu 15×15 (Tablo 9)"],
        ["Lect04", "Sıra istatistiği (median) filtresi (s.14)", "Median 9×9 ve 15×15 (Tablo 9)"],
        ["Lect04", "Laplace (4/8-komşu çekirdek, s.18-22), unsharp masking ve highboost (s.24-28), Sobel gradyanı (s.30-35)",
         "Keskinleştirme deneyleri (Tablo 9)"]]
story.append(TBL(rows, [1.5, 7.6, 7.5]))
story.append(CAP("Tablo 8. Ders notları ile deneylerin eşleşmesi."))

story.append(H2("4.1 Tasarım"))
story.append(P(
    "Ödevin \"tek seferde yalnızca bir parametre veya işlem değiştirilir\" ilkesine uygun olarak kilitli "
    "pipeline referans alınmış ve her deneyde <b>yalnızca bir aşama</b> değiştirilmiştir (ablasyon). Ödevdeki "
    "orijinal kontrollü deneyler yalnızca 10 geliştirme karesinde yapılmıştı; burada aynı soruların cevabı "
    "<b>169 görülmemiş karenin tamamında</b>, blok bootstrap ile %95 güven aralığı ve kilitli pipeline'a göre "
    "eşleştirilmiş Wilcoxon testiyle (10'luk blok ortalamaları) verilmiştir. Keskinleştirme filtreleri "
    "gürültüyü de güçlendirdiği için, Lect04 s.37-38'deki \"uzamsal iyileştirme yöntemlerini birleştirme\" "
    "örneğindeki gibi ardından Gaussian 15×15 uygulanmıştır. Bu deneyler kilitli yöntemi değiştirmek için "
    "değil, seçimlerin çok görüntüde de doğru olup olmadığını görmek için yapılmıştır."))

story.append(H2("4.2 Ders konusu bazında kontrollü karşılaştırma (169 kare)"))
rows = [["Ders", "Değiştirilen aşama → yeni seçenek", "MAE [%95 GA]", "Bias", "F1", "Kilitliye göre fark", "Wilcoxon p (blok)"]]
rows.append(["—", "<b>Kilitli nihai pipeline</b> (HE → Gaussian 15 → Otsu → kapama 9 → watershed → alan ≥ 300)",
             f"<b>{n(L0.MAE)}</b> [{n(L0.MAE_GA_alt)}–{n(L0.MAE_GA_ust)}]", n(L0.Bias), n(L0.F1, 3), "—", "—"])
for r in ab.iloc[1:].itertuples():
    rows.append([r.Ders, r.Degisiklik, f"{n(r.MAE)} [{n(r.MAE_GA_alt)}–{n(r.MAE_GA_ust)}]", n(r.Bias),
                 n(r.F1, 3), ("+" if r.Fark_kilitliye_gore > 0 else "") + n(r.Fark_kilitliye_gore),
                 pv(r.Wilcoxon_blok_p)])
story.append(TBL(rows, [1.3, 6.9, 2.6, 1.3, 1.1, 1.7, 1.7], hl_rows=(1,)))
story.append(CAP(
    "Tablo 9. Kilitli pipeline'da tek bir aşama değiştirildiğinde 169 görülmemiş karede sonuçlar. Pozitif fark: "
    "değişiklik hatayı artırıyor. p ≥ 0,05: kilitli seçenekten anlamlı farkı yok."))
story.append(IMG(ROOT / "figures_public" / "course_fig1_ablation.png", 14.5))
story.append(CAP("Şekil 7. Tablo 9'un grafiği. Kesikli çizgi ve gri bant: kilitli pipeline'ın MAE'si ve %95 güven aralığı. "
                 "40'ı aşan değerler sağ kenarda kesilmiştir."))
story.append(P(
    f"<b>Lect02 – yoğunluk dönüşümleri:</b> Bu veri setinde görüntüler çok karanlıktır (ortalama gri seviye ≈ 4, "
    f"piksellerin yarıdan fazlası tam 0). Bu yüzden yoğunluk dönüşümü yapılmadığında veya basit kontrast germe "
    f"kullanıldığında Otsu sönük hücreleri kaçırır (MAE ≈ {n(AB('Yoğunluk dönüşümü yok').MAE, 1)}, Bias negatif). "
    f"Karanlık bölgeyi genişleten dönüşümler işe yarar: histogram eşitleme en iyisidir, log dönüşümü "
    f"({n(AB('Log').MAE)}) ondan anlamlı olarak farklı değildir (p = {n(AB('Log').Wilcoxon_blok_p, 2)}), gamma γ = 0,5 "
    f"ise yeterince genişletmez ({n(AB('Gamma γ = 0,5').MAE)}). Karanlık bölgeyi daha da sıkıştıran γ = 2 ve "
    f"sigmoid ise hücrelerin çoğunu kaybettirir. Ders notundaki \"HE düşük kontrastlı görüntülerde yararlıdır\" "
    f"(s.39) gözlemi burada sayısal olarak doğrulanmıştır. Yerel histogram işleme (CLAHE) beklenenden kötüdür "
    f"({n(AB('Yerel histogram').MAE)}): 8×8'lik karolar arka plandaki gürültüyü de büyütür. Sabit eşikte T = 150 "
    f"Otsu ile aynı başarıdadır (p = {n(AB('Sabit eşik T = 150').Wilcoxon_blok_p, 2)}); T = 100 çok düşük, "
    f"T = 200 çok yüksektir. Bu, eşik seçiminin önemini ama Otsu'nun eşiği otomatik bulduğu için daha güvenli "
    f"olduğunu gösterir."))
story.append(P(
    f"<b>Lect04 – uzamsal filtreler:</b> Filtre kullanılmazsa histogram eşitleme arka plandaki gürültüyü "
    f"büyütür ve sonuç çöker (MAE {n(AB('Filtre yok').MAE, 1)}). Büyük bir yumuşatma maskesi şarttır: "
    f"Gaussian 5×5 yetersiz ({n(AB('Gaussian 5×5').MAE, 1)}), 9×9 ve üstü yeterlidir. Kutu (ortalama) filtresi "
    f"15×15 Gaussian 15×15 kadar iyidir ({n(AB('Ortalama').MAE)}, p = {n(AB('Ortalama').Wilcoxon_blok_p, 2)}); "
    f"yani burada önemli olan çekirdeğin <i>türü</i> değil <i>boyutudur</i>. Median filtresi ise kötü sonuç verir "
    f"(9×9: {n(AB('Median 9×9').MAE, 1)}): HE sonrası arka plan iki-üç gri seviyeli \"tuz-biber\" benzeri bir doku "
    f"değil, geniş alanlı bir dokudur ve medyan bu alanları düzleştirip eşik üstünde bırakır. Keskinleştirme "
    f"filtrelerinden hafif olanlar (Laplace c = 0,5; 4- veya 8-komşu çekirdek) sonucu değiştirmez; güçlü olanlar "
    f"(highboost k = 3, Sobel) kenarlarla birlikte gürültüyü de güçlendirir ve hatayı büyük ölçüde artırır. "
    f"Hücre sayımında keskinleştirme gereksizdir; çünkü sorun kenarların bulanıklığı değil, sönük hücrelerin "
    f"arka plandan ayrılmasıdır."))
story.append(P(
    f"<b>Lect03 – piksel ilişkileri:</b> 4- ve 8-komşuluk arasında, ister bağlı bileşen etiketlemede ister "
    f"watershed taşmasında olsun, nihai pipeline'da anlamlı fark yoktur (p ≥ 0,1). Çünkü kapama 9×9 ve alan "
    f"≥ 300 filtresinden sonra nesneler kalın ve düzgün kenarlıdır, köşegen bağlantı nadirdir. Baseline'da ise "
    f"4-komşuluk sayımı belirgin değiştirir ({n(AB('Baseline, CCL 4').MAE)} karşı 6,15; bu sefer daha iyi): "
    f"morfoloji yapılmayan ince, parçalı maskelerde 8-komşuluk farklı parçaları köşegenden birleştirir. Distance "
    f"transform'da Öklid, şehir-blok (D4) ve satranç tahtası (D8) uzaklıkları da benzer sonuç verir "
    f"(MAE {n(L0.MAE)} / {n(AB('Uzaklık: şehir-blok').MAE)} / {n(AB('Uzaklık: satranç').MAE)}, anlamlı fark yok): "
    f"min_distance = 20 piksel olduğu için işaretçi seçimi uzaklık ölçüsünden çok etkilenmez."))

story.append(H2("4.3 Geometrik dönüşümlerle sağlamlık (Lect03)"))
story.append(P(
    "Mikroskop görüntüleri farklı açılarda, farklı büyütmelerle veya hafif kaymalarla çekilebilir. Bu nedenle "
    "görülmemiş karelerin her ikincisine (81 kare) Lect03'teki geometrik dönüşümler uygulanmıştır: döndürme "
    "(10°, 30°, 45°, 90°), ölçekleme (×0,5; ×0,75; ×1,25; ×1,5), öteleme (5,3 ve −10,1 piksel, s.47'deki örnek) "
    "ve yatay kayma (shear 0,2). Ara değerleme olarak en yakın komşu, çift doğrusal ve çift kübik yöntemler "
    "karşılaştırılmıştır. Referans sayı, TRA etiket görüntüsü aynı dönüşümle (etiketler bozulmasın diye en "
    "yakın komşu ara değerlemeyle) dönüştürülüp yeniden sayılarak bulunmuştur; döndürmede köşelerden çıkan "
    "hücreler referanstan da düşer. Pipeline parametreleri piksel cinsinden sabit tutulmuştur."))
rows = [["Dönüşüm", "Ara değerleme", "Gerçek ort.", "MAE baseline", "MAE nihai", "Bias nihai", "F1 baseline", "F1 nihai"]]
hl = []
for r in geo.itertuples():
    if r.tur == "none":
        lvl = "Orijinal"
    elif r.tur == "rotate":
        lvl = f"Döndürme {r.seviye:.0f}°"
    elif r.tur == "scale":
        lvl = f"Ölçekleme ×{n(r.seviye, 2).rstrip('0').rstrip(',')}"
    else:
        lvl = r.Donusum
    rows.append([lvl, r.Aradeger, n(r.Ref_ort, 1), n(r.MAE_Baseline), n(r.MAE_Nihai), n(r.Bias_Nihai),
                 n(r.F1_Baseline, 3), n(r.F1_Nihai, 3)])
    if r.MAE_Nihai > 5:
        hl.append(len(rows) - 1)
story.append(TBL(rows, [4.2, 2.3, 1.6, 1.7, 1.6, 1.6, 1.7, 1.6], hl_rows=hl))
story.append(CAP("Tablo 10. Geometrik dönüşümler altında sonuçlar (81 kare). Renkli satırlar: nihai pipeline'ın MAE'si 5'i aşıyor."))
story.append(IMG(ROOT / "figures_public" / "course_fig2_geometric.png", 14.5))
story.append(CAP("Şekil 8. Geometrik dönüşümler altında MAE. 45'i aşan çubuklar kesilmiş ve değeri yazılmıştır."))
r30n, r30l, r30c = GE("rotate", 30, "en yakın komşu"), GE("rotate", 30, "çift doğrusal"), GE("rotate", 30, "çift kübik")
story.append(P(
    f"Bu test, Bölüm 3.6'daki bulanıklık zayıflığının daha geniş bir sorunun parçası olduğunu ortaya çıkarmıştır. "
    f"<b>Ara değerleme yapılmayan</b> dönüşümlerde (90° döndürme, en yakın komşu ile döndürme/öteleme) nihai "
    f"pipeline sağlamdır; örneğin 30° döndürmede en yakın komşu ile MAE {n(r30n.MAE_Nihai)}'dir. Ama aynı döndürme "
    f"<b>çift doğrusal</b> ara değerlemeyle yapılınca MAE {n(r30l.MAE_Nihai, 1)}'a, çift kübikle "
    f"{n(r30c.MAE_Nihai, 1)}'a çıkar. Yarım piksellik bir öteleme bile (çift doğrusal) MAE'yi "
    f"{n(GE('translate', 1, 'çift doğrusal').MAE_Nihai, 1)}'e çıkarır. Baseline ise bu dönüşümlerden pek etkilenmez. "
    f"Ölçekleme ayrıca beklenen bir etki gösterir: büyütmede (×1,5) hücreler büyür, alan ≥ 300 ve min_distance = 20 "
    f"gibi piksel cinsinden parametreler artık uymaz ve en yakın komşuyla bile MAE {n(GE('scale', 1.5, 'en yakın komşu').MAE_Nihai, 1)}'e çıkar. "
    f"Küçültmede (×0,5) üç yöntem aynı sonucu verir, çünkü tam yarıya küçültmede OpenCV her ikinci pikseli seçer."))
story.append(P(
    "<b>Nedeni (Şekil 9):</b> Bu veri setinde gri seviyeler seyrektir (yalnızca 0, 2, 5, 7, … gibi değerler "
    "vardır) ve piksellerin ≈ %59'u tam 0'dır. Histogram eşitlemenin dönüşüm fonksiyonu kümülatif dağılımdır "
    "(Lect02 s.29): s<sub>k</sub> = (L−1)·Σ p<sub>r</sub>(r<sub>j</sub>). Çift doğrusal ara değerleme komşu "
    "piksellerin ağırlıklı ortalamasını aldığı için (Lect03 s.26) arka planda 1, 3, 4 gibi yeni ara değerler "
    "üretir ve 0'ların oranını %59'dan %39'a düşürür. Kümülatif dağılım değiştiği için HE, arka plandaki gri "
    "seviye 1'i ≈ 130'a eşler (orijinalde arka plan 0'da kalıyordu). Gaussian ve Otsu da arka planın bir kısmını "
    "hücre sanır ve sayım iki katına çıkar. Yani Lect02 s.39'daki \"Histogram eşitleme her zaman iyi midir? "
    "Hayır\" uyarısı burada somut olarak görülür: HE, görüntünün histogram <i>şekline</i> çok duyarlıdır."))
story.append(IMG(ROOT / "figures" / "course_fig3_interpolation_mechanism.png", 13.5))
story.append(CAP("Şekil 9. Aynı kareye 5,3 / −10,1 piksellik öteleme. Üst: giriş histogramı; orta: HE sonrası histogram; "
                 "alt: segmentasyon maskesi. En yakın komşu ara değerleme histogramı korur; çift doğrusal ara değerleme "
                 "arka planda yeni gri seviyeler üretir ve HE bunları orta griye taşır."))
fo = lambda a, t: n(FX(a, t).MAE)
story.append(P(
    f"<b>Bir düzeltme önerisi (kilitli değildir, gelecek çalışma):</b> Tablo 9'da HE ile istatistiksel olarak "
    f"farkı olmayan log dönüşümü (Lect02 s.11), sabit bir formül olduğu için histogram şekline bağlı değildir. "
    f"Aynı bozulmalar log dönüşümlü pipeline ile tekrarlandığında sonuçlar Tablo 11'deki gibidir. Bu seçenek "
    f"test sonuçlarına bakıldıktan sonra bulunduğu için ödev kuralları gereği nihai yöntem yerine konmamıştır; "
    f"ancak tartışmada bir iyileştirme önerisi olarak sunulabilir. (Ödevdeki doğrulamada log içeren Pipeline D "
    f"MAE = 2,2 ile seçilmemişti; 169 karede de HE'den biraz kötüdür, ama çok daha sağlamdır.)"))
rows = [["Yoğunluk adımı", "Orijinal", "Döndürme 30° (çift doğrusal)", "Öteleme (çift doğrusal)",
         "Ölçek ×1,25 (çift doğrusal)", "Bulanıklık σ = 1"]]
for a, lab_ in (("Kilitli (HE)", "Histogram eşitleme (kilitli)"), ("Log dönüşümü", "<b>Log dönüşümü</b>"),
                ("HE, Gaussian sonrası", "Önce Gaussian, sonra HE")):
    rows.append([lab_] + [fo(a, t) for t in ("orijinal", "döndürme 30", "öteleme", "ölçek 1.25", "bulanıklık σ=1")])
story.append(TBL(rows, [4.2, 1.8, 2.9, 2.4, 2.8, 2.5], hl_rows=(2,)))
story.append(CAP("Tablo 11. Yoğunluk adımına göre MAE (81 kare). Log dönüşümü bütün bozulmalarda MAE ≈ 1,3–2,0 aralığında kalır."))

story.append(H1("5. Tartışma"))
story += LI([
    f"<b>Sonuç tek teste bağlı mı?</b> Hayır. 169 görülmemiş karede, 7 çapraz doğrulama katmanında ve 2000 "
    f"yeniden örneklenmiş test kümesinin hepsinde nihai pipeline baseline'dan iyidir. Bu sonuç sağlamdır.",
    f"<b>1,4 gerçekçi mi?</b> Kısmen. Kilitli test biraz şanslıdır; bütün görülmemiş karelerde MAE "
    f"{n(fu.MAE)} [{n(fu.MAE_GA_alt)}–{n(fu.MAE_GA_ust)}], parametre seçme süreci için CV tahmini ≈ 2,1–2,2'dir. "
    f"Raporlarken \"MAE ≈ 1,7 ± 1,0 hücre (≈ %7)\" demek daha doğrudur.",
    "<b>Sayım hatası tek başına yeterli değil.</b> Baseline'ın bazı karelerde doğru sayıya ulaşması, fazla "
    "ve eksik nesnelerin birbirini götürmesindendir (F1 ≈ 0,62). Hücre düzeyindeki F1, iki yöntemin gerçek "
    "farkını daha iyi gösterir.",
    "<b>Hata kaynakları:</b> Seq 01'de küçük parçaların fazladan sayılması (bias +1,4), Seq 02'de birbirine "
    "değen/bölünen hücrelerin birleşmesi ve sönük hücrelerin kaçırılması (bias −1,1). Hatalar zamansal "
    "olarak kümelenir (Şekil 1), bu yüzden 15 karelik bir test bu bölgeleri tamamen kaçırabilir.",
    "<b>Sınırlamalar:</b> (i) Tek veri seti ve tek hücre tipi kullanıldı; başka veri setleriyle (ör. BBBC, "
    "Fluo-N2DL-HeLa) test, bu ortamdan indirme mümkün olmadığı için yapılamadı. (ii) Referans sayılar TRA "
    "işaretçilerinden gelir; görüntü kenarındaki kesik hücreler tartışmalı olabilir. (iii) SEG maskeleri az "
    "sayıda hücre için vardır, bu yüzden SEG değerleri yalnızca destekleyici bilgidir. (iv) Yöntem bulanıklığa "
    "ve ara değerleme yapan geometrik dönüşümlere karşı kırılgandır (Bölüm 3.6 ve 4.3); ayrıca alan ve "
    "min_distance gibi parametreler piksel cinsinden olduğu için farklı büyütmede çekilmiş görüntülere doğrudan "
    "aktarılamaz.",
    "<b>Ders notları açısından en önemli ders:</b> Histogram eşitleme bu veri setinde en iyi yoğunluk "
    "dönüşümüdür, ama \"her zaman iyi\" değildir (Lect02 s.39). Kümülatif dağılıma dayandığı için görüntünün "
    "histogram şekli değişince (bulanıklık, ara değerleme) davranışı da kökten değişir. Sabit formüllü log "
    "dönüşümü (Lect02 s.11) biraz daha yüksek hata verse de çok daha sağlamdır. Ayrıca filtre seçiminde "
    "çekirdeğin türünden çok boyutu önemlidir (kutu 15×15 ≈ Gaussian 15×15), keskinleştirme (Lect04) ise "
    "sayım için yararlı değildir.",
])

story.append(H1("6. Teknik rapora eklenebilecek özet paragraf"))
story.append(BOX(Paragraph(
    f"\"Kilitli test 15 kare ve yalnızca 3 bağımsız bloktan oluştuğu için, sonucun güvenilirliği ek "
    f"deneylerle sınanmıştır. Kilitli nihai pipeline, parametreleri değiştirilmeden, geliştirme ve "
    f"doğrulamada kullanılmamış 169 karenin tamamında değerlendirilmiş ve MAE = {n(fu.MAE)} (%95 blok "
    f"bootstrap GA: {n(fu.MAE_GA_alt)}–{n(fu.MAE_GA_ust)}), ortalama yüzde hata %{n(fu.Yuzde_hata, 1)}, "
    f"hücre düzeyinde F1 = {n(fu.F1)} bulunmuştur (baseline: MAE = {n(bu.MAE)}, F1 = {n(bu.F1)}). İki yöntem "
    f"arasındaki fark, ardışık karelerin bağımlılığı hesaba katılarak 10 karelik bloklar üzerinde yapılan "
    f"eşleştirilmiş Wilcoxon testinde anlamlıdır (p {pv(tu.wilcoxon_blok_p)}, Cohen d<sub>z</sub> = "
    f"{n(tu.Cohen_dz_blok)}). Ödevin seçim kurallarıyla üretilen 2000 alternatif test kümesinde nihai "
    f"pipeline'ın MAE'si {n(rn['p2.5'])}–{n(rn['p97.5'])} aralığında değişmiş ve bütün kümelerde baseline'dan "
    f"düşük kalmıştır; dolayısıyla elde edilen 1,4 değeri biraz iyimserdir. Parametre seçiminin "
    f"genellemesi bloklu 5-katlı ve sekans-dışarıda-bırak çapraz doğrulamayla sınanmış, test katmanlarında "
    f"MAE = {n(cvs.loc['Bloklu 5-kat', 'Test_MAE_cv_secilen_mean'])} ± {n(cvs.loc['Bloklu 5-kat', 'Test_MAE_cv_secilen_std'])} "
    f"elde edilmiştir. Yöntem parlaklık ve kontrast değişimlerinden etkilenmemiş, σ = 10 gürültüde MAE "
    f"{n(nz10.MAE_Nihai)}'e yükselmiş, ancak hafif bulanıklıkta (σ = 1 px) ve çift doğrusal ara değerlemeli "
    f"döndürme/ötelemede başarısız olmuştur; bunun nedeni histogram eşitlemenin kümülatif dağılıma dayalı "
    f"olması ve ara değerlemenin arka planda yeni gri seviyeler üretmesidir. Ders notlarındaki yöntemler tek "
    f"tek değiştirilerek yapılan kontrollü deneylerde (169 kare) histogram eşitleme, büyük boyutlu "
    f"yumuşatma (Gaussian/kutu 15×15) ve Otsu seçimleri doğrulanmış; 4/8-komşuluk ve Öklid/D4/D8 uzaklık "
    f"ölçüleri arasında anlamlı fark bulunmamıştır.\"", sty["box"])))

story.append(H1("7. Tekrarlanabilirlik"))
story.append(P(
    "Bütün sayılar kodla üretilmiştir ve aynı veriyle birebir tekrarlanır (yalnızca süreler makineye göre "
    "değişir). Proje kökünde: <font name='DV'>python run_all.py robust</font> (4 çekirdekte ≈ 12 dk), "
    "<font name='DV'>python run_all.py robust_figs</font>, <font name='DV'>python report/make_robust_report.py</font>. "
    "Ders notlarıyla ilişkili deneyler: <font name='DV'>python run_all.py course course_figs</font> ve "
    "<font name='DV'>python -m src.course_alt_check</font> (sonuçlar <i>results/course/</i>). "
    "Kod: <i>src/robust_eval.py</i>, <i>src/robust_figures.py</i>, <i>src/course_eval.py</i>, <i>src/course_figures.py</i>. Sonuç dosyaları <i>results/robust/</i> "
    "klasöründedir: full_eval_per_frame.csv (184 kare × her iki yöntem), full_eval_summary.csv, "
    "paired_tests.csv, cross_validation.csv, cross_validation_summary.csv, grid_all_configs_mae.csv, "
    "robustness_summary.csv, resampled_test_sets_summary.csv. Bootstrap, gürültü ve yeniden örnekleme "
    "seed 11029 ile yapılmıştır."))


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(F, 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawRightString(19.3 * cm, 1.1 * cm, f"Ek rapor – sağlam değerlendirme · sayfa {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                        title="Hücre sayımı – kapsamlı ve sağlam değerlendirme", author="")
doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
print("Yazıldı:", OUT)
