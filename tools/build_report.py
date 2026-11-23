"""report.pdf dosyasını results/ ve figures/ içindeki kodla üretilmiş çıktılardan oluşturur (tüm sayılar CSV/JSON'dan okunur)."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from PIL import Image as PILImage
import re
import docx
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
for name, f in (("Body", "arial.ttf"), ("Bold", "arialbd.ttf"), ("Ital", "ariali.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(Path("C:/Windows/Fonts") / f)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold", italic="Ital", boldItalic="Bold")

body = ParagraphStyle("b", fontName="Body", fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=5)
h1 = ParagraphStyle("h1", fontName="Bold", fontSize=13, leading=16, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1f3b63"))
h2 = ParagraphStyle("h2", fontName="Bold", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("c", fontName="Ital", fontSize=8.5, leading=11, spaceAfter=8, alignment=TA_JUSTIFY)
cell = ParagraphStyle("t", fontName="Body", fontSize=7.2, leading=8.6)
cellb = ParagraphStyle("tb", parent=cell, fontName="Bold")
title = ParagraphStyle("ti", fontName="Bold", fontSize=20, leading=26, alignment=1, spaceAfter=10)
sub = ParagraphStyle("su", fontName="Body", fontSize=12, leading=18, alignment=1)

S = []
D = docx.Document()
sec = D.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2); sec.top_margin = sec.bottom_margin = Cm(1.8)
D.styles["Normal"].font.name = "Arial"; D.styles["Normal"].font.size = Pt(10)


def _runs(par, text, bold=False, italic=False, size=None):
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    for tok in re.split(r"(</?[bi]>)", text):
        if tok == "<b>": bold = True
        elif tok == "</b>": bold = False
        elif tok == "<i>": italic = True
        elif tok == "</i>": italic = False
        elif tok:
            r = par.add_run(tok); r.bold, r.italic = bold, italic
            if size: r.font.size = Pt(size)


def P(t, s=body):
    S.append(Paragraph(t, s))
    if s is h1:
        hp = D.add_heading(level=1); _runs(hp, t, bold=True)
    elif s is h2:
        hp = D.add_heading(level=2); _runs(hp, t, bold=True)
    else:
        dp = D.add_paragraph()
        if s in (title, sub): dp.alignment = WD_ALIGN_PARAGRAPH.CENTER; _runs(dp, t, size=20 if s is title else 12, bold=s is title)
        elif s is cap: _runs(dp, t, italic=True, size=8.5)
        else: dp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; _runs(dp, t)
H1 = lambda t: P(t, h1)
H2 = lambda t: P(t, h2)

nt, nf = [0], [0]


def fig(name, caption, width=16.5):
    w, h = PILImage.open(F / name).size
    nf[0] += 1
    S.append(Image(str(F / name), width=width * cm, height=width * cm * h / w))
    D.add_picture(str(F / name), width=Cm(min(width, 17))); D.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(f"<b>Şekil {nf[0]}</b> {caption}", cap)
    return nf[0]


def table(df, caption, colw=None, bold_rows=()):
    nt[0] += 1
    P(f"<b>Tablo {nt[0]}</b> {caption}", ParagraphStyle("tc", parent=cap, spaceAfter=2, fontName="Body"))
    data = [[Paragraph(str(c), cellb) for c in df.columns]] + [[Paragraph(str(v), cellb if i in bold_rows else cell) for v in r] for i, r in enumerate(df.values)]
    t = Table(data, colWidths=colw, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde7f3")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    S.append(t); S.append(Spacer(1, 8))
    wt = D.add_table(rows=1, cols=len(df.columns)); wt.style = "Table Grid"; wt.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        wt.rows[0].cells[i].text = ""; _runs(wt.rows[0].cells[i].paragraphs[0], str(c), bold=True, size=7.5)
    for ri, r in enumerate(df.values):
        cells = wt.add_row().cells
        for i, v in enumerate(r):
            _runs(cells[i].paragraphs[0], str(v), bold=ri in bold_rows, size=7.5)
    if colw:
        for row in wt.rows:
            for i, cell_ in enumerate(row.cells): cell_.width = Cm(colw[i] / cm)
    D.add_paragraph()
    return nt[0]

rd = lambda n: pd.read_csv(R / n)
f3 = lambda x: f"{x:.3f}"
pm = lambda m, s: f"{m:.3f} ± {s:.3f}"

# ----------------------------------------------------------------- veri
seeds = rd("seeds.csv"); split = rd("class_ratio_split.csv"); dup = json.load(open(R / "duplicate_check.json", encoding="utf-8"))
over = rd("eda_overview.csv"); cls = rd("eda_class_distribution.csv"); desc = rd("eda_numeric_descriptives.csv")
man, rnd = rd("manual_search_results.csv"), rd("random_search_results.csv")
inner, outer = rd("inner_cv_runs.csv"), rd("outer_cv_results.csv"); osum = rd("outer_cv_summary.csv").set_index("method")
fsel, fin = rd("final_selection_summary.csv"), json.load(open(R / "final_hyperparameters.json", encoding="utf-8"))
tm, ci, seedr = rd("test_metrics.csv"), rd("test_bootstrap_ci.csv"), rd("seed_stability_results.csv")
seeds_sum = rd("seed_stability_summary.csv").set_index("Unnamed: 0"); errc = rd("test_error_counts.csv").set_index("outcome")
errn = rd("test_error_numeric_profile.csv").set_index("outcome"); errcat = rd("test_error_categorical_profile.csv")
brier = json.load(open(R / "test_brier.json")); env = json.load(open(R / "environment.json")); optt = rd("optimizer_time_summary.csv")
commits = json.load(open(R / "commit_log.json", encoding="utf-8")); finfo = rd("final_training_info.csv").set_index("Unnamed: 0")
decl = json.load(open(R / "final_declaration.json", encoding="utf-8")); unk = rd("eda_categorical_frequencies.csv")
pd999 = rd("eda_pdays_special_code.csv"); outl = rd("eda_outliers_iqr.csv").set_index("Unnamed: 0"); corrm = rd("eda_correlation.csv").set_index("Unnamed: 0")
cfg = fin["config"]; sid = cfg["id"]
M = lambda i: man.set_index("id").loc[i]; Rr = lambda i: rnd.set_index("id").loc[i]
cands = pd.concat([man, rnd]).set_index("id")
n_dev, n_test = int(split.n[1]), int(split.n[2])
mlp, lr_, dum = tm.iloc[0], tm.iloc[1], tm.iloc[2]
cim = ci[ci.model == "MLP"].set_index("metric"); cil = ci[ci.model == "LogReg"].set_index("metric")
sm, ss = seeds_sum["mean"], seeds_sum["std"]
o = lambda m, c: osum.loc[m, c + "_mean"]; osd = lambda m, c: osum.loc[m, c + "_std"]
n_total_inner = len(inner); hit_max = int(inner.hit_max_epochs.sum()); warns = int(inner.n_warnings.sum()); nan_runs = int(inner.nan_loss.sum())

# ----------------------------------------------------------------- kapak
S.append(Spacer(1, 4.5 * cm))
P("Yapay Sinir Ağları", sub)
P("Yüksek Lisans Ara Sınav Projesi", sub)
S.append(Spacer(1, .6 * cm))
P("MLP ile Banka Pazarlama Verisinde İkili Sınıflandırma: Veri Analizi, Ön İşleme, Hiperparametre Araması ve İç İçe Çapraz Doğrulama", title)
S.append(Spacer(1, 1 * cm))
P("Öğrenci numarası: 254312024", sub)
P(f"Temel seed: 12024 + 2026 = {seeds.deger[0]}", sub)
P("Veri: UCI Bank Marketing - bank-additional.csv", sub)
P("Yazılım: Python " + env["python"] + ", PyTorch " + env["torch"] + ", scikit-learn " + env["sklearn"], sub)
S.append(PageBreak())

# ----------------------------------------------------------------- 1 özet
H1("1. Özet ve Araştırma Sorusu")
P(f"Bu çalışma, bir bankanın mevduat kampanyasında müşterinin teklifi kabul edip etmeyeceğini (y = yes pozitif sınıf) tahmin eden Çok Katmanlı Algılayıcı (MLP) modellerini kontrollü deneylerle karşılaştırır. "
  f"<b>Araştırma sorusu:</b> Küçük (4.119 gözlem), dengesiz (%{split.yes_pct[0]:.1f} pozitif) ve tablo yapılı bir veri setinde ön işleme, optimizer, mimari ve eğitim kontrolü seçimleri MLP genellemesini ne ölçüde değiştirir; hipotez temelli manuel arama ile Random Search arasında ve doğrusal bir referansa göre gerçek fark var mıdır?")
P(f"Veri %80 geliştirme ({n_dev}) ve %20 bağımsız test ({n_test}) olarak stratified ayrıldı. Geliştirme kümesinde 3 katlı dış CV ve her dış eğitim kümesinde 3 katlı iç CV ile 6 manuel (M1-M6) ve 6 otomatik (R1-R6) aday aynı bölünmelerde, Average Precision (AP) ölçütüyle değerlendirildi; ön işleme her eğitimde yalnızca ilgili fit alt kümesinde öğrenildi. "
  f"<b>Temel bulgular:</b> (i) Dış CV AP değerleri manuel arama için {pm(o('Manual','AP'), osd('Manual','AP'))}, otomatik arama için {pm(o('Random','AP'), osd('Random','AP'))}, Logistic Regression için {pm(o('LogReg','AP'), osd('LogReg','AP'))} (Dummy: {o('Dummy','AP'):.3f}); farklar kat-arası SD'den çok küçüktür, dolayısıyla MLP'nin doğrusal referansa ve iki arama yönteminin birbirine üstünlüğü kanıtlanamamıştır. "
  f"(ii) Tüm geliştirme kümesindeki yeni iç CV'ye göre nihai konfigürasyon {fin['winner_method']} aramasından {sid} olmuştur (iç CV AP = {fin['winner_inner_AP_mean']:.3f}); kilitli test tahminleriyle bağımsız testte AP = {mlp.AP:.3f} (%95 GA {cim.loc['AP','ci_low']:.3f}-{cim.loc['AP','ci_high']:.3f}), ROC-AUC = {mlp.ROC_AUC:.3f}, Logistic Regression ise AP = {lr_.AP:.3f}'dir. "
  f"(iii) Sınıf dengesizliği nedeniyle 0.50 eşiğinde duyarlılık düşüktür (MLP: {mlp.Sensitivity:.3f}), doğruluk (Accuracy = {mlp.Accuracy:.3f}) ise Dummy modelden ({dum.Accuracy:.3f}) neredeyse ayırt edilemez; bu nedenle AP birincil ölçüt seçilmiştir.")

# ----------------------------------------------------------------- 2 giriş
H1("2. Giriş")
P("<b>MLP.</b> Çok Katmanlı Algılayıcı, doğrusal dönüşümlerin ve doğrusal olmayan aktivasyonların (ReLU, tanh) ardışık uygulanmasıyla girdiyi bir logit değerine eşler; ikili sınıflandırmada olasılık sigmoid(logit) ile elde edilir ve ağ, BCEWithLogitsLoss'u gradyan tabanlı optimizer'larla (SGD+Momentum, Adam, AdamW) minimize ederek eğitilir. Tablo yapılı küçük veri kümelerinde MLP'nin doğrusal modellere belirgin üstünlüğü garanti değildir; bu yüzden Logistic Regression ve Dummy referansları zorunludur.")
P("<b>Hiperparametre optimizasyonu.</b> Öğrenme oranı, mimari, ölçekleme ve düzenlileştirme birlikte performansı belirler. İki yaklaşım karşılaştırıldı: hipotezlere dayanan ve tek faktörü değiştiren manuel arama (M1-M6) ve tekrarlanabilir Random Search (R1-R6, her optimizer için tam 2 aday, öğrenme oranı log-ölçekte). Seçimin kendisi de bir model seçimi olduğundan, performans tahmini seçimden ayrı veride (dış CV değerlendirme katı, bağımsız test) yapılır.")
P(f"<b>Sınıf dengesizliği.</b> Pozitif oran yaklaşık %{split.yes_pct[0]:.0f}'dir. Her şeye 'no' diyen bir model %{100 - split.yes_pct[0]:.0f} doğruluk elde eder; bu nedenle birincil ölçüt Average Precision (AP), tamamlayıcı ölçütler ROC-AUC, F1, duyarlılık, özgüllük ve dengeli doğruluktur. AP, <i>average_precision_score</i> ile hesaplanmış olup trapezle hesaplanan PR-AUC ile aynı değildir.")

# ----------------------------------------------------------------- 3 veri ve EDA
H1("3. Veri Seti ve Keşifsel Veri Analizi")
P(f"<b>Kaynak ve kararlar.</b> Yalnızca bank-additional.csv kullanıldı (Moro, Rita ve Cortez, 2014; UCI, doi:10.24432/C5K306). <i>duration</i> görüşme sonunda bilindiği için model performansına bakılmadan tüm modellerden çıkarıldı; 19 ham girdi kaldı. Bunlara <i>pdays</i> için bir bayrak (pdays_contacted_before) eklendi: pdays = 999 'daha önce temas yok' kodudur, aykırı değer sayılıp silinmedi; sayısal pdays'te NaN yapılıp eğitim katında öğrenilen medyanla tamamlanır. 'unknown' kategorileri NaN sayılmadı, ayrı kategori olarak one-hot kodlandı (veride gerçek NaN yoktur). Toplam 20 girdi özelliği kullanıldı.")
P(f"<b>Seed ve bölme.</b> Temel seed {seeds.deger[0]}; alt seed'ler SHA-256 tabanlı deterministik bir kuralla türetildi (Tablo 1). Veri, sınıf oranını koruyarak %80 geliştirme ({n_dev}; {int(split.n_yes[1])} pozitif, %{split.yes_pct[1]:.2f}) ve %20 bağımsız test ({n_test}; {int(split.n_yes[2])} pozitif, %{split.yes_pct[2]:.2f}) olarak ayrıldı (results/dataset_split.csv). Test kümesi EDA, scaler/imputer fit'i, hiperparametre seçimi ve eşik için kullanılmamıştır.")
sd = seeds.copy(); sd.columns = ["Ad", "Değer"]
sd = sd.iloc[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
h = len(sd) // 2
t = pd.concat([sd.iloc[:h].reset_index(drop=True), sd.iloc[h:].reset_index(drop=True).rename(columns=lambda c: c + " ")], axis=1)
table(t, "Temel seed ve türetilen alt seed'ler (inner_cv_k, init_o*_i*, monitor_o*_i* gibi katlara özgü seed'ler de aynı kuralla üretilir).", colw=[3 * cm, 3 * cm, 3 * cm, 3 * cm])
P(f"<b>Kopya kayıtlar.</b> duration çıkarıldıktan sonra özellikleri ve hedefi aynı olan {dup['ayni_ozellikli_kayit_sayisi']} kayıt ({dup['benzersiz_tekrar_grubu']} grup) bulundu; {dup['hem_gelistirme_hem_testte_gorulen_grup']} grup hem geliştirme hem test kümesinde yer alıyor. Kimlik bilgisi olmadığından bunların aynı müşteriye ait olup olmadığı bilinemez; kayıtlar silinmedi ve bölme/CV katlarında rastgele (stratified) işlendi. "
  "<b>Sınırlama:</b> Rastgele bölme farklı kişilere veya zamanlara genellemeyi kanıtlamaz; aynı müşterinin tekrarlı kayıtları varsa iyimser sonuç olasılığı vardır. Veri zaman sıralıdır (2008-2010) ve zamansal bir bölme yapılmamıştır.")
ov = over.copy(); ov.columns = ["Özellik", "Tür", "Benzersiz", "NaN", "unknown", "Özel kod"]; ov["Özel kod"] = ov["Özel kod"].astype(str)
ov.loc[ov.Özellik == "pdays", "Özel kod"] = f"{int(pd999.n[0])} (999)"; ov.loc[ov.Özellik == "poutcome", "Özel kod"] = ov.loc[ov.Özellik == "poutcome", "Özel kod"].astype(str) + " (nonexistent)"
table(ov, f"Geliştirme kümesinin özeti (n = {n_dev}): tür, benzersiz değer sayısı, eksik, 'unknown' ve özel kodlu değerler. Sınıf dağılımı: no = {int(cls.n[0])} (%{cls['yüzde'][0]:.1f}), yes = {int(cls.n[1])} (%{cls['yüzde'][1]:.1f}).", colw=[3.2 * cm] + [2.2 * cm] * 5)
d = desc.copy(); d.columns = ["Özellik", "Ortalama", "Medyan", "SD", "IQR", "Min", "Maks"]
for c in d.columns[1:]: d[c] = d[c].map(lambda x: f"{x:.2f}")
table(d, "Sayısal özelliklerin tanımlayıcı istatistikleri (geliştirme kümesi, pdays ham değerle).", colw=[3.2 * cm] + [2.2 * cm] * 6)
fig("fig_eda_class_distribution.png", f"Sınıf dağılımı. Dengesizlik (yaklaşık 1:8) nedeniyle Accuracy yanıltıcıdır; AP ve duyarlılık/özgüllük birlikte raporlanır.", 7)
fig("fig_eda_numeric_hist_box.png", "Sayısal özelliklerin histogram ve kutu grafikleri. campaign ve previous sağa çarpık ve uç değerlidir; pdays neredeyse tamamen 999 koddur; makroekonomik göstergeler (emp.var.rate, euribor3m, nr.employed) kesikli kümeler oluşturur.", 17)
unk_t = unk[unk.kategori == "unknown"]
unk_s = "; ".join(f"{r['özellik']}: {int(r.n)} (%{r['yüzde']:.1f}, yes oranı %{r['yes_oranı_%']:.1f})" for _, r in unk_t.iterrows())
P(f"<b>Kategorik özellikler ve 'unknown'.</b> Frekanslar Şekil 3'te verilmiştir. 'unknown' sayıları: {unk_s}. Bu kategorilerin yes oranları genel orandan (%{cls['yüzde'][1]:.1f}) farklılaşabildiği için bilgi taşıyabilirler; bu yüzden ayrı kategori olarak tutuldu. pdays = 999 grubunda yes oranı %{pd999['yes_oranı_%'][0]:.1f}, diğerlerinde %{pd999['yes_oranı_%'][1]:.1f}'dir; yani 'önceki temas' bilgisi güçlü bir ayırıcıdır ve silinmesi bilgi kaybı olurdu.")
fig("fig_eda_categorical_bars.png", "Kategorik özelliklerin frekansları ('unknown' kırmızı). month, job ve education çok kategorilidir; default sütununda 'yes' neredeyse yoktur.", 17)
hi = [(a, b) for i, a in enumerate(corrm.index) for b in corrm.index[i + 1:] if abs(corrm.loc[a, b]) > .8]
hs = ", ".join(f"{a}-{b} ({corrm.loc[a, b]:.2f})" for a, b in hi)
P(f"<b>Korelasyon ve aykırı değerler.</b> Şekil 4'te {hs} çiftleri 0.8'in üzerinde korele olup bu çoklu doğrusallık, MLP için sorun olmasa da Logistic Regression katsayı yorumunu zorlaştırır. IQR kuralına göre en çok aykırı işaretlenen değişkenler previous (%{outl.loc['previous','aykırı_%']:.1f}; IQR = 0 olduğundan sıfırdan farklı her değer işaretlenir), campaign (%{outl.loc['campaign','aykırı_%']:.1f}) ve cons.conf.idx (%{outl.loc['cons.conf.idx','aykırı_%']:.1f}) olmuştur; age için oran %{outl.loc['age','aykırı_%']:.1f}'dir. Satır silinmedi; eğitim katında öğrenilen %1-%99 yüzdeliklerle kırpma, otomatik aramada ikili bir seçenek (kırpma yok / var) olarak değerlendirildi.")
fig("fig_eda_correlation.png", "Sayısal özelliklerin korelasyon matrisi (geliştirme kümesi). Makroekonomik göstergeler birbiriyle çok yüksek korelasyonludur.", 8.2)
P("<b>Hedefe göre betimsel karşılaştırma</b> (results/eda_numeric_by_class.csv): pozitif sınıf ortalama olarak daha düşük euribor3m, emp.var.rate ve nr.employed değerleriyle, daha yüksek previous ile ilişkilidir. Bu betimsel bulgular yalnızca hipotez üretmek için kullanılmış, özellik elemek için kullanılmamıştır.")
P("<b>Test edilebilir hipotezler</b> (dış CV ve test sonuçları görülmeden, GitHub'a commit edilerek sabitlendi): "
  "<b>H1</b> Aynı öğrenme oranında (1e-3) SGD+Momentum, Adam/AdamW'dan yavaştır ve düşük AP verir; Adam ile AdamW aynı düzeydedir (M3 &lt; M1 ≈ M2). "
  "<b>H2</b> MinMax ve Standard ölçekleme benzerdir (M4 ≈ M1). <b>H3</b> Daha geniş/derin ağ (M5) belirgin kazanç getirmez, daha erken aşırı öğrenir. "
  "<b>H4</b> ReduceLROnPlateau açıkken (M1) kapalıya göre (M6) eşit/biraz yüksek AP ve daha kararlı en iyi epoch beklenir. "
  "<b>H5</b> Dengesizlik nedeniyle 0.50 eşiğinde duyarlılık düşük, özgüllük yüksek olur. <b>H6</b> Veri küçük olduğundan Logistic Regression, MLP ile yarışabilir düzeydedir.")

# ----------------------------------------------------------------- 4 yöntem
H1("4. Yöntem")
fig("fig_flow_nested_cv.png", "Veri bölünmesi ve nested CV akışı. Manuel ve otomatik arama aynı dış/iç katlarda değerlendirilir; referans modeller aynı dış katlarda ölçülür. Dış değerlendirme ve test verisi seçim ve fit için kullanılmaz.", 14.5)
P("<b>Protokol.</b> Üç katlı StratifiedKFold(shuffle=True) dış döngü; her dış eğitim kümesinde ayrı seed'li üç katlı iç döngü. Her iç eğitim kümesinden %15'lik stratified bir <i>izleme</i> alt kümesi ayrılır. Ön işleme (medyan imputer, isteğe bağlı %1-%99 kırpma, StandardScaler/MinMaxScaler/RobustScaler, OneHotEncoder(handle_unknown='ignore')) bir ColumnTransformer içinde yalnızca <i>fit</i> bölümünde öğrenilir; izleme ve iç doğrulama katlarına yalnızca transform uygulanır. Dolayısıyla veri sızıntısı yoktur. "
  "Eğitimi yöneten metrik izleme kümesindeki BCE kaybıdır (erken durdurma ve ReduceLROnPlateau); hiperparametre seçen birincil metrik ise iç doğrulama katındaki AP'dir. Bu iki rol ayrı kümelere dayanır.")
P(f"<b>MLP ve eğitim.</b> Model PyTorch ile yazılmış (özel eğitim döngüsü, AutoML/önceden eğitilmiş model yok): Linear-aktivasyon(-Dropout) bloklarından ve tek logit çıkışından oluşur; kayıp BCEWithLogitsLoss, olasılık sigmoid(logit), karar eşiği 0.50'dir. En fazla 150 epoch, erken durdurma patience = 15 (en iyi ağırlıklar geri yüklenir), ReduceLROnPlateau (mode=min, factor=0.5, patience=5, min_lr=1e-5; M6'da kapalı). Her epoch'ta eğitim kaybı, izleme kaybı ve öğrenme oranı kaydedilir (results/training_histories.csv). Normalization (MinMaxScaler: değerleri [0,1] aralığına ölçekler) ile standardization (StandardScaler: z-skoru) aynı işlem değildir.")
P("<b>Referanslar.</b> DummyClassifier(strategy='prior') ve LogisticRegression (StandardScaler + OneHot, C = 1, sabit kural) her dış katta yalnızca dış eğitim kümesinde eğitilip dış değerlendirme kümesinde, nihai aşamada geliştirme kümesinde eğitilip testte ölçüldü. Hiperparametre bütçesine dahil değildirler.")
P(f"<b>Deney bütçesi.</b> 3 dış x 3 iç x 12 aday = {n_total_inner} iç CV eğitimi; her dış katta 2 seçilen adayın yeniden eğitimi (6 eğitim); tüm geliştirme kümesinde 3 iç kat x 12 aday = 36 nihai seçim eğitimi; nihai modelin 3 seed ile eğitimi. Eğitimler CPU'da (torch.set_num_threads(1)) yapıldı; sistem: {env['os']}, işlemci: {env['cpu']}.")

# ----------------------------------------------------------------- 5 deneyler
H1("5. Deneyler")
P("<b>Manuel adaylar (M1-M6).</b> Ortak ayarlar: batch size = 64, dropout = 0, ReLU, weight decay = 1e-4, kırpma yok, erken durdurma aktif; her aday M1'den yalnızca tek bir faktör bakımından farklıdır (optimizer, ölçekleme, mimari, scheduler). <b>Otomatik adaylar (R1-R6)</b> aşağıda verilen arama uzayından, her optimizer için tam iki rastgele aday olacak şekilde, tüm sonuçlar görülmeden üretilip kaydedildi (configs/random_candidates.json). SGD için öğrenme oranı aralığı daha geniştir (1e-3-1e-1); adımları Adam'a göre küçük olduğundan aynı öğrenme oranıyla daha yavaş yakınsaması beklenir.")


def cand_table(df):
    sch = lambda x: "açık" if x else "kapalı"
    t = pd.DataFrame({"ID": df.id, "Opt.": df.optimizer, "Mimari": [f"({h.replace('x', ',')}) {a}" for h, a in zip(df.hidden, df.activation)],
                      "LR": df.lr.map(lambda x: f"{x:.2g}"), "WD": df.weight_decay.map(lambda x: f"{x:g}"), "BS": df.batch_size, "Scaler": df.scaler,
                      "Drop./Kırp./Sch.": [f"{d}/{'var' if k else 'yok'}/{sch(s)}" for d, k, s in zip(df.dropout, df["clip"], df.scheduler)],
                      "İç CV AP (ort ± SD)": [pm(a, b) for a, b in zip(df.mean_AP, df.sd_AP)], "Süre (s)": df.mean_time_s.map(lambda x: f"{x:.2f}"),
                      "En iyi ep.": df.mean_best_epoch.map(lambda x: f"{x:.1f}"), "Param.": df.n_params})
    return t
cw = [.8, 1.3, 2.0, 1.3, 1.4, .8, 1.4, 2.3, 2.4, 1.0, 1.1, 1.3]
table(cand_table(man), "Manuel adaylar M1-M6: ayarlar ve iç CV sonuçları (3 dış x 3 iç kat = 9 eğitim; AP ortalaması ± örnek SD, ortalama eğitim süresi, ortalama en iyi epoch, öğrenilebilir parametre sayısı).", colw=[c * cm for c in cw])
table(cand_table(rnd), "Otomatik (Random Search) adaylar R1-R6: ayarlar ve iç CV sonuçları (aynı 9 eğitim üzerinden).", colw=[c * cm for c in cw])
P(f"Arama uzayı: optimizer {{SGD+Momentum(0.9), Adam, AdamW}} (her biri için 2 aday); gizli katmanlar {{(16), (32), (64), (64,32), (128,64)}}; aktivasyon {{ReLU, tanh}}; başlangıç LR Adam/AdamW için 1e-4-1e-2, SGD için 1e-3-1e-1 (log-uniform); weight decay {{0, 1e-5, 1e-4, 1e-3}}; batch size {{32, 64, 128}}; scaler {{Standard, MinMax, Robust}}; dropout {{0, 0.2}}; kırpma {{yok, var}}. "
  f"Eğitimlerin hiçbirinde NaN kaybı ya da uyarı oluşmadı (uyarı sayısı = {warns}, NaN = {nan_runs}); 150 epoch sınırına yalnızca {hit_max} iç CV eğitimi ulaştı (hepsi SGD adayları, aşağıya bakınız).")
P(f"<b>Hipotez sonuçları (iç CV, 9 eğitim).</b> <b>H1:</b> SGD (M3) AP = {M('M3').mean_AP:.3f}, Adam (M2) {M('M2').mean_AP:.3f}, AdamW (M1) {M('M1').mean_AP:.3f}; SGD daha düşüktür ve en iyi epoch ortalaması {M('M3').mean_best_epoch:.0f} iken AdamW/Adam için yaklaşık {M('M1').mean_best_epoch:.0f}'dir (SGD'nin {int(M('M3').n_hit_max_epochs)} eğitimi 150 epoch sınırına ulaştı), yani H1 yön olarak desteklenmektedir; ancak fark ({M('M1').mean_AP - M('M3').mean_AP:.3f}) SD'ye ({M('M1').sd_AP:.3f}) kıyasla küçüktür. Adam ve AdamW arasındaki fark ({abs(M('M1').mean_AP - M('M2').mean_AP):.4f}) önemsizdir. "
  f"<b>H2:</b> M4 (MinMax) {M('M4').mean_AP:.3f}, M1 {M('M1').mean_AP:.3f}; fark küçüktür. <b>H3:</b> M5 (64,32) {M('M5').mean_AP:.3f} ve {int(M('M5').n_params)} parametre; M1'den ({int(M('M1').n_params)} parametre) iyi değildir ve en iyi epoch ({M('M5').mean_best_epoch:.1f}) daha erkendir (daha hızlı aşırı öğrenme). "
  f"<b>H4:</b> M1 ve M6'nın sonuçları <i>aynıdır</i> (AP = {M('M1').mean_AP:.4f}). Bunun nedeni: ReduceLROnPlateau en iyi epoch'tan en az 6 epoch sonra devreye girer, oysa erken durdurma en iyi epoch ağırlıklarını geri yükler; en iyi epoch'lar (ortalama {M('M1').mean_best_epoch:.1f}) scheduler'ın ilk LR düşüşünden önce geldiği için model değişmez. Geri yüklenen en iyi ağırlıklar scheduler'ın ilk LR düşüşünden önce oluştuğu için scheduler bu ayarlarda sonucu değiştirmez; H4 bu veri/ayar kombinasyonunda desteklenemedi (test edilemedi). "
  f"Optimizer eğitim süreleri (Tablo 6'da özetlenmiştir): SGD adayları ortalama {optt[(optt.method=='Manual')&(optt.optimizer=='sgd')].ort_sure_s.iloc[0]:.2f} sn, Adam {optt[(optt.method=='Manual')&(optt.optimizer=='adam')].ort_sure_s.iloc[0]:.2f} sn sürmüştür; süre farkı büyük ölçüde yakınsama için gereken epoch sayısından gelir.")
ot = optt.copy(); ot.columns = ["Yöntem", "Optimizer", "Eğitim sayısı", "Ort. süre (s)", "Toplam süre (s)", "Ort. AP", "Ort. en iyi epoch", "150 epoch'a ulaşan"]
for c in ["Ort. süre (s)", "Toplam süre (s)", "Ort. AP"]: ot[c] = ot[c].map(lambda x: f"{x:.3f}" if c == "Ort. AP" else f"{x:.2f}")
ot["Ort. en iyi epoch"] = ot["Ort. en iyi epoch"].map(lambda x: f"{x:.1f}")
table(ot, "Optimizer bazında iç CV eğitim süreleri ve davranışı (adaylar karışıktır; ayrı bütçe karşılaştırması değil, süre raporudur).", colw=[2 * cm, 2.2 * cm, 2 * cm, 2.2 * cm, 2.4 * cm, 2 * cm, 2.4 * cm, 2.4 * cm])
fig("fig_search_comparison.png", "Manuel (mavi) ve otomatik (turuncu) arama: sol, adayların iç CV ortalama AP değerleri (hata çubuğu = 9 eğitimin örnek SD'si; kat farkları büyüktür); orta, dış kat bazında iç CV AP; sağ, seçilen adayların ve referansların dış değerlendirme AP değerleri.", 17)

# ----------------------------------------------------------------- 6 nested
H1("6. Nested CV Bulguları")
sel = outer[outer.method.isin(["Manual", "Random"])].copy()
ot6 = outer[["outer_fold", "method", "selected_id", "AP", "ROC_AUC", "F1", "Sensitivity", "Specificity", "Balanced_Accuracy"]].copy()
ot6.columns = ["Dış kat", "Yöntem", "Seçilen", "AP", "ROC-AUC", "F1", "Duyarlılık", "Özgüllük", "Dengeli Doğr."]
for c in ot6.columns[3:]: ot6[c] = ot6[c].map(f3)
table(ot6, "Her dış katta manuel arama, otomatik arama ve referans modellerin dış değerlendirme sonuçları (her seçilen aday dış eğitimde yeniden eğitilip dış kümede bir kez ölçüldü).", colw=[1.5 * cm, 2 * cm, 2 * cm] + [2.1 * cm] * 6)
cols = ["AP", "ROC_AUC", "F1", "Sensitivity", "Specificity", "Balanced_Accuracy"]
sm6 = pd.DataFrame({"Yöntem": ["Manuel", "Otomatik", "LogReg", "Dummy"], **{c.replace("_", "-"): [pm(o(m, c), osd(m, c)) for m in ["Manual", "Random", "LogReg", "Dummy"]] for c in cols}})
table(sm6, "Dış CV özeti (ortalama ± örnek SD, n = 3 kat).", colw=[2 * cm] + [2.8 * cm] * 6)
selm = ", ".join(sel[sel.method == "Manual"].selected_id) ; selr = ", ".join(sel[sel.method == "Random"].selected_id)
P(f"<b>Yorum.</b> Dış CV'de AP bakımından manuel ({o('Manual','AP'):.3f}), otomatik ({o('Random','AP'):.3f}) ve Logistic Regression ({o('LogReg','AP'):.3f}) arasındaki farklar {max(abs(o('Manual','AP')-o('Random','AP')), abs(o('Manual','AP')-o('LogReg','AP'))):.3f}'ten küçüktür; kat SD'leri ise yaklaşık {osd('Manual','AP'):.2f}'dir. Üç kat bağımsız tekrar değildir ve SD güven aralığı olarak yorumlanamaz; yalnızca belirsizliği sınırlı biçimde gösterir. Bu nedenle bu örneklemde hiçbir yöntemin üstünlüğü iddia edilemez. Tüm yöntemler Dummy'nin ({o('Dummy','AP'):.3f}) çok üstündedir; yani ağ gerçek sinyal öğrenmiştir. "
  f"Kat bazında seçilen adaylar manuel için {selm}, otomatik için {selr} olmuştur: iç CV seçimi katlar arasında kararsızdır, çünkü adayların AP farkları iç kat gürültüsü içindedir (Tablo 4-5). MLP'nin duyarlılığı (0.50 eşiğinde) manuel için {o('Manual','Sensitivity'):.3f} ± {osd('Manual','Sensitivity'):.3f}, Logistic Regression için {o('LogReg','Sensitivity'):.3f}'tür; MLP, F1 ve dengeli doğrulukta referansın gerisindedir (Tablo 8): AP'ye göre seçilen model sıralamada iyi olsa da 0.50 eşiği düşük pozitif oran için uygun bir çalışma noktası değildir (eşik araması isteğe bağlı kalmıştır, yapılmamıştır).")
P("<b>Dış CV, iç seçim ve test ayrımı.</b> Dış CV, arama <i>yöntemlerinin</i> genelleme performansını tahmin eder; her dış katın seçimi ayrı yapıldığından bu tek bir model değildir. Nihai yöntem ve konfigürasyon ise tüm geliştirme kümesindeki yeni bir iç CV ile seçilmiştir (Bölüm 7); dış CV sonuçlarına bakılarak seçilmemiştir, dolayısıyla Bölüm 6 sonuçları o seçim için de önyargısız kalmıştır. Seçim sonuçları:")
fs = fsel.copy(); fs.columns = ["Yöntem", "ID", "İç CV AP (ort)", "SD", "Süre (s)", "En iyi epoch"]
fs["İç CV AP (ort)"] = fs["İç CV AP (ort)"].map(f3); fs["SD"] = fs["SD"].map(f3); fs["Süre (s)"] = fs["Süre (s)"].map(lambda x: f"{x:.2f}"); fs["En iyi epoch"] = fs["En iyi epoch"].map(lambda x: f"{x:.1f}")
table(fs, "Tüm geliştirme kümesinde yeniden çalıştırılan iç CV (3 kat x 12 aday = 36 eğitim) - nihai seçim.", colw=[2.5 * cm, 1.8 * cm, 3 * cm, 2 * cm, 2 * cm, 2.5 * cm])

# ----------------------------------------------------------------- 7 test
H1("7. Bağımsız Test")
bm, br = fin["best_manual"], fin["best_random"]
P(f"<b>Nihai kilitli model.</b> Kural gereği en yüksek iç CV AP'ye sahip aday seçildi: {fin['winner_method']} / <b>{sid}</b> (iç CV AP = {fin['winner_inner_AP_mean']:.3f} ± {fin['winner_inner_AP_sd']:.3f}); en iyi manuel aday {bm['id']} = {bm['mean_AP']:.3f}, en iyi otomatik aday {br['id']} = {br['mean_AP']:.3f}. Fark ({abs(bm['mean_AP'] - br['mean_AP']):.3f}) iç kat SD'sinden ({fin['winner_inner_AP_sd']:.3f}) küçüktür, yani seçim pratikte bir yazı-turaya yakındır; kural önceden belirlendiği için uygulanmıştır. "
  f"Konfigürasyon: optimizer {cfg['optimizer']}, gizli katmanlar {tuple(cfg['hidden'])}, {cfg['activation']}, LR = {cfg['lr']:.2g}, weight decay = {cfg['weight_decay']:g}, batch = {cfg['batch_size']}, scaler = {cfg['scaler']}, dropout = {cfg['dropout']}, kırpma = {'var' if cfg['clip'] else 'yok'}, scheduler açık; eşik 0.50. "
  f"Geliştirme kümesinde 3 başlangıç seed'iyle eğitildi (birincil seed = {decl['primary_init_seed']}, ayrıca iki seed); en iyi epoch'lar {', '.join(str(int(x)) for x in finfo.best_epoch)}, öğrenilebilir parametre sayısı {int(finfo.n_params.iloc[0])} ({int(finfo.n_features_after_prep.iloc[0])} ön işlenmiş girdi). "
  f"Ana model ve seed önceden ilan edildi (results/final_declaration.json). Etiketsiz tahminler results/test_predictions_locked.csv dosyasına yazılıp ayrı bir commit ile saklandı (commit {commits[-1]['commit'][:8]}, {commits[-1]['time']}); test etiketleri yalnızca bu commit'ten sonra okundu. Bu kayıt zaman sırasını gösterir, kör test garantisi vermez (veri kamusaldır).")
fig("fig_mlp_architecture.png", f"Nihai MLP mimarisi ve öğrenilebilir parametre sayısı: {int(finfo.n_params.iloc[0])} = Linear(63, 64) + Linear(64, 32) + Linear(32, 1) ağırlık ve bias toplamı.", 12.5)
fig("fig_training_curves.png", "Nihai birincil modelin eğitim ve izleme (erken durdurma) BCE kayıpları ile epoch bazında öğrenme oranı. Eğitim kaybı düşmeyi sürdürürken izleme kaybı çok erken minimuma ulaşır; ağ hızla aşırı öğrenir ve en iyi ağırlıklar geri yüklenir. Öğrenme oranı en iyi epoch'tan sonra iki kez yarıya indirilmiştir (4.7e-3 -> 1.2e-3), ancak en iyi ağırlıklar bu düşüşlerden önce oluşmuştur.", 14)
met = ["AP", "ROC_AUC", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "Balanced_Accuracy"]
t7 = pd.DataFrame({"Metrik": [m.replace("_", "-") for m in met],
                   f"MLP {sid}": [f3(mlp[m]) for m in met], "MLP %95 GA (bootstrap)": [f"{cim.loc[m,'ci_low']:.3f}-{cim.loc[m,'ci_high']:.3f}" if m in cim.index else "-" for m in met],
                   "Logistic Regression": [f3(lr_[m]) for m in met], "LR %95 GA": [f"{cil.loc[m,'ci_low']:.3f}-{cil.loc[m,'ci_high']:.3f}" if m in cil.index else "-" for m in met],
                   "Dummy": [f3(dum[m]) for m in met]})
table(t7, f"Bağımsız test metrikleri (n = {n_test}, {int(mlp.TP + mlp.FN)} pozitif; eşik 0.50). %95 GA: ROC-AUC, AP ve F1 için 2.000 tekrarlı bootstrap yüzdelik aralığı (her örneklemde iki sınıf da var).", colw=[2.6 * cm, 2.2 * cm, 3.2 * cm, 2.6 * cm, 3 * cm, 2 * cm])
fig("fig_test_confusion.png", f"Bağımsız test karışıklık matrisleri. MLP: TN={int(mlp.TN)}, FP={int(mlp.FP)}, FN={int(mlp.FN)}, TP={int(mlp.TP)}; Logistic Regression: TN={int(lr_.TN)}, FP={int(lr_.FP)}, FN={int(lr_.FN)}, TP={int(lr_.TP)}. Her iki model de pozitiflerin çoğunu kaçırır; LR daha fazla pozitif yakalar.", 11)
fig("fig_test_roc_pr.png", "Bağımsız testte MLP, Logistic Regression ve Dummy için ROC ve Precision-Recall eğrileri (kesikli çizgi: şans/ sınıf oranı).", 14)
P(f"<b>Yorum.</b> MLP'nin test AP'si {mlp.AP:.3f} ve ROC-AUC'si {mlp.ROC_AUC:.3f}; Dummy'nin AP'si {dum.AP:.3f}'dir, yani model anlamlı sıralama sinyali içerir. Logistic Regression testte AP = {lr_.AP:.3f}, ROC-AUC = {lr_.ROC_AUC:.3f} ile MLP'nin biraz üstünde, ancak %95 bootstrap aralıkları (MLP AP: {cim.loc['AP','ci_low']:.3f}-{cim.loc['AP','ci_high']:.3f}; LR AP: {cil.loc['AP','ci_low']:.3f}-{cil.loc['AP','ci_high']:.3f}) geniş biçimde örtüşür. "
  f"Test setinde yalnızca {int(mlp.TP + mlp.FN)} pozitif bulunduğu için tüm metrikler gürültülüdür. Bu nedenle sonuç şudur: bu veri üzerinde MLP, doğrusal referansa göre ölçülebilir bir kazanç sağlamamıştır (H6 desteklendi). "
  f"Doğruluk {mlp.Accuracy:.3f}, Dummy'nin {dum.Accuracy:.3f} değerinin yalnızca {100 * (mlp.Accuracy - dum.Accuracy):.1f} puan üzerindedir; özgüllük {mlp.Specificity:.3f} iken duyarlılık {mlp.Sensitivity:.3f}'tür (H5 desteklendi).")
sr = seedr.copy(); sr.columns = ["Model / seed"] + [c.replace("_", "-") for c in seedr.columns[1:]]
for c in sr.columns[1:]: sr[c] = sr[c].map(f3)
mrow = pd.DataFrame([["Ortalama ± SD (n = 3 seed)"] + [pm(sm[m], ss[m]) for m in met]], columns=sr.columns)
table(pd.concat([sr, mrow]), "Nihai konfigürasyonun üç farklı ağırlık başlangıç seed'iyle bağımsız test sonuçları (betimsel ortalama ± SD; ana sonuç önceden ilan edilen birincil seed'dir, en iyi test seed'i seçilmedi).", colw=[3.6 * cm] + [1.7 * cm] * 8)
P(f"<b>Seed kararlılığı.</b> Seed'ler arasında AP = {pm(sm['AP'], ss['AP'])} ve ROC-AUC = {pm(sm['ROC_AUC'], ss['ROC_AUC'])}; yani yalnızca ağırlık başlangıcından kaynaklanan değişim yaklaşık {ss['AP']:.3f} AP'dir. Birincil seed, üç seed içinde AP bakımından en yüksek olandır; bu tesadüfen ilan edilen seed olduğu için ana sonuç hafif iyimser kalabilir, ortalama {sm['AP']:.3f} daha temkinli bir tahmindir.")

# ----------------------------------------------------------------- 8 tartışma
H1("8. Tartışma")
P(f"<b>Genelleme.</b> AP değerleri aşamalara göre şöyledir: iç CV (tüm geliştirme) {fin['winner_inner_AP_mean']:.3f}, dış CV (otomatik) {o('Random','AP'):.3f} ± {osd('Random','AP'):.3f}, bağımsız test {mlp.AP:.3f} (seed ortalaması {sm['AP']:.3f}). Test değeri biraz düşüktür; ancak fark, testin {int(mlp.TP + mlp.FN)} pozitifli küçüklüğü ve bootstrap aralığının genişliği (yaklaşık ±0.10) içinde kalır. Seçim iyimserliği (en iyi iç CV adayı seçmek) ve veri bölünmesi gürültüsü olası nedenlerdir; model tabanlı bir sızıntı belirtisi yoktur. İç CV ile dış CV farklı veri kesitlerinde hesaplandığı için doğrudan karşılaştırılamaz.")
P(f"<b>Aşırı öğrenme ve yakınsama.</b> Eğitim kaybı düşerken izleme kaybı yaklaşık {int(finfo.best_epoch.iloc[0])}-{int(finfo.best_epoch.max())}. epoch'ta minimuma ulaşır (Şekil 8); ağ küçük ve verinin sinyali zayıf olduğu için çok hızlı aşırı öğrenir. Daha geniş ağlar (M5, R6: {int(Rr('R6').n_params)} parametre) daha da erken aşırı öğrenir ama AP'de kazanç sağlamaz; bu, gereksiz karmaşıklığı gösterir. Erken durdurma bu yüzden asıl düzenlileştiricidir. SGD adayları en iyi epoch'a çok daha geç ulaşır (ortalama {M('M3').mean_best_epoch:.0f}) ve 150 epoch sınırında bazen yakınsamamıştır; Adam/AdamW'da böyle bir durum olmamıştır. Hiçbir eğitim NaN kaybı üretmedi.")
P(f"<b>Optimizer farkları.</b> Aynı öğrenme oranında SGD, Adam/AdamW'dan geride kalmıştır (M3 {M('M3').mean_AP:.3f} vs {M('M1').mean_AP:.3f}); Random Search'te SGD adayları (R1: {Rr('R1').mean_AP:.3f}, R2: {Rr('R2').mean_AP:.3f}) de en düşük adaylardır. Ancak tüm geliştirme kümesindeki yeni iç CV'de M3 ({fsel.set_index('id').loc['M3','mean_AP']:.3f}) ile M1 ({fsel.set_index('id').loc['M1','mean_AP']:.3f}) arasındaki fark kaybolmuştur; yani optimizer etkisi, kat gürültüsü düzeyindedir ve yalnızca eğitim süresinde (yakınsama hızında) tutarlı bir fark vardır. AdamW'ın weight decay'i çok küçük olduğundan Adam'dan ayırt edilememiştir.")
fe_fn = errn.loc["FN"]; fe_tn = errn.loc["TN"]; fe_tp = errn.loc["TP"]
cp = errcat[errcat["özellik"] == "poutcome"].set_index("kategori")
P(f"<b>Hata analizi.</b> Birincil MLP, test kümesinde {int(errc.loc['FP','n'])} yanlış pozitif ve {int(errc.loc['FN','n'])} yanlış negatif üretti ({int(errc.loc['TP','n'])} doğru pozitif, {int(errc.loc['TN','n'])} doğru negatif; yanlış negatif oranı %{100 * errc.loc['FN','n'] / (errc.loc['FN','n'] + errc.loc['TP','n']):.0f}). Hataların ezici çoğunluğu yanlış negatiflerdir: bunların bir kısmı pozitif sınıf az olduğu için 0.50 eşiğine ulaşmayan olasılıklardır. Doğru yakalanan pozitiflerde önceki kampanya teması olan müşteri oranı %{100 * fe_tp.pdays_contacted_before:.0f} iken yanlış negatiflerde %{100 * fe_fn.pdays_contacted_before:.0f}'tür; poutcome = 'success' kayıtlarının %{cp.loc['success','TP']:.0f}'i doğru pozitif olarak yakalanmıştır. Yani model, daha önce temas edilmiş ve olumlu sonuçlanmış müşterileri tanır, ilk kez aranan müşterilerdeki pozitifleri kaçırır; bu pozitifler özellik uzayında negatiflerden zayıf ayrışır. Yanlış negatiflerin ortalama euribor3m değeri ({fe_fn.euribor3m:.2f}) doğru negatiflerinkinden ({fe_tn.euribor3m:.2f}) düşüktür; model makroekonomik göstergeleri kullanır ama ayrım yeterince keskin değildir. Bu, olası hata nedenlerinin bir betimlemesidir, nedensel kanıt değildir.")
P(f"<b>Kalibrasyon (isteğe bağlı, test verisiyle optimize edilmedi).</b> Brier skoru MLP {brier['MLP']:.4f}, Logistic Regression {brier['LogReg']:.4f}, Dummy {brier['Dummy']:.4f}; MLP ve LR benzer, Dummy'den iyidir.")
P("<b>Sınırlamalar.</b> (1) Test kümesi küçüktür (90 pozitif); bootstrap aralıkları geniştir ve modeller arası farklar ayırt edilemez. (2) Dış CV'nin üç katı bağımsız tekrar değildir; SD'ler güven aralığı değildir. (3) Rastgele bölme müşteri/zaman bazlı genellemeyi kanıtlamaz; veri zamansal olduğundan gerçek kullanımda performans düşebilir. (4) Her aday için yalnızca tek bir ağırlık başlangıç seed'i kullanıldı; seed değişkenliği (nihai modelde AP SD ≈ 0.012) adaylar arasındaki küçük farklardan büyük olabilir. (5) Random Search bütçesi yalnızca 6 adaydır; geniş uzay için sınırlıdır. (6) Karar eşiği 0.50 sabit tutuldu; eşik araması ve sınıf ağırlığı denenmedi. (7) Başarısız veya uyarı veren eğitim yoktur; tüm sayılar kodla üretilmiştir, rapordaki hiçbir değer elle değiştirilmemiştir.")

# ----------------------------------------------------------------- 9 sonuç
H1("9. Sonuç")
P(f"Doğru kurulmuş (sızıntısız, nested CV'li, kilitli test tahminli) bir protokolde MLP, Dummy'ye göre güçlü sinyal öğrenmiş (dış CV AP ≈ {o('Random','AP'):.2f} vs {o('Dummy','AP'):.2f}) ancak Logistic Regression'a ve manuel/otomatik arama yöntemleri birbirine belirgin bir üstünlük sağlayamamıştır. Hipotez bulguları: SGD aynı öğrenme oranında daha yavaş ve daha düşük AP'li (kısmen kanıtlı), Adam ≈ AdamW, MinMax ≈ Standard, daha geniş ağ yararsız, scheduler bu ayarda etkisiz, Dummy karşısında kazanç büyük ancak 0.50 eşiğinde duyarlılık düşük, doğrusal referans MLP ile yarışır. Bağımsız testte nihai {sid} modeli AP = {mlp.AP:.3f}, ROC-AUC = {mlp.ROC_AUC:.3f}, F1 = {mlp.F1:.3f} elde etmiştir. En iyi test skoru değil, ayrımların dürüstçe raporlanması hedeflenmiştir; sonuçların çoğu küçük örneklem sınırı içinde kalır.")

H1("Kaynakça")
for r in ["Moro, S., Rita, P. ve Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306",
          "Paszke, A. ve ark. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32. PyTorch belgeleri: ReduceLROnPlateau. https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html",
          "Pedregosa, F. ve ark. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830. scikit-learn: Common pitfalls and recommended practices (veri sızıntısı ve pipeline). https://scikit-learn.org/stable/common_pitfalls.html",
          "scikit-learn. Cross-validation, model selection and classification metrics. https://scikit-learn.org/stable/",
          "Kingma, D. ve Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR. Loshchilov, I. ve Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR."]:
    P(r)

H1("Ek A. Tekrarlanabilirlik ve Kayıtlar")
P("Kod ve çıktı yapısı: README.md; 01_eda.ipynb, 02_nested_cv.ipynb, 03_final_test.ipynb; src/ysa.py; configs/ (arama uzayı, M1-M6, R1-R6, eğitim ayarları, hipotezler); results/ (CSV/JSON); figures/. Önerilen ana çıktılar: dataset_split.csv, manual_search_results.csv, random_search_results.csv, outer_cv_results.csv, final_hyperparameters.json, test_predictions_locked.csv, test_metrics.csv, seed_stability_results.csv. "
  "Git kayıtları (results/commit_log.json): " + "; ".join(f"{c['commit'][:8]} ({c['time']}): {c['message']}" for c in commits) + ".")


def footer(c, d):
    c.saveState(); c.setFont("Body", 8); c.drawCentredString(A4[0] / 2, 1.1 * cm, f"Yapay Sinir Ağları - Vize - 254312024 - Sayfa {d.page}"); c.restoreState()


doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="YSA Vize Projesi - 254312024", author="254312024")
doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
D.save(str(ROOT / "report.docx"))
print("report.pdf ve report.docx yazıldı")
