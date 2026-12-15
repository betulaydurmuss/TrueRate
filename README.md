# TrueRate

Türkçe kullanıcı yorumlarından duygu analizi yapıp bu analize göre ürün ve mekan öneren bir sistem. Yapay Zeka dersi dönem projesi.

Bu depoda şu an projenin **veri seti** kısmı bulunuyor. Model eğitimi ve arayüz bu veri setinin üzerine kurulacak.

## Veri setinin özeti

Veri seti üç parçadan oluşuyor:

| | Türkiye geneli mekanlar | İstanbul mekanları | Ürünler |
|---|---|---|---|
| Kaynak | Google Maps (15M veri seti) | Google Maps (838k veri seti) | Trendyol |
| Kapsam | **81 il**, 240.359 mekan | İstanbul, 5.611 mekan | 476 ürün, 5 kategori |
| Depodaki yorum | 2.447.936 (dengeli alt küme) | 730.820 | 550.404 |
| Tam temiz yorum | 13.093.261 (yerelde üretilir) | 730.820 | 550.404 |
| Öne çıkan bilgiler | Konum (enlem/boylam, il, ilçe), 13 mekan grubu, kesin tarih | Yemek / servis / atmosfer alt puanları, kişi başı harcama | Marka, satıcı, satıcı puanı |
| Yorum tarihleri | 2010 - Mart 2026 | 2011 - Temmuz 2025 | Aralık 2022 - Aralık 2025 |
| Kısa ad (`domain`) | `mekan_tr` | `mekan` | `urun` |

Duygu analizi için varsayılan eğitim verisi `mekan_tr` + `urun`, toplam **2.625.314** tekil yorum.

### Etiketler

Etiketler kullanıcının verdiği yıldız puanından türetildi:

| Puan | Etiket |
|---|---|
| 1-2 | `negatif` |
| 3 | `notr` |
| 4-5 | `pozitif` |

| Etiket | Türkiye mekan (alt küme) | İstanbul mekan | Ürün |
|---|---|---|---|
| pozitif | 1.693.514 (%69) | 561.108 (%77) | 527.293 (%96) |
| negatif | 556.513 (%23) | 126.262 (%17) | 9.382 (%2) |
| notr | 197.909 (%8) | 43.450 (%6) | 13.729 (%2) |

Ham veride yorumların yaklaşık %79'u pozitif. Türkiye alt kümesinde her mekandan en fazla 20 yorum alındı. Bunların en fazla 8'i negatif, 4'ü nötr, gerisi pozitif seçildi. Bu sayede alt küme ham veriye göre daha dengeli. Yine de veri dengesiz olduğu için model eğitilirken `class_weight` kullanılmalı ve sonuçlar makro F1 ile değerlendirilmeli. Sadece doğruluğa (accuracy) bakmak yanıltıcı olur.

## Mekanlar nerede?

### İllere göre mekan sayısı (Türkiye geneli, 81 il)

İstanbul 33.307 · İzmir 15.060 · Ankara 11.238 · Antalya 11.182 · Bursa 7.592 · Muğla 7.542 · Konya 7.330 · Kayseri 5.615 · Balıkesir 5.229 · Kocaeli 5.195 · Mersin 5.092 · Manisa 4.762 · Tekirdağ 4.565 · Adana 4.024 · Sakarya 3.820 · Denizli 3.818 · Aydın 3.757 · Samsun 3.628 · Hatay 3.617 · Trabzon 3.334 · Çanakkale 3.216 · Gaziantep 3.202 · Şanlıurfa 3.149 · Afyonkarahisar 2.926 · Diyarbakır 2.840 · Edirne 2.833 · Ordu 2.815 · Eskişehir 2.500 · Kahramanmaraş 2.415 · Erzurum 2.194 · Kastamonu 2.102 · Kütahya 2.076 · Sivas 2.068 · Zonguldak 2.066 · Tokat 2.061 · Bolu 2.018 · Yozgat 1.982 · Çorum 1.954 · Mardin 1.921 · Isparta 1.833 · Van 1.744 · Rize 1.719 · Kırklareli 1.708 · Malatya 1.693 · Giresun 1.625 · Nevşehir 1.613 · Elazığ 1.575 · Aksaray 1.544 · Düzce 1.497 · Uşak 1.434 · Adıyaman 1.392 · Burdur 1.385 · Karabük 1.215 · Niğde 1.206 · Bartın 1.195 · Osmaniye 1.145 · Şırnak 1.054 · Amasya 1.037 · Kırşehir 1.036 · Batman 1.035 · Kars 980 · Bitlis 950 · Kırıkkale 937 · Yalova 918 · Bilecik 914 · Sinop 859 · Artvin 829 · Karaman 823 · Ağrı 782 · Erzincan 758 · Bingöl 750 · Muş 723 · Çankırı 692 · Gümüşhane 630 · Hakkâri 581 · Siirt 516 · Kilis 482 · Tunceli 428 · Iğdır 392 · Bayburt 359 · Ardahan 326

### Mekan grupları (Türkiye geneli)

| Grup | Mekan | Tam veride yorum | Örnek türler |
|---|---|---|---|
| Market & Alışveriş | 42.069 | 1.807.629 | Market, bakkal, AVM, kasap, giyim/elektronik mağazası, kitapçı |
| Otomotiv & Ulaşım | 41.031 | 1.135.661 | Benzinlik, oto servis, araba yıkama, taksi/otobüs durağı, otopark |
| Restoran | 40.711 | 4.888.488 | Restoran, kebapçı, balıkçı, dönerci, fast food, pizza, bar |
| Kamu & Hizmet | 39.730 | 674.788 | Noter, postane, banka, belediye, sigorta, avukat, emlakçı, terzi |
| Kafe & Tatlı | 14.400 | 1.065.739 | Kafe, kahveci, pastane, fırın, çay bahçesi |
| Güzellik & Bakım | 12.520 | 558.812 | Kuaför, berber, güzellik salonu |
| Sağlık | 11.820 | 788.908 | Hastane, diş hekimi, klinik, fizik tedavi, laboratuvar |
| Eczane | 9.819 | 86.594 | Eczane |
| Eğitim | 9.045 | 218.821 | Anaokulu, kreş, kütüphane, üniversite, kurs |
| Kültür & Eğlence | 8.019 | 1.256.670 | Park, müze, cami, tarihi yer, spor salonu |
| Veteriner & Evcil Hayvan | 4.624 | 279.426 | Veteriner, pet shop, hayvan barınağı |
| Konaklama | 1.212 | 35.848 | Otel, hostel |
| Diğer | 5.359 | 295.877 | Site, iş merkezi, kategorisi belirtilmemiş yerler |

### Ürün kategorileri

| Kategori | Ürün | Yorum | İçerik |
|---|---|---|---|
| Aksesuar | 99 | 156.335 | Çanta, cüzdan, toka |
| Giyim | 97 | 148.349 | Pantolon, body, korse, jean |
| Kozmetik & Kişisel Bakım | 89 | 94.353 | Güneş kremi, şampuan, parfüm, makyaj |
| Elektronik | 93 | 81.197 | Kulaklık, epilatör, saç düzleştirici, baskül |
| Kitap | 98 | 70.170 | Çocuk etkinlik kitapları, sınav hazırlık kitapları |

## Klasör yapısı

```
TrueRate/
├── data/
│   ├── processed/
│   │   ├── tr_places.csv               # Türkiye geneli mekan kataloğu (81 il)
│   │   ├── tr_place_reviews/           # Türkiye geneli yorumlar, dengeli alt küme (5 parça)
│   │   ├── places.csv                  # İstanbul mekanları (alt puanlı)
│   │   ├── place_reviews.parquet
│   │   ├── products.csv
│   │   ├── product_reviews.parquet
│   │   └── stats.json
│   ├── geo/                            # il ve ilçe sınırları (konumdan il/ilçe bulmak için)
│   ├── sample/                         # GitHub'da göz atmak için 500'er satırlık örnekler
│   ├── raw/                            # ham veri (depoya eklenmez)
│   ├── interim/                        # ara çıktılar (depoya eklenmez)
│   └── full/                           # 13 milyonluk tam veri (depoya eklenmez)
├── scripts/
│   ├── download_data.py
│   ├── build_dataset.py                # İstanbul mekanları + ürünler
│   ├── build_gmaps15m_stage1.py        # 15M dosyasını parça parça temizler
│   ├── build_gmaps15m_stage2.py        # tekilleştirme, kimlik, konum, ayrım, mekan tablosu
│   └── build_gmaps15m_subset.py        # depoya konan dengeli alt küme
├── truerate_data/                      # temizleme, etiketleme, konum ve yükleme fonksiyonları
└── requirements.txt
```

## Hızlı başlangıç

Hazır veriyi kullanmak için depoyu klonlamak yeterli (~350 MB):

```bash
git clone https://github.com/betulaydurmuss/TrueRate.git
cd TrueRate
pip install -r requirements.txt
```

```python
from truerate_data.load import load_sentiment, load_tr_places, load_tr_place_reviews

# duygu analizi: Türkiye mekanları + ürünler
train = load_sentiment(split="train")
val = load_sentiment(split="val")
test = load_sentiment(split="test")

# kaynak seçimi: "mekan_tr", "mekan" (İstanbul), "urun"
sadece_urun = load_sentiment(split="train", sources=("urun",))
hepsi = load_sentiment(split="train", sources=("mekan_tr", "mekan", "urun"))

# öneri sistemi için mekan kataloğu
places = load_tr_places()
ankara_kafeler = places[(places.city == "Ankara") & (places.category_group == "Kafe & Tatlı")]
```

`load_sentiment` aynı metni birden fazla kaynaktan alırsa tek kopyasını tutar (`dedupe=True`).

### Veriyi sıfırdan üretmek

```bash
# İstanbul mekanları + ürünler (~430 MB indirme, ~16 dk)
python scripts/download_data.py
python scripts/build_dataset.py

# Türkiye geneli mekanlar (7,3 GB indirme, ~25 dk, en az 8 GB RAM önerilir)
python scripts/download_data.py --tr
python scripts/build_gmaps15m_stage1.py
python scripts/build_gmaps15m_stage2.py
python scripts/build_gmaps15m_subset.py
```

İkinci aşamadan sonra 13 milyon yorumun tamamı `data/full/tr_place_reviews/` klasörüne yazılır ve `load_tr_place_reviews(full=True)` ile okunabilir. Aynı ham veriyle her çalıştırmada aynı sonuç çıkar (`random_state = 42`).

## Tablolar ve kolonlar

### `tr_places.csv` (Türkiye geneli mekan kataloğu)

| Kolon | Açıklama |
|---|---|
| `place_id` | Mekan kimliği (`GP000001` ...) |
| `name`, `category` | Mekan adı ve Google Maps kategorisi |
| `category_group` | 13 gruptan biri (yukarıdaki tablo) |
| `city`, `district` | İl ve ilçe |
| `lat`, `lng` | Yaklaşık konum (birkaç yüz metre hassasiyetle) |
| `n_reviews` | Tam veride temiz yorum sayısı |
| `avg_rating`, `positive_ratio`, `negative_ratio` | Tüm yorumlardan hesaplanan puan ve oranlar |
| `avg_food`, `avg_service`, `avg_atmosphere` | Alt puan ortalamaları (verildiyse) |
| `first_review`, `last_review` | İlk ve son yorum tarihi |
| `source_place_id` | Google'ın mekan kimliği |

Mekan istatistikleri alt kümeden değil, **13 milyonluk tam veriden** hesaplandı. Yani `avg_rating` ve `positive_ratio` her mekanın gerçek ortalamasıdır.

### `tr_place_reviews/part-*.parquet` (Türkiye geneli yorumlar)

| Kolon | Açıklama |
|---|---|
| `review_id` | Yorum kimliği (`GR00000001` ...) |
| `place_id` | `tr_places.csv` ile bağlantı |
| `text` | Hafif temizlenmiş metin: büyük/küçük harf, noktalama ve emojiler korunur. BERT tabanlı modeller için. |
| `text_clean` | Türkçe kurallarıyla (`I → ı`, `İ → i`) küçük harfe çevrilmiş, noktalaması atılmış metin. TF-IDF, Naive Bayes, SVM, LSTM gibi modeller için. |
| `rating`, `label` | Puan (1-5) ve etiket |
| `food_rating`, `service_rating`, `atmosphere_rating` | Yorumcu verdiyse alt puanlar |
| `service_type`, `meal_type`, `spend_per_person` | İçeride servis / paket, öğün, kişi başı harcama |
| `review_date` | Yorum tarihi (YYYY-AA-GG) |
| `local_guide` | Yorumcu "Yerel Rehber" mi |
| `reviewer_review_count` | Yorumcunun toplam yorum sayısı (güvenilirlik ağırlığı için kullanılabilir) |
| `n_words` | Kelime sayısı |
| `aspects` | Yorumda geçen konular, `\|` ile ayrılmış: `lezzet`, `servis`, `fiyat`, `ortam`, `temizlik`, `bekleme`, `doktor` |
| `split` | `train` / `val` / `test` |

### `places.csv` ve `place_reviews.parquet` (İstanbul mekanları)

Türkiye tablosuyla aynı yapıda. Farkları şunlar:

- Kimlikler `PL00001` ve `PR0000001` biçiminde.
- Konum kolonu yok. `district` sadece mekan adında ilçe ya da semt geçiyorsa dolu.
- Ek kolonlar: `google_rating` ve `google_review_count` (Google'daki genel puan), `typical_spend` (en sık belirtilen kişi başı harcama), `review_date_raw` (göreli tarih, ör. `2 yıl önce`), `review_month` (bu tarihten hesaplanan yaklaşık yıl-ay), `edited` (yorum düzenlenmiş mi).
- Alt puan oranı çok daha yüksek: yorumların yaklaşık %40'ında yemek / servis / atmosfer puanı var. Türkiye verisinde bu oran %6. Restoran ve kafe önerilerinde konu bazlı puanlama için bu tablo daha zengin.

### `products.csv` ve `product_reviews.parquet` (ürünler)

`product_id` (`TY` + Trendyol ürün no), `name` (bağlantıdan üretilen ad, Türkçe karakter içermez), `brand`, `category`, `seller`, `seller_rate`, `url`, `n_reviews`, `avg_rating`, `positive_ratio`, `negative_ratio`, `first_review`, `last_review`.

Yorum tablosu: `review_id` (`UR0000001` ...), `product_id`, `text`, `text_clean`, `rating`, `label`, `image_count`, `review_date`, `n_words`, `aspects` (`kargo`, `kalite`, `fiyat`, `beden`, `gorunum`, `satici`, `kullanim`), `split`.

## Temizleme adımları

1. Unicode NFC normalizasyonu, fazla boşlukların ve satır sonlarının tek boşluğa indirilmesi.
2. Kişisel veri maskeleme: bağlantılar `<URL>`, e-posta adresleri `<EMAIL>`, telefon numaraları `<TEL>` ile değiştirildi.
3. Üçten fazla tekrar eden karakterler ikiye indirildi (`çoooook → çook`).
4. Harf içermeyen yorumlar (sadece emoji, sayı ya da boş) ve puanı olup metni olmayan yorumlar çıkarıldı.
5. Temiz hali 3 karakterden kısa olan yorumlar çıkarıldı.
6. Türkçe olmayan yorumlar çıkarıldı. Türkçe karakter içermeyen ve İngilizce kelime oranı yüksek olan yorumlar İngilizce kabul edildi.
7. Aynı mekana ya da ürüne yazılmış birebir aynı yorumlar tekilleştirildi.
8. Kullanıcı adları kaldırıldı. Trendyol'da adlar zaten maskeliydi, Google verisinde ise yorumcu kimliği yoktu.
9. Türkiye verisinde konumu Türkiye sınırları dışında kalan mekanlar çıkarıldı.

| Adım | Türkiye mekan | İstanbul mekan | Ürün |
|---|---|---|---|
| Ham satır | 15.712.618 | 838.583 | 582.601 |
| Metinsiz / harfsiz | -986.072 | -30.572 | -316 |
| Çok kısa | -15.954 | -427 | -10 |
| Türkçe değil | -861.970 | -68.108 | -71 |
| Tekrar eden | -466.776 | -8.656 | -31.800 |
| Türkiye dışı | -288.585 | - | - |
| **Temiz** | **13.093.261** | **730.820** | **550.404** |
| Depoda | 2.447.936 | 730.820 | 550.404 |

### Konum bilgisi nasıl çıkarıldı?

Google mekan kimliğinin (`0x14cac9007b628be1:...`) ilk kısmı, mekanın bulunduğu S2 hücresini gösterir. Bu hücre çözülerek yaklaşık enlem ve boylam elde edildi. Koordinatlar Türkiye il ve ilçe sınırlarıyla eşleştirildi. Sınırlar geoBoundaries üzerinden OpenStreetMap verisinden alındı. Mekanların yalnızca 26'sının ilçesi bulunamadı.

## Train / val / test ayrımı

- Oranlar %80 / %10 / %10.
- Birebir aynı metin (ör. `çok güzel`) hangi kaynakta geçerse geçsin her zaman aynı bölüme düşer. Kontrol edildi: üç kaynakta birden fazla bölümde yer alan tek bir metin bile yok. Böylece eğitimde görülen bir cümle test kümesinde tekrar çıkmaz.
- İstanbul ve ürün verisinde ayrım etikete göre tabakalı (stratified) yapıldı. Türkiye verisinde yeni metinler, metnin özet değerine (hash) göre bölüme atandı. Önceki verilerde geçen metinler ise oradaki bölümünü korudu.

## Öneri sistemi için notlar

- Kaynaklarda yorumcu kimliği olmadığı için kullanıcı-öğe matrisi kurulamıyor. Bu yüzden işbirlikçi filtreleme (collaborative filtering) yerine **içerik tabanlı ve duygu ağırlıklı** öneri yapılması öneriliyor.
- Önerilen akış: model her yorum için duygu tahmini yapar, sonuçlar `place_id` / `product_id` bazında toplanır. Mekanlar il, ilçe, grup ve konuma göre filtrelenir, ardından duygu skoruna göre sıralanır.
- `lat` / `lng` ile "yakınımdaki en iyi kafeler" gibi mesafeye dayalı öneriler yapılabilir.
- `aspects` kolonu ile "servisi iyi" ya da "kargosu hızlı" gibi konu bazlı sorgular yapılabilir.
- `reviewer_review_count` ve `local_guide`, deneyimli yorumcuların yorumlarına daha fazla ağırlık vermek için kullanılabilir.
- Az yorumu olan mekanlarda ortalamalar güvenilir değil. Mekanların yaklaşık yarısında 8'den az yorum var. Sıralamada Bayesçi ortalama gibi bir düzeltme yapılmalı.

## Bilinen sınırlamalar

- Etiketler puandan türetildi, elle etiketlenmedi. Metni ile puanı çelişen yorumlar az da olsa var.
- `aspects` kolonu anahtar kelime eşleşmesiyle oluşturuldu. Yön gösterici olarak kullanılmalı.
- Türkiye verisinin depodaki hali dengeli bir alt küme. Ham verideki etiket dağılımını yansıtmaz. Gerçek dağılım için tam veri (`full=True`) kullanılmalı.
- İki Google Maps veri seti aynı derleyiciye ait. İstanbul mekanlarının bir kısmı Türkiye verisinde de var. Ortak metinler aynı bölüme düştüğü için sızıntı olmaz, `load_sentiment` tekrar eden metinleri atar.
- Konum birkaç yüz metre sapabilir. İl sınırına yakın mekanlarda il ya da ilçe nadiren yanlış çıkabilir.
- Ürün adları bağlantıdan üretildiği için Türkçe karakter içermiyor.
- Yorum metinlerinde kişi adları (ör. doktor ya da çalışan isimleri) geçebiliyor. Bunlar maskelenmedi.

## Kaynaklar ve lisans

Veri seti aşağıdaki açık veri setlerinin temizlenip yeniden düzenlenmiş halidir. Sadece eğitim ve araştırma amaçlı kullanılmalıdır, ticari kullanım için uygun değildir.

- **Turkish Google Maps Reviews (15M)**: Koçak, A. (2026). Hugging Face. https://doi.org/10.57967/hf/12321. Mart 2026'da toplanan sürüm kullanıldı.
- **Turkish Google Maps Reviews (838k)**: Koçak, A. (2025). Hugging Face. https://doi.org/10.57967/hf/12322. 24 Temmuz 2025'te toplanan sürüm kullanıldı.
- Her iki Google Maps veri setinin kullanım ve atıf koşulları kendi `LICENSE.md` dosyalarında yer alıyor. Bu depodaki değişiklikler yukarıdaki temizleme adımlarında listelendi.
- **Trendyol Turkish Product Reviews**: https://huggingface.co/datasets/Doukan/trendyol-turkish-product-reviews, CC BY-NC 4.0.
- **İl ve ilçe sınırları**: geoBoundaries (TUR ADM1 / ADM2). Kaynağı © OpenStreetMap katkıcıları, ODbL 1.0.

Yorumların asıl hakları Google Maps ve Trendyol kullanıcılarına ve platformlara aittir. Veriyi kullanırken KVKK'ya uyulmalı, yorum sahiplerini tespit etmeye yönelik bir işlem yapılmamalıdır.

```bibtex
@dataset{turkish_google_maps_reviews,
  author    = {Koçak, Abdullah},
  title     = {Turkish Google Maps Reviews},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12321},
  url       = {https://huggingface.co/datasets/opdullah/turkish-google-maps-15M}
}

@dataset{turkish_gmaps_reviews_2025,
  author    = {Koçak, Abdullah},
  title     = {Turkish Google Maps Reviews (838k)},
  year      = {2025},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12322},
  url       = {https://huggingface.co/datasets/opdullah/turkish-google-maps-reviews}
}
```
