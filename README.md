# TrueRate

Türkçe kullanıcı yorumlarından duygu analizi yapıp bu analize göre ürün ve mekan öneren bir sistem. Yapay Zeka dersi dönem projesi.

Bu depoda şu an projenin **veri seti** kısmı bulunuyor. Model eğitimi ve arayüz bu veri setinin üzerine kurulacak.

## Veri setinin özeti

| | Mekanlar | Ürünler |
|---|---|---|
| Kaynak | Google Maps yorumları (Türkiye, ağırlıklı İstanbul) | Trendyol ürün yorumları |
| Öğe sayısı | 5.611 mekan (şubeler ayrı) | 476 ürün |
| Temiz yorum sayısı | 730.820 | 550.404 |
| Kategori | Restoran, Kafe & Tatlı, Market, Eczane, Sağlık, Diğer | Aksesuar, Giyim, Kozmetik & Kişisel Bakım, Elektronik, Kitap |
| Ek bilgi | Yemek / servis / atmosfer alt puanları, kişi başı harcama, öğün, servis türü | Marka, satıcı, satıcı puanı, yorumdaki fotoğraf sayısı |
| Medyan yorum uzunluğu | 14 kelime | 7 kelime |

Toplamda **1.281.224** etiketli Türkçe yorum var.

### Etiket dağılımı

Etiketler kullanıcının verdiği yıldız puanından türetildi:

| Puan | Etiket |
|---|---|
| 1-2 | `negatif` |
| 3 | `notr` |
| 4-5 | `pozitif` |

| Etiket | Mekan | Ürün | Toplam |
|---|---|---|---|
| pozitif | 561.108 | 527.293 | 1.088.401 |
| negatif | 126.262 | 9.382 | 135.644 |
| notr | 43.450 | 13.729 | 57.179 |

Veri belirgin şekilde dengesiz (yaklaşık %85 pozitif). Model eğitilirken `class_weight`, alt örnekleme (undersampling) ya da makro F1 gibi dengesizliğe duyarlı metrikler kullanılmalı. Sadece doğruluk (accuracy) bakmak yanıltıcı olur.

## Klasör yapısı

```
TrueRate/
├── data/
│   ├── processed/              # temizlenmiş, kullanıma hazır veri
│   │   ├── places.csv
│   │   ├── place_reviews.parquet
│   │   ├── products.csv
│   │   ├── product_reviews.parquet
│   │   └── stats.json          # temizleme adımlarının sayıları ve dağılımlar
│   ├── sample/                 # GitHub'da göz atmak için 500'er satırlık örnekler
│   └── raw/                    # ham veri (depoya eklenmez, script ile indirilir)
├── scripts/
│   ├── download_data.py        # ham veriyi indirir
│   └── build_dataset.py        # temizler ve processed/ klasörünü üretir
├── truerate_data/              # temizleme, etiketleme ve yükleme fonksiyonları
└── requirements.txt
```

## Hızlı başlangıç

Hazır veriyi kullanmak için sadece depoyu klonlamak yeterli:

```bash
git clone https://github.com/betulaydurmuss/TrueRate.git
cd TrueRate
pip install -r requirements.txt
```

```python
from truerate_data.load import load_sentiment, load_places, load_place_reviews

# duygu analizi için iki alan birlikte
train = load_sentiment(split="train")
val = load_sentiment(split="val")
test = load_sentiment(split="test")

# sadece mekan yorumları
mekan_train = load_sentiment(split="train", domain="mekan")

# öneri sistemi için öğe tabloları
places = load_places()
reviews = load_place_reviews()
```

Veriyi sıfırdan üretmek isterseniz:

```bash
python scripts/download_data.py   # ~430 MB ham veri indirir
python scripts/build_dataset.py   # data/processed/ klasörünü yeniden oluşturur
```

Aynı ham veriyle her çalıştırmada aynı sonuç çıkar (`random_state = 42`).

## Tablolar ve kolonlar

### `places.csv` (mekan tablosu)

| Kolon | Açıklama |
|---|---|
| `place_id` | Mekan kimliği (`PL00001` ...). Aynı zincirin farklı şubeleri ayrı kimlik alır. |
| `name` | Mekan adı |
| `category` | Google Maps kategorisi (ör. `Kafe, Kahvaltı restoranı`) |
| `category_group` | Sadeleştirilmiş grup: Restoran, Kafe & Tatlı, Market, Eczane, Sağlık, Diğer |
| `category_types` | Google'ın İngilizce tür listesi |
| `district`, `city` | Mekan adından çıkarılabildiyse ilçe ve şehir (713 mekanda dolu) |
| `google_rating`, `google_review_count` | Google Maps'teki genel puan ve toplam yorum sayısı |
| `n_reviews` | Bu veri setinde temizlik sonrası kalan yorum sayısı |
| `avg_rating` | Veri setindeki yorumların ortalama puanı |
| `positive_ratio`, `negative_ratio` | Pozitif ve negatif yorum oranı |
| `avg_food`, `avg_service`, `avg_atmosphere` | Yemek / servis / atmosfer alt puan ortalamaları (restoran ve kafelerde) |
| `typical_spend` | En sık belirtilen kişi başı harcama aralığı |

### `place_reviews.parquet` (mekan yorumları)

| Kolon | Açıklama |
|---|---|
| `review_id` | Yorum kimliği (`PR0000001` ...) |
| `place_id` | `places.csv` ile bağlantı |
| `text` | Hafif temizlenmiş metin: büyük/küçük harf, noktalama ve emojiler korunur. BERT tabanlı modeller için. |
| `text_clean` | Küçük harfe çevrilmiş (Türkçe kurallarıyla, `I → ı`, `İ → i`), noktalama ve emojileri atılmış metin. TF-IDF, Naive Bayes, SVM, LSTM gibi modeller için. |
| `rating` | Kullanıcı puanı (1-5) |
| `label` | `negatif` / `notr` / `pozitif` |
| `food_rating`, `service_rating`, `atmosphere_rating` | Yorumcu verdiyse alt puanlar (1-5) |
| `service_type`, `meal_type`, `spend_per_person` | İçeride servis / paket, öğün türü, kişi başı harcama |
| `review_date_raw` | Google'daki göreli tarih (ör. `2 yıl önce`) |
| `review_month` | Verinin toplandığı tarihe (24.07.2025) göre hesaplanan yaklaşık yıl-ay |
| `edited` | Yorum sonradan düzenlenmiş mi |
| `n_words` | Kelime sayısı |
| `aspects` | Yorumda geçen konular, `\|` ile ayrılmış: `lezzet`, `servis`, `fiyat`, `ortam`, `temizlik`, `bekleme`, `doktor` |
| `split` | `train` / `val` / `test` |

### `products.csv` (ürün tablosu)

| Kolon | Açıklama |
|---|---|
| `product_id` | Ürün kimliği (`TY` + Trendyol ürün numarası) |
| `name` | Ürün bağlantısından çıkarılan ad (Türkçe karakterler bağlantıda olmadığı için ASCII) |
| `brand` | Marka |
| `category` | Aksesuar, Giyim, Kozmetik & Kişisel Bakım, Elektronik, Kitap |
| `seller`, `seller_rate` | Satıcı ve satıcı puanı (10 üzerinden) |
| `url` | Ürün sayfası |
| `n_reviews`, `avg_rating`, `positive_ratio`, `negative_ratio` | Yorum istatistikleri |
| `first_review`, `last_review` | İlk ve son yorum tarihi |

### `product_reviews.parquet` (ürün yorumları)

`review_id` (`UR0000001` ...), `product_id`, `text`, `text_clean`, `rating`, `label`, `image_count`, `review_date` (YYYY-AA-GG), `n_words`, `aspects` (`kargo`, `kalite`, `fiyat`, `beden`, `gorunum`, `satici`, `kullanim`), `split`.

## Temizleme adımları

1. Unicode NFC normalizasyonu, fazla boşlukların ve satır sonlarının tek boşluğa indirilmesi.
2. Kişisel veri maskeleme: bağlantılar `<URL>`, e-posta adresleri `<EMAIL>`, telefon numaraları `<TEL>` ile değiştirildi.
3. Üçten fazla tekrar eden karakterler ikiye indirildi (`çoooook → çook`).
4. Harf içermeyen yorumlar (sadece emoji, sayı ya da boş) çıkarıldı.
5. Temiz hali 3 karakterden kısa olan yorumlar çıkarıldı.
6. Türkçe olmayan yorumlar çıkarıldı. Türkçe karakter içermeyen ve İngilizce bağlaç/kelime oranı yüksek olan yorumlar İngilizce kabul edildi. Mekanlarda bu sayı yüksek çünkü turistik bölgelerde çok sayıda İngilizce yorum var.
7. Aynı öğeye yazılmış birebir aynı yorumlar tekilleştirildi.
8. Kullanıcı adı kolonu kaldırıldı. Kaynakta zaten maskeliydi (`A** K**`) ve kişileri ayırt etmeye yaramıyordu.

| Adım | Mekan | Ürün |
|---|---|---|
| Ham satır | 838.583 | 582.601 |
| Harfsiz / boş | -30.572 | -316 |
| Çok kısa | -427 | -10 |
| Türkçe değil | -68.108 | -71 |
| Tekrar eden | -8.656 | -31.800 |
| **Kalan** | **730.820** | **550.404** |

## Train / val / test ayrımı

- Oranlar benzersiz metinler üzerinden %80 / %10 / %10, etikete göre tabakalı (stratified). Satır bazında bölümler yaklaşık 1.025.054 / 129.627 / 126.543.
- Birebir aynı metin (ör. `çok güzel`) her zaman aynı bölüme düşer. Böylece eğitimde görülen bir cümle test kümesinde tekrar çıkmaz ve sonuçlar şişmez.
- Ayrım iki alan (mekan + ürün) birlikte yapıldı. `load_sentiment()` ile tek tablo halinde alınabilir.

## Öneri sistemi için notlar

- Kaynaklardaki kullanıcı bilgisi anonim olduğu için kullanıcı-öğe etkileşim matrisi kurulamıyor. Bu yüzden klasik işbirlikçi filtreleme (collaborative filtering) yerine **içerik tabanlı ve duygu ağırlıklı** öneri yapılması öneriliyor.
- Önerilen akış: model her yorum için duygu tahmini yapar, sonuçlar `place_id` / `product_id` bazında toplanır. Mekanlar ve ürünler kategori, ilçe, harcama aralığı gibi filtrelerle süzülüp duygu skoruna göre sıralanır.
- `aspects` kolonu sayesinde "servisi iyi kafeler" ya da "kargosu hızlı elektronik ürünler" gibi konu bazlı sorgular yapılabilir. Mekanlarda bunun için ayrıca yıldızlı alt puanlar da var.
- Az yorumu olan öğelerde ortalamalar güvenilir olmaz. Sıralamada `n_reviews` ile ağırlıklandırma (Bayesçi ortalama gibi) yapılmalı.

## Bilinen sınırlamalar

- Etiketler puandan türetildi. "Yemek harikaydı ama garson çok kabaydı" diyip 4 yıldız veren biri `pozitif` sayılıyor. Puan ile metnin çeliştiği yorumlar az da olsa var.
- `aspects` kolonu anahtar kelime eşleşmesiyle oluşturuldu, elle etiketlenmedi. Yön gösterici olarak kullanılmalı.
- Mekanların büyük kısmı İstanbul'da. İlçe bilgisi sadece mekan adında ilçe ya da semt geçiyorsa dolu.
- Ürün adları bağlantıdan üretildiği için Türkçe karakter içermiyor.
- Yorum metinlerinde kişi adları (ör. doktor isimleri) geçebiliyor. Bunlar maskelenmedi.

## Kaynaklar ve lisans

Veri seti aşağıdaki iki açık veri setinin temizlenip yeniden düzenlenmiş halidir. Sadece eğitim ve araştırma amaçlı kullanılmalıdır, ticari kullanım için uygun değildir.

- **Turkish Google Maps Reviews (838k)**: Koçak, A. (2025). Hugging Face. https://doi.org/10.57967/hf/12322. Kullanım ve atıf koşulları: [LICENSE.md](https://huggingface.co/datasets/opdullah/turkish-google-maps-reviews/blob/main/LICENSE.md). Bu depodaki değişiklikler yukarıdaki temizleme adımlarında listelendi. Kullanılan sürüm 24 Temmuz 2025'te toplanan veridir.
- **Trendyol Turkish Product Reviews**: https://huggingface.co/datasets/Doukan/trendyol-turkish-product-reviews, CC BY-NC 4.0.

Yorumların asıl hakları Google Maps ve Trendyol kullanıcılarına ve platformlara aittir. Veriyi kullanırken KVKK'ya uyulmalı, yorum sahiplerini tespit etmeye yönelik bir işlem yapılmamalıdır.

```bibtex
@dataset{turkish_gmaps_reviews_2025,
  author    = {Koçak, Abdullah},
  title     = {Turkish Google Maps Reviews (838k)},
  year      = {2025},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12322},
  url       = {https://huggingface.co/datasets/opdullah/turkish-google-maps-reviews}
}
```
