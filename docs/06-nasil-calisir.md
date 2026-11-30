# 6. Nasıl çalışır?

## Genel akış

```text
ham metin
  │
  ▼  1. ön bölütleme (pretok)
  │     sözcük · sayı · boşluk · noktalama · URL · e-posta · @kullanıcı · emoji · kesme+ek
  │
  ▼  2. önbellek (L1 iş parçacığına özel → L2 paylaşılan, 128 parça)
  │     önbellekte varsa doğrudan 6'ya
  │
  ▼  3. katlama (alphabet::fold)
  │     Türkçe küçük harf (I→ı, İ→i), ayrışık harf birleşimi (o+◌̈ → ö), bayt aralıkları korunur
  │
  ▼  4. arama (search)
  │     trie ile kök adayları → ek grafiğinde derinlik öncelikli arama → maliyeti en düşük çözüm
  │     sözlükte kök yoksa: bilinmeyen gövde + ek zinciri tahmini
  │
  ▼  5. bağlam sıralaması (rank) — yalnız causal/document profilinde
  │
  ▼  6. kodlama (encoder)
        her parça → sözlük kimliği; tek boşluk sonraki parçaya katılır;
        sözlükte olmayan parça → parça içi BPE → 256 bayt
```

## 1. Sözlük ve kök değişkeleri

Kaynak: `google-research/turkish-morphology` sözlüğü (47 bin satır). Her satırın `morphophonemics` alanındaki işaretler çözülür:

| İşaret | Anlam | Üretilen değişkeler |
|---|---|---|
| `kitap~` | p/t ünlüden önce yumuşar | `kitap` (ünsüzden/sözcük sonundan önce), `kitab` (yalnız ünlüden önce) |
| ad sonu `k`/`ç` | varsayılan yumuşar (`renk` → `reng`) | `K`/`Ç` korunur: `parK`, `saÇ` |
| `buru?n` | `?` önündeki ünlü düşer | `burun`, `burn` |
| `hak"` | son ünsüz ikizleşir | `hak`, `hakk` |
| `sa{t`, `r%l` | yazılı a/o ince uyum tetikler | `saat` (anahtar: ince) |
| `su^` | su sınıfı | iyelikte `-yu`, tamlayanda `-yun` |
| `ABD*e*` | yabancı/kısaltma okunuşu | ek uyumu "e"den |
| `dE` | de-/ye- daralması | `di` (yalnız y'li eklerden önce) |

Her değişke şunları taşır: giriş durumu (ad, sıfat, fiil, özel ad, zamir…), **ses anahtarı**, fiil sınıfı (geniş zaman / ettirgen / edilgen eki), sonraki parçanın ilk sesine kısıt ve önsel maliyet.

## 2. Ses anahtarı

Bir gövdeye gelecek ekin yüzeyini belirleyen her şey tek bayta sığar:

```text
bit 0  kalın ünlü        bit 2  ünlüyle biter       bit 4  zamir n'si etkin
bit 1  yuvarlak ünlü     bit 3  sert ünsüzle biter  bit 6-7 özel sınıf (su, ben/biz, o/bu/şu)
```

Fiillerde ikinci bayt geniş zaman (`Ar/Ir/r`), ettirgen (`DIr/t/Ir/Ar/It/yok`) ve edilgen (`Il/In/n`) sınıfını tutar.

## 3. Ek şablonları ve derlenmiş tablolar

Ekler şablonla tanımlanır: `(y)AcAK`, `DAn`, `lIK`… Başlangıçta her ek × her ses anahtarı için tüm yüzeyler **bir kez** hesaplanır (31.488 yuva). Örnek: `FUT` + "ara" anahtarı → `yacak` (ünsüz/son önünde) ve `yacağ` (ünlü önünde). Çalışma anında hiçbir ses kuralı işletilmez; yalnız tablo okunur. Bu tablolar CPU'da ve GPU'da aynıdır.

## 4. Ek dizilimi grafiği

48 durum, ~810 geçiş. Örnek bir yol:

```text
S_NOUN ─NESS→ S_NOUN ─AGENT_CI→ S_NOUN ─PL→ S_PL ─P1PL→ S_POSS ─ABL→ S_CASE (son)
 göz       lük          çü          ler       imiz         den
```

Sıfır uzunluklu geçiş yoktur: yalın durum, 3. tekil kişi, 2. tekil emir gibi örtük değerler "son durum" olmakla ifade edilir. Bu yüzden karakter tüketmeyen döngü oluşamaz.

## 5. Arama

- **Trie**: Kökler 38 harflik alfabe üzerinde, her düğümde 64 bitlik çocuk maskesi tutan bir trie'dedir. Çocuk indeksi `first + popcount(mask & ((1<<c)-1))` ile tek adımda bulunur.
- **DFS**: Özyinelemesiz, sabit boyutlu çerçeveli yığın. Her adımda: geçiş → (ek, anahtar, sınıf) yuvası → hazır yüzeyler → sözcükle `memcmp`.
- **Kısıtlar**: `kitab` yalnız ünlüyle başlayan ekten önce; olumsuzluğun `m` yüzeyi yalnız `-Iyor`dan önce; `ban` yalnız yönelme ekinden önce.
- **Budama**: maliyet sınırı ve adım bütçesi.

## 6. Puanlama

```text
maliyet = kök önseli + Σ ek önselleri + yüzey cezaları
```

- **Kök önseli**: sözcük türü, büyük harf kanıtı (özel ad küçük yazılırsa ceza), sık kök listesi (`data/sik_kokler.txt`).
- **Ek önselleri**: yaygın çekimler ucuz, nadir yapım ekleri pahalı.
- **Sözlükle doğrulanan türetim**: `seç+im` çözümü, sözlükte `seçim` girdisi olduğu için doğrulanır. Doğrulanan türetim sözlükteki bütün girdiden hiçbir zaman pahalı olmaz, bu yüzden yapı (kök+ek) görünür kalır. Kural yalnız en az iki harfli yapım eklerine ve en az üç harfli köklere uygulanır; fiil yapan türetimlerde ise yalnız sık köklere. Opak sözcükler (`data/opak.txt`: inci, zenci, keklik…) bütün kalır.

## 7. Bağlam sıralaması

Adaylar maliyete göre sıralandıktan sonra, causal/document profilinde özelliklerle yeniden puanlanır:

| Özellik | Örnek |
|---|---|
| Zamir uyumu | **Sen** geldiğ**in**de |
| Tamlayan → iyelik | **Ela'nın** kitab**ı** (P3SG, ACC değil) |
| Cümle sonu yüklem | Her cuma bir öykü **yaz+ar**. |
| Sayı/sıfat + ad | **üç** gül, **genç** yazar |
| Ortaç + ad | **varacağım** köy, **açacak** kişi |
| "bir" + ad | bir **açacak** (alet adı) |
| Tamlayan + 3. iyelik | **defterin** kapağı (GEN) |
| Eylem adı + iyelikli ad | **yeme** alışkanlığı |
| Edilgen eyleyici | ekibin**ce** tarandı |

Ağırlıklar `rank::Weights` içinde, JSON ile değiştirilebilir.

## 8. Bilinmeyen sözcükler

Sözlükte kök yoksa son 18 harf içinde her olası gövde sınırı denenir; gövde en az üç harf ve bir ünlü içermeli, ek zinciri grafikte ve ses uyumunda geçerli olmalıdır. Her ek harf sayısıyla orantılı kanıt ödülü alır: `lunatekten` → `lunatek+ten`. Sonuç `guessed=True` olarak işaretlenir.

## 9. Kodlayıcı

Bkz. [Token sözleşmesi](09-token-sozlesmesi.md). Hız için:

- 128 girdilik ASCII sınıf tablosu ve Türkçe harfler (U+00C0–U+017F) için bayt kalıbı yolu
- iş parçacığına özel L1 + paylaşılan parçalı L2 önbellek (her sözcük süreçte bir kez çözümlenir)
- `rayon` ile belge düzeyinde paralellik, Python'da GIL bırakma
- isteğe bağlı GPU ön-çözümlemesi ([GPU](07-gpu.md))
