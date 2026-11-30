# 9. Token sözleşmesi

Kökten'in model tokenları şu kurallara uyar (plan 04, bileşen 7):

1. **Her kimliğin sabit bir bayt yüzeyi vardır.** `decode(encode(x)) == x` her girdi için bayt bayt doğrudur. Boşluk, büyük harf ya da kesme bilgisi dışarıdan verilmez.
2. **Biçimbirim sınırları kesindir.** Bir kök ya da ek parçası sözlükte yoksa yalnız kendi sınırları içinde BPE'ye, en son 256 bayt kimliğine iner. İki ek hiçbir zaman tek tokena birleştirilmez.
3. **Ø biçimbirimler token üretmez.** Yalın durum, 3. tekil kişi, 2. tekil emir görünmez.
4. **Bağlantı sesi sağdaki eke aittir.** `araba+yı`, `ev+i+nde`, `o+nlar`, `araba+sı+yla`.
5. **Yumuşama yazıldığı parçadadır.** `kitab+ım`, `yaz+acağ+ım`, `gel+diğ+im`.
6. **Tek boşluk sonraki parçaya katılır**: `" kitap"`. Fazladan boşluklar, satır sonları ve sekmeler ayrı tokenlardır (`"  "`, `"\n\n"`, `"\t"`).
7. **Rakamlar tek tek**: `" 2" "0" "2" "4"`.
8. **Kesme kendi tokenıdır**: `"Ankara" "’" "ya"` (düz ve kıvrık kesme korunur).
9. **Kontrol kimlikleri ayrı ad alanındadır**: `<pad>=0 <unk>=1 <s>=2 </s>=3 <mask>=4 <sep>=5 <cls>=6 <|endoftext|>=7`, `<extra_0..7>`. Metinde `<s>` yazısı geçerse harf harf kodlanır; kontrol kimliği üretilmez. `decode` kontrol kimliklerini atlar.
10. **Her kimliğin bayt aralığı vardır** (`offsets`); aralıkların birleşimi tüm metni tam bir kez örter.

## Örnek

```text
"Gözlükçülerimizden biri, Ankara’ya 2024'te gelmeyebilirdi."

"Göz" "lük" "çü" "ler" "imiz" "den" " bir" "i" "," " Ankara" "’" "ya"
" 2" "0" "2" "4" "'" "te" " gel" "me" "yebil" "ir" "di" "."
```

## Bağlam profili ve tutarlılık

`stable` profilinde aynı sözcük her zaman aynı tokenlara bölünür (önbellek ve GPU için ideal). `causal` profilinde bölüm yalnız sol bağlama göre değişebilir (`geldiğinde` → `diğ·in·de` / `diğ·i·nde`); eğitim ve üretimde aynı profil kullanılmalıdır.
