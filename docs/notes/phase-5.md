---
title: Phase 5 – WindowDataset, mintavétel és az adatút mérése
tags: [szakdolgozat, hft, phase-5, data-path, adr-0005]
branch: refactor/phase-5-windows
updated: 2026-12-14
---

# Phase 5 – WindowDataset, mintavétel és az adatút mérése

> [!info] Státusz (2026-12-15)
> - **Kész:**
>   - a `WindowDataset` (érvényes pontok, mintavétel, batch-olvasás, z-score);
>   - a config-szekciók modularizálása és a cache-ek újraépítése;
>   - a két adatút-benchmark (`bench-data`, `bench-chunks`);
>   - a chunkolt preload a tanításhoz (ADR 0005 A8);
>   - a többszálas batch-előállítás és a mérése, `hft bench-threads` (A9);
>   - a szálas mérés (`20261214T163504Z-576a6f`): rossz skálázódás, a GIL a korlát;
>   - a soronkénti normalizálás chunk-betöltéskor (A10): bitre ugyanazok a minták, kb. 12× gyorsabb;
>   - négy validity review (2026-12-13: C, 2026-12-14: D és E, 2026-12-15: F);
>   - az A10 utáni szálas mérés `W` = 1500-zal (`20261214T232441Z-b26595`): a szálak skálázódnak, 4 szálon ~3×.
> - **Lezárva:** a PR #7 mergelve 2026-12-15-én (`ac522df`); a D1 és a D3 kész, a D4 és a D14 a phase 7-ben folytatódik.
> - **Következik:** a phase 6 (modellek, baseline-ok, ablak-időmérés `W` = 1500-zal), a tervével kezdve.
> - **Eldöntve 2026-12-15:** 4 szál, `queue_depth` 8 a configban (`dataset.threads`, `dataset.queue_depth`), a phase 6 induló értékeként (decision 32).
> - **Eldöntve 2026-12-14:** `W` = 1500 (5 perc) az ablációra (decision 20, ADR 0002 A20); a valós config is 1500.
> - **Későbbi méréstől függ:** a batch size (phase 6).

---

## 1. Mit old meg a phase 5?

A phase 3 és 4 cache-eiből (feature-ök és labelek) **tanítható mintákat** állít elő. Közben nem ír ki új adatmásolatot.

Követelmények:
- Memóriahatékony olvasás. A feature cache kb. 45 GiB, ez nem fér be a 24 GB RAM-ba.
- Idősoros ablakok, amelyek nem lépnek át adathiányon, segmenthatáron vagy naphatáron (D3).
- Konfigurálható input-reprezentáció és segédoszlopok (ablation, ADR 0002 B10).
- Futásidejű, kauzális normalizáció (D1).
- Reprodukálható mintavétel és shuffle (seedből).
- A test split védelme (D4), embargó.
- float64 köztes számítás, float32 kimenet.
- Mérés az optimalizálás előtt: semmi nem gyorsul „érzésre”.

A phase 5-ben **nincs modell és nincs torch**: az adatút önállóan fut és önállóan mérhető.

---

## 2. Hol van a pipeline-ban?

```mermaid
flowchart LR
    I[Ingest<br/>per-message store] --> F[features<br/>200 ms grid cache<br/>+ napi statisztikák]
    F --> FR[feature_report<br/>σ floor evidencia]
    F --> LR[label_report]
    F --> L[labels<br/>10 perc, 20 bps]
    F --> W[WindowDataset<br/>phase 5]
    L --> W
    W --> P[batch producer<br/>phase 5, A9]
    P --> T[DeepLOB tanítás<br/>phase 6–7]
```

A `WindowDataset` **nem stage, és nem ír cache-t**. Az ablakokat, a reprezentációt és a z-score-t olvasáskor számolja.

Ennek előnyei:
- nincs külön normalizált dataset;
- egy új `W` vagy egy új ablation-kísérlet nem igényel új adatmásolatot;
- a feature cache és a modellezési konfiguráció elválik egymástól.

---

## 3. Bemenet: a cache-ek

Napi fájlok, `.npy` memmapként (egy nap = 432 000 gridpont, 200 ms):

| Fájl | Típus | Méret/nap | Tartalom |
|---|---|---|---|
| `ts.npy` | int64 `[n]` | 3,46 MB | grididő, ns UTC |
| `block.npy` | int32 `[n]` | 1,73 MB | block id; −1 = használhatatlan pont |
| `price.npy` | int32 `[n, 20]` | 34,56 MB | árak **egész tickben** (pontos), `ask_0, bid_0, ask_1, …` |
| `size.npy` | float32 `[n, 20]` | 34,56 MB | méretek BTC-ben |
| `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` | float32 `[n]` | 1,73 MB / oszlop | tárolt aux oszlopok |
| `y.npy` (label cache) | int8 `[n]` | 0,43 MB | DOWN 0, FLAT 1, UP 2, érvénytelen −1 |

Egy nap kb. **74,8 MB** az E0 inputhoz, és kb. **80 MB** a maximális inputhoz.

A 10 ask és 10 bid szint ára és mérete 40 level-oszlopot ad. A `mid_return`, `obi_l1` és `obi_l10` nincs eltárolva: olvasáskor számoljuk őket.

---

## 4. A WindowDataset

### 4.1 Érvényes döntési pont

Egy nap `j` sora akkor érvényes, ha mind a négy feltétel teljesül:
1. `block[j] ≥ 0`;
2. a `j−W+1 … j` ablak **egy összefüggő blockban** van (ha egy block id egy kihagyás után újra feltűnik, az új futásnak számít);
3. `j ≥ W`, vagyis az ablak előtti sor is létezik (a `mid_return` miatt kell); az edge rule ezt is ugyanabba a blockba teszi;
4. `y[j] ≠ −1`, vagyis a horizont is a blockon és a napon belül marad.

Az ablak tehát soha nem lép át adathiányon, segmenthatáron (Bybit-újraindulás) vagy UTC naphatáron (decision 6).

> [!note] Az érvényes pontok halmaza nem függ a reprezentációtól
> Minden ablation-kísérlet **ugyanazokat a mintákat** látja (decision 22). Két kísérlet különbsége így csak a beállítás különbségéből jöhet.

### 4.2 Ablakhossz

| | `W` = 100 | `W` = 1500 |
|---|---|---|
| Előzmény (200 ms grid) | 20 s | 5 perc |
| Level input | 100 × 40 | 1500 × 40 |
| float32 level-adat mintánként | 16 KB | 240 KB |
| Érvényes pontok aránya (train) | 99,97 % | 99,56 % |

- A `W` config érték; a kód mindkettővel tesztelve van.
- Az ablation `W`-je 2026-12-14 óta 1500 (decision 20). Ez modellezési választás, nem architekturális: W változtatása se a cache-t, se a sorszintű előfeldolgozást nem érinti (ADR 0005 A10, F).
- A célváltozó (10 perces horizont, 20 bps küszöb, 3 osztály) független a `W`-től: az egyik az előrejelzés távja, a másik a modell által látott múlt.

### 4.3 Batch-interfész

```python
Batch(
    level,  # float32 [B, W, 40]  rétegenként [ask_p, ask_s, bid_p, bid_s]
    aux,    # float32 [B, W, K]   a bekapcsolt aux oszlopok, séma-sorrendben
    y,      # int64   [B]
    ts,     # int64   [B]         a döntés ideje, ts[j] (D14)
    day,    # int32   [B]
)
```

`B = 1024`, `W = 1500` és hat aux oszlop esetén: `level` `[1024, 1500, 40]`, `aux` `[1024, 1500, 6]` (kb. 283 MB).

A `read(day_idx, rows)` **batchenként** dolgozik, nem mintánként. A memmapből (referencia) a batch napjain megy végig, és minden minta ablakát normalizálja; egy betöltött chunkból csak kimásolja az ablakokat, mert a sorok már egyszer normalizálva vannak (A10). Mindkét út ugyanazt a sorfüggvényt (`_normalise_rows`) használja.

Két esetben hibát dob:
- ha nem érvényes döntési pontot kérnek tőle, mert különben egy hívó, amely maga állítja össze a sorokat, át tudna olvasni egy lyukon;
- ha egy érvényes ablakban nem véges érték van (a chunk útján már betöltéskor).

### 4.4 Ellenőrzések építéskor

- A warm-up split mintaként nem olvasható, csak statisztikát ad.
- A test split csak `allow_test=True`-val olvasható. Egy AST-teszt kikényszeríti, hogy ezt csak a phase-7 `hft eval --final` adhassa meg.
- A label cache-nek ehhez a feature cache-hez kell tartoznia (`_stage.json`). A horizontnak és a küszöbnek egyeznie kell a configgal, ahogy a gridnek is, és naponként a pontok számának és az első `ts`-nek.
- Nulla vagy nem véges level σ esetén az építés leáll (decision 15).
- Azok a napok, amelyeken egy floor aktív, a `floor_bound` listába kerülnek, a run recordhoz.

---

## 5. Reprezentáció és normalizáció

### 5.1 Reprezentációk (ADR 0002 B5–B7)

| Blokk | Lehetőségek |
|---|---|
| Ár | `raw` (ár), `ticks` (`(price − mid) / tick`), `bps` (`(price / mid − 1) · 10⁴`) |
| Méret | `raw` (BTC), `log1p` |
| Aux (modellinput lehet) | `mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` |
| Csak diagnosztika | `update_count`, `book_age_ms`: ezek a Bybit publikálási rezsimjét kódolják (ADR 0002 A16) |

A `raw` is z-score-on megy át, tehát a „raw” nem jelenti, hogy nincs normalizálás.

Az E0 input `raw / raw / aux nélkül`, ez az eredeti DeepLOB. A maximális input `bps / log1p / mind a hat aux`.

Egyetlen függvénykészlet (`hft.features.represent`) számolja a statisztikákat és az olvasáskori értékeket is, így a kettő nem térhet el egymástól.

### 5.2 Kauzális z-score (D1)

A D nap minden értékét a **D−5 … D−1 napok** statisztikáival normalizáljuk. A napi momentumokat a features stage számolja és tárolja, összevonásuk a páronkénti (Chan-féle) formulával történik. A D nap saját adata soha nem kerül bele.

$$
z = \frac{x - \mu_{D-5\ldots D-1}}{\sigma_{D-5\ldots D-1}} \quad\text{(level blokk, fajtánként: egy } \mu,\sigma \text{ minden árra, egy minden méretre)}
$$

$$
z = \frac{x - \mu}{\max(\sigma,\ \sigma_{\text{floor}})} \quad\text{(aux oszlopok, oszloponként)}
$$

A level blokknak nincs floorja: ott σ = 0 csak hibás adatból jöhet, és ilyenkor leáll. Az aux oszlopok jogosan lehetnek közel konstansak, ezért kapnak floort.

### 5.3 σ floorok (ADR 0002 A18/A19, ADR 0005 A4)

| Oszlop | Floor |
|---|---|
| `mid_return` | 5,6 · 10⁻⁶ |
| `obi_l1` | 0,250 |
| `obi_l10` | 0,176 |
| `net_ofi` | 0,088 BTC |
| `absolute_ofi_sum` | 0,078 BTC |
| `net_ofi_deep` | 0,179 BTC |

- Szabály: a legkisebb 5 napos gördülő σ fele a train napokon (feature report `3f7688…`), kerekítve. A kerekítés egyik floort sem mozdítja 0,6 %-nál többel.
- Mind a hat érték mindig a configban van, akkor is, ha a kísérlet nem kapcsolja be mindet.
- Val és test alapján nem módosítjuk őket.
- **Egyetlen train napon sem aktív egyik floor sem.**

### 5.4 Numerikus pontosság

```
tárolt ár:      int32 tick (pontos)
tárolt méret:   float32
köztes számítás: float64
modellinput:    float32 (a cast a legvégén)
```

Az árak tickből számolt különbségei (`ticks`, `bps`) egész félticken mennek, így a mid körüli kis eltérések nem vesznek el a nagy árszintek mellett.

> [!warning] MPS-előfeldolgozás kizárva (ADR 0005 A9)
> Az MPS nem számol float64-ben, és a float32-es előfeldolgozás külön numerikus validálást kívánna. MPS-re csak a kész float32 batch kerül; az MPS csak a modellé.

---

## 6. Mintavétel

### 6.1 Train: stride és offset (decision 19, ADR 0005 A2)

- `train_stride: 5`, vagyis epochonként minden 5. érvényes gridpont, 1 s-os lépésköz.
- Az átfedés így is nagy:
  - `W` = 100 mellett két szomszédos ablak 95 sort oszt meg (95 %);
  - a 10 perces horizontok 1 s eltolással kb. 99,83 %-ban fednek át.

  A minták száma tehát nem a független megfigyelések száma.
- **Az offset ciklusonként egy seedelt permutáció:** minden `stride` hosszú epoch-ciklus (0–4, 5–9, …) minden offsetet pontosan egyszer használ, így a ciklus minden érvényes pontot pontosan egyszer lát.

  ```
  példa, ciklus 0:  epoch 0 → 3,  1 → 0,  2 → 4,  3 → 1,  4 → 2
  ciklus 1:  új permutáció
  ```

  Ha minden epoch függetlenül sorsolna, 5 epoch után a várható lefedettség csak 1 − (4/5)⁵ ≈ 67,2 % lenne. A garancia az egymáshoz igazított ciklusokra szól, nem tetszőleges 5 egymást követő epochra.
- Az offset a **napkezdettől** számolt gridpozícióra vonatkozik (a validity review S2 pontja javította; korábban 1970 óta számolt).

### 6.2 Val, test és backtest

Minden érvényes pont, **időrendben**, stride és shuffle nélkül (decision 19). Ez egy élő rendszert követ, amely 200 ms-onként dönt. A stride 1 itt protokollszabály a kódban, nem config érték.

### 6.3 Méretek (`W` = 100)

| | Pontok |
|---|---|
| Train, összes érvényes pont (452 nap) | kb. 193,6 millió |
| Train, egy epoch (stride 5) | kb. 38,7 millió |
| Val (minden pont) | kb. 25,5 millió |

Ekkora mintaszámnál az adatút sebessége közvetlenül meghatározza, hány tanítást engedhetünk meg. Az ablation kb. 65 tanító run (E0–E8, 5 seed).

---

## 7. Adatszétválasztás és validitás

| Kockázat | Védelem |
|---|---|
| Normalizálás a jövőből | csak D−5 … D−1; teszt: a döntési pont utáni sorok és a későbbi napok nem változtatják meg a mintát |
| Ablak egy lyukon át | érvényes pont definíció; a `read()` hibát dob érvénytelen sorra |
| Test olvasása | `allow_test` guard és AST-teszt |
| Train → val szivárgás | dátum szerinti splitek, 1 nap embargó |
| Label nem a cache sorához tartozik | `_stage.json`, horizont, küszöb, napi pontszám és első `ts` ellenőrzése |

**Embargó-ellenőrzés** (config validálás):

```
embargo_days × 1 nap ≥ (W + stride) × grid + horizon
W = 1500:  (1500 + 5) × 0,2 s + 600 s = 901 s  ≪ 1 nap
```

Ez konzervatív plusz. A valódi garancia az, hogy minden ablak és horizont egy napon belül marad (decision 6).

### Validity review (2026-12-13)

Nem volt look-ahead és kritikus hiba sem. 5 figyelmeztetés és 6 javaslat született, mindegyik javítva vagy dokumentálva, és a reviewer utóellenőrzése **PASS** lett.

| Talált hiba | Megoldás |
|---|---|
| W1 a `read()` bármely sort kiszolgált, lyukon átnyúlót is | hibát dob, tesztekkel |
| W2 az AST guard kijátszható volt | szigorúbb szabály, tesztek minden kerülőútra |
| W3 a benchmark meleg lapokat olvasott újra | diszjunkt szeletek beállításonként |
| W4 a label-feltétel tudja, lesz-e lyuk a következő 10 percben | metrikáknál ártalmatlan, backtestnél kiválasztási look-ahead: **D20**, phase 8 |
| W5 a benchmark val adatot olvasott, és nem rögzítette | `partitions_read` a run recordban |

---

## 8. Config és cache-kulcsok (decision 28, ADR 0005 A1)

**Probléma.** Minden stage cache-kulcsa tartalmazta a teljes `hft/config.py` hash-ét. Így egy új, csak a datasetre vonatkozó config mező is érvénytelenítette volna a feature- és label-cache-eket (kb. 45 GiB, 5–7 perces újraépítés), és ez minden phase-ben megismétlődött volna.

**Megoldás.** Minden config szekció külön modul a `hft/sections/` alatt:

```
src/hft/sections/
├── base.py          # közös validálás, nincs hash-elve
├── features.py
├── labels.py
├── splits.py
├── dataset.py       # phase 5
├── bench_data.py
├── bench_chunks.py
└── …
```

- Egy stage kulcsa csak az általa deklarált szekciók moduljait hash-eli.
- A YAML egységes marad, és a `Config` összefogja a szekciókat.
- Egy új szekció mostantól egyetlen meglévő cache-t sem épít újra.

**Ellenőrzés.**
- Egyszeri újraépítés az új kulcsokkal: run `20261213T121138Z-492587`, 294,5 s.
- A négy stage cache-ének **minden fájlja bájtra azonos** a régivel.
- A régi cache-ek megmaradtak; törlésük a te engedélyedhez kötött.

---

## 9. Első mérés: globális shuffle (`hft bench-data`)

Run `20261213T122541Z-a7bf66` (347 s, provizórikus, mert piszkos fán futott). Csak az adatút, modell nélkül. Apple M4 Pro (8P + 4E mag), 24 GB.

Beállítások:
- `W` 100 és 1500;
- `B` 256 és 1024;
- időrendi és kevert olvasás **ugyanazokon a pontokon**;
- E0 és a maximális input.

| Input | `W` | Sorrend | Minta/s | Adatút-epoch |
|---|---|---|---|---|
| E0 | 100 | időrendi | 99 690 | 0,11 h |
| E0 | 100 | **kevert** | **2 033** | **5,3 h** |
| E0 | 1500 | időrendi | 7 706 | 1,4 h |
| E0 | 1500 | kevert | 810 | 13,2 h |
| max | 100 | kevert | 1 425 | 7,6 h |

(`B` = 1024.) `W` = 100-nál a kevert olvasás 49–54-szer lassabb.

> [!warning] Következtetés
> A globális shuffle ~65 tanító run mellett nem tartható.

---

## 10. Miért lassú? A memmap first-touch

**Első hipotézis (téves).** A sok napi Python-hívás lassít, mert egy kevert batch akár több száz napból áll.

**Célzott mérés:**

| Mérés | E0 | max |
|---|---|---|
| kevert batch, első érintés | 0,53 s | 0,89 s |
| ugyanaz a 20 batch azonnal újra (meleg lapok) | 0,019 s | 0,049 s |
| egy napi hívás költsége | 0,02 ms | 0,04 ms |
| a first-touch batch ideje a `memmap.__getitem__`-ben (cProfile) | 91 % | 93 % |

**Mi történik?**
1. A memmap nem tölti be a fájlt, csak a virtuális címtérbe képezi.
2. Amikor egy még nem rezidens lapot érintünk, page fault keletkezik, és a rendszer beolvassa a lapot a lemezről (Apple Siliconon 16 KB-os lapokban).
3. Egy véletlen ablak minden oszlopfájlban külön lapot érint, így egy kevert batch **több ezer apró, egymás utáni olvasás**.
4. A 45 GiB-os cache nem fér a 24 GB-ba, ezért ezek többsége első érintés.

Meleg lapokkal ugyanez a kód kb. 54 000 minta/s-ot ad.

**Tanulság.** Nem a Python-hívások a szűk keresztmetszet, hanem a lokalitás. Ezért kell a napokat csoportosan memóriában tartani: **chunkolt shuffle**.

---

## 11. Második mérés: chunkolt shuffle (`hft bench-chunks`, ADR 0005 A7)

### 11.1 Ötlet

Epochonként a train napok seedelt permutációját **chunkokra** vágjuk (C nap). A chunk napjait együtt olvassuk, és a mintáikat a chunkon belül keverjük.

| Stratégia | Mit csinál |
|---|---|
| `memmap` | a chunk napjai memmapból; az OS kezeli a lap-cache-t |
| `preload` | a chunk napjai a használat előtt RAM-ba kerülnek (`F_NOCACHE`, így nincs dupla másolat) |
| `prefetch` | mint a preload, de egy háttérszál már a következő chunkot tölti; legfeljebb 2 chunk van a memóriában |

### 11.2 Módszer

- C = 8, 16, 32, 64, 128 nap; `W` = 100, `B` = 1024, stride 5; E0 és max input.
- Beállításonként 3 egymás utáni chunk, így a chunkváltás is mérve van.
- **Azonos minták, azonos sorrend** minden stratégiánál, ezt az `order_sha256` bizonyítja; egy teszt pedig bájtra azonos batcheket ellenőriz.
- **Hidegindítás:** indulás előtt a beállítás összes fájlját kiürítjük a lap-cache-ből (`msync(MS_INVALIDATE)`, sudo nélkül). Kiürítés után a rezidens arány minden beállításnál 0 % volt.
- Minden beállítás külön folyamatban fut, torch nélkül. A szülő 0,25 s-onként méri a memory pressure-t, a swapot, a szabad memóriát és a folyamat footprintjét.
- A falióra az első betöltéstől az utolsó batchig megy, tehát a betöltés és a váltások benne vannak.
- 8 GB-os keret a tartott chunk-adatra. A kód ezt kemény korlátként kezelte (6 beállítás kimaradt), bár célértéknek szántad.

### 11.3 Eredmények

Pilot: `20261213T153456Z-e0dee1` (C = 8). Teljes run: `20261213T161931Z-b26d32` (commit `328c0d3`, tiszta fa), az 1. ismétlés után leállítva.

**Minta/s (adatút-epoch, perc), 1. ismétlés:**

| C | E0 memmap | E0 preload | E0 prefetch | max memmap | max preload | max prefetch |
|---|---|---|---|---|---|---|
| 8 | 83 075 (7,8) | 110 822 (5,8) | 111 219 (5,8) | 42 292 (15,3) | 48 710 (13,2) | 48 742 (13,2) |
| 16 | 80 318 (8,0) | 106 386 (6,1) | 108 044 (5,9) | 41 959 (15,4) | 48 296 (13,4) | 48 074 (13,4) |
| 32 | 74 861 (8,6) | 103 705 (6,2) | 103 762 (6,2) | 40 197 (16,0) | 46 032 (14,0) | 46 312 (13,9) |
| 64 | 68 382 (9,4) | **95 249 (6,8)** | kimaradt | 36 242 (17,8) | **42 442 (15,2)** | kimaradt |
| 128 | 57 543 (11,2) | kimaradt | kimaradt | 30 792 (20,9) | kimaradt | kimaradt |

**Részletek (C = 64):**

| Input | Stratégia | p50 / p99 (ms) | Betöltés / feldolgozás chunkonként (s) | Footprint (GB) | Lemezolvasás (GB) |
|---|---|---|---|---|---|
| E0 | memmap | 10,6 / 159,2 | – / 80,1 | 4,18 | 14,89 |
| E0 | preload | 10,4 / 13,4 | 1,34 / 56,2 | 8,60 | 14,40 |
| max | memmap | 23,7 / 167,8 | – / 151,2 | 4,69 | 16,15 |
| max | preload | 23,6 / 28,2 | 1,55 / 127,6 | 8,50 | 15,42 |

### 11.4 Értelmezés

1. **A chunkolás megoldja a problémát:** E0-nál 5,3 óra helyett 6–9 perc az adatút-epoch.
2. **A preload minden C-nél jobb a memmapnál:** E0-nál 28–39 %-kal, max inputnál 15–17 %-kal.
   - A memmap p99-e 117–202 ms, a preloadé 10–28 ms.
   - C = 128-nál a memmap 10–14 %-kal több bájtot olvas, mint a fájlok mérete: a cache-ből kilökött lapokat újra be kell olvasnia.
3. **A prefetch nem éri meg.** A betöltés a feldolgozás 2–3 %-a (kb. 20 ms/nap, kb. 3,7 GB/s). A prefetch ezt elrejti, de csak 0–1,6 %-ot nyer, dupla memóriáért.
4. **A sebesség csökken, ha nő a C,** mert egy batch több napból áll (p50: 9,0 ms → 10,4 ms). C = 8 → 64: −14 % (E0), −13 % (max).
5. **A memória nem volt szűk.**
   - A memory pressure mindvégig normál volt, swapout nem volt.
   - A footprint kb. 3,8 GB alap (index: int64 sorszámok kb. 1,5 GB, plusz az epoch pontjai), plusz a tartott chunk.
6. **Megismételhetőség:** a pilot napjain a preload 3 %-on, a memmap 10 %-on belül egyezik; más napokon (2. ismétlés, C = 8) 1 %-on és 6 %-on belül. C > 8-ra csak egy ismétlés van.
7. **CPU:** az adatút egyetlen magot terhel (99 % a `ps` szerint, a 12 magból 1-et).

> [!tip] Miért csak 30–45 %-ot mutatott az Activity Monitor?
> - A „Memory Used” = App Memory + Wired + Compressed. A memmap fájllapjai „Cached Files”-ként szerepelnek, mert a rendszer bármikor eldobhatja őket; ezért tűnt úgy, hogy csökken a RAM.
> - A folyamat valódi foglalása 3,8–8,6 GB volt.
> - Több RAM nem gyorsított volna: a szűk keresztmetszet egyetlen CPU-mag.

---

## 12. Döntés: chunkolt preload, 64 nap (ADR 0005 A8, a decision 29 módosítása)

- Epochonként a train napok seedelt permutációja, **legfeljebb 64 napos chunkokra** vágva.
- **Maradék (döntés, 2026-12-14):** a 64 felső korlát, nem fix méret. A napokat ⌈n / 64⌉ chunkra osztjuk, a lehető legegyenletesebben: 452 nap = **8 chunk, 4 × 57 + 4 × 56 nap**. Elvetve:
  - 7 × 64 + egy 4 napos chunk: az epoch kb. 1 %-a csak 4 napból keveredne;
  - 6 × 64 + egy 68 napos chunk: több memória, mint a döntés.
- **Config kulcs:** `dataset.train_chunk_days: 64`.
  1. A chunk RAM-ba töltődik (`preload`).
  2. Az epoch pontjai (decision 19, az offset változatlan) a chunkon belül keveredve, batchekben mennek.
  3. Utána jön a következő chunk.
- **Prefetch nincs.**
- Val, test és backtest: marad az időrendi olvasás.
- Memória:
  - a chunk kb. 4,8 GB (E0), illetve 5,1 GB (max);
  - a folyamat kb. 8,6 GB;
  - tanításkor ehhez jön a modell. Apple Siliconon a GPU ugyanazt a 24 GB-ot használja (unified memory).
- **Tartalék:** C = 32 (6,4 GB footprint, 6,2 / 14,0 perc), ha a phase-6 mérésnél szűk lesz a memória. Ez akkor újra a te döntésed.

**Elvetett változatok:**

| Változat | Miért nem |
|---|---|
| globális shuffle | 5,3 / 7,6 h epochonként, a lemez a szűk keresztmetszet |
| memmap chunkok | 28–39 % / 15–17 % lassabb, rossz p99, újraolvasás nagy C-nél |
| prefetch | ≤ 1,6 % nyereség dupla memóriáért |
| C = 8 | gyengébb keveredés (8 nap egy batchben) 1–2 perc nyereségért |
| C = 128 | preloaddal nem mérve, a memmap már újraolvas |

> [!question] Modellezési mellékhatás, amit figyelni kell
> Egy batch 64 napból keveredik, nem mind a 452-ből. Mivel a permutáció epochonként új, az epochok során bármely két nap találkozhat. Az, hogy ez hat-e a tanulásra, sebességméréssel nem látszik; a phase-6/7 tanítási görbéken kell figyelni.

**Pontosítás a CLAUDE.md-ben:** az „egyszerre legfeljebb egy nap a memóriában” szabály a store feldolgozására vonatkozik; a tanítás egy 64 napos chunkot tart.

---

## 13. Döntés: párhuzamos és aszinkron batch-előállítás (ADR 0005 A9, decision 32)

**Miért?** A preloadolt chunkból is egyetlen CPU-mag készíti a batcheket. A 12 magból 11 áll.

| Phase | Mit |
|---|---|
| **5** | szálas benchmark **1, 2, 4, 8 szállal**, csak adatút, C = 64 preload, E0 és max |
| **6** | ablak-időmérés **aszinkron előállítással** (korlátos sor, miközben a modell lépése fut), és összehasonlításként anélkül |
| **7** | a trainer ugyanezt a producert használja |

**Elvek:**
- **Szálak, közös memória:** a szálak ugyanazt a betöltött chunkot olvassák, másolás nélkül. Egy szál mindig egy egész batchet állít elő, és a batchek sorrendben jönnek ki.
- **Pontosság:** minden szál ugyanazt a `read()`-et futtatja (float64 belül, float32 kimenet).
- **Determinizmus:** egy batch tartalma csak a pozíciójától függ, így bármely szálszámnál és sormélységnél bájtra azonos, azonos sorrendű batchek jönnek. Ezt teszt ellenőrzi; CPU-n, mert az MPS nem teljesen determinisztikus.
- **Mért mutatók:**
  - phase 5:
    - end-to-end minta/s a betöltésekkel;
    - p50/p95/p99 latencia;
    - a sor kiürülése (starvation);
    - CPU-idő, használt magok;
    - gyorsulás és hatékonyság az 1 szálhoz képest;
    - memória;
  - phase 6-ban ezek mellé: GPU üresjárati idő.
- **Ha rosszul skálázódik:** először a `read()` vektorizálása jön (chunkonként egy gather a napi hívások helyett, bájtra azonos kimenettel), utána újramérés. Multiprocessing csak ha ez is kevés, és akkor új döntésként.
- **Kizárva:** free-threaded Python (marad a sima 3.14), MPS-előfeldolgozás, torch `DataLoader` worker-folyamatokkal.

**A mérés értékei (döntés, 2026-12-14):**

| Paraméter | Érték | Mit jelent |
|---|---|---|
| `threads` | 1, 2, 4, 8 | a szálszámok; az 1-esnek kötelező szerepelnie, mert ehhez mérjük a gyorsulást |
| `inline_reference` | igen, minden ismétlésben | „0 szál”: a batch a hívó szálon készül, pool nélkül, ahogy az A9 előtt; ebből látszik a pool saját költsége |
| `queue_depth` | 16 | hány batch lehet egyszerre készülőben vagy készen; nagyobbnak kell lennie a legnagyobb szálszámnál (lásd lent) |
| `chunks` | 2 | beállításonként 2 chunk, így egy chunkváltás is a mérésben van |
| `repetitions` | 3 | az epoch 0, 1 és 2 chunkjai, más-más napokkal |

Becsült futásidő: 1–1,5 óra.

**Miért nagyobb a `queue_depth`, mint a szálszám?** Amíg a fogyasztó (később a modell) egy batchet feldolgoz, csak `queue_depth − 1` batch készülhet. Ha ez kevesebb a szálszámnál, néhány szál munka nélkül áll. Ezt a reviewer vette észre, és a config ellenőrzi.

**`ThreadPoolExecutor`, korlátos sorral.** A standard library poolja újrahasznosítja a szálakat, a hibát átadja a hívónak, és leállításkor eldobja a még el nem indult feladatokat. A belső sora viszont korlátlan, ezért a producer egyszerre legfeljebb `queue_depth` batchet küld be, és a beküldés sorrendjében adja vissza őket:

```python
pending = deque()
for job in jobs:                      # a chunk batchei, sorrendben
    pending.append(pool.submit(read, *job))
    if len(pending) >= queue_depth:
        yield pending.popleft().result()   # itt vár, ha még nincs kész
while pending:
    yield pending.popleft().result()
```

> [!warning] A starvation az adat-only mérésben nem skálázódási jel
> A phase-5 mérésben a „fogyasztó” azonnal elviszi a batchet, ezért akkor is gyakran talál üres sort, ha a szálak tökéletesen skálázódnak. A reviewer szimulációjában 1/2/4/8 szálon a batchek 100/89/70/55 %-a „éhezett”, miközben a sebesség 1×/2×/4×/7,6× lett. A skálázódást ezért a **minta/s, a gyorsulás és a hatékonyság** mutatja. A starvation a phase 6-ban lesz értelmes, amikor a modell lépése a fogyasztó.

> [!warning] Ismert kockázat: a GIL
> A numpy a nagy műveleteknél elengedi a GIL-t. C = 64-nél viszont egy 1024-es batch kb. 64 napból áll, napi kb. 16 mintával: sok apró művelet, amelyeknek a Python-overheadje a GIL alatt fut. Hogy a szálak skálázódnak-e, azt mérni kell, nem feltételezni.

**Becsült igény:** C = 64-nél egy batch előállítása E0-nál kb. 10 ms, a max inputnál kb. 24 ms.
- Ha a DeepLOB lépése MPS-en ≥ 24 ms, 1 háttérszál mindent elrejt.
- Ha kb. 5 ms, akkor 2–5 szál kell, ha a skálázódás jó.

---

## 14. Megvalósítás (A8, A9)

**Teszt először.** A teszteket a döntésekből írtuk meg a kód előtt (a projekt szabálya). Így a teszt a követelményt rögzíti, nem a kód viselkedését: ha a kód tévedésből 7 × 64 napot adna, és a 4 maradék nap kimaradna, a követelményből írt teszt elbukik, a kódhoz szabott teszt viszont zölden rögzítené a hibát. A teszt először piros, ami bizonyítja, hogy képes elkapni a hibát; utána a kód teszi zölddé.

| Elem | Mit csinál |
|---|---|
| `chunk_plan(n_days, chunk_days, seed, epoch)` | a napok permutációja (seed-tag 4), ⌈n / C⌉ egyenlő chunkra |
| `WindowDataset.train_chunks(epoch)` | az epoch pontjai chunkonként, chunkon belül keverve (seed-tag 5) |
| `WindowDataset.load_chunk(days)` | a chunk napjai RAM-ba, `F_NOCACHE`-szal (`npy.read_npy`); csak olvasható; ellenőrzi, hogy a fájl azonos-e azzal, amiből az index épült |
| `WindowDataset.read(day_idx, rows, data=chunk)` | a betöltött chunkból olvas; a chunkon kívüli napra hibát ad; `data` nélkül a memmapből (eval) |
| `producer.produce(...)` | batchek a poolon, sorrendben, korlátos sorral; a chunk eldobása a következő betöltése előtt; leállítás hibánál és korai kilépésnél |
| `hft bench-threads` | a mérés tracked runként, beállításonként külön folyamatban, hidegindítással |

A betöltött chunk explicit paraméter, nem a dataset belső állapota, így a szálaknak nem kell zár.

**Amit a tesztek bizonyítanak:**
- 452 nap → 8 chunk (4 × 57 + 4 × 56), egy nap sem vész el, és az epoch minden pontja pontosan egyszer szerepel; a decision 19 ciklusa megmarad. Ezt valós adaton is ellenőriztük.
- 0, 1, 2, 4 és 8 szálon, 1, 3 és 16-os sormélységgel bájtra azonos batchek, azonos sorrendben.
- A chunkból olvasott batch bájtra azonos a memmapessel, szintetikus és valós adaton is.
- Egyszerre egy chunk van a memóriában (weakref-teszt).
- Egy szál hibája eljut a hívóhoz, és korai kilépés után nem marad futó szál.
- Egy félbeszakadt vagy hibás run `metrics.json`-ja ezt jelzi (`status`, `settings_done` / `settings_expected`).

Végül 478 gyors és 9 lassú teszt megy át, és a smoke run is sikeres.

## 15. Validity review az A8/A9-re (2026-12-14, ADR 0005 D)

Kritikus hiba nincs. A reviewer megerősítette:
- minden epoch pontosan a saját pontjait használja, egyszer;
- a sorrend reprodukálható, és az új seed-tagek nem ütköznek;
- csak train adat és a warm-up statisztika kerül olvasásra;
- a batchek nem függenek a szálszámtól;
- a pontosság és a kauzális z-score változatlan;
- a CPU-idő minden szálat beszámít (4 szál: 3,99 mag).

| Találat | Javítás |
|---|---|
| W1 a starvation adat-only mérésben nem skálázódási jel | leírás javítva, a logban p99 jelenik meg, a jelentését tesztek rögzítik |
| S1 a betöltött chunk írható volt | csak olvasható |
| S2 egy közben lecserélt fájl csendben elcsúsztatná a sorokat | `load_chunk` ellenőrzi a hosszt és az első `ts`-t |
| S3 az „egy chunk a memóriában” csak számláló volt | weakref-teszt |
| S4 a `partitions_read` nem említette a warm-up statisztikát | mindhárom bench rögzíti |
| S5 egy félbeszakadt run teljesnek látszó `metrics.json`-t hagyott | státusz és darabszám a fájlban |
| S6 a gyorsuláshoz kell az 1 szál; `queue_depth` = szálszám mellett egy szál áll | a config ellenőrzi mindkettőt |
| S7 a `Batch.day` az epoch-terv nézete volt | másolat; a producer dokumentálja, hogy a hívó zárja le |
| S8 a várakozási statisztika jelentése nem volt tesztelve | teszt: a chunkváltás legalább a betöltésig vár |

## 16. A szálas mérés eredménye (run `20261214T163504Z-576a6f`)

30 beállítás, mind sikeres; ismétlésen belül minden beállítás ugyanazokat a mintákat olvasta, ugyanabban a sorrendben.

| Bemenet | inline | 1 szál | 2 szál | 4 szál | 8 szál |
|---|---|---|---|---|---|
| E0 (minta/s) | 95–97 k | 94–98 k | 141–145 k | 138–140 k | 92–93 k |
| max (minta/s) | 43 k | 43–44 k | 64–65 k | 59–61 k | 37–38 k |

- A pool ingyen van; 2 szál ~1,5×, efölött semmi, 8 szálon lassabb, és nő a p99.
- A rep 1 és 2 más napokon 3 %-on belül egyezik.
- **Miért?** Külön processzek ugyanarra a munkára 1,93× és 3,68× (2 és 4), a szálak 1,4× és 1,06×: a GIL a korlát, nem a memória-sávszélesség.
- **De a feltételezett ok nem stimmelt:** egy 57 napos batch csak 20–25 %-kal lassabb egy 1 naposnál `W` = 100-on, `W` = 1500-on egyáltalán nem. A napok mentén vektorizálás tehát alig hozna valamit.
- `W` = 1500-on a szálak skálázódnak (4 szálon 3,4×), ott maga a számítás drága: max bemenettel 3,8 k minta/s szálanként, ~2,8 óra egy epoch adatútja egy szálon.

## 17. Döntés: soronként egyszer normalizálni (ADR 0005 A10)

> [!tip] A lényeg
> Egy sor modellbemenete csak a sortól, a napja statisztikájától és (a `mid_return`-nél) az előző sortól függ. Stride 5 mellett viszont egy sor ~W/5 = 300 ablakban szerepel egy epochban, val-ban 1500-ban. Eddig minden ablak újraszámolta.

- A `load_chunk` a chunk minden sorát **egyszer** kiszámolja (ugyanazok a függvények, float64, a végén float32), a producer szálain, naponként.
- A batch már csak kimásolja az ablakait, egy fancy indexszel.
- A memmapes `read()` változatlan, ez a referencia.
- **Bitre azonos:** 12 golden digest a valós cache-en (E0 és max, `W` 100 és 1500, chunk, memmap és val), előtte és utána, mind egyezik; tesztek minden reprezentációra, `W` = 1500-ra, szélső esetekre.
- **Ellenőrzések:** nem véges érték egy valid ablakban → hiba betöltéskor, a nap nevével; nem véges aux σ → hiba már a dataset építésekor.

**Mérés (ad hoc, max bemenet, egy 57 napos chunk):**

| `W` | szálak | minta/s | betöltés | csúcs a 2,5 GB-os alap fölött |
|---|---|---|---|---|
| 100 | inline | 546 k (előtte 43 k) | 6,0 s | 5,1 GB |
| 100 | 4 | 1,10 M | 1,8 s | 6,2 GB |
| 1500 | inline | 45 k (előtte ~3,8 k) | 5,3 s | 5,6 GB |
| 1500 | 4 | 125 k (előtte 12,9 k) | 2,4 s | 8,4 GB |
| 1500 | 8 | 68 k | 2,3 s | 10,9 GB |

- Egy `W` = 1500-as epoch (38,5 M minta) adatútja: ~15 perc inline, ~5,5 perc 4 szálon (előtte 2,8 óra és 50 perc).
- **Memória:** a chunk ~4,8 GB, betöltéskor szálanként +~0,5 GB float64 átmeneti tömb, plusz a batchek (W = 1500-on 283 MB/batch). A sor mélysége az azonnal fogyasztó mérésben keveset számít, modell mellett (phase 6) többet.

## 18. Validity review az A10-re (2026-12-14, ADR 0005 E)

**PASS**, kritikus hiba nincs. A reviewer saját stresszteszttel nézte (W 100 és 1500, minden reprezentáció, 4 szálon fordított napsorrendben): 0 eltérés; a véges-ellenőrzés 1200 próbán pontosan a régivel egyezett.

| Találat | Javítás |
|---|---|
| W1 a nap végén túli és a negatív sor tesztje nem a szomszéd nap valid pontjára esett | új teszt pont ilyen sorokkal; egy védelem nélküli mutánson elbukik |
| S1 a nem véges érték csak döntési ponton volt tesztelve | ablak belsejében és az ablak előtti sorban (mid_return) is, plusz egy ablakon kívüli NaN, ami nem hiba |
| S2 a szálas betöltés hibaága nem volt tesztelve | inline és 3 szálon is; ismétlődő/rendezetlen napok |
| S3 azonos hosszal lecserélt `y`/`block` fájl | `load_chunk` ellenőrzi, hogy minden indexelt pont címkézett és használható |
| S4 a `per_chunk_load_s` jelentése változott | az ADR rögzíti; az újramérés előtt commit |

A reviewer tévedésből lefuttatta a valós adatos slow teszteket is (csak olvasás, ~17 s, mind zöld).

## 18b. Felelősségi szétválasztás (2026-12-15, ADR 0005 F)

> [!note] Elv
> A `W` = 1500 modellezési választás és fő benchmark-eset, nem architekturális követelmény: W változtatása se a cache-t, se a sorszintű előfeldolgozást nem érintheti.

| Komponens | Hol | Mitől függ |
|---|---|---|
| perzisztens tár | `features`, `labels` stage | grid, mélység, horizont, küszöb; W-től nem |
| sorszintű előfeldolgozás | `_normalise_rows` (mindkét olvasási út ezt hívja) | `price`, `volume`, `aux`, `sigma_floor`, napi statisztika |
| memóriabeli chunk | `load_chunk` → `ChunkData` | sorszintű tömbök; egyetlen W-függő mező a `valid` |
| sampler | `_index`, `eval_points`, `train_chunks`, … | W, stride, chunkméret, seed, split |
| batch-olvasó, producer | `_gather`, `producer.produce` | W (gyűjtés), batch, szálak, sor |
| modell | 6–7. fázis | csak a `Batch` |

Javítva: V1 egyetlen sorfüggvény a két útnak (eddig duplikált volt az összerakás); V2 kétlépéses betöltés (sorok, utána ablakok); V3 saját szakasz a kódban; V4 elavult docstringek. Kimenet bitre ugyanaz (12 golden digest). Új tesztek: három különböző W mellett a sortömbök bitre azonosak, csak a `valid` tér el; egy nap sorai ugyanazok egyedül, más napokkal és szálakon. A validity review PASS (70 368 referencia-olvasás régi és új kóddal, 0 eltérés); a három javaslata beépítve: az indexet használó ellenőrzés is a második lépésbe került.

## 18c. Szálas mérés az A10 után (run `20261214T232441Z-b26595`)

`W` = 1500, `B` = 1024, `queue_depth` 16, a tiszta `32b7a28` commiton; 30 beállítás, mind sikeres, 51 perc. Ismétlésen és bemeneten belül minden beállítás ugyanazokat a mintákat olvasta, ugyanabban a sorrendben.

| Bemenet | inline | 1 szál | 2 szál | 4 szál | 8 szál |
|---|---|---|---|---|---|
| E0 (minta/s) | 85 k | 85 k | 161–168 k | 246–247 k | 238–250 k |
| max (minta/s) | 49 k | 48–49 k | 94–95 k | 157–159 k | 202–203 k |
| max: epoch adatútja | 13,1 perc | 13,2 perc | 6,7 perc | 4,0 perc | 3,2 perc |
| max: footprint | 8,2 GB | 8,2 GB | 9,2–9,4 GB | 10,8–11,8 GB | 13,8–14,2 GB |

- **Skálázódás:** 2 szál szinte veszteség nélkül (hatékonyság 0,94–0,98), 4 szál 2,9× (E0) és 3,2× (max). 8 szál max-nál +28 %, E0-nál semmi.
- **Miért áll meg?** Szálanként is lassul egy batch olvasása (max p50: 19 → 23 → 34 ms 1, 4, 8 szálon). Egy batch 283 MB másolás, így valószínűleg a memória-sávszélesség a korlát (nem bizonyított). A gépen 8 performance és 4 efficiency mag van.
- **Ismétlések:** 1 %-on belül egyeznek (E0 2 szálon 4 %).
- **Chunkváltás:** prefetch nincs, ezért a fogyasztó kivárja a betöltést. Max bemenettel ez inline 6,3–7,3 s, 4 szálon 2,5–3,1 s, epochonként (8 chunk) ~54 s, illetve ~22 s.
- **Memória:**
  - 0–2 szálon a memory pressure végig normal.
  - 4 szálon 2 beállításban rövid warning (0,5–0,8 s).
  - 8 szálon mind a 6 beállításban warning (0,8–3,2 s), és egyszer 243 MB swap-növekedés.
  - Közben más alkalmazások is futottak (induláskor 2,0 GB swap, 4,8 GB szabad memória).
- **Amit ez a mérés nem mér:** a lassú fogyasztót. Itt a fogyasztó azonnal eldobja a batchet. Modell mellett (phase 6) a sorban `queue_depth` darab, egyenként 283 MB-os batch várhat:
  - 16-os mélységnél ez 4,5 GB;
  - 8-asnál 2,3 GB;
  - 5-ösnél 1,4 GB.

  A sor a chunkváltást nem takarja el, mert a következő chunk csak az előző utolsó batche után töltődik be. Csak a modelllépés és a batch közti ingadozást simítja, az pedig kicsi (4 szálig a p99 a p50 legfeljebb 1,5-szerese).
- **Javaslat**, amit 2026-12-15-én elfogadtál (a phase-6 időmérés erősíti meg):
  - induló érték 4 szál, `queue_depth` 8;
  - 2 szál, ha a modell 90 k minta/s-nál kevesebbet fogyaszt;
  - a 8 szálat elvetném: alig vagy semmit nem hoz, minden beállításban volt pressure warning, egyszer swap is, és a p99 elmegy 94 ms-ig.

## 19. Nyitott pontok

| Kérdés | Honnan dől el |
|---|---|
| szálszám, sor mélysége (32) | induló érték 4 és 8 (2026-12-15); a phase-6 időmérés erősíti meg |
| batch size | phase 6 (decision 10) |
| C = 32 tartalék | ha a modell mellett szűk a memória |
| a 64 napos keverés hatása a tanulásra | phase-6/7 tanítási görbék |
| val/test chunkokban, időrendben | phase 7 (A10 terve) |
| D20 (label-kiválasztás look-ahead) | phase 8, backtest |

**A phase 5 zárása:**
1. ~~A `hft bench-threads` újrafuttatása `W` = 1500-zal~~ (kész, 18c; az ADR 0005-ben).
2. ~~Szálszám és sor mélysége~~ (4 és 8 a configban, 2026-12-15).
3. ~~PR~~ (PR #7, mergelve 2026-12-15).

---

## 20. Hivatkozások

| Mi | Hol |
|---|---|
| Döntések, mérések, review-k | `docs/project/adr/0005-windowed-dataset-and-sample-reading.md` (A1–A10, Measured, Thread measurement, A10 measurements, Thread measurement after A10, C, D, E, F) |
| Döntéslista | `docs/project/implementation-plan.md` §6: 19, 20, 28–32 |
| Kód | `src/hft/datasets/windows.py`, `producer.py`, `npy.py`, `bench*.py`, `chunk_bench*.py`, `thread_bench*.py`, `probes.py`; `src/hft/sections/` |
| Runok | rebuild `20261213T121138Z-492587` · bench-data `20261213T122541Z-a7bf66` · chunk pilot `20261213T153456Z-e0dee1` · chunk full `20261213T161931Z-b26d32` · threads `20261214T163504Z-576a6f` · threads A10 után `20261214T232441Z-b26595` |
| Commitok | a `refactor/phase-5-windows` ágon: `61df613` (phase 5 alap + bench-data), `328c0d3` (bench-chunks), `2acbdcb` (A8/A9), `94aa715` (A10), `fb63a45` (F), `fd9a23d` (4 szál, mélység 8); merge: PR #7, `ac522df` |
| Tesztek | 518 gyors és 10 lassú, valós adatos teszt; mind átmegy |

### Fogalmak

- **E0:** `raw` ár, `raw` méret, aux nélkül; az eredeti DeepLOB inputja.
- **max input:** `bps`, `log1p`, mind a hat aux; a legdrágább olvasás.
- **Adatút-epoch:** egy epoch mintáinak előállítási ideje, modell nélkül.
- **Footprint és RSS:** a footprint a folyamat valódi memóriája; az RSS a lap-cache-ből érintett fájllapokat is számolja.
- **Starvation:** a fogyasztó (a modell) kérne batchet, de a sorban nincs kész. Csak akkor beszédes, ha a fogyasztónak saját munkája van (phase 6).
- **Inline referencia:** a batch a hívó szálon készül, pool nélkül; ehhez képest látszik a pool költsége.
- **GPU üresjárat:** az az idő, amikor az MPS a következő batchre vár.
- **Golden digest:** a batchek bájtjainak SHA-256 lenyomata; ha a változtatás előtt és után egyezik, a kimenet bitre azonos.
- **GIL:** a Python globális zárja; egyszerre csak egy szál futtat Python-kódot, a numpy nagy műveletei közben elengedik.
