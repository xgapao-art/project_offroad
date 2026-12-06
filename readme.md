# Project Offroad

**Project Offroad** je vlastní 3D off-road simulátor a technologické demo napsané v moderním C++, postavené na grafickém API **Vulkan**, fyzikálním enginu (vlastní fyzika vozidel a terénu) a procedurálním i samplovaném zvukovém enginu pro dieselové motory.

---

## Hlavní vlastnosti

* **Grafický engine na míru (Vulkan):**
  * Vlastní správa Vulkan instance, výběr GPU (s podporou CLI přepisu), swapchainu, synchronizace snímků a příkazových bufferů.
  * **Stínování:** Dynamická stínová mapa (`shadow_depth`).
  * **Dynamická vegetace a tráva:** GPU deformace trávy pod koly a karoserií vozidla (`grass_body_deform`, `grass_wheel_dir`), ovlivňovaná systémem větru (`WindSystem`).
  * **Deformace terénu a stopy pneumatik:** Sledování stop pneumatik v terénu (`TireTrackSystem`, `track_mask`).
  * **Fyzikální simulace vody:** Interaktivní vodní hladina s výpočtem vlnění v shaderu (`water_sim`).
  * **Částicové efekty:** Simulace výfukových plynů (`ExhaustSmokeSystem`, `smoke`) závislá na zatížení motoru.
  * **Kamera a UI:** Volná kamera (`FreeFlyCamera`), sledovací kamera vozidla, počítadlo FPS a 2D overlay vrstva.
* **Fyzika a vozidla:**
  * Detailní fyzikální model terénu a podvozku (`PhysicsWorld`).
  * Podpora hierarchie vozidel načítaných z `.glb` (glTF 2.0) modelů (např. prototyp *Land Rover Defender 90*).
* **Zvukový systém (Audio):**
  * Postaveno na knihovně **miniaudio** s bezlockovým kruhovým bufferem (`SpscRingBuffer`).
  * Hybridní zvuk dieselového motoru kombinující syntézu (`DieselEngineSynth`) a přehrávání smyček reálných samplů podle otáček a zatížení (`SampledDieselEngine`).
* **Nástroje a testování:**
  * Samostatný CLI nástroj `asset_inspect` pro analýzu a validaci 3D modelů (`.glb`).
  * Rozsáhlá sada jednotkových a integračních testů pokrývající Vulkan pipeline, fyziku, zvuk, generování terénu i načítání assetů.

---

## Struktura projektu

```text
project_offroad/
├── assets/                  # Herní zdroje (3D modely a zvuky)
│   ├── audio/               # WAV smyčky dieselového motoru (volnoběh, zátěž, akcelerace)
│   ├── vegetation/          # 3D modely vegetace (např. jehličnany)
│   └── vehicles/            # 3D modely vozidel (defender90_prototype01.glb)
├── config/                  # Konfigurační soubory (default_settings.json)
├── shaders/                 # GLSL shadery (terén, tráva, voda, stíny, kouř, stopy, UI)
├── src/                     # Zdrojové kódy hlavní aplikace
│   ├── assets/              # Načítání a analýza glTF/GLB modelů
│   ├── audio/               # Zvukový engine, syntéza a samplování motoru
│   ├── core/                # Konfigurace a zpracování argumentů příkazové řádky
│   ├── physics/             # Fyzikální svět, kolize a dynamika vozidla
│   ├── platform/            # Správa okna a vstupů (GLFW / platformní vrstva)
│   ├── renderer/            # Kompletní Vulkan renderer a jednotlivé render passy
│   ├── vehicle/             # Hierarchie částí vozidla (karoserie, kola, nápravy)
│   ├── world/               # Terén, tráva, voda, vítr, výfukový kouř a stopy kol
│   └── main.cpp             # Vstupní bod aplikace a hlavní herní smyčka
├── tests/                   # Jednotkové a integrační testy (CTest / vlastní test runner)
├── tools/                   # Pomocné vývojářské nástroje (asset_inspect)
└── CMakeLists.txt           # Hlavní konfigurační soubor pro sestavení přes CMake
```

---

## Požadavky na sestavení

Pro kompilaci a spuštění projektu budete potřebovat:

* **Kompilátor C++** s podporou C++17 nebo C++20 (GCC, Clang nebo MSVC)
* **CMake** (verze 3.16 nebo vyšší)
* **Vulkan SDK** (včetně kompilátoru shaderů `glslangValidator` nebo `glslc`, pokud se shadery kompilují při buildu)
* **Grafická karta** s podporou Vulkan API (minimálně Vulkan 1.1/1.2)
* Závislosti spravované projektem (např. GLFW, GLM, miniaudio, tinygltf / nlohmann_json – dle nastavení v `CMakeLists.txt`)

---

## Sestavení a spuštění

1. **Klonování repozitáře:**
   ```bash
   git clone https://github.com/xgapao-art/project_offroad.git
   cd project_offroad
   ```

2. **Konfigurace a kompilace pomocí CMake:**
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ```

3. **Spuštění simulátoru:**
   Spouštějte z kořenového adresáře projektu (nebo z adresáře, kde jsou dostupné složky `assets/`, `shaders/` a `config/`):
   ```bash
   ./build/project_offroad
   ```

---

## Spuštění testů a nástrojů

### Testy
Projekt obsahuje desítky testů ověřujících funkčnost jednotlivých modulů bez nutnosti spouštět celé GUI:
```bash
cd build
ctest --output-on-failure
```

### Nástroj pro inspekci assetů (`asset_inspect`)
Slouží k výpisu struktury, uzlů a metadat `.glb` souborů:
```bash
./build/asset_inspect assets/vehicles/defender90_prototype01.glb
```

---

## Konfigurace a CLI parametry

* Výchozí nastavení aplikace (rozlišení, grafické předvolby, cesty k assetům) se načítá ze souboru `config/default_settings.json`.
* Aplikace podporuje argumenty příkazové řádky (viz `src/core/CliOptions.cpp`), například pro vynucení konkrétního GPU zařízení v systémech s více grafickými kartami (integrovaná vs. dedikovaná GPU) nebo změnu konfiguračního souboru. Pro zobrazení dostupných přepínačů spusťte aplikaci s parametrem `--help`.