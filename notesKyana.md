# :yellow_square: Notes Kyana: Overzicht

## :red_circle: Doel
Met Stable Diffusion v1.5 een kleine eigen dataset genereren van afbeeldingen met een **witte achtergrond** en **2 geometrische vormen** (keuze uit: driehoek, vierkant, cirkel rechthoek).
Elke vorm heeft 1 **effen kleur** (keuze uit: blauw, groen, rood, geel).
De vormen overlappen niet en staan in een **compositionele relatie** tot elkaar: boven, onder, links van of rechts van.


## :red_circle: Opbouw van het notebook
### :large_blue_diamond: 1. Setup
- Imports: `diffusers` (SD + ControlNet), `torch`, `cv2` (=OpenCV), `PIL`, `numpy`, `csv`
- Vorm-, kleur-, en relatielists staan in `shapes`, `colors` en `relations`
- Device wordt automatisch gekozen (ik heb cuda op mijn laptop)
- Mappen:
  - `dataset-Kyana/images/` wordt gebruikt in de main loop zonder evaluatie om alle afbeeldingen te genereren uit de samples
  - `dataset-Kyana/test/SD/` en `dataset-Kyana/test/CN/` worden gebruikt voor handmatige generatieruns. Binnenin `CN` zijn er nog twee submappen, namelijk `generations/` en `scribbles/`; de generations bevat de gegenereerde afbeeldingen door ControlNet, en scribbles bevat de scribbles die in layout_map() worden aangemaakt
  - `dataset-Kyana/analysis/` bevat twee submappen: `failed` en `ok`; in failed komen alle gegenereerde afbeeldingen die niet inhoudelijk correct zijn (dus een verkeerd kleur, verkeerde vorm, te veel/weinig vormen, foute relatie), en in ok komen de afbeeldingen die inhoudelijk wel volledig correct zijn (met uitzondering van de witte achtergrond)
    - Daarbijkomend is er nog een `meta.csv` die per gegenereerde sample data bijhoudt van het generatieproces (waarom het fout loopt, welke colors en shapes en relaties werden gebruikt, score, ...)

### :large_blue_diamond: 2. Samples en prompts
- `make_samples()` maakt alle combinaties van (kleur1, vorm1, kleur2, vorm2, relatie). Combinaties met dezelfde kleur of dezelfde vorm worden geskipped
- `build_prompt()` zet een sample om naar een zin, bijvoorbeeld "*a blue triangle above a green square on a plain solid white background, flat vector illustration, ...*"
- `NEGATIVE` is een vaste negatieve prompt voor Stable Diffusion / ControlNet

### :large_blue_diamond: 3. Baseline: enkel Stable Diffusion 1.5
- `generate()` gebruikt de StableDiffusionPipeline met manueel getweakete parameters (num_inference_steps en guidance_scale heb ik zelf wat uitgetest tot de sweet spot momenteel)
- Dit werd alleen gebruikt om handmatig losse samples te genereren

### :large_blue_diamond: 4. Uitbreiding met ControlNet
- Uit de Stable Diffusion-generaties alleen was dus zeer duidelijk een pure prompt-generation tot geen bruikbare afbeeldingen leidt, dus daarom gekozen om ControlNet met scribble maps bovenop SD 1.5 te gebruiken
- `layout_map()` tekent met PIL een zwarte afbeelding met witte contouren van de twee vormen op vaste posities. De positie hangt af van de relaties, met een willekeurige jitter van ong 15px en een willekeurige grootte
- `generate_cn()` geeft die scribble en de prompt samen aan de ControlNet-pipeline; zo ligt de layout voor de vormen vast en vult SD de vormen in met kleur
- Conclusie uit de handmatige tests: ControlNet geeft overduidelijk veeeeeel betere resultaten die nu wel bruikbaar zijn, daarom wordt ControlNet gebruikt voor de verdere generatiestappen

### :large_blue_diamond: 5. Volledige generatie
- Er is een loop die over alle samples gaat met de `generate_cn()`, en de afbeeldingen worden opgeslaan in `dataset-Kyana/images/` met een filename in de vorm van `idx_kleur1_vorm1_relatie_vorm2_kleur2.png`

### :large_blue_diamond: 6. Automatische evaluatie (met OpenCV)
Elke gegenereerde afbeelding wordt automatisch gecontroleerd nu.
- `analyse()`
  - Schat de achtergrondkleur via de randpixels, dit is nodig omdat SD de achtergrond *(persoonlijke testing hier)* nooit wit (heeft ge)maakt
  - Berekent per pixel de afstand tot de achtergrond (Lab-kleurruimte, na Gaussian blur (toegepast omdat SD vaak patronen/ruis in de achtergrond steekt en met een blur erover wordt dit eig wat uitgesmooth)), en bepaalt een drempel met Otsu
  - Maakt een masker, zoekt contouren en houdt exact 2 objecten over (met een threshold momenteel ingesteld op 1500px oppervlakte minimaal)
  - Bepaalt per object kleur (median HSV), vorm en zwaartepunt
- `classify_color()` zet HSV om naar rood, geel, groen of blauw
- `classify_shape()` doet de vormherkenning via de convex hull: eerst de cirkelcheck via circulariteit, dan het aantal hoekpunten (3 = driehoek, 4 = vierkant of rechthoek op basis van de aspect ratio)
- `relation()` bepaalt uit de zwaartepunten of A boven, onder, links of rechts van B staat
- `check()` combineert alles en geeft een resultaat met `content_ok` (vormen, kleuren en relatie kloppen), `bg_ok` (achtergrond is effectief wit) en `valid` (beide waar), plus de eerste `reason` voor mislukking in de volgorde 'aantal objecten -> kleur -> vorm -> relatie'

### :large_blue_diamond: 7. Generate &amp; Analyse
- Voor elke sample: genereren, analyseren en de afbeelding opslaan in `dataset-Kyana/analysis/ok/` of `dataset-Kyana/analysis/failed/`
- Voor de eerste 10 samples wordt ook de mask opgeslagen (`idx_kleur1_vorm1_relatie_vorm2_kleur2_mask.png`) om te debuggen
- Na elke generatie komt er meteen een row bij in `meta.csv` (idx, kleuren, vormen, relatie, kleuren_ok, vormen_ok, relatie_ok, bg_ok, valid, content_ok, n_objects, bg_rgb, reason, detected, file), dus ook voor de mislukte generaties

-----
## :red_circle: Outputs
- `dataset-Kyana/images/`: de gegenereerde dataset (ongefilterd) (note: momenteel heb ik die *logisch* nog niet laten uitgenereren dus heb die na ergens 2min runnen geïnterrupt)
- `dataset-Kyana/test/SD/` en `dataset-Kyana/test/CN/`: handmatige vergelijking van baseline en ControlNet, inclusief scribbles
- `dataset-Kyana/analysis/ok/` en `dataset-Kyana/analysis/failed/`: afbeeldingen gesorteerd op validatie, plus `meta.csv` en de maskers voor de eerste 10 maskers


## :red_circle: Observaties tijdens het experimenteren (personal notes)
- ControlNet lost de layout (dus positie en vorm) grotendeels op; de weak spot is de kleur (en achtergrond)
- Veel (eig alle die ik gezien heb) afbeeldingen hebben geen witte achtergrond (meestal groen, grijsgroen, blauwachtig of patronen (*zelfs for some weird reason een eiken houten tafelblad-patroon??!!*)), daarom wordt er dus in de validatie onderscheid gemaakt tussen `content_ok` en `bg_ok` om `valid` te bepalen, maar niet voor de verdeling in die `failed`- en `ok`-mappen (`content_ok=True` komt in `ok`, anders `failed`)
- In de eerste evaluatie-runs kwamen vooral `color_not_found` en `wrong_shape` voor; de detected kolom in de csv toonde vaak dat een blauwe vorm met hue rond 60 tot 75 als groen werd gezien
  - Dit wijst dus op color leakage van Stable Diffusion
  - Ook worden er soms extra vormen binnenin de twee geometrische vormen gegenereerd; soms detecteert de analyser die en geeft dan `amount_objects` als reason voor failure, soms niet en geeft die success terug (als al de rest wel in orde is obviously)
- Enkele samples kregen `reason=ok` maar toch `valid=false`; de inhoud klopte dus maar de achtergrond was niet wit
- De generatie zelf (prompt, parameters, ControlNet) is voor het validatiegedeelte ongewijzigd gebleven (wel aangepast tov Jurgen zijn notebook)
