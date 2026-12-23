# Gemeinsames DynaMix-Training mehrerer Systeme

Dieser Serverteil braucht nur dieses Repository, dessen Python-Abhaengigkeiten
und einen lokal vorbereiteten Datenordner. Externe Analyseordner und das
Context-phi-Repository werden nicht benoetigt. Die Modellarchitektur und das
bisherige Training unter `src/dynamix` werden wiederverwendet.

## Daten lokal vorbereiten

Die lokale Vorbereitung liegt unter
`Master_Thesis/generate_trainingdata/multisystem/prepare_experiment.py` mit
`dadras_halvorsen.json`. Dort stehen auch Anleitung und Erweiterungsschnittstelle.
Der erzeugte Ordner heisst `dadras_halvorsen_15e_50m_5p` und enthaelt
`manifest.json`, `evaluation`, `single`, `multi` und `transients`.

Den **vollstaendigen Ordner** auf den Server kopieren nach:

```text
~/training_data/multisystem/dadras_halvorsen_15e_50m_5p
```

Die Quelltrajektorien und die lokale Datenvorbereitung muessen nicht auf den
Server. Die Daten enthalten alle Parameter- und Systemzuordnungen fuer die
spaetere Auswertung. Nach Aenderungen am Python-Code oder den Gleichungen
neue Datenstaende beziehungsweise neue Ausgabepfade verwenden.

## Starten

Aus dem b-tipping-Repository:

```bash
# Vorab: Datenpruefung und Ausgabe aller fuenf Trainingsbefehle
bash experiments/multisystem/train.sh --dry-run

# Fuenf Trainings nacheinander auf GPU 2, danach Bifurkationsdiagramme
GPU_ID=2 bash experiments/multisystem/run_all.sh

# Fuenf Trainings gleichzeitig, je eines auf GPU 0 bis 4;
# danach Bifurkationssweeps parallel auf denselben GPUs
GPUS="0,1,2,3,4" bash experiments/multisystem/run_all.sh
```

Mit fuenf GPUs ist die Trainingszuordnung:

| GPU | Training |
| --- | --- |
| 0 | single_vanilla |
| 1 | multi_vanilla |
| 2 | multi_cphi |
| 3 | transients_vanilla |
| 4 | transients_cphi |

`GPUS` akzeptiert auch weniger GPUs sowie andere Indizes, beispielsweise
`GPUS="0,2,4"`. Pro GPU laeuft hoechstens ein Trainingsprozess; weitere Jobs
warten in ihrer jeweiligen GPU-Warteschlange. Die Bifurkationsauswertung
beginnt, sobald alle fuenf Trainings erfolgreich abgeschlossen sind.
`GPUS` hat Vorrang vor `GPU_ID`. `run_all.sh --dry-run` zeigt die fuenf
Trainingsbefehle einschliesslich GPU-Zuordnung und startet keine Berechnung.

Fuer die Bifurkationen werden die Parameterpunkte eines Systems auf die GPUs
verteilt. Bei 320 Punkten und fuenf GPUs berechnet jede GPU 64 Punkte fuer
alle Modelle; anschliessend werden die Ergebnisse zusammengefuehrt. Danach
folgt das naechste System. So koennen auch mit nur zwei Systemen alle fuenf
GPUs genutzt werden. Die drei Vergleichsuebersichten bleiben gleich.
Die Teilprozesse verwenden globale Parameterindizes fuer die Zufallsseeds;
GPU-Zahl und Aufteilung veraendern die simulierte Ground Truth nicht.

Getrennt starten oder einen anderen GPU-Pool fuer Bifurkationen verwenden:

```bash
GPUS="0,1,2,3,4" bash experiments/multisystem/train.sh
GPUS="0,1,2,3,4" bash experiments/multisystem/bifurcations.sh

# Trainings auf fuenf, danach Bifurkationen auf drei GPUs
GPUS="0,1,2,3,4" BIFURCATION_GPUS="0,2,4" bash experiments/multisystem/run_all.sh
```

Direkt mit Python ist dieselbe Auswahl ueber `--gpu-ids 0 1 2 3 4` moeglich.
GPU-IDs muessen eindeutig und nichtnegativ sein; CUDA-Verfuegbarkeit wird
vor dem Start aller angeforderten Prozesse geprueft. Scheitert ein Prozess,
werden die anderen von diesem Starter gestarteten Prozesse beendet. Bereits
abgeschlossene Trainings und gueltige Bifurkationsteilergebnisse bleiben
erhalten. Fremde Prozesse werden nicht beeinflusst.

Der Interpreter wird in `.venv314/bin/python`, `venv/bin/python` oder
`.venv/bin/python` gesucht. Mit `PYTHON=/pfad/zur/umgebung/bin/python` laesst
er sich festlegen. CUDA-Verfuegbarkeit wird vor Trainingsbeginn geprueft.
`GPU_ID` bezieht sich auf die fuer den Prozess sichtbaren GPUs.

Abweichende Daten-/Ergebnispfade:

```bash
DATA_ROOT=/pfad/zum/bundle RUN_ROOT=/pfad/zu/modellen GPU_ID=1 \
  bash experiments/multisystem/train.sh

DATA_ROOT=/pfad/zum/bundle RUN_ROOT=/pfad/zu/modellen OUTPUT_ROOT=/pfad/zu/bildern GPU_ID=1 \
  bash experiments/multisystem/bifurcations.sh
```

Ohne `RUN_ROOT` wird `results/<Name-aus-Manifest>/models` verwendet.
Shell-Dateien verwenden LF; `bash script.sh` funktioniert ohne `chmod`.
Die Launcher geben zusaetzliche Optionen an den jeweiligen Python-Treiber
weiter; `--help` ist auch direkt mit Python verfuegbar.

## Die fuenf Laeufe

| Ordner | Datenbedingung | Parametereingang |
| --- | --- | --- |
| single_vanilla | Ein Wert pro System: Dadras e=6.185714..., Halvorsen a=1.4 | keiner |
| multi_vanilla | 8 Dadras- und 9 Halvorsen-Werte | keiner |
| multi_cphi | exakt dieselben Mehrparameter-Fenster | Cphi in den Experten |
| transients_vanilla | Mehrparameter-Fenster + ca. 30 % Transienten | keiner |
| transients_cphi | exakt dieselben gemischten Fenster | Cphi in den Experten |

Das Rezept legt 15 Experten, 50 latente Dimensionen pro Experte und 5 PWL fest;
500 Epochen, 20 Batches/Epoche, Batchgroesse 8, Seed 8, Noise 0.02, RAdam von
0.004 bis 0.00001 und Auswertung/Checkpoints alle 25 Epochen. Beide Varianten
haben reine Zustandskontexte. `context_phi` wird nicht ins Modell eingespeist.
Die phi-Dateien werden ausschliesslich bei Cphi uebergeben.

Alle Laeufe verwenden denselben zurueckgehaltenen Mehrparameter-Test. Die
Daten sind bereits normiert, deshalb deaktiviert der Starter eine erneute
Normierung anhand des kurzen Evaluationskontexts. Die bisherigen Quellen
haben per Trajektorie normierte Daten; neue Quellen koennen nach derselben
Schnittstelle ausschliesslich Trainingsstatistiken verwenden.

Zuerst nur die ersten drei Laeufe:

```bash
GPU_ID=2 bash experiments/multisystem/train.sh --phases single multi
GPU_ID=2 bash experiments/multisystem/bifurcations.sh --groups single multi
```

Nur Vanilla auf allen vorbereiteten Bedingungen:

```bash
GPU_ID=2 bash experiments/multisystem/train.sh --models vanilla
```

Prozesslogs stehen in `<RUN_ROOT>/<Laufname>/training.log`. Vollstaendig
abgeschlossene Laeufe werden bei erneutem Start nur dann uebersprungen, wenn
Daten, Hyperparameter, Trainingscode und Checkpoint-Pruefsumme passen.
Unvollstaendige Laeufe werden nicht automatisch fortgesetzt oder ueberschrieben;
dafuer einen neuen `RUN_ROOT` waehlen. Einzelne fehlende Modellvarianten
koennen mit `--phases ... --models ...` gestartet werden.

## Bifurkationsdiagramme

```bash
GPU_ID=2 bash experiments/multisystem/bifurcations.sh

# Nur gespeicherte Punkte neu zeichnen
bash experiments/multisystem/bifurcations.sh --plot-only
```

Pro System werden 320 Parameterpunkte ueber den gesamten konfigurierten
Bereich simuliert, mit 5000 Burn-in-Schritten, 500 Kontextpunkten und 15000
Vorhersageschritten. Die ersten 1000 Vorhersageschritte werden vor der
Maxima-Auswertung verworfen. Voreinstellung ist die z-Komponente (`--components 2`),
dt=0.01 und ein Rollout. Eine andere Auswahl ist beispielsweise
`--components 0 1 2 --rollouts 3`.

**Alle Modelle erhalten pro Parameter und Rollout denselben echten Kontext
und dieselbe Ground Truth.** Cphi erhaelt zusaetzlich den konstanten bekannten
Parameter. Die Achsen zeigen lokale Maxima in standardisierten Koordinaten,
wie die bisherige Bifurkationsauswertung. Die Simulation wird pro Trajektorie
standardisiert; anschliessend werden dem Modell diese Koordinaten direkt
uebergeben. Das ist eine Auswertung mit echtem Kontext am jeweiligen
Sweep-Parameter, auch beim Modell mit Einparameter-Training.

Unter `<RUN_ROOT>/../bifurcations` entstehen standardmaessig:

```text
comparison_single_component_2.png
comparison_multi_component_2.png
comparison_transients_component_2.png
systems/dadras/<Modell>_component_2.png
systems/halvorsen/<Modell>_component_2.png
cache/*.npz
bifurcation_summary.json
```

Die drei Uebersichten zeigen je System eine eigene Spalte und darunter Ground
Truth, Vanilla und gegebenenfalls Cphi. Fuer jedes Modell und System gibt es
zusaetzlich ein eigenes Bild mit Ground Truth. Blaue senkrechte Linien markieren
die tatsaechlichen Trainingsparameter des jeweiligen Systems; in der
Transientenbedingung schliesst das die zusaetzlichen Parameterpunkte ein.

Caches enthalten Punkte, Identitaeten und Diagnosen. Geaenderte Daten,
Checkpoints, Gleichungen oder Sweep-Einstellungen erfordern einen neuen
Ausgabepfad oder ausdruecklich `--force-recompute`. `--plot-only` verlangt
passende vorhandene Caches. Nichtendliche oder betragsmaessig ueber 1e6
liegende Rollouts werden im Bild und in den Diagnosen gekennzeichnet und
liefern keine Bifurkationspunkte. Sie werden nicht still als erfolgreich
behandelt. `--max-abs-state` steuert diese Grenze.

Bei mehreren GPUs liegen Teilcaches, Ausfuehrungsplan und Prozesslogs unter
`bifurcations/workers/<System-und-Gruppen>/`. Nach einem Abbruch werden beim
gleichen Sweep gueltige fertige Teile erneut verwendet. Fertige Gesamtcaches
lassen sich auch mit einer anderen GPU-Anzahl neu zeichnen; GPU-Zuordnung und
Aufteilung sind kein Bestandteil der inhaltlichen Cache-Identitaet.

## 3D-Trajektorien an frei gewaehlten Parametern

Ein zusaetzliches Skript verwendet dieselben Systemdefinitionen und denselben
Checkpoint-Lader. Es benoetigt keine neuen Trainingsdaten und veraendert keine
Trainingslaeufe. Vom Repository-Verzeichnis aus zum Beispiel:

```bash
.venv314/bin/python experiments/multisystem/trajectories.py \
  --data-root "$HOME/training_data/multisystem/dadras_halvorsen_15e_50m_5p" \
  --model-dir results/dadras_halvorsen_15e_50m_5p/models/multi_cphi \
  --system dadras 5.2 6.185714285714286 6.4 \
  --system halvorsen 1.4 1.75 2.1 \
  --gpu-id 0
```

`--system <ID> <Parameterwerte...>` beliebig oft wiederholen. Die IDs und
Gleichungen kommen aus `manifest.json`; das funktioniert auch fuer weitere
dreidimensionale Systeme im Bundle. `--model-dir` kann auf jeden passenden
Vanilla- oder Cphi-Lauf zeigen. Cphi bekommt den korrekt umgerechneten,
konstanten Parameter, Vanilla bekommt keinen Parameterinput.

Pro Parameter werden standardmaessig **12000 Punkte** mit der systemeigenen
Schrittweite simuliert: **2000 Kontextpunkte**, danach **10000 frei generierte
Vorhersageschritte**, ohne weitere Ground Truth waehrend der Vorhersage. Davor
liegt der Burn-in aus dem Manifest (hier 5000 Schritte). Mit
`--burn-in-steps 0` entfaellt dieser. `--context-steps`, `--forecast-steps` und
`--mse-steps` passen die Laengen an. Anders als in der Bifurkationsauswertung
werden Mittelwert und Standardabweichung hier **nur aus dem Kontext** bestimmt;
derselbe Transform gilt fuer Vorhersage und zukuenftige Ground Truth.

Jedes Bild zeigt die beiden 3D-Trajektorien nebeneinander mit gemeinsamen
Achsengrenzen. **DH und D_STSP** verwenden alle 10000 Vorhersageschritte mit
den bestehenden Metrikfunktionen; **MSE** ist das Mittel der quadrierten
Abweichungen ueber die ersten 500 Vorhersageschritte und alle drei Komponenten,
in den gemeinsamen standardisierten Koordinaten. Alle drei Werte stehen auf
dem Bild und werden auch im Terminal ausgegeben. Histogramm-Bins und
Spektrenglaettung kommen aus den Trainingseinstellungen des Manifests.

Die Voreinstellung fuer die Ausgabe ist
`<Repository>/results/<Bundle-Name>/trajectories/<Modellname>/`.
Experiment und Modell werden automatisch aus Manifest und `--model-dir`
bestimmt. Fuer den Beispielaufruf entsteht damit:

```text
results/dadras_halvorsen_15e_50m_5p/trajectories/
  multi_cphi/
    dadras/<Parameter>.png
    dadras/<Parameter>.npz
    halvorsen/<Parameter>.png
    halvorsen/<Parameter>.npz
    metrics.json
```

Die NPZ-Dateien enthalten Kontext, zukuenftige Ground Truth, rohe Vorhersage,
Normierungsstatistiken und den Simulationsanfangszustand. `metrics.json`
enthaelt alle Parameter, Seeds, Metriken und die Checkpoint-Pruefsumme des
aktuellen Aufrufs. Weitere Modelle bekommen eigene Unterordner neben
`multi_cphi`, beispielsweise `multi_vanilla` oder `single_vanilla`.
`--output-root` ersetzt bei Bedarf den gesamten modellspezifischen Ausgabeordner.
Der Seed haengt von System und Parameter ab, unabhaengig von Listenreihenfolge
und Modellwahl; damit sind getrennte Modellvergleiche reproduzierbar.
`--seed` ueberschreibt den Manifest-Seed, `--device cpu` erlaubt CPU-Auswertung.

Nichtendliche oder betragsmaessig ueber 1e6 liegende Vorhersagen werden als
divergiert markiert; das Bild zeigt dann den gueltigen Anfang und der NPZ-Cache
bewahrt die ganze Vorhersage. DH/D_STSP werden in diesem Fall nicht berechnet.
Die MSE bleibt verfuegbar, wenn die ersten 500 Schritte gueltig waren.
Undefinierte Metriken erscheinen als `n/a` im Plot bzw. `null` in JSON.
Die ODE-Simulation bricht ab, falls die bestehende Ableitungsgrenze eingreift,
damit keine kuenstlich begrenzte Trajektorie als Ground Truth dient.

## Wiederholung mit Dadras-Holdout und zwei Original-Pretrained-Baselines

Das separate Experiment heisst `dadras_halvorsen_15e_50m_5p_dadras_lt6p2`.
Der lokale Helfer `generate_trainingdata/multisystem/derive_bundle.py` filtert
den vollstaendigen bisherigen Datenordner mit `dadras_halvorsen_holdout.json`:
Dadras e in **[6.2, 6.4] wird aus allen Trainingsfenstern entfernt**, sowohl
aus Attraktoren als auch aus Transienten und ihren Kontexten. Halvorsen,
Testdaten, physikalische Gleichungen, Parameter-Normierung und Hyperparameter
bleiben erhalten. Die Auswertung reicht weiterhin bis e=6.4.

Die Budgets bleiben 1152 Attraktorfenster bzw. zusaetzlich 494 Transientenfenster
je System (30.0122 % Transienten). Erlaubte Dadras-Fenster werden gleichmaessig
nach Parametergruppen wiederholt, um die entfernten zu ersetzen. Alle erlaubten
alten Fenster bleiben dabei enthalten. Halvorsen-Fenster bleiben exakt erhalten.
`window_parent_indices.npy` und `window_parent_condition.npy` dokumentieren
jede Wiederverwendung; es werden keine neuen unabhaengigen Beobachtungen
behauptet. Es gibt sieben Dadras-Attraktorparameter, zusaetzlich 62 erlaubte
Transientenparameter und insgesamt 68 unterschiedliche Dadras-Trainingswerte
in der Transientenbedingung. Die obere Grenze dort ist e=6.1887326.

Den neuen lokalen Datenordner komplett nach
`~/training_data/multisystem/dadras_halvorsen_15e_50m_5p_dadras_lt6p2/` kopieren.
Er enthaelt `manifest.json`, `evaluation/`, `multi/` und `transients/`.
Das Einparameter-Training und dessen Plots sind in diesem Experiment entfallen.

Im b-tipping-Repository auf dem Server:

```bash
GPUS="0,1,2,3,4" bash experiments/multisystem/run_holdout.sh --dry-run
GPUS="0,1,2,3,4" bash experiments/multisystem/run_holdout.sh
```

Der Probelauf validiert das Bundle und zeigt die **vier** Trainingsbefehle.
Beim echten Start werden zuerst die beiden Original-HF-Assets aufgeloest,
dann laufen die vier Trainings, danach die Bifurkationssweeps und automatisch
die Trajektorienauswertung. Die GPU-Pools funktionieren wie beim bisherigen
Experiment; sechs Auswertungsmodelle werden bei fuenf GPUs entsprechend
eingereiht. Fuer die Auswertung allein:

```bash
DATA_ROOT="$HOME/training_data/multisystem/dadras_halvorsen_15e_50m_5p_dadras_lt6p2" \
  GPUS="0,1,2,3,4" bash experiments/multisystem/trajectories.sh
```

**Die Original-Laderoute wurde wiedergefunden:**
`generate_trainingdata/diffrentbutconst_prams/pretrained_vs_phi_median_slides_server.py`
laedt `load_hf_model` und `DynaMixForecaster` aus `Dynamix_original` mit
expliziter Modul-Isolation. `pretrained.py` verwendet genau diesen Weg fuer
`dynamix-3d-alrnn-v1.0` und `dynamix-6d-alrnn-v1.0`. Standardpfad ist das
Nachbar-Repository `~/Dynamix_original`; mit `PRETRAINED_REPO_ROOT` bzw.
`--pretrained-repo-root` kann dessen Pfad geaendert werden. Der 6D-Forecaster
uebernimmt die vorhandene `pos_embedding`-Einbettung der drei beobachteten
Komponenten und gibt deren drei Vorhersagekomponenten zurueck. Wie im frueheren
Vergleich bleibt seine interne Kontext-Standardisierung eingeschaltet;
die inverse Transformation liefert die gemeinsamen Auswertungskoordinaten.

Configs und Gewichte kommen aus `DurstewitzLab/dynamix`, vorhandene HF-Caches
werden verwendet. Die Assets, Originalquellen und Konfigurationen werden fuer
die Auswertung gehasht; Worker laden genau die zuvor aufgeloesten Assets mit
dem Original-Lader. Neue Trainings und beide Baselines erhalten denselben
echten Kontext und dieselbe Ground Truth je Parameter.

Unter `results/dadras_halvorsen_15e_50m_5p_dadras_lt6p2/` entstehen:

```text
models/{multi_vanilla,multi_cphi,transients_vanilla,transients_cphi}/
bifurcations/comparison_{multi,transients}_component_2.png
bifurcations/systems/<DS>/<Modell>_component_2.png
trajectories/<Modell>/<DS>/<Parameter>.png
trajectories/<Modell>/<DS>/<Parameter>.npz
trajectories/<Modell>/metrics.json
trajectories/<Modell>/evaluation.log
trajectories/comparisons/{multi,transients}/<DS>/<Parameter>.png
```

`<Modell>` umfasst die vier neuen Laeufe sowie `pretrained_3d` und
`pretrained_6d`. Beide Baselines erscheinen in jedem gruppierten
Bifurkationsvergleich; der ausgesparte Dadras-Bereich ist orange hinterlegt,
tatsaechliche Trainingsparameter bleiben blau markiert. Dazu gibt es je
Baseline und System ein eigenes Bifurkationsdiagramm gegen Ground Truth.

Fuenf Parameter je System werden wie zuletzt ausgewertet: Dadras
`4.91 5.29 5.65 6.03 6.39`, Halvorsen `1.405 1.58 1.76 1.93 2.095`.
Damit entstehen **60 einzelne 3D-Vergleichsbilder** und **20 gemeinsame Bilder**,
die Ground Truth, Vanilla, Cphi und beide Pretrained-Baselines zusammen zeigen.
Die gemeinsamen Bilder werden aus den gespeicherten Arrays erstellt; Kontext
und Ground Truth werden vorher auf exakte Uebereinstimmung geprueft.
Laengen und Metriken bleiben 2000 Kontextpunkte, 10000 Vorhersageschritte,
DH/D_STSP ueber den ganzen Forecast und MSE ueber dessen erste 500 Schritte.

## Vier Systeme mit den Originaltrajektorien der ALRNN-Versuche

Die lokale Konfiguration `generate_trainingdata/multisystem/four_systems.json`
und `prepare_four_systems.py` erzeugen zwei neue, voneinander unabhaengige Bundles:

| Bundle | Neue Trainings | Analyse |
| --- | --- | --- |
| `four_systems_15e_50m_5p_multi` | `multi_vanilla`, `multi_cphi` | vier Bifurkationsvergleiche und 20 gemeinsame 3D-Bilder |
| `four_systems_15e_50m_5p_single` | `single_vanilla`, `single_cphi` | genau vier gemeinsame 3D-Bilder, keine Bifurkationssweeps |

Jedes Bild vergleicht Ground Truth, Vanilla, Cphi sowie die Original-Pretrained-
Modelle 3D und 6D. Einzelbilder pro Modell werden fuer diese Rezepte nicht erzeugt;
Arrays, Metriken und Prozesslogs bleiben pro Modell erhalten. Pretrained-Lader,
GPU-Pool und Metriken verwenden denselben Weg wie das Dadras-Holdout-Experiment.
Beide neuen Modelle je Bedingung werden von Grund auf trainiert; der alte
Dadras/Halvorsen-Checkpoint wird nicht veraendert.

Die Quelldaten wurden ueber `ALRNN-DSR-extended/alrnn_python/` und dessen
`run_{dadras,rossler,lorenz_rho}_combined_balanced_cphi.sh` sowie
`run_mixed_combined_balanced.sh` gefunden. Lokal werden die vorhandenen Ordner
unter `generate_trainingdata/mixed_parameter_trajectories/datasets/` gelesen:

| System | ALRNN-Quelle / bestehende DynaMix-Quelle | Einzelparameter |
| --- | --- | --- |
| Dadras | `combined_dadras/dadras_e_5p2_to_6p2` | e=6.2 |
| Halvorsen | bisherige neun Attraktorparameter, a in [1.4, 2.1] | a=1.4 |
| Roessler | `combined_rossler/rossler_a_0p05_to_0p35` | a=0.2 |
| Lorenz | `combined_lorenz_rho/lorenz_rho_1_to_30` | rho=30 |

Dadras/Roessler enthalten je 18 lange Attraktortrajektorien (100000 Punkte,
2000 Burn-in), 400 kurze Trajektorien (1500 Punkte, ohne Burn-in), sowie je
200 Sinus-, steigende und fallende Verlaeufe (5000 Punkte, 2000 Burn-in).
Die konstanten Parameter sind Dadras 5.2/5.7/6.2 und Roessler .05/.2/.35.
Lorenz enthaelt 28 lange, 500 kurze und 300/200/200 dynamische Trajektorien;
die konstanten Parameter sind zwoelf gleichmaessige Werte von 1 bis 30.
Verwendet werden die gespeicherten Beobachtungen einschliesslich ihres Rauschens,
keine Neusimulationen. Die ersten 85 % jeder ALRNN-Trajektorie sind Training.
Alle Fenster und ihre Kontexte bleiben innerhalb dieser Trainingspraefixe.

Das Mehrparameter-Bundle enthaelt **2048 Fenster je System, insgesamt 8192**.
Jede Originaltrajektorie der drei ALRNN-Quellen kommt mindestens einmal vor;
weitere Fenster werden nach Trainingslaenge gewichtet, konstante Parameter
balanciert und die Zeiten in bis zu zehn Abschnitte geschichtet. Das ist eine
endliche, gespeicherte Fensterbank aus den Originaldaten, keine Wiederholung
der zufaelligen Mini-Batches des frueheren ALRNN-Trainings. Die 1152 bisherigen
Halvorsen-Fenster werden nach Parameter balanciert wiederholt. Jeder Quellindex,
Fensterstart, Kontextspender und die Quellenpruefsummen werden gespeichert.

Fenster behalten 500 Kontextpunkte, 200 Datenpunkte mit 199 naechsten Targets
und die bisherige 50-Punkte-Ueberlappung. Das erste Fenster jeder konstanten
Originaltrajektorie beginnt bei Punkt 0. Sein Kontext kommt aus einer anderen langen
Attraktortrajektorie am exakt gleichen Anfangsparameter, ausschliesslich aus
deren Trainingspraefix. So verschwinden fruehe Transienten nicht durch die
Kontextlaenge. Die ersten Fenster dynamischer Trajektorien werden gemeinsam
ueber ihre Trainingszeit geschichtet. Damit bleiben auch bei einem Fenster
pro Trajektorie spaetere Driftphasen vertreten; je ein fruehes Fenster pro Modus
bleibt erhalten. Spaetere Fenster verwenden zusammenhaengenden Kontext derselben
Trajektorie. Die kompletten zeitabhaengigen phi-Arrays werden erhalten; Cphi
erhaelt den zum jeweiligen Zustandsuebergang gehoerenden Parameter, keinen
konstanten Ersatzwert. Kontext-phi bleibt wie bisher als Modelleingang deaktiviert.

Das Einzelparameter-Bundle verwendet ausschliesslich die langen konstanten
Attraktortrajektorien der ausgewaehlten Werte, fuer Halvorsen die vorhandenen
Attraktorfenster. Es enthaelt **128 Fenster je System, insgesamt 512**; die
128 Halvorsen-Fenster am Einzelparameter werden jeweils genau einmal gespeichert.
ALRNN-Zustandsnormierungen werden hier ausschliesslich aus den ausgewaehlten
Attraktor-Trainingspraefixen neu bestimmt. Beim Mehrparameter-Versuch bleibt
die originale feste ALRNN-Trainingsnormierung erhalten. Auswertung und alle
Vergleichsmodelle verwenden jeweils dieselben Koordinaten; Halvorsen behaelt
seine bisherige Normierung. Das zusaetzliche DynaMix-Trainingsrauschen bleibt
wie zuvor .02, die Quellbeobachtungen werden dabei nicht ueberschrieben.
Die Optimierung bleibt auf 500 Epochen mit 20 Batches zu acht Fenstern begrenzt,
also 10000 Schritte je Modell. Eine groessere Fensterbank verlaengert daher
nicht proportional das Training, braucht aber mehr Ladezeit und CPU-/GPU-Speicher.

Die Mehrparameter-Auswertung bleibt innerhalb der Trainingsbereiche:
Dadras [5.2, 6.2], Halvorsen [1.4, 2.1], Roessler [.05, .35], Lorenz [1, 30].
Blaue Linien markieren die konstanten Trainingsparameter; die dynamischen
Trajektorien decken zusaetzlich den kontinuierlichen Bereich ab.
Fixpunktzweige (besonders bei Lorenz unterhalb des chaotischen Bereichs) werden
als stationaere Punkte mitgezeichnet, auch wenn dort keine strikten lokalen
Maxima existieren. Numerisch stationaer bedeutet eine gesamte Spannweite von
hoechstens `1e-6 * max(1, abs(Median))` im ausgewerteten Abschnitt.
Die fuenf
3D-Parameter je System stehen in der lokalen Config. Sie unterscheiden sich
von den konstanten Stuetzstellen; wegen der Drifts sind sie keine Garantie
fuer vollstaendig ungesehene Parameter. Jeder Test verwendet 2000 echte
Kontextpunkte und 10000 freie Vorhersageschritte, DH/D_STSP ueber alle 10000
und MSE ueber die ersten 500 Schritte. Das bleibt eine Rekonstruktion aus
echtem Kontext am jeweiligen Parameter, keine Vorhersage eines unbekannten
Bifurkationsregimes ohne solchen Kontext.

Beide fertigen lokalen Ordner vollstaendig hierhin kopieren:

```text
~/training_data/multisystem/four_systems_15e_50m_5p_multi/
~/training_data/multisystem/four_systems_15e_50m_5p_single/
```

Danach aus diesem Repository auf dem Server:

```bash
GPUS="0,1,2,3,4" bash experiments/multisystem/run_four_systems.sh all --dry-run
GPUS="0,1,2,3,4" bash experiments/multisystem/run_four_systems.sh multi
GPUS="0,1,2,3,4" bash experiments/multisystem/run_four_systems.sh single
# Oder alle vier Trainings gemeinsam, danach die Auswertungen:
GPUS="0,1,2,3,4" bash experiments/multisystem/run_four_systems.sh all
```

Mit `all` laufen alle vier Trainings in einem gemeinsamen GPU-Pool:
GPU 0 `multi_vanilla`, GPU 1 `multi_cphi`, GPU 2 `single_vanilla` und
GPU 3 `single_cphi` bei der oben angegebenen GPU-Liste. Bei weniger GPUs
warten weitere Trainings in der Warteschlange ihrer jeweiligen GPU; es laeuft
hoechstens ein Training pro GPU. Die beiden Bundles und bestehenden Laeufe
werden vor dem Anlegen neuer Ausgaben geprueft.

Erst wenn alle vier Trainings erfolgreich fertig sind, beginnen die Auswertungen.
Die Mehrparameter-Bifurkationen verteilen ihre Parameterpunkte auf den gesamten
GPU-Pool. Danach folgen die Mehrparameter- und Einzelparameter-Trajektorien,
jeweils mit bis zu vier parallelen Modellprozessen. Die alleinigen Modi `multi`
und `single` trainieren weiterhin je zwei Modelle und werten ihren Versuch aus.
Identisch abgeschlossene Trainings werden anhand ihrer Pruefsummen uebersprungen;
unvollstaendige Laeufe werden nicht automatisch neu gestartet. `all --train-only`
beendet den gemeinsamen Lauf nach den Trainings, ohne Auswertungen zu starten.
`FOUR_SYSTEM_DATA_ROOT` ersetzt den gemeinsamen Elternordner beider Bundles.

Die Ergebnisse landen getrennt unter `results/four_systems_15e_50m_5p_{multi,single}`.
Gemeinsame Trajektorienbilder liegen in `trajectories/comparisons/<multi|single>/<DS>/`,
die vier Bifurkationsbilder im Mehrparameter-Ordner unter
`bifurcations/systems/<DS>/comparison_multi_component_2.png`.

## Weitere Systeme und eigene Quellen

Die Anzahl und Definition der Systeme kommen ausschliesslich aus dem lokalen
Rezept und dem resultierenden Manifest. Die drei Uebersichten bekommen
automatisch weitere Spalten. Mit `--systems lorenz rossler` lassen sich
einzelne System-IDs auswaehlen, sofern sie im Bundle enthalten sind.

`systems.py` enthaelt die bisherigen Gleichungen fuer Dadras, Halvorsen,
Lorenz, Roessler (a oder c), TSUCS1 und die weiteren bisherigen Standardregime.
Fuer ein neues System einen Callable `rhs(t, state, raw_parameter, **params)`
in einem Modul innerhalb dieses Repositorys anlegen und im lokalen Rezept
`definition.rhs="experiments.multisystem.mein_system:rhs"` angeben. Es wird
lokal und auf dem Server dieselbe Gleichung verwendet; die Quelldatei wird
in die Identitaetspruefung einbezogen.

Die lokale Vorbereitung kann fehlende Ausgangsdatensaetze fuer neue Systeme
mit `source_generation` und `--generate-missing-sources` erzeugen. Danach
bleibt der Serverablauf unveraendert. Zusammen trainierte Systeme muessen
dieselbe Beobachtungsdimension und kompatible Fensterformate haben.
