# Dossier source pour le rapport du projet

> Document de transfert destiné à un autre assistant IA pour rédiger un rapport
> final en français, avec figures et preuves. Les éléments ci-dessous décrivent
> l'état documenté du dépôt au **10 décembre 2026**. Distinguer strictement les
> fonctions implémentées, les essais réussis, les critères non vérifiés et les
> critères échoués.

## Consignes pour rédiger le rapport final

1. Présenter un projet IoT/MLOps réalisé en grande partie, mais **ne pas le
   déclarer entièrement conforme** : l'erreur MAE passe le seuil du professeur,
   mais une des deux traversées critiques n'a pas reçu d'alerte anticipée.
2. Employer des formulations précises : « implémenté » n'est pas synonyme de
   « validé en conditions réelles » ; « résultat de simulation » n'est pas une
   preuve de performance en production.
3. Utiliser uniquement les chiffres et résultats de ce document ou des fichiers
   de preuve cités. Ne pas inventer de captures d'écran, résultats, identifiants
   Telegram, tests matériels ou exécutions GitHub Actions.
4. Les schémas générés peuvent illustrer l'architecture, mais ne sont pas des
   preuves d'exécution. Pour les preuves, utiliser des captures authentiques,
   datées et non modifiées des interfaces et rapports.
5. Ne pas afficher de secrets, jetons, mots de passe, identifiants de bot ou
   contenu de `.env`. Masquer les identifiants personnels dans les captures.
6. Les évaluations scellées `20261210` et `20261212` ont chacune été scorées
   une fois ; l'essai `20261211` a consommé son run avant les prédictions, sans
   métriques. Ne rescoring aucun de ces seeds et ne régler aucun modèle/règle
   sur leurs lignes.

## 1. Résumé exécutif

Le projet construit un système de surveillance d'une cuve d'eau : simulation
d'un capteur ultrasonique et d'une commande de pompe, ingestion MQTT, stockage
temporel, visualisation, génération de données historiques, modèles de
prévision/anomalie, suivi MLOps, service d'inférence et alertes.

**Résultat principal par rapport au sujet du professeur :**

- **MAE inférieur à la référence naïve : réussi** aux horizons 6 h et 24 h sur
  l'évaluation de remplacement, jamais utilisée auparavant.
- **Alerte au moins 6 h avant chaque niveau critique : échoué.** Une des deux
  traversées a eu une alerte 14,1 h avant ; l'autre n'a reçu aucune alerte
  admissible.
- **Acceptation globale de cette évaluation : FAIL.** Le rapport ajoute aussi
  des limites de biais par régime, plus strictes que le critère MAE du sujet ;
  elles échouent aux deux horizons.
- Une tentative indépendante (seed `20261211`) n'a produit aucune métrique :
  le scorer s'est arrêté avant prédiction car la première mesure retenue était
  à 00:01, après la limite de contexte attendue à 00:00. Ce n'est ni un succès ni
  un échec du modèle ; ne pas relancer ce seed.
- Le tirage indépendant corrigé (seed `20261212`) bat aussi la baseline MAE aux
  deux horizons, mais manque une traversée critique sur quatre. Son verdict est
  également **FAIL**.

Le système est donc une réalisation intégrée importante et démontrable, mais le
critère de réussite d'alerte anticipée n'est pas satisfait. Ne pas présenter le
projet comme « 100 % validé ».

## 2. Sujet du professeur et état constaté

| Exigence du sujet | Réalisation et statut constatés |
|---|---|
| 1. Simuler HC-SR04 et relais dans Wokwi ; distance vers niveau et volume | Projet ESP32/Wokwi, conversions et logique de relais présents. Vérifications manuelles du simulateur et du tableau de bord documentées. Le test machine-readable de communication Wokwi de 30 minutes avec au moins 95 % des messages reçus n'est pas enregistré : **preuve partielle**. |
| 2. Générer 3 mois de données avec consommation, pics, remplissages et événements étiquetés | Générateur synthétique déterministe de 90 jours, événements étiquetés, validation, versionnage DVC, chargement TimescaleDB et rejeu MQTT documentés. Enregistrement de 129 159 mesures et 48 événements. **Réalisé et vérifié dans le dépôt.** |
| 3. MQTT vers TimescaleDB ; Grafana niveau, volume, autonomie | Mosquitto, Node-RED, TimescaleDB, Grafana, worker et panneaux de prévision/anomalie/autonomie documentés. Les contrôles d'intégration et de persistance réussissent. La preuve complète de latence live ≤ 5 s sur tous les panneaux reste **partielle**. |
| 4. Prévision 6 h/24 h, naïf puis LightGBM ; anomalies Isolation Forest | Baselines persistence/seasonal-naive, modèles Ridge/LightGBM, Isolation Forest et règles de diagnostic implémentés. Les deux horizons dépassent les baselines MAE sur le holdout de remplacement. L'évaluation anomalies donne 4 événements de test détectés sur 4, mais l'échantillon est petit. |
| 5. MLflow, DVC, FastAPI conteneurisé, CI GitHub Actions | Registre/expériences MLflow, pipeline/versionnage DVC, API FastAPI et images Docker/Compose sont présents. Un démarrage depuis un clone propre a réussi en 197,5 s avec `/health`, `/ready` et `/v1/forecast` à HTTP 200. La preuve d'exécution finale des workflows hébergés GitHub Actions/GHCR reste à obtenir. |
| 6. Dérive Evidently et réentraînement après changement de consommation | Monitoring, rapports Evidently, déclencheur sur dégradation et orchestrateur de réentraînement implémentés et exercés sur rejeu isolé. Des événements de réentraînement ont été enregistrés, mais aucun candidat n'a franchi ses gates ; promotion/rechargement API non démontrés : **partiel**. |
| 7. Alertes Telegram : niveau bas, niveau bas prévu, anomalie | Plusieurs scénarios Telegram live ont été essayés et une livraison/récupération critique a été confirmée. Certaines alertes fuite/pompe ont seulement été persistées dans un rejeu isolé, sans envoi Telegram. Les preuves complètes par message restent partielles et le critère lead-time échoue sur le holdout. |

## 3. Architecture et technologies

### Chaîne de données

1. **Capteur/simulateur :** ESP32 DevKit simulé dans Wokwi, capteur
   ultrasonique HC-SR04, relais et LED témoin de pompe. La LED représente une
   pompe ; ce n'est pas une pompe physique.
2. **Télémétrie :** messages JSON via MQTT ; broker Mosquitto/HiveMQ public selon
   le parcours utilisé ; Node-RED valide et achemine les messages.
3. **Stockage :** PostgreSQL/TimescaleDB pour mesures, événements, prévisions,
   anomalies et alertes.
4. **Visualisation :** Grafana provisionné avec niveau, volume, historique,
   pompe, prévisions, autonomie, anomalies et panneaux MLOps.
5. **Machine learning :** génération Python (pandas/NumPy), scikit-learn,
   LightGBM, MLflow, DVC et Evidently.
6. **Service et orchestration :** FastAPI, Docker/Compose, worker planifié,
   GitHub Actions.
7. **Notifications :** moteur de règles et transitions d'alertes avec Telegram
   Bot API.

### Conversion et logique du réservoir

La configuration décrit une cuve cylindrique verticale de diamètre 100 cm et
hauteur utile 150 cm, soit une capacité déclarée de 1 178,097 L. Le capteur
utilise 15 cm comme distance cuve pleine et 165 cm comme distance cuve vide.
Le firmware prend la médiane de cinq mesures, convertit distance → niveau (%) →
volume (L), et publie la télémétrie toutes les 5 secondes.

La commande simulée démarre la pompe à ≤ 35 % et l'arrête à ≥ 90 %. Une
protection de marche à sec et un délai de reprise sont configurés. Le relais et
la LED ne prouvent pas le fonctionnement d'une pompe réelle.

## 4. Données synthétiques et validation

- Génération reproductible de **90 jours**, avec séparation documentée
  `[63, 12, 15]` jours pour entraînement, validation et test.
- Profil de consommation avec pics journaliers, remplissages et événements
  synthétiques étiquetés, dont fuite, capteur figé/bloqué, dropout, spike,
  hausse de consommation et coupure d'approvisionnement.
- Les fichiers historiques/événements sont versionnés avec DVC ; pipeline de
  validation, chargement transactionnel et rejeu accéléré MQTT présents.
- Le worker rééchantillonne les données sur une grille de 15 minutes pour les
  features et prévisions.
- Une vérification d'intégration a persisté **4 308/4 308** mesures sur une
  fenêtre de trois jours, produit **288 prévisions appariées par horizon** et
  constaté zéro intervalle manquant supérieur à 15 minutes.
- Les données Wokwi ne sont pas présentées comme données d'entraînement des
  90 jours ; le dépôt documente une réserve sur le décalage d'horloge de la
  simulation.

## 5. Modèles et évaluation

### Méthodes

- Références naïves : persistence et seasonal-naive.
- Prévision : Ridge et LightGBM pour les horizons **+6 h** et **+24 h**, avec
  variables décalées, fenêtres glissantes, données pompe/débit et variables
  calendaires ; les profils attendus sont ajustés sur les données
  d'entraînement.
- Prévention des fuites : séparation temporelle, validations bloquées, gap lié
  à l'horizon et tests de parité entraînement/service.
- Anomalies : Isolation Forest multimodal et diagnostics déterministes
  (`LEAK`, `FROZEN_SENSOR`, `SPIKE`, `PUMP_RUNNING_DRY`, etc.).
- Autonomie : estimation fondée sur le taux courant, le profil attendu et le
  croisement de prévision.

### Holdout scellé de remplacement — résultat final

L'évaluation finale a utilisé les champions MLflow figés, seed `20261210`,
séparation `[63, 12, 15]`, période test **du 2026-09-14 inclus au 2026-09-29
exclu** et un contexte de features de huit jours. Elle a été exécutée une seule
fois.

| Horizon | MAE modèle | Meilleur MAE naïf | Biais normal | Limite de biais locale | Verdict |
|---|---:|---:|---:|---:|---|
| 6 h | 10,30 pp | 14,38 pp (persistence) | −4,23 pp | ±2 pp | MAE passe ; biais échoue |
| 24 h | 19,71 pp | 27,81 pp (persistence/seasonal-naive) | −5,90 pp | ±3 pp | MAE passe ; biais échoue |

Au niveau courant inférieur à 40 %, la MAE reste meilleure que la meilleure
baseline : **17,58 vs 21,46 pp** à 6 h et **25,74 vs 51,46 pp** à 24 h.
Le biais d'outage est rapporté séparément : **+4,76 pp** à 6 h et
**+24,95 pp** à 24 h.

L'évaluation a compté deux traversées critiques :

- 2026-09-18 : `PUMP_NO_FLOW`, avance de **14,1 h** — satisfait l'objectif 6 h.
- 2026-09-22 : aucune alerte admissible — **objectif manqué**.

Résultat d'alertes : **7 alertes anticipées**, **1 épisode de fausse alerte**,
soit **0,47/semaine** (sous la référence de 1/semaine). Cela ne compense pas la
traversée critique manquée.

**Verdict final :** MAE professeur réussie ; critère lead-time échoué ; verdict
global des gates d'évaluation = **FAIL**. Les limites de biais ci-dessus sont
des gates de projet supplémentaires, pas le critère MAE formulé par le
professeur.

### Tentative indépendante — non évaluée

Un second tirage synthétique a été généré avec seed `20261211`, sans modifier
les champions ni les critères. Le run MLflow
`11554bb3e47a431d832551eafed39abe` est `FAILED` : le scorer a rejeté le
contexte de télémétrie avant la construction des features et toute prédiction
(première mesure à `2026-09-06T00:01:00Z`, limite requise à
`2026-09-06T00:00:00Z`). Aucun rapport ni métrique n'a été produit. Cet essai
n'apporte donc aucune preuve sur la qualité des modèles ; il ne remplace ni
n'efface le verdict FAIL du holdout `20261210`. Ne pas relancer le seed
`20261211`.

Cause de préparation identifiée : le générateur simule des pertes de messages ;
le filtrage `ts >= début_contexte` n'a donc pas garanti une mesure exactement à
cette borne. Le nouveau CLI testé `wlm.validation.prepare_sealed` conserve la
dernière mesure antérieure ou égale à la borne ; il a été utilisé pour le seed
`20261212`. Cela ne permet pas de réutiliser le seed ou le run échoué `20261211`.

### Holdout indépendant seed `20261212` — résultat final

Le dataset corrigé, avec la mesure de contexte à la borne, a été scoré une seule
fois avec les mêmes champions, seuils et séparation `[63, 12, 15]`.

| Horizon | MAE modèle | Meilleur MAE naïf | Biais normal | Verdict |
|---|---:|---:|---:|---|
| 6 h | 14,00 pp | 18,63 pp | −0,47 pp (limite ±2) | MAE et biais passent |
| 24 h | 22,39 pp | 29,92 pp | −12,28 pp (limite ±3) | MAE passe ; biais échoue |

La MAE de bas niveau passe aussi aux deux horizons (23,26 vs 28,95 pp à 6 h ;
30,18 vs 42,96 pp à 24 h). Quatre traversées critiques ont été recensées :
trois ont reçu une alerte 9,55 h, 29,28 h et 12,37 h à l'avance ; la première,
le 2026-09-15, n'a reçu aucune alerte admissible. Les fausses alertes sont de
0,00 épisode/semaine. Le critère d'alerte anticipée et l'acceptation globale
échouent.

Le résultat est enregistré dans
`reports/success/sealed_evaluation_independent_20261212.json` et MLflow run
`6309837c8b4d4595beb9edcf62806ab8` (`FINISHED`). Il constitue une preuve
supplémentaire, pas une annulation du verdict du seed `20261210`.

### Isolation Forest

Le rapport d'évaluation d'anomalies documente, sur son split test, 4 événements
sur 4 détectés (fuite, coupure, spike et capteur figé), précision de diagnostic
100 % et zéro fausse alerte dans cet échantillon. Les délais moyens dépendent
du type : coupure 1 761 min, fuite 319 min, capteur figé 63 min, spike 13 min.
Échantillon réduit : ne pas généraliser ces chiffres à tous les événements ou à
une installation réelle.

### Identifiants MLflow du holdout

- Champion prévision 6 h v2, run
  `d6b1f595469c4faaabcd920732e55b54`.
- Champion prévision 24 h v2, run
  `d3c227ba8314471b84533739891e0a59`.
- Champion anomalie v1, run `f9f212d4674d4a9abe7e9134a7754c04`.
- Run d'évaluation de remplacement :
  `4a007a9da0f74daa96d9cd56e3081f07`, statut MLflow `FINISHED`, verdict
  `FAIL`, rapport et métriques enregistrés.
- Tentative indépendante seed `20261211` :
  `11554bb3e47a431d832551eafed39abe`, statut MLflow `FAILED` avant prédiction ;
  aucun rapport/métrique n'existe.
- Holdout indépendant seed `20261212` :
  `6309837c8b4d4595beb9edcf62806ab8`, statut `FINISHED`, verdict **FAIL** ;
  métriques et rapport enregistrés.
- Attention : le document de gel indique que l'API en service utilisait encore
  les prévisions v1/1 ; ne pas affirmer que les champions v2 évalués étaient
  déployés dans l'API.

## 6. Alertes : règles et état des preuves

Règles principales configurées :

- Niveau bas : avertissement à 25 %, critique à 15 %.
- Niveau bas prédit : fenêtre d'avertissement 24 h et critique 6 h.
- Autonomie faible : seuil de 12 h.
- Anomalies/diagnostics : fuite, capteur figé/bloqué, spike, valeur invalide,
  appareil hors ligne et pompe sans débit.
- Cooldowns, réarmement et transitions d'état pour réduire les répétitions.

Les tests live Telegram documentés couvrent niveau warning/critique, niveau bas
prédit, autonomie faible, spike/capteur figé et appareil hors ligne. Les chemins
fuite et pompe sans débit ont été testés dans un service d'alertes isolé sans
dispatch Telegram. Le rapport final de lead-time porte sur un rejeu des règles
de production, pas sur une mesure de latence physique ni sur la réception de
chaque notification par Telegram.

## 7. MLOps, conteneurs et monitoring

- MLflow suit les expériences et contient des modèles enregistrés avec alias
  `champion`/`challenger`.
- DVC versionne les données et le pipeline ; l'instantané du 9 décembre 2026
  rapporte `dvc status` propre et pipeline à jour.
- FastAPI expose notamment `/health`, `/ready`, `/v1/forecast`, `/v1/anomaly`,
  `/v1/models` et un endpoint administrateur de rechargement.
- Test depuis un clone Git propre : images construites et Compose lancé en
  **197,5 s** (limite 600 s) ; `/health`, `/ready`, `/v1/forecast` ont renvoyé
  HTTP 200 ; prévisions 6 h et 24 h valides.
- Evidently compare les features de référence aux données récentes ; le worker
  calcule l'erreur roulante et déclenche des tentatives après dégradation
  persistante.
- Le rejeu de changement de régime a exercé ingestion, dérive, déclencheurs et
  gates de candidats. Le rapport de succès indique qu'aucun candidat n'a été
  promu et que le rechargement API n'a pas été démontré.
- GitHub Actions est configuré pour lint/tests, intégration et builds ; la
  preuve d'une dernière exécution hébergée verte doit être ajoutée si elle est
  disponible.
- Diagnostic en trois folds sur données de développement : cette exécution de
  la règle actuelle couvre 4/4 traversées observées. La variante autonomie non
  gated n'améliore aucun délai et dépasse 1 fausse alerte/semaine dans un fold ;
  la variante au seuil de niveau 35 % reproduit les résultats actuels. Une
  ancienne preuve, `reports/success/05_alert_lead_time_replay.json`, indique
  toutefois 3/4 traversées et un minimum de 3,17 h ; cette différence n'est
  pas réconciliée. L'ancien fichier est non versionné et ne donne ni run IDs,
  ni hashes des entrées, ni commande de génération ; aucun producteur de ce
  fichier n'a été retrouvé dans le dépôt. La nouvelle exécution enregistre
  désormais ces métadonnées, mais reste un diagnostic, pas un holdout. Aucune
  modification de règle n'est donc justifiée à ce stade ; l'évaluation scellée
  reste **FAIL**.

## 8. Critères professeur et verdict

Le critère explicitement chiffré de qualité de prévision est satisfait :
**MAE < meilleure baseline naïve aux deux horizons**. Le critère anticipé est
échoué : **pas d'alerte ≥ 6 h avant chaque traversée critique**. Une seule des
deux traversées a été avertie suffisamment tôt.

Autres statuts utiles pour le rapport :

- Données synthétiques 90 jours et versionnage : réalisé.
- Ingestion/dashboard : implémentés, preuve complète de latence live encore
  partielle.
- API/conteneurs : démarrage propre vérifié.
- Dérive/réentraînement : chemin exercé, mais aucune promotion réussie.
- Telegram : scénarios partiels ; preuve complète de livraison manquante.
- Faux positifs d'alerte : 0,47/semaine sur l'évaluation de remplacement.

Ne pas confondre le critère professeur « MAE sous baseline » avec la gate
supplémentaire de biais normal du projet. Les biais normalisés ont échoué, mais
le MAE sous baseline a réussi. Le lead-time, lui, fait partie du succès
opérationnel demandé et a échoué.

## 9. Sources d'évidence existantes

Utiliser d'abord ces fichiers comme sources factuelles. Les rapports de
couverture et d'early-warning plus anciens ne remplacent pas le résultat du
holdout de remplacement.

| Source | Ce qu'elle étaye |
|---|---|
| `README.md` | Architecture générale, installation et état du holdout |
| `docs/ROADMAP.md` | Implémentation par phase, Wokwi, Grafana, worker, Telegram, drift et limites |
| `iot/wokwi/README.md`, `iot/wokwi/diagram.json`, `iot/wokwi/sketch.ino` | Montage et comportement du simulateur |
| `config/tank.yaml`, `config/alerts.yaml` | Géométrie, conversion, seuils et cooldowns |
| `reports/success/03_forecast_coverage.json` | Rejeu de 3 jours et couverture des prévisions |
| `reports/success/07_mlops_versioning.json` | Instantané MLflow/DVC daté du 9 décembre |
| `reports/success/08_clean_start.json` | Build/démarrage depuis clone propre |
| `reports/success/11_alert_development_folds_20261210.json` | Comparaison diagnostic-only des règles d'alerte sur trois folds développement ; n'est pas une nouvelle preuve holdout |
| `reports/anomaly_evaluation.json` | Rappel événements et délais d'anomalies |
| `reports/success/sealed_evaluation_replacement_20261210.json` | Résultat définitif MAE, biais et lead-time |
| `docs/SEALED_EVALUATION.md`, `docs/SEALED_EVALUATION_REPLACEMENT.md` | Protocole gelé, limites et statut du holdout de remplacement |
| `docs/SEALED_EVALUATION_INDEPENDENT_20261211.md` | Protocole et échec de précondition du tirage indépendant ; pas de métriques |
| `reports/success/sealed_evaluation_independent_20261212.json` | Résultat du second tirage ; MAE passe, mais lead-time échoue |
| `docs/SEALED_EVALUATION_INDEPENDENT_20261212.md` | Politique gelée et verdict du second tirage indépendant |
| `reports/success_criteria.md` | Tableau régénéré après l'évaluation scellée ; les critères 4 et 5 utilisent le résultat final, tandis que les autres lignes restent liées à leurs preuves datées respectives |

**Incohérence de dates à vérifier :** `docs/ROADMAP.md` contient une entrée de
rejeu « Completed isolated replay (2026-12-29) », alors que ce dossier est daté
du 2026-12-10. Ne pas utiliser cette date ou les détails de cette entrée dans le
rapport sans confirmation. Le statut de dérive/réentraînement résumé ici est
limité aux résultats du tableau de critères horodaté et aux autres preuves
antérieures à la date du dossier.

Le premier holdout, seed `20261`, a été consommé lors d'une tentative interrompue
par un défaut du scorer. Le remplacement seed `20261210` et l'évaluation
indépendante `20261212` ont tous deux été scorés une fois et ont échoué au
critère d'alerte anticipée. La tentative `20261211` a échoué avant les
prédictions et ne fournit aucun résultat modèle. Ne jamais présenter cette
tentative interrompue comme un résultat valide ni rescoring un holdout consommé.

## 10. Plan de figures et preuves visuelles à préparer

Ces éléments sont des **captures à obtenir**, pas des fichiers image déjà
disponibles. L'assistant rédacteur doit les marquer « à capturer » si elles ne
sont pas fournies.

| Figure proposée | Capture authentique souhaitée | Ce qu'elle prouve / ne prouve pas |
|---|---|---|
| 1. Architecture générale | Schéma clair dérivé du README et du code | Illustration d'architecture seulement, pas une preuve d'exécution |
| 2. Wokwi | Simulation active avec ESP32, HC-SR04, relais/LED témoin et distance manipulée | Existence du prototype simulé ; ne prouve pas le test 30 min ni du matériel réel |
| 3. Ingestion et base | Node-RED et résultat SQL/TimescaleDB avec mesures synthétiques | Chemin d'ingestion ; masquer topics sensibles et données non pertinentes |
| 4. Grafana | Dashboard réel avec niveau, volume, historique, prévision/autonomie si disponibles | État visuel des panneaux ; ne pas prétendre prouver une latence < 5 s sans mesure |
| 5. MLflow | Run scellé, versions candidates, métriques 6 h/24 h et verdict | Résultats mesurés ; afficher le verdict **FAIL** sans recadrage trompeur |
| 6. DVC | Terminal avec `dvc status` et/ou graphe pipeline | État DVC au moment de la capture seulement |
| 7. API/Compose | `/docs` ou résultats `/health` et `/ready`, plus services Docker actifs | Contrôle d'intégration ; capturer l'environnement réel |
| 8. GitHub Actions | Page d'un workflow de commit correspondant | Seulement si un run hébergé réel est disponible et vert |
| 9. Telegram | Messages reçus pour les scénarios réels, secrets et informations personnelles masqués | Livraison des seuls scénarios montrés ; ne pas fabriquer les messages manquants |
| 10. Dérive | Rapport/graphique Evidently et événements de retraining issus du rejeu | Dérive et tentatives exercées ; préciser qu'aucun candidat n'a été promu |

Des graphiques peuvent être tracés à partir des JSON cités, en indiquant dans la
légende qu'ils sont dérivés des métriques enregistrées. Ne pas transformer une
illustration générée en capture d'écran de Wokwi, Grafana, MLflow, Telegram ou
GitHub.

## 11. Structure conseillée du rapport final

1. Résumé et objectif.
2. Cahier des charges du professeur.
3. Architecture et technologies.
4. Conception IoT : cuve, conversion, Wokwi et MQTT.
5. Données synthétiques, événements et DVC.
6. Modèles, baselines, protocole d'évaluation et résultats.
7. Alertes, Telegram, lead-time et limites.
8. MLflow, FastAPI, Docker, CI, Evidently et réentraînement.
9. Tableau de conformité par exigence, avec PASS/PARTIAL/FAIL/NOT VERIFIED.
10. Limites, travail restant et conclusion honnête.
