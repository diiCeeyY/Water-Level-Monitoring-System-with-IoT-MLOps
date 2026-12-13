# Dossier source pour le rapport du projet

> Document de transfert destiné à un autre assistant IA pour rédiger un rapport
> final en français, avec figures et preuves. Les éléments ci-dessous décrivent
> l'état documenté du dépôt au **11 décembre 2026**. Distinguer strictement les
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
- Le challenger 24 h fondé sur des chemins de demande et la logique du relais
  reste expérimental : biais dans la limite de ±3 pp et MAE sous la baseline
  naïve dans les trois folds, mais MAE supérieure à l'incumbent dans deux folds.
  Il n'est donc pas promu ; le modèle de production reste inchangé.

Le système est donc une réalisation intégrée importante et démontrable, mais le
critère de réussite d'alerte anticipée n'est pas satisfait. Ne pas présenter le
projet comme « 100 % validé ».

### Tableau d'acceptation à présenter

| Domaine | Démontré | Encore ouvert |
|---|---|---|
| Réentraînement | Le worker v1 isolé a détecté la dégradation, entraîné les deux candidats et rejeté la paire lorsque le candidat 6 h a échoué à sa gate ; les deux incumbents v1 sont restés actifs. Un test fixture séparé a vérifié la promotion par paire et le rechargement FastAPI. | Une paire réellement réentraînée qui améliore les deux horizons ; le rechargement en production. Le critère global reste **PARTIAL**. |
| Prévision 24 h | Sur le holdout scellé indépendant `20261212`, l'incumbent bat la meilleure baseline naïve en MAE : 22,39 contre 29,92 pp. Preuve : `reports/success/sealed_evaluation_independent_20261212.json`. | Le biais normal est de −12,28 pp, hors limite ±3 pp. |
| Alertes anticipées — benchmark gelé de forte demande | 26/35 traversées évaluables ont reçu une décision d'alerte à temps. | Cinq décisions tardives et quatre traversées manquées ; le manque scellé du 15 septembre reste inexpliqué. |
| Livraison Telegram | Le chemin enregistre l'heure de décision et l'accusé de réception de l'API Telegram. | Le test live reste en pause, en attente de vérification de la destination privée et du récepteur. La réception par un client et le délai d'au moins six heures avant franchissement restent non vérifiés. |

**Démonstration recommandée :** montrer le véritable rejeu de réentraînement du worker. Il a constaté les contrôles de performance 6 h dégradés, lancé les entraînements des deux horizons, puis conservé les modèles v1 parce que le candidat 6 h ne passait pas la gate. La promotion/recharge validée avec des fixtures est une preuve d'intégration distincte, pas une preuve de qualité d'un modèle réellement réentraîné. Voir `reports/success/27_worker_retraining_integration_20261211.json` et `reports/success/30_successful_promotion_api_reload_20261211.json`.

## 2. Sujet du professeur et état constaté

| Exigence du sujet | Réalisation et statut constatés |
|---|---|
| 1. Simuler HC-SR04 et relais dans Wokwi ; distance vers niveau et volume | Projet ESP32/Wokwi, conversions et logique de relais présents. Vérifications manuelles du simulateur et du tableau de bord documentées. Essai de 30 minutes du 12 décembre : 360/360 messages reçus, séquences 0 à 359, médiane de 2,385 s. Le seuil de travail révisé après cet essai (≤ 2,5 s) est atteint. Le seuil initial du guide (< 2 s) reste dépassé. |
| 2. Générer 3 mois de données avec consommation, pics, remplissages et événements étiquetés | Générateur synthétique déterministe de 90 jours, événements étiquetés, validation, versionnage DVC, chargement TimescaleDB et rejeu MQTT documentés. Enregistrement de 129 159 mesures et 48 événements. **Réalisé et vérifié dans le dépôt.** |
| 3. MQTT vers TimescaleDB ; Grafana niveau, volume, autonomie | Mosquitto, Node-RED, TimescaleDB, Grafana, worker et panneaux de prévision/anomalie/autonomie documentés. Les contrôles d'intégration et de persistance réussissent. **PASS en simulation locale.** Les 12 publications MQTT sont visibles dans Grafana en 2,203 s au maximum. Les 11 panneaux sont alimentés. Historique des modèles et alerte de test préchargés. Le trajet public Wokwi reste hors périmètre. [Captures et mesures](../reports/success/dashboard/README.md). |
| 4. Prévision 6 h/24 h, naïf puis LightGBM ; anomalies Isolation Forest | Baselines persistence/seasonal-naive, modèles Ridge/LightGBM, Isolation Forest et règles de diagnostic implémentés. Les deux horizons dépassent les baselines MAE sur le holdout de remplacement. L'évaluation anomalies donne 4 événements de test détectés sur 4, mais l'échantillon est petit. |
| 5. MLflow, DVC, FastAPI conteneurisé, CI GitHub Actions | Registre/expériences MLflow, pipeline/versionnage DVC, API FastAPI et images Docker/Compose sont présents. Un démarrage depuis un clone propre a réussi en 197,5 s avec `/health`, `/ready` et `/v1/forecast` à HTTP 200. [GitHub Actions](https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/49001832354) a validé 7/7 jobs sur le commit `c04b724`. La publication GHCR reste à vérifier. |
| 6. Dérive Evidently et réentraînement après changement de consommation | **PASS — sous-critère d'automatisation/gating** : le worker isolé v1 a enregistré les contrôles 6 h dégradés des 2 et 3 octobre (12,48 et 14,75 pp ; seuil 11,86 pp), lancé deux runs MLflow le 3 octobre et terminé les deux horizons. Le candidat 6 h a empiré de 2,33 pp (17,08 contre 14,75 ; biais absolu 2,34 pp, gate échouée) ; le 24 h s'est amélioré de 4,24 pp (15,50 contre 19,74). Rejeter la paire était correct et les champions v1 sont restés actifs. **PASS — détection Evidently en développement** : comparaison de 6 019 références d'entraînement (8 juillet–9 septembre) à 672 points de la première semaine après le changement ×2,5 du 29 septembre ; partage de dérive 0,75 (6/8, seuil 0,5), avec niveau, débits 6 h/24 h, débit horaire maximal, taux net 6 h et fraction pompe 6 h signalés. **PASS — surveillance de dérive par le worker pour le bundle de test** : le chemin normal a chargé le modèle v1 (hash identique au serving-cache), validé le hash et le schéma des 6 019 lignes de référence, produit le rapport HTML/JSON par feature pour le 29 septembre–6 octobre et persisté la même métrique 0,75 ; aucun événement de réentraînement n'a été créé. Les références du bundle de test ont été reconstruites depuis `historical_90d.parquet`, le split d'entraînement configuré et le profil du modèle source. Le bundle serving-cache d'origine n'a ni parquet de référence ni fenêtre d'entraînement dans son manifeste ; les fichiers suivis ne permettent pas de dire si la référence a été omise ensuite ou jamais fournie. **PASS — promotion par paire et rechargement FastAPI en stack isolé** : les candidats v2 préparés ont passé les gates existantes ; le chemin normal a déplacé les deux alias champion de v1 à v2 et appelé `/admin/reload`. L'API a servi v2 pour les deux horizons sans redémarrage, et les prédictions d'une requête fixe ont correspondu aux artefacts directs après arrondi. Les métriques fixture ne prouvent pas la qualité d'un modèle réentraîné. **Diagnostic de développement post-déclenchement 6 h** : le candidat v2 et l'incumbent v1, vérifiés par leurs hashes, ont été évalués sur 168 origines appariées pré-définies du 18 octobre 00:00 au 19 octobre 18:00 UTC, après maturation de toutes les cibles à 6 h. MAE candidat 21,35 contre 17,56 pp (Δ +3,79 pp), biais −5,60 contre −0,91 pp. Le candidat est pire sur deux des trois cycles pompe (+7,40 et +21,12 pp de MAE), légèrement meilleur sur le troisième (−0,24 pp), et meilleur dans le groupe du 19 octobre sans cycle. Cette courte fenêtre de développement justifie de garder l'incumbent, sans généraliser à l'exploitation ; gates et promotion inchangées. Le critère global reste **partiel** : le véritable réentraînement n'a produit aucune paire meilleure sur les deux horizons et le déploiement/rechargement en production reste non vérifié. Voir `reports/success/27_worker_retraining_integration_20261211.json`, les preuves `reports/success/28_evidently_drift_after_shift_20261211.json` / `.html`, `reports/success/29_worker_path_drift_20261211.json`, `_worker_report.json` et `.html`, `reports/success/30_successful_promotion_api_reload_20261211.json`, `reports/success/31_worker_6h_retraining_loss_by_day_20261211.json` et `reports/success/32_worker_6h_post_trigger_cycle_eval_20261211.json`. |
| 7. Alertes Telegram : niveau bas, niveau bas prévu, anomalie | Plusieurs scénarios Telegram live ont été essayés et une livraison/récupération critique a été confirmée. Certaines alertes fuite/pompe ont seulement été persistées dans un rejeu isolé, sans envoi Telegram. Les logs du worker distinguent maintenant décision et accusé API ; l'heure observée par un client récepteur n'est pas encore mesurée. Les preuves complètes par message restent partielles et le critère lead-time échoue sur le holdout. |

### Réplication indépendante du candidat 6 h (développement seulement)

Le couple v1-incumbent / candidat rejeté a été évalué sur la fenêtre pré-définie du 4 au 18 octobre UTC avec les seeds 20261242 et 20261244, soit 1 344 origines appariées et cibles matures par seed. La MAE du candidat est supérieure de 0,58 pp et 0,19 pp au total. Sur les horizons croisant un cycle de pompe, l'écart est +3,34 pp (23 groupes ; 16 défaites, 7 gains) et +2,16 pp (24 groupes ; 19 défaites, 5 gains), avec un biais candidat plus négatif. Sans cycle pompe dans l'horizon, le candidat améliore la MAE de 1,48 pp et 1,38 pp.

L'inspection des artefacts confirme deux modèles LightGBM L1. Le candidat ajoute `lag_72` (52 variables contre 51) et modifie six paramètres d'entraînement (`n_estimators` 154→201, `colsample_bytree` 1,0→0,8, `min_child_samples` 40→80, `reg_alpha` 0→1, `reg_lambda` 1→0, `subsample` 1,0→0,8). Le snapshot et la configuration ont changé, mais aucune ablation ne démontre la causalité. L'investigation de ce candidat rejeté est close : conserver l'incumbent v1 et les gates existantes. Ces deux seeds de développement ne mesurent ni la fréquence opérationnelle ni la performance en production ; le critère global reste **partiel**. Preuve : `reports/success/33_worker_6h_independent_seed_replication_20261211.json`.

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

### Diagnostic développement du biais 24 h — non promotionnel

Un diagnostic walk-forward à quatre folds, avec périodes distinctes de
validation, calibration et évaluation, observe un biais normal négatif à 24 h
dans trois folds sur quatre. Le mélange avec le niveau courant n'est pas une
correction fiable : trois folds donnent un poids nul ; dans le quatrième, le
poids 1 dégrade la MAE de 29,61 à 38,03 pp (égale à la baseline naïve) et le
biais de −8,55 à −12,62 pp.

Deux folds contiennent une traversée critique ; toutes deux ont reçu une alerte
plus de 6 h à l'avance, mais les fausses alertes étaient respectivement de 2 et
1 épisode/semaine avant mélange. Les deux autres folds n'avaient aucune
traversée : leur critère d'alerte est **non vérifié**. Ces petits échantillons
de développement ne justifient ni changement des seuils d'alerte ni promotion
d'un calibrateur. Ce diagnostic ne modifie pas les verdicts holdout.

Détails reproductibles : `reports/success/12_walk_forward_bias_calibration_diagnostic_20261210.json`.

### Diagnostic développement des remplissages et alertes — non promotionnel

Un diagnostic supplémentaire a vérifié l'alignement des cibles 24 h avec la
mesure exactement à `issue_time + 24 h`. Huit appels FastAPI locaux, alimentés
par les données de développement et des modèles de fold, ont également rendu
les mêmes prévisions arrondies que le chemin hors ligne. Cela vérifie des
échantillons, pas un déploiement complet ni une livraison Telegram réelle.

Le dataset n'a pas d'étiquette explicite « remplissage ». Un proxy de diagnostic
(pompe active puis hausse mesurée d'au moins 5 pp dans les 6 h) a donc été
utilisé, sans entrer comme feature du modèle. En évaluation normale, les
fenêtres 24 h contenant ce proxy ont un biais moyen de **−9,88 pp** (1 095
fenêtres), contre **+5,53 pp** sans proxy (608 fenêtres). Les fenêtres se
chevauchent et le proxy n'est pas une étiquette terrain ; ce résultat est une
association, pas une causalité. Un classifieur de remplissage avec les features
disponibles à l'instant de prévision a une AUC de validation très variable
(0,581–0,921). Une correction additive globale ajustée sur la calibration
dégrade la MAE d'évaluation dans trois folds sur quatre ; elle n'est pas
promue.

Dans les deux folds de développement qui contiennent une traversée critique,
la première alerte admissible est **PUMP_NO_FLOW**, à 17,28 h et 8,62 h avant
la traversée. À ces instants, l'ETA de traversée dérivée des prévisions est
nulle/absente : les niveaux prévus à 6 h et 24 h restent au-dessus du seuil,
alors que le minimum observé dans les 24 h suivantes atteint respectivement
4,9 % et 0 %. Cela suggère que le diagnostic de pompe, plutôt que la prévision
de traversée, a fourni l'avertissement dans ces deux scénarios de panne
d'alimentation. Ce constat ne démontre pas la cause du holdout manqué du
15 septembre. Le rejeu hors ligne ne mesure pas l'heure d'envoi ou de réception
Telegram. Aucune règle ou modèle de production n'a été changé.

Détails : `reports/success/13_development_refill_warning_diagnostic_20261210.json`.

### Comparaison contrôlée des features de réponse de pompe à 24 h

Le benchmark est le LightGBM 24 h courant (MLflow version 2, run
`d3c227ba8314471b84533739891e0a59`). Le candidat a été ajusté sur les mêmes
**7 362 lignes d'entraînement et de validation**, avec les mêmes paramètres
LightGBM, le même profil et les mêmes cibles ; il ajoute seulement la durée de
la marche de pompe en cours et la variation du niveau depuis le démarrage de
cette marche. Les tendances 1 h, 3 h, 6 h et 24 h existaient déjà dans le
benchmark et restent inchangées. Aucun calibrateur ni réglage supplémentaire
n'a été appliqué.

L'évaluation fraîche utilise une continuation synthétique indépendante de
21 jours (seed `20261223`, sans événements injectés), découpée en trois fenêtres
chronologiques. Le proxy de remplissage futur a été calculé **après** les
prédictions et sert uniquement à ventiler les erreurs. Chaque nombre de proxy
compte des origines de prévision de 15 min dont les fenêtres 24 h se chevauchent,
pas des épisodes indépendants.

| Fold (origines) | Actuel MAE / biais (pp) | Candidat MAE / biais (pp) | Meilleur naïf MAE (pp) | MAE niveau <40 %, actuel → candidat (n) | Proxy remplissage : n ; MAE actuel → candidat ; biais actuel → candidat (pp) | Sans proxy : n ; MAE actuel → candidat ; biais actuel → candidat (pp) | Gates |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 (672) | 10,45 / −0,90 | 10,79 / −0,50 | 21,46 | 7,18 → 7,57 (51) | 551 ; 10,94 → 11,11 ; −2,88 → −2,59 | 121 ; 8,21 → 9,35 ; +8,11 → +9,03 | Échec : MAE et bas niveau |
| 2 (672) | 11,04 / +0,87 | 10,99 / +0,79 | 23,38 | 4,45 → 4,32 (37) | 484 ; 10,03 → 9,54 ; −3,83 → −4,25 | 188 ; 13,65 → 14,74 ; +12,97 → +13,76 | Passe |
| 3 (577) | 13,00 / −7,24 | 12,87 / −6,63 | 19,60 | 10,47 → 9,57 (54) | 489 ; 13,98 → 13,55 ; −9,30 → −8,83 | 88 ; 7,56 → 9,07 ; +4,21 → +5,56 | Échec : biais |

Le candidat bat le naïf dans les trois folds, mais ne satisfait pas tous les
critères dans aucun fold sauf le deuxième : au fold 1, sa MAE globale et sa
MAE de bas niveau empirent ; au fold 3, son biais normal reste hors de la
limite ±3 pp. Le proxy conserve le motif attendu (biais négatif avec
remplissage, positif sans proxy), mais le candidat ne le corrige pas de façon
stable et dégrade les fenêtres sans proxy dans les trois folds. **Hypothèse
non confirmée ; candidat non promu.** Le modèle courant et le benchmark
d'avertissement restent inchangés. Aucun rejeu de la politique ETA, aucune
modification de production et aucune donnée scellée ou Telegram n'ont été
utilisés.

Détails reproductibles : protocole gelé
`reports/success/19_development_24h_pump_response_protocol_20261210.json`,
résultats
`reports/success/20_development_24h_pump_response_comparison_20261210.json`,
et script `scripts/evaluate_24h_pump_response.py`.

### Diagnostic rétrospectif du biais 24 h par cycle de pompe

Ce diagnostic reprend exclusivement la continuation synthétique déjà évaluée
(seed `20261223`) et le modèle incumbent gelé ; l'empreinte des mesures
reproduites correspond exactement au rapport précédent. Aucun candidat n'a été
réentraîné, aucune donnée scellée n'a été consultée et aucun modèle, seuil,
politique d'alerte ou résultat MLflow n'a été modifié. Le biais signé est
`prédiction − niveau observé` : une valeur négative indique une sous-prévision.

Chaque origine de prévision est affectée une seule fois au premier cycle de
pompe réel intersectant son horizon 24 h. Les origines sans cycle intersectant
sont regroupées par jour UTC. Les contributions sont la somme des erreurs du
groupe divisée par le nombre total d'origines du fold ; elles s'additionnent au
biais du fold. Les fenêtres 24 h d'origines adjacentes se chevauchent : les
comptes ne sont donc pas des échantillons indépendants. Les volumes sur 24 h
sont les flux réellement simulés, moyennés sur les origines de chaque groupe ;
le volume du cycle décrit toute la marche de pompe.

| Fold | Groupe | Origines | Niveau au départ du cycle | Pompe du cycle (L ; h) | Pompe / consommation moyennes sur 24 h (L) | Erreur moyenne (pp) | Contribution au biais du fold (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | pompe-001 | 97 | 35,3 % | 680 ; 0,28 | 673 / 403 | −6,49 | −0,94 |
| 1 | pompe-002 | 97 | 34,3 % | 680 ; 0,28 | 673 / 568 | −8,11 | −1,17 |
| 1 | pompe-003 | 97 | 33,1 % | 680 ; 0,28 | 673 / 638 | +5,52 | +0,80 |
| 1 | pompe-004 | 97 | 34,9 % | 680 ; 0,28 | 673 / 427 | −6,99 | −1,01 |
| 1 | pompe-005 | 62 | 34,9 % | 680 ; 0,28 | 675 / 389 | −9,35 | −0,86 |
| 1 | sans cycle (jours UTC regroupés) | 222 | — | — | 0 / 388 | +6,90 | +2,28 |
| 2 | pompe-005 | 35 | 34,9 % | 680 ; 0,28 | 670 / 389 | +2,29 | +0,12 |
| 2 | pompe-006 | 97 | 35,3 % | 680 ; 0,28 | 673 / 314 | −7,28 | −1,05 |
| 2 | pompe-007 | 97 | 33,6 % | 680 ; 0,28 | 673 / 506 | −9,18 | −1,32 |
| 2 | pompe-008 | 98 | 34,9 % | 680 ; 0,28 | 666 / 548 | −7,37 | −1,07 |
| 2 | pompe-009 | 68 | 32,2 % | 760 ; 0,32 | 753 / 556 | +6,07 | +0,61 |
| 2 | sans cycle (jours UTC regroupés) | 277 | — | — | 0 / 349 | +8,70 | +3,59 |
| 3 | pompe-009 | 29 | 32,2 % | 760 ; 0,32 | 750 / 589 | +13,01 | +0,65 |
| 3 | pompe-010 | 97 | 34,8 % | 680 ; 0,28 | 673 / 443 | −10,36 | −1,74 |
| 3 | pompe-011 | 97 | 34,6 % | 680 ; 0,28 | 673 / 407 | −14,29 | −2,40 |
| 3 | pompe-012 | 97 | 35,3 % | 680 ; 0,28 | 673 / 470 | −8,39 | −1,41 |
| 3 | pompe-013 | 97 | 35,3 % | 680 ; 0,28 | 673 / 672 | −17,72 | −2,98 |
| 3 | sans cycle (jours UTC regroupés) | 160 | — | — | 0 / 352 | +2,30 | +0,64 |

Le biais global incumbent reste −0,90 pp, +0,87 pp et −7,24 pp aux folds 1,
2 et 3. Au fold 3, les quatre cycles pompe-010 à pompe-013 apportent ensemble
−8,53 pp au biais du fold ; les groupes sans cycle en compensent +0,64 pp et le
cycle pompe-009 +0,65 pp. La sous-prévision est donc répartie sur plusieurs
cycles consécutifs, et pas seulement sur une marche atypique. Les démarrages
des cycles concernés sont tous proches de 34,6–35,3 % et leurs pompages sont
identiques (680 L, 0,28 h), alors que leurs biais vont de −8,39 à −17,72 pp.
Le plus grand écart, pompe-013, coïncide avec la plus forte consommation moyenne
sur l'horizon (672 L) ; toutefois, des horizons comparables en volume ont aussi
des biais différents d'un fold à l'autre. Le volume total seul n'explique donc
pas la variation ; le diagnostic ne prouve pas sa cause.

Par exemple, pompe-001 (fold 1) et pompe-013 (fold 3) commencent toutes deux
près de 35,3 %, apportent 680 L en 0,28 h, et leurs origines sont centrées vers
midi locale ; pourtant, la consommation moyenne sur 24 h passe de 403 à 672 L
et l'erreur de −6,49 à −17,72 pp. Les niveaux de départ, l'état de pompe et
l'heure d'origine sont documentés par cycle dans le rapport JSON.

Le simulateur a enregistré sur toute la continuation 8 920 L pompés et
9 332 L consommés, sans fuite injectée, et le bilan de volume se réconcilie
exactement. Le détail reproductible, incluant chaque jour sans cycle, les
heures et niveaux d'origine, et les volumes par horizon, se trouve dans
`reports/success/21_development_24h_fold_bias_cycle_diagnostic_20261210.json`.
Le générateur expose ce bilan uniquement par une fonction diagnostique
optionnelle ; la génération habituelle et le schéma des mesures restent
inchangés.

### Expérience appariée de demande sur l'incumbent 24 h

Le protocole a été gelé avant simulation dans
`reports/success/22_development_paired_demand_protocol_20261210.json`.
Une continuation synthétique fraîche (seed `20261224`, 21 jours, sans
événements injectés) fournit huit origines fixes, espacées de 48 h. Chaque
origine a douze continuations de demande (96 continuations au total), et les
huit origines appartiennent à huit cycles distincts. La prévision incumbent et
les 51 features exactes, l'historique visible sur la grille 15 min et l'état
physique/relai au départ sont enregistrés pour chaque origine.

Seule la demande aléatoire pendant `[origine, origine + 24 h)` varie entre les
branches. Le préfixe et la demande après l'horizon restent ceux du scénario de
base ; disponibilité de la pompe, logique de relais, bruit du capteur, pertes
de messages, réseau, réglages et semence du simulateur sont fixes. Le script
vérifie l'identité de l'état jusqu'à l'origine et l'identité des séquences de
bruit capteur, messages et RSSI jusqu'à la fin de l'horizon. La pompe répond
normalement à la trajectoire de demande de chaque continuation.

Le niveau final simulé est le niveau capteur visible dans la fenêtre exacte de
15 min correspondant à la cible incumbent à +24 h ; le niveau physique vrai
est également conservé dans le JSON. La différence signée est
`prévision incumbent − moyenne simulée`. L'écart-type et l'intervalle P10–P90
décrivent la dispersion des douze demandes simulées, pas un intervalle de
confiance.

| Cycle (origine UTC) | Niveau vrai / pompe à l'origine | Prévision (%) | Moyenne simulée (%) | Différence (pp) | Écart-type (pp) | P10–P90 simulé (%) | Consommation / apport pompe moyens (L) | 1er démarrage pompe (n/12 ; délai moyen h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cycle-01 (30 sept., 12 h) | 66,9 % / arrêtée | 56,56 | 74,05 | −17,49 | 20,70 | 40,34–91,84 | 428 / 510 | 9/12 ; 19,69 |
| cycle-02 (2 oct., 12 h) | 41,9 % / arrêtée | 51,81 | 67,42 | −15,60 | 6,05 | 56,37–71,53 | 379 / 680 | 12/12 ; 5,85 |
| cycle-04 (4 oct., 12 h) | 88,1 % / arrêtée | 52,37 | 56,37 | −4,00 | 11,63 | 46,83–65,54 | 432 / 57 | 1/12 ; 20,30 |
| cycle-05 (6 oct., 12 h) | 76,5 % / arrêtée | 49,40 | 60,15 | −10,75 | 21,00 | 39,40–88,12 | 424 / 230 | 4/12 ; 20,16 |
| cycle-06 (8 oct., 12 h) | 59,1 % / arrêtée | 71,94 | 77,59 | −5,65 | 9,05 | 66,62–86,07 | 471 / 683 | 12/12 ; 13,68 |
| cycle-07 (10 oct., 12 h) | 39,9 % / arrêtée | 59,44 | 57,16 | +2,29 | 5,40 | 51,31–63,69 | 490 / 693 | 12/12 ; 3,93 |
| cycle-09 (12 oct., 12 h) | 67,0 % / arrêtée | 62,40 | 63,08 | −0,67 | 21,63 | 38,42–87,24 | 447 / 400 | 7/12 ; 16,05 |
| cycle-10 (14 oct., 12 h) | 37,5 % / arrêtée | 64,16 | 62,88 | +1,28 | 7,85 | 54,14–70,44 | 381 / 680 | 12/12 ; 2,06 |

À ces états fixes, six prévisions sont sous la moyenne des continuations, mais
les différences ne sont pas uniformes. Les cycles 01, 02 et 05 montrent les
plus grandes sous-prévisions ; le cycle 02 a une dispersion relativement
étroite (écart-type 6,05 pp), tandis que les cycles 01 et 05 ont une forte
dispersion. Le cycle 09 est presque sans biais moyen (−0,67 pp), mais sa
dispersion est également élevée. **Sous-prévision moyenne et incertitude
importante coexistent** ; ces résultats conditionnels suggèrent d'étudier les
deux pistes séparément, sans conclure que le modèle est systématiquement biaisé
pour tous les états ni que l'intervalle suffirait au critère de biais.

Cette expérience reste un diagnostic synthétique avec douze tirages de demande
par état, pas une nouvelle validation ni une preuve terrain. Aucun modèle ou
seuil n'a été changé ; aucune donnée scellée, production, politique d'alerte ou
intégration Telegram n'a été touchée. La référence au benchmark d'alerte reste
**26/35 avertissements à temps**. Le rapport complet conserve chaque
continuation, le volume, le timing de remplissage, les niveaux vrais/observés,
les historiques et les empreintes des sources :
`reports/success/23_development_paired_demand_experiment_20261210.json`.
L'évaluateur reproductible est `scripts/evaluate_paired_demand_experiment.py`.
La cause du miss scellé du 15 septembre et l'heure d'arrivée des alertes
Telegram restent non résolues.

### Challenger 24 h par demande et relais — développement uniquement

Le protocole gelé avant sélection et évaluation est
`reports/success/24_relay_demand_challenger_protocol_20261210.json`. Le
challenger forme des profils horaires à partir des seules télémétries de
formation (62 journées complètes, 8 à 9 paires de profils adjacents par
jour local), puis simule le niveau, la pompe, les seuils du relais, la marche à
sec et son délai de reprise. Aucun état de pompe futur, demande future ni bruit
de capteur futur n'est utilisé pour produire une prévision. Le simulateur a été
vérifié contre le générateur avec une trajectoire de demande connue.

Sur les 14 heures d'origine de sélection, réparties sur neuf cycles, la moyenne
des chemins a obtenu une MAE pondérée par cycle de **16,46 pp**, contre
**18,66 pp** pour la médiane ; la moyenne a donc été gelée comme résumé ponctuel.
Sur l'évaluation fraîche (seed `20261228`), les résultats sont :

| Fold (origines partagées) | Incumbent MAE / biais / MAE niveau bas | Challenger MAE / biais / MAE niveau bas | Meilleure naïve MAE | Verdict des gates |
|---|---|---|---:|---|
| 1 (672) | 10,65 / +0,08 / 3,67 pp | 13,15 / −2,83 / 7,69 pp | 22,96 pp | Échec : MAE supérieure à l'incumbent |
| 2 (672) | 9,52 / −0,88 / 5,08 pp | 10,72 / +1,59 / 8,27 pp | 25,45 pp | Échec : MAE supérieure à l'incumbent |
| 3 (577) | 14,66 / +1,83 / 6,63 pp | 11,93 / +0,02 / 9,51 pp | 24,20 pp | Réussite du fold |

Le challenger respecte la limite de biais ±3 pp et bat la meilleure baseline
naïve dans les trois folds, mais ne bat l'incumbent que dans le troisième :
**l'ensemble des critères n'est pas satisfait**. Les MAE de niveau bas sont
rapportées sans être un gate supplémentaire, comme prévu au protocole ; elles
sont plus élevées pour le challenger dans chaque fold. Le fold 3 ne contient
que 577 origines valides : le scénario se termine avant que les dernières
origines de la fenêtre complète aient leur cible à +24 h. Ces origines sans
cible ne sont pas remplacées, et ce fold est plus court que les deux premiers.

Aucun modèle de production, réglage, politique d'alerte ou benchmark n'a changé.
Le benchmark d'alerte reste **26/35 avertissements à temps**. L'essai ne
réévalue ni les délais d'alerte, ni l'arrivée Telegram, ni le miss scellé du
15 septembre ; ces deux derniers points restent non résolus. Résultats
reproductibles dans
`reports/success/25_relay_demand_challenger_results_20261210.json` ;
évaluateur dans `scripts/evaluate_relay_demand_challenger.py`.

### Prévision à 24 h et niveau courant

Deux essais de développement utilisent chacun six simulations indépendantes
de trois semaines, soit 12 096 prévisions appariées par essai. Dans le premier,
l'ajout du niveau courant aux 51 variables du modèle réentraîné fait passer
la MAE de 11,66 à 11,64 pp. Les deux variantes respectent la limite de biais
de ±3 pp pendant 13 semaines sur 18, contre 14 pour le modèle de référence.

Sur six autres simulations, le recentrage sur les 72 heures de prévisions
précédentes fait passer le nombre de semaines conformes de 15 à 16 sur 18.
La MAE augmente dans les six simulations. Sous 40 % au moment de la prévision,
elle passe de 8,03 à 9,26 pp. Aucun candidat ne satisfait tous les critères
chaque semaine. Le modèle en service reste inchangé. Voir les [résultats
et limites](../reports/success/level_ablation/README.md).

### Modèle direct de risque de traversée — développement uniquement

Avec l'accord utilisateur qu'une alerte directe « traversée critique prévue »
compte comme niveau bas prévu, et un budget maximal de **1 fausse alerte par
semaine**, un modèle logistique a été entraîné sur des features disponibles à
l'instant de décision. Les épisodes de panne d'alimentation ont été gardés
entiers dans les partitions ; les étiquettes à horizon 24 h ont été purgées aux
frontières.

Le seuil de score gelé sur calibration (0,913 ; score non calibré, pas une
probabilité) a produit 1 alerte fausse en 1,857 semaine (**0,538/semaine**) et
a averti 18,03 h avant l'unique traversée de calibration. Sur la période
d'évaluation ultérieure de 12 jours, le risque direct a averti 8,87 h avant
l'unique traversée évaluée, avec **0 fausse alerte** ; le diagnostic
`PUMP_NO_FLOW` a averti 8,62 h à l'avance, tandis que la règle d'ETA de
prévision n'a pas averti avant le franchissement (première alerte 38 minutes
après).

Ce résultat est encourageant, mais très provisoire : une seule traversée
indépendante en évaluation et une seule traversée en calibration ne suffisent
pas à établir la fiabilité. Le comparateur ETA utilise des modèles refaits
localement sur les données de développement, non un champion MLflow rechargé ;
le rejeu ne vérifie pas la livraison Telegram. Aucun changement de production
n'a été effectué ; le critère de biais MAE à 24 h restait indépendamment non
satisfait à ce stade.

Détails et protocole : `reports/success/14_development_crossing_risk_experiment_20261210.json`.

### Suivi du risque de traversée v2 — développement uniquement

L'évaluateur et le modèle exacts du premier essai n'ont pas été retrouvés dans
l'historique Git ni dans les artefacts locaux. Une reconstruction a produit un
score de **0,913395** au point de contrôle du 4 septembre à 01:30, contre
**0,9138** dans l'ancien rapport. Ce modèle est donc traité comme un **nouveau
candidat v2** ; le seuil n'a pas été ajusté pour reproduire ce score.

Le candidat v2 et son pipeline de prétraitement ont été enregistrés avec leurs
empreintes SHA-256. Entraînement chronologique : du 8 juillet au 26 août
(4 560 lignes, 4,21 % de labels positifs). Calibration séparée : du 27 août au
9 septembre, avec purge de 24 h. Le seuil de score non calibré **0,900250** a
été choisi sur cette fenêtre ; il a averti **20,03 h** avant l'unique
traversée de calibration et produit **1 fausse alerte sur 1,857 semaine**
(**0,538/semaine**), dans le budget convenu.

Le protocole, le seuil, les règles de correspondance et les seeds de suivi ont
été gelés avant l'évaluation. Sur **12 semaines ordinaires** (seeds
`20261213–20261215`), aucun franchissement critique n'a eu lieu. Le modèle
direct a produit **7 épisodes de fausse alerte**, soit **0,583/semaine**,
inférieur au plafond d'un par semaine. Les chemins ETA et `PUMP_NO_FLOW` n'ont
produit aucune alerte dans ces semaines.

Les essais de panne ciblés restent séparés de cette estimation ordinaire :

- **Coupures longues :** 3 franchissements sur 3 ; le risque direct a averti
  12,48 h, 11,00 h et 10,73 h à l'avance. `PUMP_NO_FLOW` a averti 12,23 h,
  10,75 h et 35,23 h à l'avance. Le chemin ETA n'a fourni aucun avertissement
  admissible à six heures.
- **Coupures courtes :** les 3 scénarios se sont rétablis d'au moins 5 pp dans
  les 24 h suivant la fin de la coupure, sans franchissement critique. Le
  candidat direct a néanmoins émis 3 épisodes d'alerte, et `PUMP_NO_FLOW` un
  épisode, sur ces scénarios ; ils sont rapportés comme stress tests et ne sont
  pas inclus dans le budget des semaines ordinaires.
- **Pompe fonctionnelle sous forte demande :** le rapport initial comptait
  42 franchissements, dont 7 avant le début de la fenêtre de décision (jour 8).
  Sur les **35 franchissements évaluables**, le risque direct en a averti 26
  au moins six heures à l'avance, en a averti 5 trop tard et n'en a pas averti
  4. L'ETA en a averti 8 à temps, 2 trop tard et 25 pas du tout ;
  `PUMP_NO_FLOW` en a averti 2 à temps, 1 trop tard et 32 pas du tout. Le seul
  franchissement dont l'échéance six heures précédant le seuil dépassait la
  fin de la fenêtre avait déjà reçu un avertissement admissible avant cette
  fin. Ce scénario intentionnellement défavorable ne représente pas le taux
  d'alarme d'une semaine ordinaire.

Le diagnostic rétrospectif des **9 cas manqués** par le risque direct montre
qu'à l'échéance, les 9 scores étaient sous le seuil et les 9 lignes admissibles
du point de vue qualité capteur. Le changement de niveau sur 3 h était positif
dans les 9 cas ; ceux sur 1 h, 6 h et 24 h l'étaient dans 8 cas sur 9. La pompe
était active dans 8 cas sur 9. Les 5 alertes tardives sont arrivées 4,5 à
5,83 h après l'échéance ; le changement 1 h au premier avertissement était
alors de -13,8 à -32,9 pp. Les 4 cas sans alerte avaient des scores compris
entre 0,0021 et 0,0471. Trois épisodes de récupération sans franchissement,
dans ce même scénario, sont remontés depuis 16,3–18,1 % avec activité de la
pompe ; ces quelques contrôles et les changements de niveau mixtes ne suffisent
pas à justifier un nouveau modèle ou un changement de seuil. Le candidat v2
reste donc un benchmark gelé, pas un candidat de production.

Les niveaux/pompes des scénarios de coupure et la récupération ont été vérifiés
à part à partir des mêmes générations synthétiques déterministes ; les
prédictions d'alerte n'ont pas été rescorrées. Ces résultats ne remplacent ni
ne combinent le précédent avertissement de **8,87 h** : ils proviennent d'un
nouveau modèle, d'un seuil de calibration séparé et de nouveaux seeds. Ils ne
valident pas la livraison Telegram, n'expliquent pas le holdout manqué et ne
corrigent pas le biais de prévision 24 h. Aucun modèle ou seuil de production
n'a changé ; aucune donnée scellée, exécution MLflow ou notification Telegram
n'a été utilisée.

Détails : `reports/success/16_crossing_risk_candidate_v2_model.json`,
`reports/success/16_development_crossing_risk_v2_protocol_20261210.json` et
`reports/success/17_development_crossing_risk_v2_followup_20261210.json`.
La correction du dénominateur et les traces à l'échéance sont consignées dans
`reports/success/18_heavy_demand_crossing_deadline_diagnostic_20261210.json`.
L'évaluateur versionné se trouve dans
`scripts/evaluate_crossing_risk_followup.py`.

### Alerte anticipée avec historique des franchissements

Une variante hors ligne combine le score v2 et la récurrence des passages
sous le seuil critique lorsque la pompe fonctionne au moins la moitié du temps.
Sur six nouvelles simulations de forte demande récurrente, 161/161 décisions
respectent le préavis de six heures, contre 113/161 pour v2. Avec une alerte
distincte entre 6 et 24 heures avant chaque passage, le résultat est de 141/161.
En régime ordinaire, les deux variantes donnent 15 faux épisodes en 24 semaines.

Après une hausse soudaine de la demande, la variante atteint 105/108.
Trois alertes restent tardives. La variante reste hors ligne. Le [rapport
expérimental](../reports/success/warning_history/README.md) conserve le
benchmark gelé de 26/35 et ne valide pas la réception Telegram.

### Diagnostic des trois retards après changement de consommation

Les trois mesures respectaient les critères de qualité. Au dernier instant
utile, les scores de risque restaient sous le seuil et aucun jour passé ne
correspondait au créneau recherché. Sur douze nouvelles simulations
appariées, la variante testée réduit les fausses alertes de 1,85 à 0,58
par semaine, mais passe de 43/51 à 41/51 avertissements dans les délais.
Dans cinq cas sur douze, le délai de six heures expirait avant la première
décision possible sur des mesures différentes du témoin. Dans les sept
autres cas, aucun avertissement en réaction au changement ne respectait
le préavis pour le premier franchissement. [Variante rejetée](../reports/success/shift_deadlines/README.md).

### Prévision à 24 h avec calendrier local

Sur 16 simulations indépendantes en régime normal, la MAE globale passe de
12,37 à 10,57 points. Pour les 2 467 observations dont le niveau initial est
inférieur à 40 %, la règle conserve exactement la prévision existante.
Le biais hebdomadaire respecte la limite de ±3 points pendant 36 semaines
sur 48, contre 35 pour le modèle actuel. Lors de la réplication, ce taux
recule de 19/24 à 17/24. Le candidat reste hors production.
Voir [les résultats détaillés](../reports/success/level_ablation/calendar/README.md).

Sur les 12 semaines hors limite, 11 présentent une surestimation et la dernière une sous-estimation. Dans les 11 premières, les prévisions émises entre
60 % inclus et 70 % exclu contribuent à hauteur de +2,20 points au biais
moyen de +3,82 points. Le fonctionnement futur de la pompe est connu
uniquement après coup. Ce constat reste une piste à tester.
Voir [le diagnostic des 12 semaines](../reports/success/level_ablation/calendar/bias_audit.md).

Sur 72 nouvelles semaines simulées, une correction limitée aux niveaux
de 60 % inclus à 70 % exclu a porté le nombre de semaines respectant le
seuil de biais de 45 à 48 par rapport au modèle expérimental précédent.
La MAE globale est passée de 11,31 à 11,37 points. Les 3 886 prévisions
émises sous 40 % restent identiques à celles du modèle en service.
Seules 39 semaines satisfont tous les critères. La correction reste hors
production. Voir [la comparaison](../reports/success/level_ablation/calendar/band/README.md).

### Reprise après erreur et alerte en cas de coupure

Une erreur pendant la création de l’alerte pouvait laisser la prévision
enregistrée et empêcher une nouvelle tentative. Le correctif regroupe
les écritures dans une seule transaction. En base isolée, la reprise crée
une seule alerte. Le cas manqué de septembre reste inexpliqué.

En simulation, une estimation conditionnelle sans remplissage après deux
diagnostics consécutifs de pompe sans débit a donné 11/12 décisions dans
les délais. La dernière a eu sept minutes de retard. Cette variante reste
hors production. Voir [les vérifications](../reports/success/worker_warning/README.md).

Dans [la comparaison des fréquences de contrôle](../reports/success/worker_warning/cadence/README.md), les deux cadences (5 et 15 minutes) donnent 21/23 décisions à temps sur de nouvelles coupures simulées. Le gain médian de 10 minutes ne suffit pas pour les deux retards. Dans un cas, le délai estimé dépasse 24 h. Dans l

Dans la [comparaison avec des témoins appariés](../reports/success/worker_warning/demand_twins/README.md), la règle sélectionnée en calibration conserve la confirmation de panne. Elle avertit à temps pour 14/15 franchissements en demande ordinaire et 2/16 à demande multipliée par 2,5. Dans les 15 retards, les mesures du témoin sain et du réservoir en panne restent identiques à la limite des six heures. Dans un autre essai, un signal amont idéal simulé donne 23/23 décisions à temps sur coupures longues, mais 17 faux épisodes sur 24 coupures courtes. Ce signal est absent du matériel actuel. Aucun déploiement.

Dans une [étude distincte du délai de réparation](../reports/success/worker_warning/demand_twins/restoration/README.md), attendre une estimation simulée réduit les faux épisodes de 21 à 11, mais les décisions à temps passent de 20/22 à 18/22 par rapport au signal amont immédiat. Deux échéances précèdent la coupure de 14 et 188 minutes. Deux autres sont manquées à cause de 15 minutes d

Le [test de dimensionnement de la réserve](../reports/success/worker_warning/demand_twins/reserve/sizing/README.md) ramène les franchissements à six heures de 6/36 à 2/36 en forte demande avec un seuil de mise en marche de 50 %. Les deux franchissements restants sont évités à 35 %. Les démarrages en régime sain et forte demande passent de 129 à 173. Le seuil actuel de 35 % est conservé. Le bilan figé des alertes reste à 26/35 et la réception Telegram reste à vérifier.

### Préavis de consommation planifiée

Un calendrier simulé de forte demande porte le nombre de décisions prises
au moins six heures avant le passage critique de 107 à 125 sur 135.
Sept décisions restent tardives et trois passages sans avertissement.
Avec les préavis mixtes, les témoins enregistrent 0,73 puis 0,58 fausse
alerte par semaine. Si chaque témoin conserve une réservation annulée sans
que le système le sache, le plafond est dépassé. Aucun calendrier réel
n’est connecté. La référence de 26/35 reste inchangée. Voir
[l’expérience](../reports/success/usage_notice/README.md).

### Hausse brutale de consommation

Sur deux séries indépendantes de simulations, la règle expérimentale fondée
sur la fréquence des puisages a averti à temps pour 55/66 puis 49/60 passages
critiques. La règle de comparaison a obtenu 52/66 puis 49/60. Le gain initial
ne se répète pas. Les témoins ordinaires ont produit 0,44 puis 0,51 fausse
alerte par semaine avec la règle expérimentale. Dans 13 cas sur 32, les entrées
de la règle étaient identiques à celles du témoin jusqu’à la dernière décision
possible six heures avant le premier passage. La règle reste hors production.
Voir [le rapport](../reports/success/draw_frequency/README.md).

### Contrôle des données utilisées pour les alertes

Sur un instant simulé, les modèles v1 en cache ont donné des diagnostics
cohérents entre prévision et détection dans quatre cas (signal normal, figé,
obstrué et pic). Le retrait de 707 mesures postérieures à la demande n’a
modifié aucune réponse. Le calcul de confiance utilise désormais les
statistiques brutes du capteur. À prévisions et délai estimé identiques,
un test a confirmé que la règle existante bloque l’alerte de niveau bas
prévu si le signal est figé. Le seuil reste inchangé. Le résultat de 26/35
reste la référence. Ce contrôle ne mesure ni le préavis ni la réception
Telegram. Voir [les résultats](../reports/success/serving_quality.json)..

### Délais de décision pour les anomalies

Une nouvelle simulation a produit des décisions dans les délais pour 32/32
capteurs obstrués et 40/40 capteurs figés, mais seulement 2/24 fuites lentes
et 0/24 fuites brusques. Pour 45 des 48 fuites, le débit minimal sur six
heures est resté sous le seuil de 2 L/h pendant toute la fenêtre de détection.
Aucun signal brut de la forêt d’isolement n’est apparu à temps pour ces
48 fuites. La réception Telegram reste à vérifier.
Voir [le diagnostic](../reports/success/anomaly_dispatch/README.md).

### Détection expérimentale des pertes prolongées

Le détecteur a confirmé une baisse prolongée dans les délais pour 20/30
fuites brusques et 24/30 fuites lentes. Sur 32 semaines témoins en régime
ordinaire, aucune fausse alerte confirmée n’a été relevée. Avec une demande
multipliée par 2,5, on en compte 8 en 24 semaines, au-delà du plafond de 6.
Le détecteur a aussi confirmé 33/36 pics de consommation. La baisse de
niveau seule ne permet donc pas de conclure à une fuite. Le détecteur reste
hors production. Voir [les résultats](../reports/success/sustained_loss/README.md).

### Simulation d’un débitmètre en sortie de cuve

Lorsque la fuite se situe entre la cuve et le débitmètre, le détecteur
confirme dans les délais 26/30 fuites brusques et 29/30 fuites lentes.
Aucun des 36 pics de consommation ne déclenche de confirmation. Lorsque
la fuite se situe après le débitmètre, son débit est comptabilisé comme
une consommation et aucune des 60 fuites n’est confirmée. Le seuil
expérimental de 90 % reste hors de portée pour les fuites brusques avec
ce réglage. Le débitmètre est simulé et le système déployé reste inchangé.
Voir [la comparaison des emplacements](../reports/success/outlet_meter/README.md).

Sur les mêmes nouvelles simulations, un contrôle toutes les cinq minutes
a confirmé 58/60 fuites dans les délais, contre 56/60 toutes les quinze
minutes. Il a aussi classé un pic de consommation sur 36 comme une fuite,
contre zéro avec le contrôle à quinze minutes. Les deux variantes restent
hors production. Voir [la comparaison](../reports/success/outlet_meter/cadence/README.md).

### Isolation Forest

Le rapport d'évaluation d'anomalies documente, sur son split test, 4 événements
sur 4 détectés (fuite, coupure, spike et capteur figé), précision de diagnostic
100 % et zéro fausse alerte dans cet échantillon. Les délais moyens dépendent
du type : coupure 1 761 min, fuite 319 min, capteur figé 63 min, spike 13 min.
Échantillon réduit : ne pas généraliser ces chiffres à tous les événements ou à
une installation réelle.

#### Délais de diagnostic en simulation

Le contrôle de développement utilise six nouvelles simulations avec événements
et quatre témoins de 28 jours. Les règles examinent les 30 dernières minutes
avec des mesures valides sur au moins 24 minutes distinctes. Les 16 entrées
de l’Isolation Forest restent inchangées.

| Événement | Délai cible | Diagnostics corrects dans le délai |
|---|---:|---:|
| Capteur figé | 60 min | 30/30 (maximum 42 min) |
| Capteur bloqué | 60 min | 24/24 (maximum 43 min) |
| Fuite lente | 6 h | 5/18 |
| Fuite brutale | 60 min | 0/18 |

Sur la grille de 15 minutes, le premier diagnostic correct du capteur figé
respectait le délai dans 5 cas sur 30 avant l’ajout de la règle courte.
Aucun faux diagnostic de capteur figé sur les 16 semaines témoins.
La variante expérimentale combinant les deux règles de fuite atteint 17/18
dans chaque catégorie, mais produit 141 épisodes de fausse détection confirmée
(au moins deux diagnostics sur trois). Elle reste hors application.
Le critère 6 reste **PARTIAL**. Ces délais ne mesurent pas la réception Telegram.

Reproduction avec `python scripts/evaluate_anomaly_timing.py`, puis avec
`--fresh`. Voir `reports/success/anomaly_timing_selection.json` et
`reports/success/anomaly_timing_fresh.json`, variante `frozen_only`.

#### Fuites et fortes consommations

Sur une nouvelle simulation de développement, le candidat hors ligne signale
dans les délais 23/24 fuites brutales et 23/24 fuites lentes. Les confirmations
dans les délais atteignent respectivement 21/24 et 22/24. Sur 24 semaines
sans incident, les fausses confirmations passent de 216 pour la variante
expérimentale précédente à 10, contre 6 pour les règles actuelles.
Le candidat confirme à tort 23/24 pics de demande prolongés. Trois paires
de simulations donnent exactement les mêmes mesures pour une fuite et une
consommation de même débit. Le candidat reste hors service. Voir le
[rapport](../reports/success/leak_timing/README.md).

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
dispatch Telegram. Le worker journalise désormais l'identifiant d'alerte,
l'instant de prévision, l'heure de décision et l'accusé de réception de l'API
Telegram. **Aucune heure d'observation par un client récepteur n'a encore été
enregistrée** : l'accusé API ne prouve pas l'arrivée visible. Le test live est
**en attente de vérification de la destination et du récepteur** ; aucun appel
à l'API Telegram ni message n'a été envoyé. Le rapport final
de lead-time porte sur un rejeu des règles de production, pas sur une mesure de
latence physique ni sur la réception de chaque notification par Telegram.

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
- Un suivi de développement avec un nouveau seed a obtenu une MAE 6 h au-dessus
  du seuil sur deux contrôles quotidiens consécutifs ; le déclencheur s'est
  activé le 3 octobre. La MAE 24 h était calculable le 1er octobre avec 97
  résultats matures du nouveau régime. Le candidat entraîné en mémoire a
  amélioré la MAE 24 h sur la fenêtre suivante, mais pas la MAE 6 h ; il n'a
  pas été enregistré ni promu. Ce suivi compare les bundles locaux v1 et ne
  prétend pas reproduire le champion v3 de l'ancien rejeu.
- Un test d'intégration séparé a démarré un worker et des services jetables,
  puis publié les mesures par jour jusqu'à la fin du retraining déclenché le
  3 octobre. Les deux runs MLflow sont terminés ; la gate 6 h échoue sur MAE
  relative au champion et biais, la gate 24 h passe, donc la paire reste
  rejetée. Les champions v1 sont restés actifs. Le test n'a pas exercé le
  scheduler d'inférence, l'API de rechargement ni une promotion automatique.
- GitHub Actions a validé les tests sous Python 3.11, 3.12 et 3.13, l'intégration
  MQTT, la qualité du modèle et les deux images Docker sur le commit c04b724.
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
- Ingestion et affichage Grafana en simulation locale, 12/12 sous cinq secondes.
- API/conteneurs : démarrage propre vérifié.
- Dérive/réentraînement : déclenchement et sous-processus worker vérifiés sur
  une stack jetable ; paire de candidats rejetée ; aucune promotion en
  production.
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
| `reports/success/12_walk_forward_bias_calibration_diagnostic_20261210.json` | Diagnostic développement du biais 24 h et du mélange avec persistance ; non promotionnel |
| `reports/success/13_development_refill_warning_diagnostic_20261210.json` | Diagnostic des biais associés aux remplissages, parité d'inférence et traces d'alertes de développement ; non promotionnel |
| `reports/success/19_development_24h_pump_response_protocol_20261210.json` | Protocole gelé de comparaison 24 h ; seed frais, features candidates, splits et gates |
| `reports/success/20_development_24h_pump_response_comparison_20261210.json` | Résultats par fold de l'incumbent, du candidat, des naïfs et du proxy de remplissage ; aucune promotion |
| `scripts/evaluate_24h_pump_response.py` | Génération déterministe du scénario et reproduction de l'évaluation sans effets MLflow/production |
| `reports/success/21_development_24h_fold_bias_cycle_diagnostic_20261210.json` | Diagnostic rétrospectif incumbent par cycle, contribution au biais et bilan hydrique simulé ; pas une nouvelle validation |
| `scripts/diagnose_24h_fold_bias_by_cycle.py` | Reproduit les prédictions incumbent et regroupe les erreurs par cycle avec un bilan hydrique facultatif |
| `reports/success/22_development_paired_demand_protocol_20261210.json` | Protocole gelé de continuations appariées, heures d'origine fixes et graines de demande |
| `reports/success/23_development_paired_demand_experiment_20261210.json` | Résultats par cycle des 96 continuations, prédictions, moyennes, dispersions, volumes et timing des remplissages |
| `scripts/evaluate_paired_demand_experiment.py` | Reproduit les continuations appariées et vérifie que seule la demande future varie |
| `reports/success/24_relay_demand_challenger_protocol_20261210.json` | Protocole gelé du challenger par demande et relais, résumé ponctuel, folds et critères d'avancement |
| `reports/success/25_relay_demand_challenger_results_20261210.json` | Sélection moyenne/médiane et comparaison par fold à l'incumbent et aux naïfs ; candidat non promu |
| `scripts/evaluate_relay_demand_challenger.py`, `tests/unit/test_relay_demand_challenger.py` | Évaluateur déterministe, estimation des profils de formation, simulation du relais et tests contre fuite temporelle |
| `src/wlm/alerts/engine.py`, `src/wlm/alerts/service.py`, `tests/unit/test_alert_engine.py` | Timestamps décision/accusé API corrélés par ID d'alerte ; l'heure de réception client reste à mesurer |
| `reports/success/14_development_crossing_risk_experiment_20261210.json` | Essai développement d'un modèle logistique de risque de traversée, seuil gelé et comparaison des alertes ; non promotionnel |
| `reports/success/16_development_crossing_risk_v2_protocol_20261210.json`, `17_development_crossing_risk_v2_followup_20261210.json` | Candidat v2 versionné, calibration séparée et suivi développement sur 12 semaines ordinaires plus scénarios de stress ; non promotionnel |
| `scripts/evaluate_crossing_risk_followup.py`, `reports/success/16_crossing_risk_candidate_v2.joblib` | Évaluateur et pipeline logisticien/prétraitement versionnés par empreintes SHA-256 ; candidat expérimental seulement |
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
| 4. Grafana | Captures synchronisées avec les lignes SQL | Mesure locale du publish MQTT à l'affichage, sans recalcul des modèles |
| 5. MLflow | Run scellé, versions candidates, métriques 6 h/24 h et verdict | Résultats mesurés ; afficher le verdict **FAIL** sans recadrage trompeur |
| 6. DVC | Terminal avec `dvc status` et/ou graphe pipeline | État DVC au moment de la capture seulement |
| 7. API/Compose | `/docs` ou résultats `/health` et `/ready`, plus services Docker actifs | Contrôle d'intégration ; capturer l'environnement réel |
| 8. GitHub Actions | [Exécution du commit c04b724](https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/49001832354) | Sept jobs validés, images construites sans publication GHCR |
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
