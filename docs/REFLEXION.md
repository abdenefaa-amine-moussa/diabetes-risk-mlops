# Réflexion sur les essais

1. Meilleur F1 en validation croisée : Random Forest (0,684), retenu comme modèle.
   Meilleur recall : Decision Tree (0,790 en validation croisée, 0,833 sur le test).
2. Le recall mesure la part des cas positifs détectés. Un faux négatif est un risque
   non signalé. Les faux positifs entraînent des examens et une inquiétude inutiles :
   la precision du Random Forest sur le test est de 0,609. Nous retenons le F1,
   qui équilibre precision et recall.
3. Un zéro de Glucose, BloodPressure, SkinThickness, Insulin ou BMI représente ici
   une mesure manquante. Il est remplacé par la médiane, calculée dans le pipeline
   sur les seules données d'entraînement, pour éviter la fuite de données.
4. Limites : 768 observations, uniquement des femmes Pima de 21 ans et plus.
   Le modèle ne se généralise pas à toute la population et ne pose pas de diagnostic.