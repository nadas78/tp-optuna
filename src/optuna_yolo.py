import optuna
import mlflow
import mlflow.pytorch
from ultralytics import YOLO

def objectif(trial):
    # 1️⃣ Définition des hyperparamètres à optimiser
    epochs = trial.suggest_int("epochs", 5, 20)
    imgsz = trial.suggest_categorical("imgsz", [320, 416, 640])

    # 2️⃣ Démarrer un run MLflow par trial
    with mlflow.start_run(run_name=f"optuna_yolo_trial_{trial.number}"):

        # Log des hyperparamètres
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("imgsz", imgsz)

        # 3️⃣ Charger le modèle YOLO tiny
        model = YOLO("yolov8n.pt")  # tiny version

        # 4️⃣ Lancer l'entraînement
        results = model.train(
            data="data.yaml",
            epochs=epochs,
            imgsz=imgsz,
            device="cpu"  # mets "cuda" si tu as GPU
        )

        # 5️⃣ Récupérer la métrique principale
        mAP50 = results.metrics.box.map50

        # Log des métriques dans MLflow
        mlflow.log_metric("metrics/mAP50(B)", mAP50)

        return mAP50  # Optuna cherche à maximiser cette valeur


def lancer_etude(n_trials=5):
    study = optuna.create_study(direction="maximize")
    study.optimize(objectif, n_trials=n_trials)

    print("🔥 Meilleurs hyperparamètres trouvés :")
    print(study.best_params)
    print("🎯 Meilleure mAP50 :", study.best_value)

if __name__ == "__main__":
    lancer_etude(n_trials=5)
