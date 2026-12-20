"""
XGBoost 分类模型训练脚本（与论文建模所用流程完全一致，类结构版本）
====================================================================

流程：
    1. 读取数据train_set和test_set 是由 data/all_data.xlsx，按 7:3 分层切分训练集与保留测试集（random_state=42）
    2. 训练集上做 5 折交叉验证（ROC-AUC，评估稳定性）
    3. 用固定超参数训练最终模型（见下方 XGB_PARAMS，即已发布模型的最终参数）
    4. 保留测试集评估（Accuracy / Precision / Recall / F1 / ROC-AUC / PR-AUC）
    5. 绘制并保存 ROC / PR 曲线（对应论文 Figure 1C / 1D）
    6. 分析 Morgan 指纹位重要性
    7. 保存模型至 model/xgb_best_model.joblib

用法：
    python xgboost_model.py
"""

import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
import joblib

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

DATA_PATH = "data/train_set.xlsx"
TEST_PATH = "data/test_set.xlsx"
RESULTS_DIR = "results"
MODEL_PATH = "model/xgb_best_model1.joblib"
RANDOM_STATE = 42

FIXED_PARAMS = dict(
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

PARAM_GRID = {
    "n_estimators": [3, 5, 7],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.02, 0.03, 0.05],
    "subsample": [0.7, 0.8, 0.9],
}


class XGBoostPipeline:
    """XGBoost 二分类模型训练流水线（网格搜索 4 个超参数，其余固定）。"""

    def __init__(self, train_path=DATA_PATH, test_path=TEST_PATH,
                 results_dir=RESULTS_DIR, model_path=MODEL_PATH,
                 fixed_params=FIXED_PARAMS, param_grid=PARAM_GRID,
                 random_state=RANDOM_STATE):
        self.train_path = train_path
        self.test_path = test_path
        self.results_dir = results_dir
        self.model_path = model_path
        self.fixed_params = fixed_params
        self.param_grid = param_grid
        self.random_state = random_state

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.best_params = None
        self.grid_search_result = None

        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

    def load_data(self):
        train_df = pd.read_excel(self.train_path)
        test_df = pd.read_excel(self.test_path)

        self.X_train = train_df.drop(columns=["label"])
        self.y_train = train_df["label"]
        self.X_test = test_df.drop(columns=["label"])
        self.y_test = test_df["label"]
        self.X_test = self.X_test[self.X_train.columns]

        print(f"训练集加载完成: {self.train_path}  样本数={len(self.y_train)}, 特征数={self.X_train.shape[1]}")
        print(f"测试集加载完成: {self.test_path}  样本数={len(self.y_test)}, 特征数={self.X_test.shape[1]}")
        return self

    def grid_search(self):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        base_model = XGBClassifier(**self.fixed_params)
        grid = GridSearchCV(
            estimator=base_model,
            param_grid=self.param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=False,
        )
        grid.fit(self.X_train, self.y_train)

        self.grid_search_result = grid
        self.best_params = grid.best_params_
        print("\n===== 网格搜索最优参数 =====")
        print("Best ROC-AUC (CV):", grid.best_score_)
        print("Best params     :", self.best_params)
        return self

    def build_model(self):
        model_params = dict(self.fixed_params)
        model_params.update(self.best_params)
        self.model = XGBClassifier(**model_params)
        print(f"\n最终模型参数: {model_params}")
        return self

    def cross_validate(self):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(
            self.model, self.X_train, self.y_train,
            scoring="roc_auc", cv=cv, n_jobs=-1,
        )
        print("\n===== 5-Fold CV ROC-AUC (最优参数) =====")
        print("每折:", scores)
        print("均值:", scores.mean())
        print("标准差:", scores.std())
        return self

    def train(self):
        self.model.fit(self.X_train, self.y_train)
        print("\n模型训练完成")
        return self

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        y_proba = self.model.predict_proba(self.X_test)[:, 1]

        print("\n===== 测试集评估结果 =====")
        print("Accuracy :", accuracy_score(self.y_test, y_pred))
        print("Precision:", precision_score(self.y_test, y_pred))
        print("Recall   :", recall_score(self.y_test, y_pred))
        print("F1-score :", f1_score(self.y_test, y_pred))
        print("ROC-AUC  :", roc_auc_score(self.y_test, y_proba))
        print("PR-AUC   :", average_precision_score(self.y_test, y_proba))
        print("\nConfusion Matrix:")
        print(confusion_matrix(self.y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        return self

    def plot_roc_curve(self):
        y_proba = self.model.predict_proba(self.X_test)[:, 1]
        fpr, tpr, _ = roc_curve(self.y_test, y_proba)
        roc_auc = roc_auc_score(self.y_test, y_proba)

        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - XGBoost")
        plt.legend(loc="lower right")
        plt.grid(True)

        roc_path = os.path.join(self.results_dir, "xgb_roc_curve.png")
        plt.savefig(roc_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"\nROC 曲线已保存: {roc_path}")
        return self

    def plot_pr_curve(self):
        y_proba = self.model.predict_proba(self.X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(self.y_test, y_proba)
        pr_auc = average_precision_score(self.y_test, y_proba)
        baseline = self.y_test.mean()

        plt.figure(figsize=(6, 6))
        plt.plot(recall, precision, label=f"PR (AP = {pr_auc:.3f})")
        plt.hlines(baseline, 0, 1, linestyles="--",
                   label=f"Random baseline (Pos rate = {baseline:.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve - XGBoost")
        plt.legend(loc="lower left")
        plt.grid(True)

        pr_path = os.path.join(self.results_dir, "xgb_pr_curve.png")
        plt.savefig(pr_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"PR 曲线已保存: {pr_path}")
        return self

    def analyze_feature_importance(self, top_n=30):
        fi = pd.DataFrame({
            "feature": self.X_train.columns,     # ← 关键修复
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)

        morgan_fi = fi[fi["feature"].str.startswith("morgan_bit")]
        print(f"\n===== Top {top_n} Morgan Bits =====")
        print(morgan_fi.head(top_n))
        return self

    def save_model(self):
        joblib.dump(self.model, self.model_path)
        print(f"\n模型已保存: {self.model_path}")
        if self.best_params is not None:
            params_path = os.path.join(self.results_dir, "xgb_best_params.json")
            with open(params_path, "w", encoding="utf-8") as f:
                json.dump(self.best_params, f, indent=2, ensure_ascii=False)
            print(f"最优参数已保存: {params_path}")
        return self

    def run(self):
        return (
            self.load_data()
                .grid_search()
                .build_model()
                .cross_validate()
                .train()
                .evaluate()
                .plot_roc_curve()
                .plot_pr_curve()
                .analyze_feature_importance()
                .save_model()
        )


if __name__ == "__main__":
    XGBoostPipeline().run()
